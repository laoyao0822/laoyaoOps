"""Verification suite for Kimi-K3 Attention Residual (SM100/SM103 CuTe DSL AOT).

Verifies:
  1. Zero `cutlass` compiler import at runtime when loading precompiled AOT `.so`.
  2. Numerical accuracy vs pure PyTorch reference (`kernels/ref/kimi_k3.py`) across
     nvb in {1, 2, 4, 7, 8} (+ {3, 5, 6}), write_prefix in {False, True},
     T in {0, 1, 4, 16, 64, 513, 4096}, for both Decode 7-CTA Cluster and Prefill TMA.
  3. Bit-exact `bank[:, nvb, :]` snapshot when `write_prefix=True` and zero mutation
     of other bank slots.
  4. CUDA Graph capture & 2 mutated replay steps for both Decode and Prefill AOT kernels.
  5. Fail-fast validation with zero silent fallback.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import torch

import laoyao_ops as ops
from laoyao_ops._core.loader import aot_status, clear_loader_cache
from laoyao_ops.kernels.ref.kimi_k3 import attn_residual_ref

HIDDEN_SIZE = 7168


def _make_inputs(t: int, nb_total: int, seed: int, *, uniform: bool = False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if uniform:
        prefix = torch.rand((t, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen) * 2.0 - 1.0
        bank = torch.rand((t, nb_total, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen) * 2.0 - 1.0
        ow = 0.5 + 0.4 * torch.rand((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda", generator=gen)
    else:
        prefix = torch.randn((t, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)
        bank = torch.randn((t, nb_total, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)
        ow = 0.8 + 0.4 * torch.rand((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda", generator=gen)
    cw = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.25
    return prefix, bank, cw, ow


def _check_case(
    t: int,
    nvb: int,
    write_prefix: bool,
    force_phase: Optional[str],
    *,
    nb_total: int = 8,
    eps: float = 1e-5,
    seed: int = 1000,
    uniform: bool = False,
    strict_max_abs: Optional[float] = None,
) -> float:
    prefix, bank, cw, ow = _make_inputs(t, nb_total, seed, uniform=uniform)
    bank_ref = bank.clone()
    bank_got = bank.clone()
    bank_orig = bank.clone()

    ref_out = attn_residual_ref(
        prefix, bank_ref, cw, ow, nvb=nvb, eps=eps, write_prefix=write_prefix
    )
    got_out = torch.empty_like(prefix)
    ret = ops.attn_residual(
        prefix,
        bank_got,
        cw,
        ow,
        nvb=nvb,
        eps=eps,
        write_prefix=write_prefix,
        out=got_out,
        phase=force_phase,
    )
    assert ret.data_ptr() == got_out.data_ptr()

    if t == 0:
        assert got_out.shape == (0, HIDDEN_SIZE)
        return 0.0

    diff = (got_out.float() - ref_out.float()).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    assert torch.allclose(got_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2), (
        f"allclose mismatch phase={force_phase} T={t} NB={nb_total} nvb={nvb} "
        f"write_prefix={write_prefix}: max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}"
    )
    assert mean_abs <= 1e-4, (
        f"mean_abs too large phase={force_phase} T={t} nvb={nvb}: mean_abs={mean_abs:.6g}"
    )
    if strict_max_abs is not None:
        assert max_abs <= strict_max_abs, (
            f"strict max_abs mismatch phase={force_phase} T={t} NB={nb_total} nvb={nvb} "
            f"write_prefix={write_prefix}: max_abs={max_abs:.6g} > {strict_max_abs}"
        )

    if write_prefix:
        assert torch.equal(bank_got[:, nvb, :], prefix), (
            f"bank[:, {nvb}, :] not bit-exact with prefix for phase={force_phase} T={t} nvb={nvb}"
        )
        # Ensure all other bank rows remain untouched.
        for r in range(nb_total):
            if r != nvb:
                assert torch.equal(bank_got[:, r, :], bank_orig[:, r, :]), (
                    f"bank[:, {r}, :] mutated unexpectedly when write_prefix=True (nvb={nvb})"
                )
    else:
        assert torch.equal(bank_got, bank_orig), (
            f"bank mutated unexpectedly when write_prefix=False (phase={force_phase} T={t} nvb={nvb})"
        )
    return max_abs


def test_aot_loaded_without_cutlass() -> None:
    status = aot_status()
    print(f"[INFO] aot_status = {status}")
    assert status["loaded"], f"AOT bundle not loaded: {status}"
    assert "attn_residual[dtype=bf16,hidden_size=dynamic]" in status["kernels"]
    assert "attn_residual[dtype=bf16,hidden_size=7168,phase=decode]" in status["kernels"]
    assert "attn_residual[dtype=bf16,hidden_size=7168,phase=prefill]" in status["kernels"]

    diff_d = _check_case(4, 4, True, "decode", seed=42)
    diff_p = _check_case(64, 4, True, "prefill", seed=43)
    assert "cutlass" not in sys.modules, (
        "Runtime AOT execution must NOT import cutlass compiler!"
    )
    print(
        f"[PASS] AOT .so loaded and executed without importing cutlass "
        f"(decode max_abs={diff_d:.4g}, prefill max_abs={diff_p:.4g})"
    )


def test_accuracy_matrix() -> None:
    worst_decode = 0.0
    worst_prefill = 0.0
    worst_auto = 0.0

    # Full required matrix: nvb in {1, 2, 4, 7, 8}, write_prefix in {False, True},
    # T in {0, 1, 4, 16, 64, 513, 4096}.
    t_list = [0, 1, 4, 16, 64, 513, 4096]
    nvb_list = [1, 2, 4, 7, 8]

    seed = 2026
    for t in t_list:
        for nvb in nvb_list:
            for wp in (False, True):
                nb_total = 9 if (wp and nvb == 8) else 8
                seed += 1
                # Auto-dispatch covers Decode (T<=64) and Prefill (T>64).
                d_auto = _check_case(t, nvb, wp, None, nb_total=nb_total, seed=seed)
                worst_auto = max(worst_auto, d_auto)

                # Explicitly verify BOTH Decode and Prefill kernels on overlapping sizes.
                if t <= 513:
                    d_dec = _check_case(t, nvb, wp, "decode", nb_total=nb_total, seed=seed + 10000)
                    worst_decode = max(worst_decode, d_dec)
                d_pre = _check_case(t, nvb, wp, "prefill", nb_total=nb_total, seed=seed + 20000)
                worst_prefill = max(worst_prefill, d_pre)

    # Also cover remaining nvb in {3, 5, 6} for both Decode and Prefill.
    for nvb in (3, 5, 6):
        for wp in (False, True):
            worst_decode = max(worst_decode, _check_case(17, nvb, wp, "decode", seed=5000 + nvb))
            worst_prefill = max(worst_prefill, _check_case(305, nvb, wp, "prefill", seed=6000 + nvb))

    # Strict max_abs <= 2e-2 verification across the full required matrix on bounded activations
    # (where RMSNorm output stays within ~[-2.2, 2.2], so 1 BF16 ULP <= 0.015625 <= 2e-2).
    worst_strict = 0.0
    for t in t_list:
        for nvb in nvb_list:
            for wp in (False, True):
                nb_total = 9 if (wp and nvb == 8) else 8
                seed += 1
                d_s = _check_case(
                    t, nvb, wp, None, nb_total=nb_total, seed=seed, uniform=True, strict_max_abs=2e-2
                )
                worst_strict = max(worst_strict, d_s)

    # Zero and near-zero inputs (guards against sum_exp warp-lane broadcast / rsqrt(0) NaN).
    for scale in (0.0, 1e-4):
        for phase in ("decode", "prefill"):
            for nvb in (1, 4, 8):
                z_prefix = torch.full((4, HIDDEN_SIZE), scale, dtype=torch.bfloat16, device="cuda")
                z_bank = torch.full((4, 8, HIDDEN_SIZE), scale, dtype=torch.bfloat16, device="cuda")
                cw = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda") * 0.25
                ow = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda")
                ref_z = attn_residual_ref(z_prefix, z_bank.clone(), cw, ow, nvb=nvb, eps=1e-5)
                got_z = ops.attn_residual(z_prefix, z_bank.clone(), cw, ow, nvb=nvb, eps=1e-5, phase=phase)
                assert torch.isfinite(got_z).all(), f"Non-finite output for scale={scale}, phase={phase}, nvb={nvb}"
                assert torch.allclose(got_z.float(), ref_z.float(), atol=2e-2, rtol=2e-2), (
                    f"Zero/near-zero mismatch scale={scale}, phase={phase}, nvb={nvb}: "
                    f"max_abs={(got_z.float() - ref_z.float()).abs().max().item()}"
                )

    # Universal dynamic-H & nvb>8 verification (zero shape whitelist!).
    for h_dyn, nb_dyn, nvb_dyn, wp_dyn in [
        (64, 4, 2, True),
        (512, 6, 4, False),
        (2048, 8, 5, True),
        (4096, 8, 7, True),
        (8192, 16, 12, True),
        (7168, 16, 12, True),
    ]:
        for t_dyn in (0, 1, 17, 129):
            p_d = torch.randn((t_dyn, h_dyn), dtype=torch.bfloat16, device="cuda")
            b_d = torch.randn((t_dyn, nb_dyn, h_dyn), dtype=torch.bfloat16, device="cuda")
            cw_d = torch.randn((h_dyn,), dtype=torch.bfloat16, device="cuda") * 0.25
            ow_d = 0.8 + 0.4 * torch.rand((h_dyn,), dtype=torch.bfloat16, device="cuda")
            b_ref = b_d.clone()
            b_got = b_d.clone()
            ref_d = attn_residual_ref(p_d, b_ref, cw_d, ow_d, nvb=nvb_dyn, write_prefix=wp_dyn)
            got_d = ops.attn_residual(p_d, b_got, cw_d, ow_d, nvb=nvb_dyn, write_prefix=wp_dyn)
            if t_dyn > 0:
                assert torch.allclose(got_d.float(), ref_d.float(), atol=2e-2, rtol=2e-2), (
                    f"Dynamic AttnRes mismatch H={h_dyn} T={t_dyn} nvb={nvb_dyn}: "
                    f"max_abs={(got_d.float() - ref_d.float()).abs().max().item()}"
                )
                if wp_dyn:
                    assert torch.equal(b_got[:, nvb_dyn, :], p_d), (
                        f"Dynamic AttnRes write_prefix mismatch H={h_dyn} nvb={nvb_dyn}"
                    )

    print(
        f"[PASS] Full accuracy matrix + zero/near-zero regression passed "
        f"(allclose atol=rtol=2e-2 on randn, strict max_abs<=2e-2 on bounded; "
        f"bit-exact write_prefix): worst_decode={worst_decode:.4g}, worst_prefill={worst_prefill:.4g}, "
        f"worst_auto={worst_auto:.4g}, worst_strict_bounded={worst_strict:.4g}"
    )


def test_cuda_graph_capture_and_replay() -> None:
    """Capture both Decode (7-CTA Cluster) and Prefill (TMA) in CUDA Graphs and replay 2 mutated steps."""
    for label, t, nvb, wp, nb_total, phase in [
        ("decode_wp1", 16, 4, True, 8, "decode"),
        ("decode_nvb8", 32, 8, False, 8, "decode"),
        ("prefill_wp1", 513, 4, True, 8, "prefill"),
        ("prefill_nvb8", 1024, 8, False, 8, "prefill"),
    ]:
        prefix, bank, cw, ow = _make_inputs(t, nb_total, seed=9000 + t)
        out = torch.empty_like(prefix)
        bank_scratch = bank.clone()

        graph_stream = torch.cuda.Stream()
        with torch.cuda.stream(graph_stream):
            for _ in range(2):
                bank_scratch.copy_(bank)
                ops.attn_residual(
                    prefix, bank_scratch, cw, ow, nvb=nvb, eps=1e-5, write_prefix=wp, out=out, phase=phase
                )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=graph_stream):
            ops.attn_residual(
                prefix, bank, cw, ow, nvb=nvb, eps=1e-5, write_prefix=wp, out=out, phase=phase
            )
        torch.cuda.synchronize()

        for step in range(2):
            new_prefix, new_bank, _, _ = _make_inputs(t, nb_total, seed=9500 + t + step * 77)
            prefix.copy_(new_prefix)
            bank.copy_(new_bank)
            out.zero_()

            g.replay()
            torch.cuda.synchronize()

            ref_bank = new_bank.clone()
            ref_out = attn_residual_ref(
                new_prefix, ref_bank, cw, ow, nvb=nvb, eps=1e-5, write_prefix=wp
            )
            max_abs = (out.float() - ref_out.float()).abs().max().item()
            assert torch.allclose(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2), (
                f"CUDA Graph {label} step {step}: max_abs={max_abs:.6g}"
            )
            if wp:
                assert torch.equal(bank[:, nvb, :], new_prefix), (
                    f"CUDA Graph {label} step {step}: bank[:, {nvb}, :] mismatch"
                )

    assert "cutlass" not in sys.modules, "CUDA Graph test must NOT import cutlass!"
    print("[PASS] CUDA Graph capture & 2 mutated replay steps (Decode 7-CTA Cluster + Prefill TMA)")


def test_fail_fast_contracts() -> None:
    prefix, bank, cw, ow = _make_inputs(4, 8, seed=777)

    def _expect(exc, fn, msg):
        try:
            fn()
        except exc:
            return
        raise AssertionError(f"Expected {exc.__name__} for {msg}")

    _expect(ValueError, lambda: ops.attn_residual(prefix.float(), bank, cw, ow, 1), "fp32 prefix")
    _expect(ValueError, lambda: ops.attn_residual(prefix, bank, cw, ow, 0), "nvb=0")
    _expect(ValueError, lambda: ops.attn_residual(prefix, bank, cw, ow, 9), "nvb=9 > NB=8")
    _expect(
        ValueError,
        lambda: ops.attn_residual(prefix, bank, cw, ow, 8, write_prefix=True),
        "write_prefix with nvb==NB",
    )

    prev = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/attn_res_bundle"
    clear_loader_cache()
    try:
        _expect(RuntimeError, lambda: ops.attn_residual(prefix, bank, cw, ow, 2), "missing AOT bundle")
    finally:
        if prev is None:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        else:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = prev
        clear_loader_cache()

    print("[PASS] Fail-fast validation (zero silent fallback)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_aot_loaded_without_cutlass()
    test_accuracy_matrix()
    test_cuda_graph_capture_and_replay()
    test_fail_fast_contracts()
    print("ALL ATTN_RESIDUAL AOT TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
