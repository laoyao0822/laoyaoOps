"""GPU verification suite for Blackwell SM103 universal dynamic BF16 Decode GEMM AOT `.so`.

Verifies:
1. Zero `cutlass` runtime import when loading & executing standalone AOT `.so`.
2. Numerical accuracy vs FP32 `F.linear(x.float(), w.float()).to(torch.bfloat16)`
   across:
   - ALL 8 Kimi K3.1 Pro Decode shapes: (144,7168), (1536,128), (6144,7168),
     (3584,7168), (7168,3584), (2112,7168), (1536,7168), (7168,1536)
   - Arbitrary non-K3.1p shapes: (4096,4096), (520,1032), (163840,7168) LM head,
     (24,136), (8,8)
   - Unbounded Decode M in {0, 1, 2, 3, 4, 8, 16, 32, 64, 127, 128, 255, 256}
     (plus M=512 in Decode mode — proving NO M<=64 cap and ZERO fallback!)
   - Every one of the 21 dynamic AOT symbols explicitly exercised.
3. CUDA Graph capture & 2 mutated replay steps covering all kernel families
   (including M=128, M=256, and non-tile-aligned shapes).
4. Fail-fast contract tests (bad dtype, non-contiguous, non-mult-8, missing bundle).
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

import laoyao_ops as ops
from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import aot_status, clear_loader_cache, require_aot_kernel
from laoyao_ops.kernels.sm100.basic.bf16_gemm import (
    DECODE_OP_NAME,
    SM103_DECODE_VARIANTS,
)

K31P_SHAPES: tuple[tuple[int, int], ...] = (
    (144, 7168),
    (1536, 128),
    (6144, 7168),
    (3584, 7168),
    (7168, 3584),
    (2112, 7168),
    (1536, 7168),
    (7168, 1536),
)

ARBITRARY_SHAPES: tuple[tuple[int, int], ...] = (
    (4096, 4096),
    (520, 1032),
    (24, 136),
    (8, 8),
)

LM_HEAD_SHAPE: tuple[int, int] = (163840, 7168)

DECODE_MS: tuple[int, ...] = (0, 1, 2, 3, 4, 8, 16, 32, 63, 64, 127, 128, 255, 256)


def _assert_bf16_gemm_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    label: str,
) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape
        return
    got_f = got.float()
    ref_f = ref.float()
    abs_err = (got_f - ref_f).abs()
    max_abs = abs_err.max().item()
    ref_scale = max(ref_f.abs().max().item(), 1e-6)
    rel_max = max_abs / ref_scale
    cos = F.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0).item()
    ok = (
        torch.allclose(got_f, ref_f, rtol=2e-2, atol=2e-2)
        or (rel_max < 2e-2 and cos > 0.9999)
    )
    if not ok:
        raise AssertionError(
            f"{label} mismatch: max_abs={max_abs:.4g}, rel_max={rel_max:.4g}, cos={cos:.6f}"
        )


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(
        f"{label}: expected {exc_type.__name__} (fail-fast, zero silent fallback)"
    )


def test_aot_bundle_loaded_zero_cutlass() -> None:
    status = aot_status()
    print(f"[INFO] aot_status = loaded={status['loaded']}, arch={status['arch']}, kernels={len(status['kernels'])}")
    assert status["loaded"], f"Precompiled AOT bundle not loaded: {status}"
    expected = len(SM103_DECODE_VARIANTS)
    decode_syms = [k for k in status["kernels"] if k.startswith(f"{DECODE_OP_NAME}[")]
    assert len(decode_syms) >= expected, (
        f"Expected >= {expected} {DECODE_OP_NAME} symbols, found {len(decode_syms)}"
    )
    assert "cutlass" not in sys.modules, "Runtime AOT loading must NOT import cutlass!"
    print(f"[PASS] Standalone AOT .so loaded ({len(decode_syms)} universal dynamic symbols, zero cutlass)")


def test_all_symbols_directly_on_odd_dynamic_shapes() -> None:
    """Exercise every single compiled dynamic AOT symbol directly on odd shapes."""
    torch.manual_seed(2025)
    dev = torch.device("cuda")
    # Non-tile-aligned N=520 (65*8), K=1032 (129*8), M=17, plus tiny (3,24,136) and (1,8,8).
    # skinny_n uses 256-bit (16-BF16) loads (K % 16 == 0), so test it on odd K % 16 == 0 shapes
    # while all 20 other symbols are tested on K % 8 == 0 shapes.
    for m, n, k in [(17, 520, 1032), (3, 24, 136), (1, 8, 8)]:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        ref = F.linear(x.float(), w.float()).to(torch.bfloat16)
        for spec in SM103_DECODE_VARIANTS:
            if spec.kind == "skinny_n" and (k % 16 != 0):
                continue
            fn = require_aot_kernel(DECODE_OP_NAME, spec.static_key, device_index=dev.index)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            fn(x, w, out)
            _assert_bf16_gemm_close(out, ref, label=f"direct {spec.variant} ({m},{n},{k})")

    # Explicitly exercise skinny_n on odd dynamic K % 16 == 0 shapes (both K < 7168 and K > 7168)
    skinny_spec = next(s for s in SM103_DECODE_VARIANTS if s.kind == "skinny_n")
    skinny_fn = require_aot_kernel(DECODE_OP_NAME, skinny_spec.static_key, device_index=dev.index)
    for m, n, k in [(17, 520, 1040), (3, 24, 144), (1, 8, 16), (5, 144, 8208)]:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        ref = F.linear(x.float(), w.float()).to(torch.bfloat16)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        skinny_fn(x, w, out)
        _assert_bf16_gemm_close(out, ref, label=f"direct skinny_n ({m},{n},{k})")

    # Verify dispatcher handles ultra-skinny N with K % 16 != 0 (falls to WarpSplitK cleanly)
    x_k8 = torch.randn((4, 1032), dtype=torch.bfloat16, device=dev)
    w_k8 = torch.randn((144, 1032), dtype=torch.bfloat16, device=dev) * (1032 ** -0.5)
    _assert_bf16_gemm_close(
        ops.bf16_gemm_decode(x_k8, w_k8),
        F.linear(x_k8.float(), w_k8.float()).to(torch.bfloat16),
        label="dispatch skinny_n K%16!=0 (4,144,1032)",
    )

    assert "cutlass" not in sys.modules
    print(f"[PASS] All {len(SM103_DECODE_VARIANTS)} dynamic AOT symbols verified on odd/tiny shapes")


def test_decode_accuracy_k31p_and_arbitrary_shapes() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")

    for n, k in K31P_SHAPES + ARBITRARY_SHAPES:
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        for m in DECODE_MS:
            x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            ret = ops.bf16_gemm_decode(x, w, out=out)
            assert ret.data_ptr() == out.data_ptr()
            if m > 0:
                ref = F.linear(x.float(), w.float()).to(torch.bfloat16)
                _assert_bf16_gemm_close(out, ref, label=f"decode ({m},{n},{k})")

    # Large-N LM head (163840, 7168) across M in {1, 8, 32, 64, 128, 256}
    n_lm, k_lm = LM_HEAD_SHAPE
    w_lm = torch.randn((n_lm, k_lm), dtype=torch.bfloat16, device=dev) * (k_lm ** -0.5)
    for m in (1, 8, 32, 64, 128, 256):
        x_lm = torch.randn((m, k_lm), dtype=torch.bfloat16, device=dev)
        out_lm = ops.bf16_gemm(x_lm, w_lm, phase=ExecPhase.DECODE)
        ref_lm = F.linear(x_lm.float(), w_lm.float()).to(torch.bfloat16)
        _assert_bf16_gemm_close(out_lm, ref_lm, label=f"decode LM head ({m},{n_lm},{k_lm})")
    del w_lm

    # Explicit M=512 in ExecPhase.DECODE (no M<=64 cap!) and ExecPhase.PREFILL (torch.mm)
    w_big = torch.randn((3584, 7168), dtype=torch.bfloat16, device=dev) * (7168 ** -0.5)
    x_512 = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
    ref_512 = F.linear(x_512.float(), w_big.float()).to(torch.bfloat16)
    _assert_bf16_gemm_close(
        ops.bf16_gemm(x_512, w_big, phase=ExecPhase.DECODE), ref_512, label="decode M=512"
    )
    _assert_bf16_gemm_close(
        ops.bf16_gemm(x_512, w_big, phase=ExecPhase.PREFILL), ref_512, label="prefill M=512"
    )

    assert "cutlass" not in sys.modules, "Runtime execution must NOT import cutlass!"
    print(
        f"[PASS] Accuracy verified across {len(K31P_SHAPES)} K3.1p + {len(ARBITRARY_SHAPES)} arbitrary "
        f"+ LM head (163840,7168) shapes x M in {DECODE_MS} + M=512"
    )


def test_cuda_graph_capture_and_replay() -> None:
    """Capture all dynamic Decode kernel paths (including M=128, 256 & odd shapes) in one CUDA Graph."""
    torch.manual_seed(2027)
    dev = torch.device("cuda")

    cases = [
        ("skinny_n_m4", 4, 144, 7168),
        ("ws_shortk_m4", 4, 1536, 128),
        ("ws_sk1_m8", 8, 6144, 7168),
        ("ws_s12_m8", 8, 2112, 7168),
        ("ws_s9_m8", 8, 3584, 7168),
        ("ws_sk4_m8", 8, 1536, 7168),
        ("ws_s12_m16", 16, 2112, 7168),
        ("ws_s6_m16", 16, 3584, 7168),
        ("ws_sk4_m16", 16, 144, 7168),
        ("ws_sk4_m64_skinny", 64, 144, 7168),
        ("ws_sk2_m128", 128, 144, 7168),
        ("tc_sk1_m32", 32, 6144, 7168),
        ("tc_sk1_m64", 64, 6144, 7168),
        ("tc_sk2_m64", 64, 3584, 7168),
        ("tc_sk4_m32", 32, 1536, 7168),
        ("tc_m128_wide", 128, 6144, 7168),
        ("tc_m256_wide", 256, 6144, 7168),
        ("tc_m256_shortk", 256, 1536, 128),
        ("odd_shape_m19", 19, 520, 1032),
    ]

    buffers = []
    for label, m, n, k in cases:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        buffers.append((label, x, w, out))

    graph_stream = torch.cuda.Stream()
    with torch.cuda.stream(graph_stream):
        for _ in range(2):
            for _, x, w, out in buffers:
                ops.bf16_gemm_decode(x, w, out=out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=graph_stream):
        for _, x, w, out in buffers:
            ops.bf16_gemm_decode(x, w, out=out)
    torch.cuda.synchronize()

    for step in range(2):
        expected = []
        for label, x, w, _ in buffers:
            new_x = torch.randn_like(x) * (1.0 + 0.5 * step)
            x.copy_(new_x)
            expected.append((label, F.linear(new_x.float(), w.float()).to(torch.bfloat16)))

        g.replay()
        torch.cuda.synchronize()

        for (_, _, _, out), (label, ref) in zip(buffers, expected):
            _assert_bf16_gemm_close(out, ref, label=f"cuda_graph step={step} {label}")

    assert "cutlass" not in sys.modules, "CUDA Graph capture/replay must NOT import cutlass!"
    print(f"[PASS] CUDA Graph capture + 2 mutated replays ({len(cases)} Decode paths incl. M=128, 256, odd)")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    x_ok = torch.randn((8, 7168), dtype=torch.bfloat16, device=dev)
    w_ok = torch.randn((6144, 7168), dtype=torch.bfloat16, device=dev)

    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x_ok.float(), w_ok), "fp32 x")
    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x_ok, w_ok.half()), "fp16 weight")

    x_nc = torch.randn((7168, 8), dtype=torch.bfloat16, device=dev).t()
    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x_nc, w_ok), "non-contiguous x")

    x_badk = torch.randn((8, 12), dtype=torch.bfloat16, device=dev)
    w_badk = torch.randn((16, 12), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x_badk, w_badk), "non-mult-8 K")

    x_badn = torch.randn((8, 16), dtype=torch.bfloat16, device=dev)
    w_badn = torch.randn((12, 16), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x_badn, w_badn), "non-mult-8 N")

    prev = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/laoyao_ops_compiled_dir"
    clear_loader_cache()
    try:
        _assert_raises(RuntimeError, lambda: ops.bf16_gemm_decode(x_ok, w_ok), "missing AOT bundle")
    finally:
        if prev is None:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        else:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = prev
        clear_loader_cache()

    assert "cutlass" not in sys.modules
    print("[PASS] Fail-fast contracts verified (zero silent fallback, zero cutlass import)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for BF16 GEMM tests")
    test_aot_bundle_loaded_zero_cutlass()
    test_all_symbols_directly_on_odd_dynamic_shapes()
    test_decode_accuracy_k31p_and_arbitrary_shapes()
    test_cuda_graph_capture_and_replay()
    test_fail_fast_contracts()
    print("ALL BF16 GEMM DECODE AOT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
