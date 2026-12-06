"""GPU verification suite for Blackwell SM100/SM103 CuTe DSL AOT RMSNorm & Fused-Add-RMSNorm.

Covers:
1. Standalone AOT `.so` build (in a child process) + runtime `tvm_ffi` load with
   strict zero-`cutlass` import assertion.
2. Numerical exactness vs `rmsnorm_ref` and `fused_add_rmsnorm_ref` across all
   Kimi K3.1 Pro hidden sizes H in {128, 512, 1536, 3584, 7168} and dynamic T in
   {0, 1, 7, 16, 64, 65, 128, 129, 256, 257, 513, 4096}, including bit-exact
   residual update, edge cases (zero input, eps=1e-6), and in-place `out is x`.
3. Fail-fast behavior on unsupported hidden size (zero silent fallback).
4. CUDA Graph capture & replay (2 mutated replay steps) for both Decode and Prefill
   dispatch paths.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import torch

import laoyao_ops as ops
from laoyao_ops._core.arch import get_arch_tag
from laoyao_ops._core.loader import aot_status, clear_loader_cache
from laoyao_ops.kernels.ref.basic import fused_add_rmsnorm_ref, rmsnorm_ref

HIDDEN_SIZES = (128, 512, 1536, 3584, 7168)
TOKEN_COUNTS = (0, 1, 7, 16, 64, 65, 128, 129, 256, 257, 513, 4096)


def _default_compiled_root() -> Path:
    env = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "python" / "laoyao_ops" / "_compiled"


def ensure_aot_bundle(compiled_root: Path, arch_tag: str, *, rebuild: bool = False) -> Path:
    """Compile the unified AOT `.so` in a child subprocess so runtime never imports cutlass."""
    arch_dir = compiled_root / arch_tag
    so_path = arch_dir / "liblaoyao_ops.so"
    manifest_path = arch_dir / "manifest.json"
    if not rebuild and so_path.is_file() and manifest_path.is_file():
        return so_path

    print(f"[BUILD] Compiling unified kimi_k31p_sm103 AOT .so into {arch_dir} ...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "laoyao_ops.aot",
            "build",
            "--profile",
            "kimi_k31p_sm103",
            "--arch",
            arch_tag,
            "--output-dir",
            str(compiled_root),
        ],
        check=True,
    )
    return so_path


def test_aot_load_and_zero_cutlass() -> None:
    """Verify standalone AOT .so loads via tvm_ffi without importing cutlass."""
    status = aot_status()
    print(f"[INFO] aot_status = {status}")
    assert status["loaded"], f"AOT bundle failed to load: {status}"
    for h in HIDDEN_SIZES:
        assert f"rmsnorm[dtype=bf16,hidden_size={h}]" in status["kernels"], f"Missing rmsnorm H={h}"
        assert (
            f"fused_add_rmsnorm[dtype=bf16,hidden_size={h}]" in status["kernels"]
        ), f"Missing fused_add_rmsnorm H={h}"

    assert "rmsnorm[dtype=bf16,hidden_size=dynamic]" in status["kernels"], "Missing dynamic rmsnorm"
    assert (
        "fused_add_rmsnorm[dtype=bf16,hidden_size=dynamic]" in status["kernels"]
    ), "Missing dynamic fused_add_rmsnorm"

    # Fail-fast checks: non-multiple-of-8 H and wrong dtype (zero silent fallback).
    x_bad_h = torch.randn((4, 12), dtype=torch.bfloat16, device="cuda")
    w_bad_h = torch.ones((12,), dtype=torch.bfloat16, device="cuda")
    try:
        ops.rmsnorm(x_bad_h, w_bad_h)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for non-mult-8 hidden_size=12")

    x_fp32 = torch.randn((4, 128), dtype=torch.float32, device="cuda")
    w_fp32 = torch.ones((128,), dtype=torch.float32, device="cuda")
    try:
        ops.rmsnorm(x_fp32, w_fp32)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for float32 rmsnorm")

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print("[PASS] Standalone AOT .so loaded cleanly with zero cutlass import & fail-fast verified")


def _assert_bf16_exactness(got: torch.Tensor, ref: torch.Tensor, *, label: str) -> tuple[float, int, float]:
    """Verify BF16 output matches PyTorch ref within 2e-2 atol / 1.5e-2 rtol and <=2 ULP."""
    if got.numel() == 0:
        return 0.0, 0, 100.0
    diff = (got.float() - ref.float()).abs()
    max_abs = diff.max().item()
    # Strict max_abs <= 2e-2 for all normal magnitudes (|ref| <= 2.5 where 1 bf16 ULP <= 0.015625),
    # plus allclose(atol=2e-2, rtol=1.5e-2) covering rare 5-sigma Gaussian tails (|ref| > 4 -> 1 ULP = 0.03125).
    normal_mask = ref.float().abs() <= 2.5
    if normal_mask.any():
        normal_max = diff[normal_mask].max().item()
        assert normal_max <= 2e-2, f"{label} normal-range max_abs={normal_max:.6g} > 2e-2"
    assert torch.allclose(got.float(), ref.float(), atol=2e-2, rtol=1.5e-2), (
        f"{label} allclose failed: max_abs={max_abs:.6g}"
    )
    got_bits = got.view(torch.int16).to(torch.int32)
    ref_bits = ref.view(torch.int16).to(torch.int32)
    max_ulp = (got_bits - ref_bits).abs().max().item()
    bit_exact_pct = 100.0 * (got_bits == ref_bits).float().mean().item()
    assert max_ulp <= 2, f"{label} max_ulp={max_ulp} > 2 (max_abs={max_abs:.6g})"
    return max_abs, max_ulp, bit_exact_pct


def test_numerical_exactness() -> None:
    """Verify RMSNorm and Fused-Add-RMSNorm across all H and T (including T=0 and regime boundaries)."""
    torch.manual_seed(202604)
    worst_rms_err = 0.0
    worst_fused_err = 0.0
    worst_ulp = 0
    min_bit_exact_pct = 100.0

    for h in HIDDEN_SIZES:
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        for t in TOKEN_COUNTS:
            x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 1.5
            out = torch.empty_like(x)
            ops.rmsnorm(x, w, eps=1e-5, out=out)
            ref = rmsnorm_ref(x, w, eps=1e-5)
            err, ulp, pct = _assert_bf16_exactness(out, ref, label=f"rmsnorm(T={t}, H={h})")
            worst_rms_err = max(worst_rms_err, err)
            worst_ulp = max(worst_ulp, ulp)
            min_bit_exact_pct = min(min_bit_exact_pct, pct)

            res = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 1.5
            res_got = res.clone()
            out_fused = torch.empty_like(x)
            ops.fused_add_rmsnorm(x, res_got, w, eps=1e-5, out=out_fused)
            ref_norm, ref_res = fused_add_rmsnorm_ref(x, res, w, eps=1e-5)
            assert torch.equal(res_got, ref_res), f"residual mismatch for T={t}, H={h}"
            ferr, fulp, fpct = _assert_bf16_exactness(
                out_fused, ref_norm, label=f"fused_add_rmsnorm(T={t}, H={h})"
            )
            worst_fused_err = max(worst_fused_err, ferr)
            worst_ulp = max(worst_ulp, fulp)
            min_bit_exact_pct = min(min_bit_exact_pct, fpct)

        # Edge cases: zero input, eps=1e-6, and in-place aliasing (out is x).
        x_zero = torch.zeros((7, h), dtype=torch.bfloat16, device="cuda")
        o_zero = ops.rmsnorm(x_zero, w, eps=1e-6)
        assert torch.equal(o_zero, torch.zeros_like(x_zero)), f"zero-input mismatch H={h}"

        x_alias = torch.randn((19, h), dtype=torch.bfloat16, device="cuda")
        r_alias = torch.randn((19, h), dtype=torch.bfloat16, device="cuda")
        ref_an, ref_ar = fused_add_rmsnorm_ref(x_alias, r_alias, w, eps=1e-6)
        ops.fused_add_rmsnorm(x_alias, r_alias, w, eps=1e-6, out=x_alias)
        assert torch.equal(r_alias, ref_ar), f"in-place residual mismatch H={h}"
        _assert_bf16_exactness(x_alias, ref_an, label=f"in-place out=x (H={h})")

    # Universal dynamic-H CuTe DSL AOT path: arbitrary H % 8 == 0 outside static hot-path list!
    for h_dyn in (8, 24, 256, 1024, 2048, 4096, 8192, 16384):
        w_d = 0.8 + 0.4 * torch.rand((h_dyn,), dtype=torch.bfloat16, device="cuda")
        for t_d in (0, 1, 17, 257):
            x_d = torch.randn((t_d, h_dyn), dtype=torch.bfloat16, device="cuda") * 1.5
            o_d = ops.rmsnorm(x_d, w_d, eps=1e-5)
            _assert_bf16_exactness(o_d, rmsnorm_ref(x_d, w_d, eps=1e-5), label=f"dyn rmsnorm({t_d},{h_dyn})")

            r_d = torch.randn((t_d, h_dyn), dtype=torch.bfloat16, device="cuda") * 1.5
            r_got = r_d.clone()
            o_fd, r_out = ops.fused_add_rmsnorm(x_d, r_got, w_d, eps=1e-5)
            ref_fn, ref_fr = fused_add_rmsnorm_ref(x_d, r_d, w_d, eps=1e-5)
            assert torch.equal(r_out, ref_fr), f"dyn residual mismatch ({t_d}, {h_dyn})"
            _assert_bf16_exactness(o_fd, ref_fn, label=f"dyn fused_add({t_d},{h_dyn})")

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print(
        f"[PASS] Exactness verified across H={HIDDEN_SIZES} x T={TOKEN_COUNTS} "
        f"(worst max_abs: rmsnorm={worst_rms_err:.4e}, fused_add={worst_fused_err:.4e}, "
        f"max_ulp={worst_ulp}, min_bit_exact={min_bit_exact_pct:.4f}%; "
        f"residual bit-exact; in-place out=x passed)"
    )


def test_cuda_graph_capture_and_replay() -> None:
    """Verify CUDA Graph capture + 2 mutated replay steps for Decode and Prefill regimes."""
    torch.manual_seed(202605)
    graph_cases = [
        ("Decode H=7168 T=16", 16, 7168),
        ("Decode H=1536 T=16", 16, 1536),
        ("Decode H=128 T=7", 7, 128),
        ("Prefill H=7168 T=513", 513, 7168),
        ("Prefill H=1536 T=513", 513, 1536),
        ("Prefill H=512 T=513", 513, 512),
    ]

    for label, t, h in graph_cases:
        x_r = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        w_r = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        o_r = torch.empty_like(x_r)

        x_f = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        res_f = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        w_f = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        o_f = torch.empty_like(x_f)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(2):
                ops.rmsnorm(x_r, w_r, eps=1e-5, out=o_r)
                ops.fused_add_rmsnorm(x_f, res_f.clone(), w_f, eps=1e-5, out=o_f)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            ops.rmsnorm(x_r, w_r, eps=1e-5, out=o_r)
            ops.fused_add_rmsnorm(x_f, res_f, w_f, eps=1e-5, out=o_f)
        torch.cuda.synchronize()

        for step in range(2):
            new_xr = torch.randn_like(x_r) * (step + 1.25)
            new_xf = torch.randn_like(x_f) * (step + 0.75)
            new_rf = torch.randn_like(res_f) * (step + 1.5)
            x_r.copy_(new_xr)
            x_f.copy_(new_xf)
            res_f.copy_(new_rf)

            g.replay()
            torch.cuda.synchronize()

            ref_r = rmsnorm_ref(new_xr, w_r, eps=1e-5)
            _assert_bf16_exactness(o_r, ref_r, label=f"{label} step {step} rmsnorm graph")

            ref_fn, ref_fr = fused_add_rmsnorm_ref(new_xf, new_rf, w_f, eps=1e-5)
            assert torch.equal(res_f, ref_fr), f"{label} step {step} residual graph mismatch"
            _assert_bf16_exactness(o_f, ref_fn, label=f"{label} step {step} fused_add graph")

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print(f"[PASS] CUDA Graph capture & 2-step mutated replay passed for all {len(graph_cases)} cases")


def main() -> int:
    parser = argparse.ArgumentParser(description="Test SM100/SM103 CuTe DSL AOT RMSNorm")
    parser.add_argument("--compiled-dir", type=Path, default=None)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for RMSNorm tests")

    compiled_root = (args.compiled_dir or _default_compiled_root()).resolve()
    arch_tag = get_arch_tag()
    ensure_aot_bundle(compiled_root, arch_tag, rebuild=args.rebuild)

    os.environ["LAOYAO_OPS_COMPILED_DIR"] = str(compiled_root)
    clear_loader_cache()

    test_aot_load_and_zero_cutlass()
    test_numerical_exactness()
    test_cuda_graph_capture_and_replay()
    print("ALL SM100 CUTE DSL AOT RMSNORM TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
