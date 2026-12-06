"""GPU verification suite for Blackwell SM100/SM103 CuTe DSL AOT activation kernels.

Verifies:
  1. Standalone AOT `.so` loading & execution via TVM-FFI with ZERO `cutlass` import at runtime.
  2. Numerical accuracy of `situ_and_mul` (linear_beta=25.0, linear_beta=None, and custom
     runtime beta/linear_beta) and `silu_and_mul` vs PyTorch FP32 references across all
     Kimi K3.1 Pro shapes: D in {768, 3072, 4224, 6144, 33792}, T in {0, 1, 7, 16, 64, 513, 4096}.
  3. Edge dimensions (D in {8, 24, 40}, divisible by 8 but not 16), 2D row-strided
     non-contiguous inputs/outputs, and extreme numeric inputs.
  4. CUDA Graph capture & 2 mutated replay steps covering both Decode (128-bit, 128-thread)
     and Prefill (256-bit, 256-thread) dispatch paths.
  5. Fail-fast contract enforcement (missing AOT bundle, wrong dtype, non-multiple-of-8 dim/stride).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

import laoyao_ops as ops
from laoyao_ops._core.arch import get_arch_tag
from laoyao_ops._core.loader import aot_status, clear_loader_cache
from laoyao_ops.kernels.ref.basic import silu_and_mul_ref, situ_and_mul_ref

K31P_DIMS = (768, 3072, 4224, 6144, 33792)
K31P_TOKENS = (0, 1, 7, 16, 64, 513, 4096)


def ensure_aot_bundle(compiled_dir: Path, force_rebuild: bool = False) -> None:
    """Ensure the unified AOT `.so` exists, building in a child subprocess if needed."""
    arch_tag = get_arch_tag()
    lib_path = compiled_dir / arch_tag / "liblaoyao_ops.so"
    manifest_path = compiled_dir / arch_tag / "manifest.json"
    needs_build = force_rebuild or not (lib_path.is_file() and manifest_path.is_file())
    if not needs_build:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        kernels = manifest.get("kernels", {})
        expected = {
            "situ_and_mul[dtype=bf16,has_linear_beta=True]",
            "situ_and_mul[dtype=bf16,has_linear_beta=False]",
            "silu_and_mul[dtype=bf16]",
        }
        if not expected.issubset(kernels.keys()):
            needs_build = True

    if needs_build:
        cmd = [
            sys.executable,
            "-m",
            "laoyao_ops.aot",
            "build",
            "--profile",
            "kimi_k31p_sm103",
            "--arch",
            arch_tag,
            "--output-dir",
            str(compiled_dir),
        ]
        subprocess.run(cmd, check=True)

    os.environ["LAOYAO_OPS_COMPILED_DIR"] = str(compiled_dir)
    clear_loader_cache()


def _assert_bf16_accuracy(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    label: str,
    atol: float = 2e-2,
    rtol: float = 2e-2,
    max_ulp: int = 1,
) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0
        return
    assert got.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
    assert got.shape == ref.shape
    diff = (got.float() - ref.float()).abs()
    max_abs = diff.max().item()
    ulp = (got.view(torch.int16).int() - ref.view(torch.int16).int()).abs().max().item()
    if ulp > max_ulp:
        raise AssertionError(f"{label}: max BF16 ULP={ulp} > {max_ulp} (max_abs={max_abs:.6g})")
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        raise AssertionError(
            f"{label}: allclose failed (max_abs={max_abs:.6g}, max_ulp={ulp}, atol={atol}, rtol={rtol})"
        )
    # Whenever |ref| < 2.0, 1 BF16 ULP <= 0.015625, so strict max_abs <= 2e-2 must hold.
    small_mask = ref.float().abs() < 2.0
    if small_mask.any():
        small_max_abs = diff[small_mask].max().item()
        if small_max_abs > atol:
            raise AssertionError(
                f"{label}: small-magnitude max_abs={small_max_abs:.6g} > {atol:.6g} (max_ulp={ulp})"
            )


def test_zero_cutlass_import() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported before loading AOT .so"
    status = aot_status()
    print(f"[INFO] aot_status = {status}")
    assert status["loaded"], f"AOT bundle failed to load: {status}"
    for key in (
        "situ_and_mul[dtype=bf16,has_linear_beta=True]",
        "situ_and_mul[dtype=bf16,has_linear_beta=False]",
        "silu_and_mul[dtype=bf16]",
    ):
        assert key in status["kernels"], f"Missing AOT symbol {key} in {status['kernels']}"

    x = torch.randn((16, 2 * 768), dtype=torch.bfloat16, device="cuda")
    o = torch.empty((16, 768), dtype=torch.bfloat16, device="cuda")
    ops.situ_and_mul(x, beta=4.0, linear_beta=25.0, out=o)
    ops.situ_and_mul(x, beta=4.0, linear_beta=None, out=o)
    ops.silu_and_mul(x, out=o)
    torch.cuda.synchronize()
    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print("[PASS] Standalone AOT .so loaded and executed with ZERO cutlass import")


def test_k31p_accuracy_matrix() -> None:
    torch.manual_seed(2026)

    for d in K31P_DIMS:
        for t in K31P_TOKENS:
            # 1) Standard activation scale (unit normal) verifying strict max_abs <= 2e-2 & ULP <= 1
            gate_up = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda")
            out = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")

            ops.situ_and_mul(gate_up, beta=4.0, linear_beta=25.0, out=out)
            ref_lb = situ_and_mul_ref(gate_up, beta=4.0, linear_beta=25.0)
            _assert_bf16_accuracy(out, ref_lb, label=f"situ_and_mul(lb=25) unit {(t, d)}")

            ops.situ_and_mul(gate_up, beta=4.0, linear_beta=None, out=out)
            ref_nolb = situ_and_mul_ref(gate_up, beta=4.0, linear_beta=None)
            _assert_bf16_accuracy(out, ref_nolb, label=f"situ_and_mul(lb=None) unit {(t, d)}")

            ops.silu_and_mul(gate_up, out=out)
            ref_silu = silu_and_mul_ref(gate_up)
            _assert_bf16_accuracy(out, ref_silu, label=f"silu_and_mul unit {(t, d)}")

            # 2) Wide dynamic range (std=3.0) where outputs span [-40, 40] (verify ULP <= 1 & allclose 2e-2)
            if t > 0 and t <= 513:
                wide = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda") * 3.0
                ops.situ_and_mul(wide, beta=4.0, linear_beta=25.0, out=out)
                _assert_bf16_accuracy(
                    out,
                    situ_and_mul_ref(wide, beta=4.0, linear_beta=25.0),
                    label=f"situ_and_mul(lb=25) wide {(t, d)}",
                )
                ops.situ_and_mul(wide, beta=4.0, linear_beta=None, out=out)
                _assert_bf16_accuracy(
                    out,
                    situ_and_mul_ref(wide, beta=4.0, linear_beta=None),
                    label=f"situ_and_mul(lb=None) wide {(t, d)}",
                )
                ops.silu_and_mul(wide, out=out)
                _assert_bf16_accuracy(
                    out,
                    silu_and_mul_ref(wide),
                    label=f"silu_and_mul wide {(t, d)}",
                )

    # 3) Custom runtime beta & linear_beta values (verifying runtime scalar plumbing)
    x_custom = torch.randn((64, 2 * 3072), dtype=torch.bfloat16, device="cuda")
    o_custom = torch.empty((64, 3072), dtype=torch.bfloat16, device="cuda")
    ops.situ_and_mul(x_custom, beta=2.5, linear_beta=10.0, out=o_custom)
    _assert_bf16_accuracy(
        o_custom,
        situ_and_mul_ref(x_custom, beta=2.5, linear_beta=10.0),
        label="situ_and_mul custom (beta=2.5, lb=10.0)",
    )
    ops.situ_and_mul(x_custom, beta=6.0, linear_beta=None, out=o_custom)
    _assert_bf16_accuracy(
        o_custom,
        situ_and_mul_ref(x_custom, beta=6.0, linear_beta=None),
        label="situ_and_mul custom (beta=6.0, lb=None)",
    )

    torch.cuda.synchronize()
    print(f"[PASS] Full K3.1p accuracy matrix ({len(K31P_DIMS)} D x {len(K31P_TOKENS)} T + custom beta/linear_beta)")


def test_strided_and_edge_shapes() -> None:
    torch.manual_seed(2027)

    # Non-multiple-of-16 dimensions (divisible by 8 only -> 128-bit path)
    for d in (8, 24, 40, 120):
        for t in (1, 17, 256):
            x = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda")
            o = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")
            ops.situ_and_mul(x, beta=4.0, linear_beta=25.0, out=o)
            _assert_bf16_accuracy(o, situ_and_mul_ref(x, 4.0, 25.0), label=f"edge situ_lb {(t, d)}")
            ops.situ_and_mul(x, beta=4.0, linear_beta=None, out=o)
            _assert_bf16_accuracy(o, situ_and_mul_ref(x, 4.0, None), label=f"edge situ_nolb {(t, d)}")
            ops.silu_and_mul(x, out=o)
            _assert_bf16_accuracy(o, silu_and_mul_ref(x), label=f"edge silu {(t, d)}")

    # 2D row-strided non-contiguous input & output (both 16B-only and 32B-aligned strides)
    for extra_stride in (8, 64):
        for t, d in ((16, 3072), (512, 4224), (4096, 6144)):
            in_backing = torch.randn((t, 2 * d + extra_stride), dtype=torch.bfloat16, device="cuda")
            out_backing = torch.full((t, d + extra_stride), -99.0, dtype=torch.bfloat16, device="cuda")
            x_view = in_backing[:, : 2 * d]
            o_view = out_backing[:, :d]
            assert not x_view.is_contiguous() and not o_view.is_contiguous()

            ops.situ_and_mul(x_view, beta=4.0, linear_beta=25.0, out=o_view)
            _assert_bf16_accuracy(
                o_view, situ_and_mul_ref(x_view, 4.0, 25.0), label=f"strided({extra_stride}) situ_lb {(t, d)}"
            )
            # Ensure guard padding columns were untouched
            assert (out_backing[:, d:] == -99.0).all(), "Strided store overwrote padding columns!"

            ops.silu_and_mul(x_view, out=o_view)
            _assert_bf16_accuracy(
                o_view, silu_and_mul_ref(x_view), label=f"strided({extra_stride}) silu {(t, d)}"
            )
            assert (out_backing[:, d:] == -99.0).all(), "Strided store overwrote padding columns!"

    # 3D contiguous tensor support
    x_3d = torch.randn((4, 8, 2 * 768), dtype=torch.bfloat16, device="cuda")
    o_3d = ops.situ_and_mul(x_3d, beta=4.0, linear_beta=25.0)
    _assert_bf16_accuracy(o_3d, situ_and_mul_ref(x_3d, 4.0, 25.0), label="3D situ_lb")

    # Extreme values (saturation of tanh / sigmoid underflow & overflow)
    vals = torch.tensor(
        [-1000.0, -100.0, -25.0, -8.0, -1.0, -0.0, 0.0, 1.0, 8.0, 25.0, 100.0, 1000.0, -50.0, 50.0, -0.01, 0.01],
        dtype=torch.bfloat16,
        device="cuda",
    )
    x_ext = torch.cat([vals, vals.flip(0)]).view(1, 32).contiguous()
    o_ext = torch.empty((1, 16), dtype=torch.bfloat16, device="cuda")
    ops.situ_and_mul(x_ext, beta=4.0, linear_beta=25.0, out=o_ext)
    _assert_bf16_accuracy(o_ext, situ_and_mul_ref(x_ext, 4.0, 25.0), label="extreme situ_lb")
    ops.situ_and_mul(x_ext, beta=4.0, linear_beta=None, out=o_ext)
    _assert_bf16_accuracy(o_ext, situ_and_mul_ref(x_ext, 4.0, None), label="extreme situ_nolb")
    ops.silu_and_mul(x_ext, out=o_ext)
    _assert_bf16_accuracy(o_ext, silu_and_mul_ref(x_ext), label="extreme silu")
    torch.cuda.synchronize()
    print("[PASS] Edge shapes (D=8/24/40), 2D row-strided views, 3D contiguous, and extreme values")


def test_cuda_graph_capture_and_replay() -> None:
    """Capture & replay Decode (128-bit) and Prefill (256-bit) paths with 2 mutated replay steps."""
    torch.manual_seed(2028)

    # Decode buffers (triggers 128-thread, 128-bit path)
    dec_gu = torch.randn((16, 2 * 3072), dtype=torch.bfloat16, device="cuda")
    dec_o_lb = torch.empty((16, 3072), dtype=torch.bfloat16, device="cuda")
    dec_o_nolb = torch.empty((16, 3072), dtype=torch.bfloat16, device="cuda")
    dec_o_silu = torch.empty((16, 3072), dtype=torch.bfloat16, device="cuda")

    # Prefill buffers (4096 * 6144 = 25.1M > 16M -> triggers 256-thread, 256-bit path)
    pre_gu = torch.randn((4096, 2 * 6144), dtype=torch.bfloat16, device="cuda")
    pre_o_lb = torch.empty((4096, 6144), dtype=torch.bfloat16, device="cuda")
    pre_o_silu = torch.empty((4096, 6144), dtype=torch.bfloat16, device="cuda")

    graph_stream = torch.cuda.Stream()
    with torch.cuda.stream(graph_stream):
        for _ in range(2):
            ops.situ_and_mul(dec_gu, beta=4.0, linear_beta=25.0, out=dec_o_lb)
            ops.situ_and_mul(dec_gu, beta=4.0, linear_beta=None, out=dec_o_nolb)
            ops.silu_and_mul(dec_gu, out=dec_o_silu)
            ops.situ_and_mul(pre_gu, beta=4.0, linear_beta=25.0, out=pre_o_lb)
            ops.silu_and_mul(pre_gu, out=pre_o_silu)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=graph_stream):
        ops.situ_and_mul(dec_gu, beta=4.0, linear_beta=25.0, out=dec_o_lb)
        ops.situ_and_mul(dec_gu, beta=4.0, linear_beta=None, out=dec_o_nolb)
        ops.silu_and_mul(dec_gu, out=dec_o_silu)
        ops.situ_and_mul(pre_gu, beta=4.0, linear_beta=25.0, out=pre_o_lb)
        ops.silu_and_mul(pre_gu, out=pre_o_silu)
    torch.cuda.synchronize()

    for step in range(2):
        new_dec = torch.randn_like(dec_gu) * (0.7 + 0.5 * step)
        new_pre = torch.randn_like(pre_gu) * (0.8 + 0.3 * step)
        dec_gu.copy_(new_dec)
        pre_gu.copy_(new_pre)

        g.replay()
        torch.cuda.synchronize()

        _assert_bf16_accuracy(
            dec_o_lb,
            situ_and_mul_ref(new_dec, 4.0, 25.0),
            label=f"Graph step {step} Decode situ_lb",
        )
        _assert_bf16_accuracy(
            dec_o_nolb,
            situ_and_mul_ref(new_dec, 4.0, None),
            label=f"Graph step {step} Decode situ_nolb",
        )
        _assert_bf16_accuracy(
            dec_o_silu,
            silu_and_mul_ref(new_dec),
            label=f"Graph step {step} Decode silu",
        )
        _assert_bf16_accuracy(
            pre_o_lb,
            situ_and_mul_ref(new_pre, 4.0, 25.0),
            label=f"Graph step {step} Prefill situ_lb",
        )
        _assert_bf16_accuracy(
            pre_o_silu,
            silu_and_mul_ref(new_pre),
            label=f"Graph step {step} Prefill silu",
        )

    assert "cutlass" not in sys.modules, "CUDA Graph capture/replay must NOT import cutlass!"
    print("[PASS] CUDA Graph capture & 2 mutated replay steps (Decode 128b + Prefill 256b, zero cutlass)")


def test_fail_fast_contracts() -> None:
    # 1) Indivisible D (not multiple of 8) -> ValueError
    bad_x = torch.randn((4, 24), dtype=torch.bfloat16, device="cuda")
    bad_o = torch.empty((4, 12), dtype=torch.bfloat16, device="cuda")
    try:
        ops.situ_and_mul(bad_x, beta=4.0, linear_beta=25.0, out=bad_o)
        raise AssertionError("Expected ValueError on D=12 (not divisible by 8)")
    except ValueError:
        pass

    # 2) Wrong dtype (FP32) -> ValueError
    fp32_x = torch.randn((4, 32), dtype=torch.float32, device="cuda")
    fp32_o = torch.empty((4, 16), dtype=torch.float32, device="cuda")
    try:
        ops.silu_and_mul(fp32_x, out=fp32_o)
        raise AssertionError("Expected ValueError on float32 input")
    except ValueError:
        pass

    # 3) Missing AOT bundle -> RuntimeError (no silent fallback)
    ok_x = torch.randn((4, 32), dtype=torch.bfloat16, device="cuda")
    saved = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/laoyao_ops_activation_bundle"
    clear_loader_cache()
    try:
        try:
            ops.situ_and_mul(ok_x)
            raise AssertionError("Expected RuntimeError on missing AOT bundle")
        except RuntimeError:
            pass
    finally:
        if saved is not None:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = saved
        else:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        clear_loader_cache()

    assert "cutlass" not in sys.modules
    print("[PASS] Fail-fast contracts (indivisible D, wrong dtype, missing AOT bundle)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Test SM100/SM103 CuTe DSL AOT activation kernels.")
    parser.add_argument(
        "--compiled-dir",
        type=Path,
        default=None,
        help="Directory holding <arch>/liblaoyao_ops.so + manifest.json.",
    )
    parser.add_argument("--rebuild", action="store_true", help="Force AOT rebuild in subprocess.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for test_activation.py")

    default_dir = Path(
        os.environ.get(
            "LAOYAO_OPS_COMPILED_DIR",
            str(Path(__file__).resolve().parents[1] / "python" / "laoyao_ops" / "_compiled"),
        )
    )
    compiled_dir = (args.compiled_dir or default_dir).resolve()
    ensure_aot_bundle(compiled_dir, force_rebuild=args.rebuild)

    test_zero_cutlass_import()
    test_k31p_accuracy_matrix()
    test_strided_and_edge_shapes()
    test_cuda_graph_capture_and_replay()
    test_fail_fast_contracts()

    assert "cutlass" not in sys.modules, "Final check: cutlass was unexpectedly imported!"
    print("ALL SM100/SM103 CUTE DSL AOT ACTIVATION TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
