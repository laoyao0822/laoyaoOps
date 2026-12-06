"""Stage 0 GPU verification suite: numerical exactness, zero-compiler AOT loading, and CUDA Graph capture/replay."""

from __future__ import annotations

import os
import sys

import torch

import laoyao_ops as ops
from laoyao_ops._core.loader import clear_loader_cache
from laoyao_ops.kernels.ref import (
    fused_add_rmsnorm_ref,
    mla_output_gate_ref,
    rmsnorm_ref,
    silu_and_mul_ref,
    situ_and_mul_ref,
)


def _assert_close(got: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float, label: str) -> None:
    max_abs = (got.float() - ref.float()).abs().max().item() if got.numel() else 0.0
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        raise AssertionError(f"{label} mismatch: max_abs={max_abs:.6g} (atol={atol}, rtol={rtol})")


def test_aot_loaded_without_cutlass() -> None:
    """Verify AOT .so loads and executes without importing nvidia-cutlass-dsl."""
    status = ops.aot_status()
    print(f"[INFO] aot_status = {status}")
    assert status["loaded"], f"Expected precompiled AOT bundle to be loaded: {status}"
    assert "mla_output_gate[dtype=bf16]" in status["kernels"]

    x = torch.randn((16, 1536), dtype=torch.bfloat16, device="cuda")
    g = torch.randn((16, 1536), dtype=torch.bfloat16, device="cuda")
    out = ops.mla_output_gate(x, g)
    ref = mla_output_gate_ref(x, g)
    assert torch.equal(out, ref), (
        f"CuTe DSL AOT mla_output_gate must match bf16 double rounding bit-for-bit; "
        f"max_diff={(out.float() - ref.float()).abs().max().item()}"
    )
    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass compiler!"
    print("[PASS] AOT .so loaded and executed bit-exact without importing cutlass")


def test_mla_output_gate_shapes_and_fallback() -> None:
    torch.manual_seed(2026)
    # Kimi K3.1 Pro realistic shapes: TP8=1536, TP4=3072, TP1=12288, plus T=0 and odd T.
    shapes = [(0, 1536), (1, 1536), (7, 1536), (64, 1536), (257, 3072), (32, 12288), (13, 128)]
    for t, h in shapes:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 2.0
        g = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 4.0
        ref = mla_output_gate_ref(x, g)

        # 1. AOT path (pre-allocated out=)
        out = torch.empty_like(x)
        ret = ops.mla_output_gate(x, g, out=out)
        assert ret.data_ptr() == out.data_ptr()
        assert torch.equal(out, ref), f"AOT mla_output_gate mismatch for shape {(t, h)}"

        # 2. Triton fallback path
        os.environ["LAOYAO_OPS_DISABLE_AOT"] = "1"
        clear_loader_cache()
        try:
            out_triton = ops.mla_output_gate(x, g)
            _assert_close(out_triton, ref, atol=1e-2, rtol=1e-2, label=f"Triton mla_output_gate {(t, h)}")
        finally:
            os.environ.pop("LAOYAO_OPS_DISABLE_AOT", None)
            clear_loader_cache()

    print("[PASS] mla_output_gate (AOT bit-exact + Triton fallback across K3.1p shapes)")


def test_situ_and_silu() -> None:
    torch.manual_seed(2027)
    # K3.1p Dense MLP inter=33792 (TP8=4224), Shared=6144 (TP8=768), MoE Expert inter=3072
    shapes = [(0, 3072), (1, 768), (7, 3072), (64, 4224), (257, 6144)]
    for t, d in shapes:
        gate_up = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda") * 3.0
        # SiTU with K3.1p beta=4.0, linear_beta=25.0
        out = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")
        ret = ops.situ_and_mul(gate_up, beta=4.0, linear_beta=25.0, out=out)
        assert ret.data_ptr() == out.data_ptr()
        ref = situ_and_mul_ref(gate_up, beta=4.0, linear_beta=25.0)
        _assert_close(out, ref, atol=2e-2, rtol=2e-2, label=f"situ_and_mul {(t, d)}")

        # SiTU without linear_beta
        out_nob = ops.situ_and_mul(gate_up, beta=4.0, linear_beta=None)
        ref_nob = situ_and_mul_ref(gate_up, beta=4.0, linear_beta=None)
        _assert_close(out_nob, ref_nob, atol=2e-2, rtol=2e-2, label=f"situ_and_mul(linear_beta=None) {(t, d)}")

        # Standard SwiGLU (silu_and_mul)
        out_silu = ops.silu_and_mul(gate_up)
        ref_silu = silu_and_mul_ref(gate_up)
        _assert_close(out_silu, ref_silu, atol=2e-2, rtol=2e-2, label=f"silu_and_mul {(t, d)}")

    print("[PASS] situ_and_mul (K3.1p beta=4.0/25.0) and silu_and_mul")


def test_rmsnorm_and_fused_add() -> None:
    torch.manual_seed(2028)
    # K3.1p hidden=7168, latent=3584, q_lora=1536, kv_lora=512, head_dim=128
    for t, h in [(0, 7168), (1, 7168), (7, 7168), (64, 7168), (19, 3584), (33, 1536), (16, 512), (5, 128)]:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        w = (0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda"))

        out = torch.empty_like(x)
        ret = ops.rmsnorm(x, w, eps=1e-5, out=out)
        assert ret.data_ptr() == out.data_ptr()
        ref = rmsnorm_ref(x, w, eps=1e-5)
        _assert_close(out, ref, atol=1.5e-2, rtol=1.5e-2, label=f"rmsnorm {(t, h)}")

        res = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        res_copy = res.clone()
        out_fused = torch.empty_like(x)
        normed, updated_res = ops.fused_add_rmsnorm(x, res_copy, w, eps=1e-5, out=out_fused)
        assert normed.data_ptr() == out_fused.data_ptr()
        assert updated_res.data_ptr() == res_copy.data_ptr()
        ref_norm, ref_res = fused_add_rmsnorm_ref(x, res, w, eps=1e-5)
        assert torch.equal(updated_res, ref_res), f"fused_add_rmsnorm residual mismatch {(t, h)}"
        _assert_close(normed, ref_norm, atol=1.5e-2, rtol=1.5e-2, label=f"fused_add_rmsnorm {(t, h)}")

    print("[PASS] rmsnorm and fused_add_rmsnorm (K3.1p H=7168/3584/1536/512/128)")


def test_cuda_graph_capture_and_replay() -> None:
    """Verify AOT CuTe DSL (.so via TVM-FFI env stream) and Triton ops capture & replay cleanly in CUDA Graph."""
    torch.manual_seed(2029)
    bs = 16
    x_gate = torch.randn((bs, 1536), dtype=torch.bfloat16, device="cuda")
    g_gate = torch.randn((bs, 1536), dtype=torch.bfloat16, device="cuda")
    o_gate = torch.empty_like(x_gate)

    gu = torch.randn((bs, 2 * 3072), dtype=torch.bfloat16, device="cuda")
    o_situ = torch.empty((bs, 3072), dtype=torch.bfloat16, device="cuda")

    x_norm = torch.randn((bs, 7168), dtype=torch.bfloat16, device="cuda")
    res_norm = torch.randn((bs, 7168), dtype=torch.bfloat16, device="cuda")
    w_norm = torch.ones((7168,), dtype=torch.bfloat16, device="cuda")
    o_norm = torch.empty_like(x_norm)

    # Warmup on side stream before CUDA Graph capture (matching laoyaoInfer cuda-graph.md).
    graph_stream = torch.cuda.Stream()
    with torch.cuda.stream(graph_stream):
        for _ in range(2):
            ops.mla_output_gate(x_gate, g_gate, out=o_gate)
            ops.situ_and_mul(gu, beta=4.0, linear_beta=25.0, out=o_situ)
            ops.fused_add_rmsnorm(x_norm, res_norm.clone(), w_norm, eps=1e-5, out=o_norm)
    torch.cuda.synchronize()

    # Capture static execution graph.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=graph_stream):
        ops.mla_output_gate(x_gate, g_gate, out=o_gate)
        ops.situ_and_mul(gu, beta=4.0, linear_beta=25.0, out=o_situ)
        ops.fused_add_rmsnorm(x_norm, res_norm, w_norm, eps=1e-5, out=o_norm)
    torch.cuda.synchronize()

    # Mutate static inputs in place and replay twice to confirm stream binding & fixed-address updates.
    for step in range(2):
        new_x = torch.randn_like(x_gate) * (step + 1)
        new_g = torch.randn_like(g_gate) * (step + 1)
        new_gu = torch.randn_like(gu) * 2.0
        new_xn = torch.randn_like(x_norm)
        new_rn = torch.randn_like(res_norm)

        x_gate.copy_(new_x)
        g_gate.copy_(new_g)
        gu.copy_(new_gu)
        x_norm.copy_(new_xn)
        res_norm.copy_(new_rn)

        g.replay()
        torch.cuda.synchronize()

        assert torch.equal(o_gate, mla_output_gate_ref(new_x, new_g)), f"Graph replay step {step}: mla_output_gate mismatch"
        _assert_close(
            o_situ,
            situ_and_mul_ref(new_gu, beta=4.0, linear_beta=25.0),
            atol=2e-2,
            rtol=2e-2,
            label=f"Graph replay step {step}: situ_and_mul",
        )
        ref_n, ref_r = fused_add_rmsnorm_ref(new_xn, new_rn, w_norm, eps=1e-5)
        assert torch.equal(res_norm, ref_r), f"Graph replay step {step}: residual mismatch"
        _assert_close(o_norm, ref_n, atol=1.5e-2, rtol=1.5e-2, label=f"Graph replay step {step}: fused_add_rmsnorm")

    print("[PASS] CUDA Graph capture & replay (CuTe DSL AOT .so + Triton ops)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Stage 0 tests")
    test_aot_loaded_without_cutlass()
    test_mla_output_gate_shapes_and_fallback()
    test_situ_and_silu()
    test_rmsnorm_and_fused_add()
    test_cuda_graph_capture_and_replay()
    print("ALL STAGE 0 LAOYAO_OPS TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
