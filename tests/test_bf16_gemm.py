"""GPU verification suite for Blackwell SM103 universal dynamic BF16 GEMM.

Covers:
1. All 21 universal dynamic (M, N, K) Decode AOT symbols exercised directly on odd shapes.
2. Decode accuracy across K3.1p, arbitrary shapes, LM head (163840, 7168), M=0..512,
   3D [B, S, K] inputs, M=1 strided slices, ExecPhase.VERIFY, and ExecPhase.PREFILL (torch.mm).
3. PDL stream-ordering safety for dynamically produced weights across all 3 kernel families.
4. CUDA Graph capture/replay, fail-fast contracts (incl. out aliasing), and zero `cutlass` import.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

import laoyao_ops as ops
from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import aot_status, clear_loader_cache, require_aot_kernel
from laoyao_ops.kernels.sm100.basic.bf16_gemm import DECODE_OP_NAME, SM103_DECODE_VARIANTS

K31P_SHAPES = (
    (144, 7168), (1536, 128), (6144, 7168), (3584, 7168),
    (7168, 3584), (2112, 7168), (1536, 7168), (7168, 1536),
)
ARBITRARY_SHAPES = ((4096, 4096), (520, 1032), (24, 136), (8, 8))


def _assert_close(got: torch.Tensor, ref: torch.Tensor, *, label: str) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape
        return
    got_f, ref_f = got.float(), ref.float()
    max_abs = (got_f - ref_f).abs().max().item()
    rel_max = max_abs / max(ref_f.abs().max().item(), 1e-6)
    cos = F.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0).item()
    if not (torch.allclose(got_f, ref_f, rtol=2e-2, atol=2e-2) or (rel_max < 2e-2 and cos > 0.9999)):
        raise AssertionError(f"{label}: max_abs={max_abs:.4g}, rel_max={rel_max:.4g}, cos={cos:.6f}")


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def test_all_21_dynamic_symbols() -> None:
    status = aot_status()
    assert status["loaded"] and "cutlass" not in sys.modules
    torch.manual_seed(2025)
    dev = torch.device("cuda")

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
            _assert_close(out, ref, label=f"direct {spec.variant} ({m},{n},{k})")

    skinny_spec = next(s for s in SM103_DECODE_VARIANTS if s.kind == "skinny_n")
    skinny_fn = require_aot_kernel(DECODE_OP_NAME, skinny_spec.static_key, device_index=dev.index)
    for m, n, k in [(17, 520, 1040), (1, 8, 16), (5, 144, 8208)]:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        skinny_fn(x, w, out)
        _assert_close(out, F.linear(x.float(), w.float()).to(torch.bfloat16), label=f"skinny ({m},{n},{k})")
    print(f"[PASS] All {len(SM103_DECODE_VARIANTS)} universal dynamic BF16 Decode symbols verified")


def test_decode_and_prefill_accuracy() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")

    for n, k in K31P_SHAPES + ARBITRARY_SHAPES:
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        for m in (0, 1, 4, 16, 64, 128, 256):
            x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            out = ops.bf16_gemm_decode(x, w)
            if m > 0:
                _assert_close(out, F.linear(x.float(), w.float()).to(torch.bfloat16), label=f"dec ({m},{n},{k})")

    # Large-N LM head (163840, 7168) + M=512 Decode / Verify / Prefill + 3D + M=1 strided slice
    w_lm = torch.randn((163840, 7168), dtype=torch.bfloat16, device=dev) * (7168 ** -0.5)
    for m in (1, 16, 128):
        x_lm = torch.randn((m, 7168), dtype=torch.bfloat16, device=dev)
        _assert_close(
            ops.bf16_gemm(x_lm, w_lm, phase=ExecPhase.DECODE),
            F.linear(x_lm.float(), w_lm.float()).to(torch.bfloat16),
            label=f"LM head M={m}",
        )
    del w_lm

    w_big = torch.randn((3584, 7168), dtype=torch.bfloat16, device=dev) * (7168 ** -0.5)
    x_512 = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
    ref_512 = F.linear(x_512.float(), w_big.float()).to(torch.bfloat16)
    _assert_close(ops.bf16_gemm(x_512, w_big, phase=ExecPhase.DECODE), ref_512, label="decode M=512")
    _assert_close(ops.bf16_gemm(x_512, w_big, phase=ExecPhase.VERIFY), ref_512, label="verify M=512")
    _assert_close(ops.bf16_gemm(x_512, w_big, phase=ExecPhase.PREFILL), ref_512, label="prefill M=512")

    # 3D [B, S, K] and M=1 contiguous slice with non-canonical stride(0) > K
    x3 = torch.randn((2, 5, 7168), dtype=torch.bfloat16, device=dev)
    ref3 = F.linear(x3.float(), w_big.float()).to(torch.bfloat16)
    _assert_close(ops.bf16_gemm(x3, w_big, phase=ExecPhase.DECODE), ref3, label="3D decode")
    _assert_close(ops.bf16_gemm(x3, w_big, phase=ExecPhase.PREFILL), ref3, label="3D prefill")

    x_m1_slice = torch.randn((4, 8192), dtype=torch.bfloat16, device=dev)[:1, :7168]
    assert x_m1_slice.is_contiguous() and x_m1_slice.stride(0) == 8192
    _assert_close(
        ops.bf16_gemm_decode(x_m1_slice, w_big),
        F.linear(x_m1_slice.float(), w_big.float()).to(torch.bfloat16),
        label="M=1 strided slice",
    )
    print("[PASS] BF16 GEMM accuracy (K3.1p + arbitrary + LM head + M=512 + 3D + M=1 slice + Prefill)")


def test_pdl_chained_dynamic_weight() -> None:
    """Verify PDL stream ordering when `weight` is produced by a predecessor PDL kernel."""
    torch.manual_seed(2027)
    dev = torch.device("cuda")
    # Covers SkinnyN (N=144, K=7168, M=4), WarpSplitK (N=1536, K=7168, M=8), Tcgen05 (N=1536, K=7168, M=32)
    for m, n, k in [(4, 144, 7168), (8, 1536, 7168), (32, 1536, 7168)]:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        src = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        w_norm = torch.ones((k,), dtype=torch.bfloat16, device=dev)
        w_dyn = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        # Chain rmsnorm (PDL) -> bf16_gemm_decode (PDL) consuming rmsnorm's output as `weight`!
        for _ in range(5):
            src.normal_(0.0, 1.0)
            ops.rmsnorm(src, w_norm, out=w_dyn)
            ops.bf16_gemm_decode(x, w_dyn, out=out)
        ref = F.linear(x.float(), w_dyn.float()).to(torch.bfloat16)
        _assert_close(out, ref, label=f"PDL dynamic weight ({m},{n},{k})")
    print("[PASS] PDL chained dynamic-weight stream ordering verified")


def test_fail_fast_and_cuda_graph() -> None:
    dev = torch.device("cuda")
    x = torch.randn((8, 7168), dtype=torch.bfloat16, device=dev)
    w = torch.randn((6144, 7168), dtype=torch.bfloat16, device=dev) * (7168 ** -0.5)

    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x.float(), w), "fp32 x")
    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x, w.half()), "fp16 w")
    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(x.t(), w), "non-contiguous x")
    _assert_raises(
        ValueError,
        lambda: ops.bf16_gemm_decode(
            torch.randn((8, 12), dtype=torch.bfloat16, device=dev),
            torch.randn((16, 12), dtype=torch.bfloat16, device=dev),
        ),
        "non-mult-8 K",
    )
    # Aliasing & Prefill non-contiguous out fail-fast
    sq_x = torch.randn((16, 16), dtype=torch.bfloat16, device=dev)
    sq_w = torch.randn((16, 16), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: ops.bf16_gemm_decode(sq_x, sq_w, out=sq_x), "decode out aliases x")
    _assert_raises(ValueError, lambda: ops.bf16_gemm(sq_x, sq_w, out=sq_w, phase=ExecPhase.PREFILL), "prefill out aliases w")
    bcast_o = torch.empty((1, 16), dtype=torch.bfloat16, device=dev).expand(16, 16)
    _assert_raises(ValueError, lambda: ops.bf16_gemm(sq_x, sq_w, out=bcast_o, phase=ExecPhase.PREFILL), "prefill broadcast out")

    # Missing bundle fail-fast
    prev = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/laoyao_ops_compiled"
    clear_loader_cache()
    try:
        _assert_raises(RuntimeError, lambda: ops.bf16_gemm_decode(x, w), "missing bundle")
    finally:
        if prev is None:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        else:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = prev
        clear_loader_cache()

    # CUDA Graph across SkinnyN, WarpSplitK, Tcgen05SplitK, M=256, and odd shapes
    cases = [(4, 144, 7168), (8, 6144, 7168), (16, 2112, 7168), (64, 3584, 7168), (256, 6144, 7168), (19, 520, 1032)]
    bufs = [
        (
            torch.randn((m, k), dtype=torch.bfloat16, device=dev),
            torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5),
            torch.empty((m, n), dtype=torch.bfloat16, device=dev),
        )
        for m, n, k in cases
    ]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for bx, bw, bo in bufs:
            ops.bf16_gemm_decode(bx, bw, out=bo)
    torch.cuda.synchronize()
    for step in range(2):
        refs = []
        for bx, bw, _ in bufs:
            nx = torch.randn_like(bx) * (1.0 + 0.5 * step)
            bx.copy_(nx)
            refs.append(F.linear(nx.float(), bw.float()).to(torch.bfloat16))
        g.replay()
        torch.cuda.synchronize()
        for (_, _, bo), ref in zip(bufs, refs):
            _assert_close(bo, ref, label=f"cuda_graph step={step}")

    assert "cutlass" not in sys.modules
    print("[PASS] BF16 GEMM fail-fast + CUDA Graph (zero cutlass)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_all_21_dynamic_symbols()
    test_decode_and_prefill_accuracy()
    test_pdl_chained_dynamic_weight()
    test_fail_fast_and_cuda_graph()
    print("ALL BF16 GEMM AOT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
