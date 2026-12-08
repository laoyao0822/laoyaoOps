"""GPU verification suite for Phase 1 P1-11 low-latency dense BF16 skinny GEMM (`skinny_bf16_gemm`).

Covers:
- All Kimi K3.1 Pro projection shapes across M in [1, 2, 3, 4, 5, 6, 8, 12, 16, 33, 64]
- Arbitrary odd shapes (N=1, 13, 257; K=8, 24, 136, 520; M=7, 19) proving zero shape whitelists
- Optional fused residual, in-place `out=residual`, row-strided `a`/`residual`/`out` (both 32B
  and 16B-only alignment), 1D & 3D contiguous inputs, and `M == 0`
- Bitwise determinism across repeated launches (including Split-K paths)
- CUDA Graph capture & mutated replay across all 3 regimes + Split-K
- Zero `cutlass` runtime import and strict fail-fast contract checks
"""

from __future__ import annotations

import os
import sys

import torch

from laoyao_ops._core.loader import aot_status, clear_loader_cache
from laoyao_ops.api.gemm import skinny_bf16_gemm
from laoyao_ops.kernels.ref.gemm import skinny_bf16_gemm_ref

KIMI_K31P_SHAPES: tuple[tuple[int, int], ...] = (
    (2272, 7168),
    (22528, 1536),
    (6400, 1536),
    (7168, 3584),
    (3584, 7168),
    (6288, 7168),
    (1536, 7168),
    (1536, 128),
    (144, 7168),
    (7168, 768),
)

KIMI_TOKEN_COUNTS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 12, 16, 33, 64, 128, 256, 512)


def _assert_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    atol: float = 2.0e-2,
    rtol: float = 2.0e-2,
    label: str,
) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape and got.dtype == ref.dtype
        return
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        diff = (got.float() - ref.float()).abs()
        max_abs = diff.max().item()
        rel_l2 = (diff.pow(2).sum().sqrt() / ref.float().pow(2).sum().sqrt().clamp_min(1e-12)).item()
        raise AssertionError(
            f"{label} mismatch: max_abs={max_abs:.6g}, rel_l2={rel_l2:.6g} (atol={atol}, rtol={rtol})"
        )


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast, zero silent fallback)")


def test_aot_symbol_zero_cutlass() -> None:
    status = aot_status()
    assert status["loaded"], f"Expected precompiled AOT bundle: {status}"
    assert "skinny_bf16_gemm[dtype=bf16]" in status["kernels"], (
        f"Missing skinny_bf16_gemm[dtype=bf16] in AOT bundle: {status['kernels']}"
    )
    assert "cutlass" not in sys.modules, "Runtime AOT load must NOT import cutlass!"
    print(f"[PASS] skinny_bf16_gemm AOT symbol present ({status['arch']}, zero cutlass)")


def test_kimi_k31p_matrix() -> None:
    torch.manual_seed(101)
    dev = torch.device("cuda")
    for n, k in KIMI_K31P_SHAPES:
        scale = k ** -0.5
        b = (torch.randn((n, k), dtype=torch.float32, device=dev) * scale).to(torch.bfloat16)
        for m in KIMI_TOKEN_COUNTS:
            a = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            got = skinny_bf16_gemm(a, b)
            ref = skinny_bf16_gemm_ref(a, b)
            _assert_close(got, ref, label=f"kimi M={m} N={n} K={k} no_res")

            res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
            got_res = skinny_bf16_gemm(a, b, residual=res)
            ref_res = skinny_bf16_gemm_ref(a, b, residual=res)
            _assert_close(got_res, ref_res, label=f"kimi M={m} N={n} K={k} res")
    print(
        f"[PASS] Kimi K3.1 Pro matrix ({len(KIMI_K31P_SHAPES)} shapes x "
        f"{len(KIMI_TOKEN_COUNTS)} M values, with & without residual)"
    )


def test_arbitrary_odd_shapes() -> None:
    torch.manual_seed(202)
    dev = torch.device("cuda")
    odd_cases = [
        # Regime A (M <= 4, K <= 256): odd N, non-16-mult K, subwarp & full-warp K
        (1, 1, 8),
        (2, 13, 24),
        (3, 257, 24),
        (4, 13, 136),
        (4, 257, 248),
        # Regime B (M <= 4, K > 256): non-16-mult K (v4 path), skinny N Split-K, odd N
        (1, 13, 520),
        (2, 13, 1544),
        (3, 257, 520),
        (4, 512, 7168),
        (4, 257, 3584),
        # Regime C (M >= 5): odd M, odd N, non-64-mult K, Split-K & non-Split-K
        (5, 1, 8),
        (7, 13, 24),
        (7, 13, 520),
        (7, 257, 520),
        (8, 512, 7168),
        (19, 13, 136),
        (19, 257, 520),
        (19, 257, 3584),
    ]
    for m, n, k in odd_cases:
        scale = k ** -0.5
        a = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        b = (torch.randn((n, k), dtype=torch.float32, device=dev) * scale).to(torch.bfloat16)
        res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        _assert_close(skinny_bf16_gemm(a, b), skinny_bf16_gemm_ref(a, b), label=f"odd {(m, n, k)}")
        _assert_close(
            skinny_bf16_gemm(a, b, residual=res),
            skinny_bf16_gemm_ref(a, b, residual=res),
            label=f"odd_res {(m, n, k)}",
        )
    print(f"[PASS] Arbitrary odd shapes ({len(odd_cases)} cases, zero shape whitelists)")


def test_inplace_strided_nd_and_empty() -> None:
    torch.manual_seed(303)
    dev = torch.device("cuda")

    # 1. In-place out == residual across all 3 regimes + Split-K + BN=64
    inplace_shapes = [
        (2, 1536, 128),    # Regime A
        (1, 144, 7168),    # Regime B + Split-K
        (3, 7168, 3584),   # Regime B
        (8, 512, 7168),    # Regime C + Split-K
        (12, 6288, 7168),  # Regime C BN=32
        (64, 7168, 1536),  # Regime C BN=64
    ]
    for m, n, k in inplace_shapes:
        a = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        b = (torch.randn((n, k), dtype=torch.float32, device=dev) * (k ** -0.5)).to(torch.bfloat16)
        res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        ref = skinny_bf16_gemm_ref(a, b, residual=res)
        buf = res.clone()
        ret = skinny_bf16_gemm(a, b, residual=buf, out=buf)
        assert ret.data_ptr() == buf.data_ptr()
        _assert_close(buf, ref, label=f"inplace {(m, n, k)}")

    # 2. Row-strided a (32B-aligned AND 16B-only-aligned offset/stride), residual, and out
    for m, n, k, a_pad, a_col_off in [
        (3, 1536, 128, 16, 0),    # Regime A strided
        (2, 3584, 1536, 8, 8),    # Regime B 16B-only aligned ptr & stride (exercises v4 path!)
        (4, 144, 3584, 24, 8),    # Regime B + Split-K 16B-only aligned
        (7, 257, 520, 8, 8),      # Regime C strided + odd dims
        (16, 512, 3584, 16, 16),  # Regime C + Split-K strided
    ]:
        a_full = torch.randn((m, a_col_off + k + a_pad), dtype=torch.bfloat16, device=dev)
        a_view = a_full[:, a_col_off : a_col_off + k]
        b = (torch.randn((n, k), dtype=torch.float32, device=dev) * (k ** -0.5)).to(torch.bfloat16)
        res_full = torch.randn((m, n + 13), dtype=torch.bfloat16, device=dev)
        res_view = res_full[:, :n]
        out_full = torch.empty((m, n + 19), dtype=torch.bfloat16, device=dev)
        out_view = out_full[:, :n]

        ret = skinny_bf16_gemm(a_view, b, residual=res_view, out=out_view)
        assert ret.data_ptr() == out_view.data_ptr()
        _assert_close(
            out_view,
            skinny_bf16_gemm_ref(a_view, b, residual=res_view),
            label=f"strided {(m, n, k, a_pad, a_col_off)}",
        )

    # 3. Disjoint column slices of the same 2D buffer (a and out side-by-side)
    shared = torch.randn((8, 512 + 256), dtype=torch.bfloat16, device=dev)
    a_slice = shared[:, :512]
    out_slice = shared[:, 512:]
    b_slice = (torch.randn((256, 512), dtype=torch.float32, device=dev) * (512 ** -0.5)).to(
        torch.bfloat16
    )
    ref_slice = skinny_bf16_gemm_ref(a_slice, b_slice)
    skinny_bf16_gemm(a_slice, b_slice, out=out_slice)
    _assert_close(out_slice, ref_slice, label="disjoint_col_slice")

    # 4. 1D and 3D contiguous inputs
    a1 = torch.randn((256,), dtype=torch.bfloat16, device=dev)
    b1 = (torch.randn((144, 256), dtype=torch.float32, device=dev) * (256 ** -0.5)).to(torch.bfloat16)
    r1 = torch.randn((144,), dtype=torch.bfloat16, device=dev)
    out1 = skinny_bf16_gemm(a1, b1, residual=r1)
    assert out1.shape == (144,)
    _assert_close(out1, skinny_bf16_gemm_ref(a1, b1, residual=r1), label="1D")

    a3 = torch.randn((2, 5, 512), dtype=torch.bfloat16, device=dev)
    b3 = (torch.randn((257, 512), dtype=torch.float32, device=dev) * (512 ** -0.5)).to(torch.bfloat16)
    r3 = torch.randn((2, 5, 257), dtype=torch.bfloat16, device=dev)
    out3 = skinny_bf16_gemm(a3, b3, residual=r3)
    assert out3.shape == (2, 5, 257)
    _assert_close(out3, skinny_bf16_gemm_ref(a3, b3, residual=r3), label="3D")

    # 5. M == 0 empty inputs (2D and 3D)
    a0 = torch.empty((0, 7168), dtype=torch.bfloat16, device=dev)
    b0 = torch.randn((144, 7168), dtype=torch.bfloat16, device=dev)
    r0 = torch.empty((0, 144), dtype=torch.bfloat16, device=dev)
    o0 = skinny_bf16_gemm(a0, b0, residual=r0)
    assert o0.shape == (0, 144) and o0.dtype == torch.bfloat16
    o0_inplace = skinny_bf16_gemm(a0, b0, residual=r0, out=r0)
    assert o0_inplace.data_ptr() == r0.data_ptr()

    a0_3d = torch.empty((2, 0, 128), dtype=torch.bfloat16, device=dev)
    b0_3d = torch.randn((64, 128), dtype=torch.bfloat16, device=dev)
    o0_3d = skinny_bf16_gemm(a0_3d, b0_3d)
    assert o0_3d.shape == (2, 0, 64) and o0_3d.dtype == torch.bfloat16

    # 6. Bitwise determinism across repeated launches (Split-K & non-Split-K)
    for m, n, k in [(1, 144, 7168), (8, 144, 7168), (8, 512, 7168), (8, 3584, 7168)]:
        a = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        b = (torch.randn((n, k), dtype=torch.float32, device=dev) * (k ** -0.5)).to(torch.bfloat16)
        r = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        first = skinny_bf16_gemm(a, b, residual=r)
        for _ in range(4):
            again = skinny_bf16_gemm(a, b, residual=r)
            assert torch.equal(first, again), f"Non-deterministic output for {(m, n, k)}"

    print("[PASS] In-place out=residual, strided 16B/32B, 1D/3D, M=0, and Split-K determinism")


def test_cuda_graph_capture_replay() -> None:
    torch.manual_seed(404)
    dev = torch.device("cuda")

    # Cover all 3 regimes + Split-K + fused residual + in-place residual in one CUDA Graph
    # captured with zero warmup on an ephemeral stream (verifies workspace graph-pool safety).
    a_ra = torch.randn((2, 128), dtype=torch.bfloat16, device=dev)
    b_ra = (torch.randn((1536, 128), dtype=torch.float32, device=dev) * (128 ** -0.5)).to(torch.bfloat16)
    o_ra = torch.empty((2, 1536), dtype=torch.bfloat16, device=dev)

    a_rb = torch.randn((1, 3584), dtype=torch.bfloat16, device=dev)
    b_rb = (torch.randn((7168, 3584), dtype=torch.float32, device=dev) * (3584 ** -0.5)).to(torch.bfloat16)
    r_rb_init = torch.randn((1, 7168), dtype=torch.bfloat16, device=dev)
    r_rb_buf = r_rb_init.clone()

    a_rbsk = torch.randn((2, 7168), dtype=torch.bfloat16, device=dev)
    b_rbsk = (torch.randn((144, 7168), dtype=torch.float32, device=dev) * (7168 ** -0.5)).to(torch.bfloat16)
    o_rbsk = torch.empty((2, 144), dtype=torch.bfloat16, device=dev)

    a_rcsk = torch.randn((8, 7168), dtype=torch.bfloat16, device=dev)
    b_rcsk = (torch.randn((512, 7168), dtype=torch.float32, device=dev) * (7168 ** -0.5)).to(torch.bfloat16)
    r_rcsk = torch.randn((8, 512), dtype=torch.bfloat16, device=dev)
    o_rcsk = torch.empty((8, 512), dtype=torch.bfloat16, device=dev)

    a_rc64 = torch.randn((64, 1536), dtype=torch.bfloat16, device=dev)
    b_rc64 = (torch.randn((6400, 1536), dtype=torch.float32, device=dev) * (1536 ** -0.5)).to(torch.bfloat16)
    o_rc64 = torch.empty((64, 6400), dtype=torch.bfloat16, device=dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        skinny_bf16_gemm(a_ra, b_ra, out=o_ra)
        skinny_bf16_gemm(a_rb, b_rb, residual=r_rb_buf, out=r_rb_buf)
        skinny_bf16_gemm(a_rbsk, b_rbsk, out=o_rbsk)
        skinny_bf16_gemm(a_rcsk, b_rcsk, residual=r_rcsk, out=o_rcsk)
        skinny_bf16_gemm(a_rc64, b_rc64, out=o_rc64)
    torch.cuda.synchronize()

    for step in range(3):
        na_ra = torch.randn_like(a_ra)
        na_rb = torch.randn_like(a_rb)
        nr_rb = torch.randn_like(r_rb_init)
        na_rbsk = torch.randn_like(a_rbsk)
        na_rcsk = torch.randn_like(a_rcsk)
        nr_rcsk = torch.randn_like(r_rcsk)
        na_rc64 = torch.randn_like(a_rc64)

        a_ra.copy_(na_ra)
        a_rb.copy_(na_rb)
        r_rb_buf.copy_(nr_rb)
        a_rbsk.copy_(na_rbsk)
        a_rcsk.copy_(na_rcsk)
        r_rcsk.copy_(nr_rcsk)
        a_rc64.copy_(na_rc64)

        g.replay()
        torch.cuda.synchronize()

        _assert_close(o_ra, skinny_bf16_gemm_ref(na_ra, b_ra), label=f"graph_ra_{step}")
        _assert_close(
            r_rb_buf,
            skinny_bf16_gemm_ref(na_rb, b_rb, residual=nr_rb),
            label=f"graph_rb_inplace_{step}",
        )
        _assert_close(o_rbsk, skinny_bf16_gemm_ref(na_rbsk, b_rbsk), label=f"graph_rbsk_{step}")
        _assert_close(
            o_rcsk,
            skinny_bf16_gemm_ref(na_rcsk, b_rcsk, residual=nr_rcsk),
            label=f"graph_rcsk_{step}",
        )
        _assert_close(o_rc64, skinny_bf16_gemm_ref(na_rc64, b_rc64), label=f"graph_rc64_{step}")

    print("[PASS] CUDA Graph capture & 3 mutated replays (Regimes A/B/C + Split-K + in-place)")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    a = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    b = torch.randn((64, 128), dtype=torch.bfloat16, device=dev)

    _assert_raises(ValueError, lambda: skinny_bf16_gemm(a.float(), b), "fp32 a")
    _assert_raises(ValueError, lambda: skinny_bf16_gemm(a, b.float()), "fp32 b")
    _assert_raises(ValueError, lambda: skinny_bf16_gemm(a.cpu(), b), "cpu a")
    _assert_raises(
        ValueError,
        lambda: skinny_bf16_gemm(
            torch.randn((4, 12), dtype=torch.bfloat16, device=dev),
            torch.randn((64, 12), dtype=torch.bfloat16, device=dev),
        ),
        "K % 8 != 0",
    )
    _assert_raises(
        ValueError,
        lambda: skinny_bf16_gemm(a, torch.randn((64, 64), dtype=torch.bfloat16, device=dev)),
        "K mismatch",
    )
    _assert_raises(
        ValueError,
        lambda: skinny_bf16_gemm(a, torch.randn((128, 64), dtype=torch.bfloat16, device=dev).t()),
        "non-contiguous b",
    )
    a_bad_stride = torch.randn((4, 132), dtype=torch.bfloat16, device=dev)[:, :128]
    _assert_raises(ValueError, lambda: skinny_bf16_gemm(a_bad_stride, b), "a stride % 8 != 0")
    a_misaligned = torch.randn((4, 136), dtype=torch.bfloat16, device=dev)[:, 1:129]
    _assert_raises(ValueError, lambda: skinny_bf16_gemm(a_misaligned, b), "a misaligned ptr")

    # Aliasing contracts: out overlapping a/b or shifted overlap with residual must fail fast
    a_sq = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    b_sq = torch.randn((128, 128), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: skinny_bf16_gemm(a_sq, b_sq, out=a_sq), "out aliases a")

    res_buf = torch.randn((4, 136), dtype=torch.bfloat16, device=dev)
    _assert_raises(
        ValueError,
        lambda: skinny_bf16_gemm(
            a_sq, b_sq, residual=res_buf[:, :128], out=res_buf[:, 4:132]
        ),
        "shifted out/residual overlap",
    )

    # Missing AOT bundle must fail fast with RuntimeError (zero silent fallback)
    prev = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/laoyao_ops_compiled"
    clear_loader_cache()
    try:
        _assert_raises(RuntimeError, lambda: skinny_bf16_gemm(a, b), "missing AOT bundle")
    finally:
        if prev is None:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        else:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = prev
        clear_loader_cache()

    assert "cutlass" not in sys.modules, "Fail-fast path must NOT import cutlass!"
    print("[PASS] Fail-fast contracts (dtype/device/alignment/aliasing/missing bundle, zero cutlass)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_aot_symbol_zero_cutlass()
    test_kimi_k31p_matrix()
    test_arbitrary_odd_shapes()
    test_inplace_strided_nd_and_empty()
    test_cuda_graph_capture_replay()
    test_fail_fast_contracts()
    print("ALL PHASE 1 SKINNY BF16 GEMM TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
