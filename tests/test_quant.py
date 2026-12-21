"""GPU verification suite for SM100/SM103 CuTe DSL AOT Quantization & Fused Activation+Quant kernels.

Covers `mxfp8_quant`, `fp8_quant`, `situ_and_mul_mxfp8_quant`, and `silu_and_mul_mxfp8_quant`:
- Zero-`cutlass` runtime loading & strict fail-fast validation.
- Bit-exact OCP MXFP8 (`group_size=32`, E4M3FN + UE8M0) in both linear and Blackwell
  `SWIZZLE_32_4_4` 128x4 layouts (including pre-poisoned `0xAB` padding-byte zeroing).
- Bit-exact dynamic per-token-group (`group_size` in {32, 64, 128, 256, 512}) and per-token
  FP8 E4M3FN quantization with and without `scale_ue8m0`.
- Fused SiTU-GLU & SwiGLU + MXFP8 quantization accuracy, strided 2D inputs, cross-consistency,
  and unified CUDA Graph capture + mutated replays.
"""

from __future__ import annotations

import sys

import torch

import laoyao_ops as ops
from laoyao_ops.kernels.ref import (
    fp8_quant_ref,
    mxfp8_quant_ref,
    silu_and_mul_mxfp8_quant_ref,
    situ_and_mul_mxfp8_quant_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _assert_mxfp8_swizzled_zero_padding(
    scale_got: torch.Tensor, scale_ref: torch.Tensor, label: str
) -> None:
    assert scale_got.dtype == torch.uint8 and scale_got.shape == scale_ref.shape, (
        f"{label}: scale shape/dtype mismatch {scale_got.shape}/{scale_got.dtype} vs {scale_ref.shape}"
    )
    assert torch.equal(scale_got, scale_ref), f"{label}: swizzled scale/zero-pad mismatch"


def _unswizzle_ue8m0(sf: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Invert Blackwell `SWIZZLE_32_4_4` to linear `[rows, k // 32]` uint8 UE8M0 scales."""
    g = k // 32
    if rows == 0:
        return torch.empty((0, g), dtype=torch.uint8, device=sf.device)
    padded_g = ((g + 3) // 4) * 4
    n_col_blocks = padded_g // 4
    flat = sf.view(torch.uint8).reshape(-1)
    r = torch.arange(rows, device=sf.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=sf.device, dtype=torch.int64)[None, :]
    off = (
        ((r // 128) * n_col_blocks + (c // 4)) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (c % 4)
    )
    return flat[off]


def _ue8m0_to_fp32(s: torch.Tensor) -> torch.Tensor:
    si = s.to(torch.int32)
    bits = torch.where(si == 0, torch.full_like(si, 0x00400000), si << 23)
    return bits.view(torch.float32)


def _assert_mxfp8_dequant_close(
    got_q: torch.Tensor,
    got_s: torch.Tensor,
    ref_q: torch.Tensor,
    ref_s: torch.Tensor,
    *,
    swizzled: bool,
    label: str,
) -> None:
    assert got_q.dtype == torch.float8_e4m3fn and got_s.dtype == torch.uint8
    assert got_q.shape == ref_q.shape and got_s.shape == ref_s.shape
    m, d = got_q.shape
    if m == 0:
        return

    if swizzled:
        pm, pg = ops.mxfp8_swizzled_scale_shape(m, d)
        valid_mask = torch.zeros((pm * pg,), dtype=torch.bool, device=got_s.device)
        r = torch.arange(m, device=got_s.device, dtype=torch.int64)[:, None]
        c = torch.arange(d // 32, device=got_s.device, dtype=torch.int64)[None, :]
        off = (
            ((r // 128) * (pg // 4) + (c // 4)) * 512
            + (r % 32) * 16
            + ((r % 128) // 32) * 4
            + (c % 4)
        )
        valid_mask[off] = True
        assert (got_s.view(-1)[~valid_mask] == 0).all(), f"{label}: swizzled pad not zero ({m},{d})"
        gs_lin = _unswizzle_ue8m0(got_s, m, d)
        rs_lin = _unswizzle_ue8m0(ref_s, m, d)
    else:
        gs_lin = got_s
        rs_lin = ref_s

    # SFU approx can flip a single ULP at a power-of-2 boundary; check both scales and dequantized values
    scale_diff = (gs_lin.to(torch.int16) - rs_lin.to(torch.int16)).abs().max().item()
    assert scale_diff <= 1, f"{label}: scale diff={scale_diff} ({m},{d})"

    dq_got = got_q.float().view(m, d // 32, 32) * _ue8m0_to_fp32(gs_lin).unsqueeze(-1)
    dq_ref = ref_q.float().view(m, d // 32, 32) * _ue8m0_to_fp32(rs_lin).unsqueeze(-1)
    assert torch.allclose(dq_got, dq_ref, atol=1e-2, rtol=1.5e-1), (
        f"{label}: dequant mismatch ({m},{d}): max={(dq_got - dq_ref).abs().max().item()}"
    )


def test_mxfp8_quant() -> None:
    torch.manual_seed(600)
    dev = torch.device("cuda")

    for dtype in (torch.bfloat16, torch.float32):
        for swizzled in (False, True):
            for m, k in [
                (0, 128),
                (1, 32),
                (1, 7168),
                (7, 96),
                (64, 3584),
                (127, 160),
                (128, 3072),
                (129, 3584),
                (256, 7168),
            ]:
                x = torch.randn((m, k), dtype=dtype, device=dev) * 2.5
                if m > 0:
                    x[0, :32] = 0.0  # all-zero group -> sf=0, q=0
                ref_q, ref_s = mxfp8_quant_ref(x, swizzled=swizzled)

                if swizzled:
                    # Poison preallocated scale buffer with 0xAB to prove in-kernel zero-padding
                    padded_m, padded_g = ops.mxfp8_swizzled_scale_shape(m, k)
                    s_buf = torch.full((padded_m, padded_g), 0xAB, dtype=torch.uint8, device=dev)
                    got_q, got_s = ops.mxfp8_quant(x, swizzled=True, out_scale=s_buf)
                    assert got_s.data_ptr() == s_buf.data_ptr()
                    _assert_mxfp8_swizzled_zero_padding(got_s, ref_s, f"mxfp8 {dtype} ({m},{k})")
                else:
                    got_q, got_s = ops.mxfp8_quant(x, swizzled=False)
                    assert torch.equal(got_s, ref_s), f"mxfp8 linear scale mismatch {dtype} ({m},{k})"

                assert got_q.dtype == torch.float8_e4m3fn
                assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)), (
                    f"mxfp8 q mismatch {dtype} sw={swizzled} ({m},{k})"
                )

        # Row-strided 2D slice + 3D input + extreme/subnormal values
        x_wide = torch.randn((19, 256), dtype=dtype, device=dev)
        x_slice = x_wide[:, :160]  # stride=256 (div by 8 & 4), K=160 (G=5, non-mult-4)
        for swizzled in (False, True):
            got_q, got_s = ops.mxfp8_quant(x_slice, swizzled=swizzled)
            ref_q, ref_s = mxfp8_quant_ref(x_slice, swizzled=swizzled)
            assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
            assert torch.equal(got_s, ref_s)

        x3 = torch.randn((2, 5, 128), dtype=dtype, device=dev)
        got_q3, got_s3 = ops.mxfp8_quant(x3, swizzled=False)
        ref_q3, ref_s3 = mxfp8_quant_ref(x3, swizzled=False)
        assert got_q3.shape == (2, 5, 128) and got_s3.shape == (2, 5, 4)
        assert torch.equal(got_q3.view(torch.uint8), ref_q3.view(torch.uint8))
        assert torch.equal(got_s3, ref_s3)

        # Edge values: subnormal, zero, +inf, NaN
        edge = torch.zeros((4, 64), dtype=dtype, device=dev)
        edge[1, :32] = 1e-37 if dtype == torch.bfloat16 else 1e-38
        edge[2, 0] = float("inf")
        edge[2, 1] = -3.0
        edge[3, 0] = float("nan")
        edge[3, 1] = 2.0
        got_eq, got_es = ops.mxfp8_quant(edge, swizzled=False)
        ref_eq, ref_es = mxfp8_quant_ref(edge, swizzled=False)
        assert torch.equal(got_es, ref_es), f"mxfp8 edge scale mismatch {dtype}"
        # Compare non-NaN elements bit-exactly
        valid = ~torch.isnan(edge)
        assert torch.equal(got_eq.view(torch.uint8)[valid], ref_eq.view(torch.uint8)[valid])

    print("[PASS] mxfp8_quant (BF16/FP32, linear & SWIZZLE_32_4_4 zero-pad, strided/3D/edges, bit-exact)")


def test_fp8_quant() -> None:
    torch.manual_seed(610)
    dev = torch.device("cuda")

    for dtype in (torch.bfloat16, torch.float32):
        for ue8m0 in (False, True):
            # Per-token-group (group_size in 32, 64, 128, 256, 512)
            for m, k, gs in [
                (0, 256, 128),
                (1, 128, 128),
                (7, 384, 128),
                (16, 128, 32),
                (19, 256, 64),
                (33, 512, 256),
                (9, 1024, 512),
                (64, 3584, 128),
            ]:
                x = torch.randn((m, k), dtype=dtype, device=dev) * 3.0
                if m > 0:
                    x[0, :gs] = 0.0
                got_q, got_s = ops.fp8_quant(x, group_size=gs, scale_ue8m0=ue8m0)
                ref_q, ref_s = fp8_quant_ref(x, group_size=gs, scale_ue8m0=ue8m0)
                assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)), (
                    f"fp8 group q mismatch {dtype} ue8m0={ue8m0} ({m},{k},gs={gs})"
                )
                assert torch.equal(got_s, ref_s), (
                    f"fp8 group scale mismatch {dtype} ue8m0={ue8m0} ({m},{k},gs={gs})"
                )

            # Per-token whole-row (including K > 16384 2-pass path)
            for m, k in [(0, 128), (1, 16), (7, 128), (32, 3584), (16, 7168), (4, 18432)]:
                x = torch.randn((m, k), dtype=dtype, device=dev) * 2.0
                if m > 0:
                    x[0, :] = 0.0
                got_q, got_s = ops.fp8_quant(x, group_size=None, scale_ue8m0=ue8m0)
                ref_q, ref_s = fp8_quant_ref(x, group_size=None, scale_ue8m0=ue8m0)
                assert got_s.shape == (m, 1)
                assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)), (
                    f"fp8 per_token q mismatch {dtype} ue8m0={ue8m0} ({m},{k})"
                )
                assert torch.equal(got_s, ref_s), (
                    f"fp8 per_token scale mismatch {dtype} ue8m0={ue8m0} ({m},{k})"
                )

    print("[PASS] fp8_quant (BF16/FP32, dynamic group_size & per_token, raw & UE8M0, bit-exact)")


def test_activation_mxfp8_quant() -> None:
    torch.manual_seed(620)
    dev = torch.device("cuda")

    for swizzled in (False, True):
        for m, d in [(0, 3072), (1, 32), (7, 96), (16, 3072), (127, 128), (129, 3072), (64, 4096)]:
            gu = torch.randn((m, 2 * d), dtype=torch.bfloat16, device=dev) * 3.0
            if m > 0:
                gu[0, :32] = 0.0
                gu[0, d : d + 32] = 0.0

            for label, fn, ref_fn in [
                (
                    "situ_lb",
                    lambda x, s: ops.situ_and_mul_mxfp8_quant(x, beta=4.0, linear_beta=25.0, swizzled=swizzled, out_scale=s),
                    lambda x: situ_and_mul_mxfp8_quant_ref(x, beta=4.0, linear_beta=25.0, swizzled=swizzled),
                ),
                (
                    "situ_nolb",
                    lambda x, s: ops.situ_and_mul_mxfp8_quant(x, beta=4.0, linear_beta=None, swizzled=swizzled, out_scale=s),
                    lambda x: situ_and_mul_mxfp8_quant_ref(x, beta=4.0, linear_beta=None, swizzled=swizzled),
                ),
                (
                    "silu",
                    lambda x, s: ops.silu_and_mul_mxfp8_quant(x, swizzled=swizzled, out_scale=s),
                    lambda x: silu_and_mul_mxfp8_quant_ref(x, swizzled=swizzled),
                ),
            ]:
                ref_q, ref_s = ref_fn(gu)
                s_buf = None
                if swizzled:
                    pm, pg = ops.mxfp8_swizzled_scale_shape(m, d)
                    s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)
                got_q, got_s = fn(gu, s_buf)
                _assert_mxfp8_dequant_close(
                    got_q, got_s, ref_q, ref_s, swizzled=swizzled, label=f"{label} sw={swizzled}"
                )

    # Strided 2D slice
    gu_wide = torch.randn((11, 256), dtype=torch.bfloat16, device=dev)
    gu_slice = gu_wide[:, :192]  # D=96, G=3
    q_s, s_s = ops.situ_and_mul_mxfp8_quant(gu_slice, swizzled=True)
    ref_qs, ref_ss = situ_and_mul_mxfp8_quant_ref(gu_slice, swizzled=True)
    assert q_s.shape == (11, 96) and s_s.shape == (128, 4)
    _assert_mxfp8_dequant_close(
        q_s, s_s, ref_qs, ref_ss, swizzled=True, label="situ strided swizzled"
    )

    print("[PASS] situ_and_mul_mxfp8_quant & silu_and_mul_mxfp8_quant (linear & swizzled zero-pad + strided)")


def test_fail_fast_and_cuda_graph() -> None:
    dev = torch.device("cuda")
    x = torch.randn((16, 256), dtype=torch.bfloat16, device=dev)
    gu = torch.randn((16, 512), dtype=torch.bfloat16, device=dev)

    # Fail-fast contracts (incl. strided overlap & FP32 scalar bounds)
    _assert_raises(ValueError, lambda: ops.mxfp8_quant(x.half()), "mxfp8 fp16")
    _assert_raises(ValueError, lambda: ops.mxfp8_quant(x[:, :240]), "mxfp8 K%32!=0")
    _assert_raises(ValueError, lambda: ops.fp8_quant(x, group_size=12), "fp8 gs%8!=0")
    _assert_raises(ValueError, lambda: ops.fp8_quant(x, group_size=True), "fp8 bool gs")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: ops.situ_and_mul_mxfp8_quant(gu, beta=0.0), "situ beta=0")
    _assert_raises(ValueError, lambda: ops.situ_and_mul_mxfp8_quant(gu, beta=1e300), "situ beta>FLT_MAX")
    _assert_raises(ValueError, lambda: ops.situ_and_mul_mxfp8_quant(gu, beta=True), "situ bool beta")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: ops.silu_and_mul_mxfp8_quant(gu[:, :480]), "silu D%32!=0")

    # Regression (P1-3): 1-row slice with non-8-aligned stride(0) must succeed cleanly
    row1_mx = torch.randn((4, 36), dtype=torch.bfloat16, device=dev)[:1, :32]
    q1, s1 = ops.mxfp8_quant(row1_mx, swizzled=False)
    rq1, rs1 = mxfp8_quant_ref(row1_mx, swizzled=False)
    assert torch.equal(q1.view(torch.uint8), rq1.view(torch.uint8)) and torch.equal(s1, rs1)
    q1f, s1f = ops.fp8_quant(row1_mx, group_size=32)
    rq1f, rs1f = fp8_quant_ref(row1_mx, group_size=32)
    assert torch.equal(q1f.view(torch.uint8), rq1f.view(torch.uint8)) and torch.equal(s1f, rs1f)
    row1_gu = torch.randn((4, 68), dtype=torch.bfloat16, device=dev)[:1, :64]
    qa1, sa1 = ops.situ_and_mul_mxfp8_quant(row1_gu, swizzled=True)
    rqa1, rsa1 = situ_and_mul_mxfp8_quant_ref(row1_gu, swizzled=True)
    assert qa1.shape == (1, 32) and sa1.shape == (128, 4)
    _assert_mxfp8_dequant_close(qa1, sa1, rqa1, rsa1, swizzled=True, label="row1_gu swizzled")

    # Unified CUDA Graph capture + 2 mutated replays
    m, k = 19, 3072
    x_g = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    gu_g = torch.randn((m, 2 * k), dtype=torch.bfloat16, device=dev)
    pm, pg = ops.mxfp8_swizzled_scale_shape(m, k)

    mx_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    mx_s = torch.empty((pm, pg), dtype=torch.uint8, device=dev)
    fp8_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    fp8_s = torch.empty((m, k // 128), dtype=torch.float32, device=dev)
    act_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    act_s = torch.empty((pm, pg), dtype=torch.uint8, device=dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops.mxfp8_quant(x_g, swizzled=True, out_q=mx_q, out_scale=mx_s)
        ops.fp8_quant(x_g, group_size=128, scale_ue8m0=True, out_q=fp8_q, out_scale=fp8_s)
        ops.situ_and_mul_mxfp8_quant(gu_g, beta=4.0, linear_beta=25.0, swizzled=True, out_q=act_q, out_scale=act_s)
    torch.cuda.synchronize()

    for _ in range(2):
        nx = torch.randn_like(x_g) * 2.0
        ngu = torch.randn_like(gu_g) * 2.0
        x_g.copy_(nx)
        gu_g.copy_(ngu)
        mx_s.fill_(0xAB)
        act_s.fill_(0xAB)
        g.replay()
        torch.cuda.synchronize()

        rmq, rms = mxfp8_quant_ref(nx, swizzled=True)
        assert torch.equal(mx_q.view(torch.uint8), rmq.view(torch.uint8))
        assert torch.equal(mx_s, rms)

        rfq, rfs = fp8_quant_ref(nx, group_size=128, scale_ue8m0=True)
        assert torch.equal(fp8_q.view(torch.uint8), rfq.view(torch.uint8))
        assert torch.equal(fp8_s, rfs)

        raq, ras = situ_and_mul_mxfp8_quant_ref(ngu, beta=4.0, linear_beta=25.0, swizzled=True)
        _assert_mxfp8_dequant_close(
            act_q, act_s, raq, ras, swizzled=True, label="cuda_graph situ swizzled"
        )

    # Verify num_valid_rows active-row early exit (SiTU clamped/unclamped + SiLU, sentinel tail untouched)
    gu_vr = torch.randn((512, 768), dtype=torch.bfloat16, device=dev)
    for m_valid in (0, 128, 256):
        nvr = torch.tensor([m_valid], dtype=torch.int32, device=dev)
        out_q_vr = torch.full((512, 384), 0xA5, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        out_s_vr = torch.full((512, 12), 0xAB, dtype=torch.uint8, device=dev)
        ops.situ_and_mul_mxfp8_quant(
            gu_vr, beta=4.0, linear_beta=25.0, swizzled=True,
            out_q=out_q_vr, out_scale=out_s_vr, num_valid_rows=nvr,
        )
        if m_valid > 0:
            dq, ds = ops.situ_and_mul_mxfp8_quant(gu_vr[:m_valid], beta=4.0, linear_beta=25.0, swizzled=True)
            assert torch.equal(out_q_vr[:m_valid].view(torch.uint8), dq.view(torch.uint8))
            assert torch.equal(out_s_vr[:m_valid], ds)
        if m_valid < 512:
            assert (out_q_vr[m_valid:].view(torch.uint8) == 0xA5).all()
            assert (out_s_vr[m_valid:] == 0xAB).all()

        out_q_silu = torch.full((512, 384), 0xA5, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        out_s_silu = torch.full((512, 12), 0xAB, dtype=torch.uint8, device=dev)
        ops.silu_and_mul_mxfp8_quant(
            gu_vr, swizzled=True, out_q=out_q_silu, out_scale=out_s_silu, num_valid_rows=nvr,
        )
        if m_valid > 0:
            dq2, ds2 = ops.silu_and_mul_mxfp8_quant(gu_vr[:m_valid], swizzled=True)
            assert torch.equal(out_q_silu[:m_valid].view(torch.uint8), dq2.view(torch.uint8))
            assert torch.equal(out_s_silu[:m_valid], ds2)
        if m_valid < 512:
            assert (out_q_silu[m_valid:].view(torch.uint8) == 0xA5).all()

    _assert_raises(
        ValueError,
        lambda: ops.situ_and_mul_mxfp8_quant(
            gu_vr, swizzled=False, num_valid_rows=torch.tensor([128], dtype=torch.int32, device=dev)
        ),
        "num_valid_rows requires swizzled=True",
    )

    assert "cutlass" not in sys.modules
    print("[PASS] Quant fail-fast + unified CUDA Graph (zero cutlass)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_mxfp8_quant()
    test_fp8_quant()
    test_activation_mxfp8_quant()
    test_fail_fast_and_cuda_graph()
    print("ALL QUANTIZATION AOT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
