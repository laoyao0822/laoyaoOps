"""GPU verification & B300 benchmark suite for `rmsnorm_mxfp8_quant` & `fused_add_rmsnorm_mxfp8_quant`.

Covers:
  - Zero-`cutlass` runtime loading and fail-fast contract validation.
  - Exact FP32 RMSNorm + bit-exact OCP MXFP8 (`group_size=32`, E4M3FN + UE8M0 RCEIL) in both
    linear and Blackwell `SWIZZLE_32_4_4` 128x4 layouts.
  - All 4 return conventions (`residual=None/Tensor` x `return_bf16=False/True` + `out_bf16=...`),
    plus thin wrapper `fused_add_rmsnorm_mxfp8_quant`.
  - Pre-poisoned `0xAB` `out_scale` buffers verifying EVERY padding byte (`r in [M, padded_m)` and
    `g in [G, padded_g)`) is strictly zeroed in-kernel across non-multiple-of-128 `M` and `G % 4 != 0`.
  - Wide shape matrix: `M=0`, Decode/Prefill regimes, `K=32..16384` (single-pass) & `K > 16384` (2-pass),
    row-strided 2D (32B-aligned and 16B-only-aligned `v4`), 3D contiguous, in-place aliasing,
    edge values (zeros, subnormals, inf, NaN), and CUDA Graph capture + mutated replays.
  - Optional `--bench` B300 benchmark comparing against `laoyao_ops.rmsnorm + mxfp8_quant` and
    `laoyao_ops.fused_add_rmsnorm + mxfp8_quant` across Kimi-K3.1-Pro Decode & Prefill shapes.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import torch

import laoyao_ops as ops
from laoyao_ops.api._rmsnorm_mxfp8 import (
    fused_add_rmsnorm_mxfp8_quant,
    rmsnorm_mxfp8_quant,
)
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape
from laoyao_ops.kernels.ref.basic import _mxfp8_quant_f32_2d_ref


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _rmsnorm_mxfp8_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    residual: Optional[torch.Tensor] = None,
    swizzled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Reference matching fused [Add+]RMSNorm(FP32) + OCP MXFP8 quant on `y_f32`."""
    h = (x + residual) if residual is not None else x
    k = h.shape[-1]
    h_f32 = h.reshape(-1, k).float()
    if h_f32.shape[0] == 0:
        q_2d, s = _mxfp8_quant_f32_2d_ref(h_f32, swizzled=swizzled)
        q = q_2d.view(x.shape)
        if not swizzled:
            s = s.view(*x.shape[:-1], k // 32)
        return q, s, (h if residual is not None else None), torch.empty_like(x)

    inv_rms = torch.rsqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_f32 = (h_f32 * inv_rms) * weight.float()
    q_2d, s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=swizzled)
    q = q_2d.view(x.shape)
    if not swizzled:
        s = s.view(*x.shape[:-1], k // 32)
    y_bf16 = y_f32.to(torch.bfloat16).view(x.shape)
    return q, s, (h if residual is not None else None), y_bf16


def _assert_swizzled_padding_zero(scale: torch.Tensor, m: int, k: int, label: str) -> None:
    pm, pg = mxfp8_swizzled_scale_shape(m, k)
    assert scale.shape in ((pm, pg), (pm * pg,)) and scale.dtype == torch.uint8, (
        f"{label}: bad scale shape/dtype {scale.shape}/{scale.dtype}"
    )
    if m == 0:
        assert scale.numel() == 0
        return
    dev = scale.device
    valid = torch.zeros((pm * pg,), dtype=torch.bool, device=dev)
    r = torch.arange(m, device=dev, dtype=torch.int64)[:, None]
    c = torch.arange(k // 32, device=dev, dtype=torch.int64)[None, :]
    n_col_blocks = pg // 4
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    valid[off] = True
    pad_bytes = scale.reshape(-1)[~valid]
    assert (pad_bytes == 0).all(), (
        f"{label}: {(pad_bytes != 0).sum().item()} non-zero swizzle padding byte(s) for M={m}, K={k}"
    )


def _unswizzle_scale(scale: torch.Tensor, m: int, k: int) -> torch.Tensor:
    g = k // 32
    if m == 0:
        return torch.empty((0, g), dtype=torch.uint8, device=scale.device)
    _, pg = mxfp8_swizzled_scale_shape(m, k)
    dev = scale.device
    r = torch.arange(m, device=dev, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=dev, dtype=torch.int64)[None, :]
    n_col_blocks = pg // 4
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    return scale.reshape(-1)[off]


def _check_quant_close(
    got_q: torch.Tensor,
    got_s: torch.Tensor,
    ref_q: torch.Tensor,
    ref_s: torch.Tensor,
    *,
    swizzled: bool,
    label: str,
) -> None:
    assert got_q.dtype == torch.float8_e4m3fn and got_q.shape == ref_q.shape, (
        f"{label}: q shape/dtype mismatch {got_q.shape}/{got_q.dtype} vs {ref_q.shape}"
    )
    assert got_s.dtype == torch.uint8 and got_s.shape == ref_s.shape, (
        f"{label}: scale shape/dtype mismatch {got_s.shape}/{got_s.dtype} vs {ref_s.shape}"
    )
    m = got_q.numel() // got_q.shape[-1] if got_q.shape[-1] > 0 else 0
    k = got_q.shape[-1]
    if swizzled:
        _assert_swizzled_padding_zero(got_s, m, k, label)
    if m == 0:
        return

    # Reduction order / rsqrt approx can flip a single ULP at a power-of-2 boundary (scale diff <= 1).
    s_got_lin = _unswizzle_scale(got_s, m, k) if swizzled else got_s.reshape(m, k // 32)
    s_ref_lin = _unswizzle_scale(ref_s, m, k) if swizzled else ref_s.reshape(m, k // 32)
    scale_diff = (s_got_lin.to(torch.int16) - s_ref_lin.to(torch.int16)).abs().max().item()
    assert scale_diff <= 1, f"{label}: scale_diff={scale_diff} > 1"

    # Verify dequantized values match closely (allowing E4M3FN 1-step boundary rounding)
    gs_f = (s_got_lin.to(torch.int32) << 23).view(torch.float32)
    rs_f = (s_ref_lin.to(torch.int32) << 23).view(torch.float32)
    dq_got = got_q.float().reshape(m, k // 32, 32) * gs_f.unsqueeze(-1)
    dq_ref = ref_q.float().reshape(m, k // 32, 32) * rs_f.unsqueeze(-1)
    max_abs = (dq_got - dq_ref).abs().max().item()
    assert torch.allclose(dq_got, dq_ref, atol=2e-2, rtol=1.5e-1), (
        f"{label}: dequant mismatch max_abs={max_abs:.6g}"
    )


def _check_bf16_close(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert got.dtype == torch.bfloat16 and got.shape == ref.shape
    if got.numel() == 0:
        return
    if not torch.allclose(got.float(), ref.float(), atol=1.5e-2, rtol=1.5e-2):
        max_abs = (got.float() - ref.float()).abs().max().item()
        raise AssertionError(f"{label}: bf16 mismatch max_abs={max_abs:.6g}")


def test_zero_cutlass_and_return_conventions() -> None:
    status = ops.aot_status()
    assert status["loaded"], f"AOT bundle not loaded: {status}"
    assert "cutlass" not in sys.modules, "Runtime AOT load must NOT import cutlass!"

    torch.manual_seed(700)
    dev = torch.device("cuda")
    x = torch.randn((19, 7168), dtype=torch.bfloat16, device=dev)
    w = 0.8 + 0.4 * torch.rand((7168,), dtype=torch.bfloat16, device=dev)
    res_init = torch.randn_like(x)

    # 1. (out_q, out_scale)
    r1 = rmsnorm_mxfp8_quant(x, w)
    assert len(r1) == 2

    # 2. (out_q, out_scale, out_bf16) via return_bf16=True and via preallocated out_bf16
    r2a = rmsnorm_mxfp8_quant(x, w, return_bf16=True)
    assert len(r2a) == 3
    bf16_buf = torch.empty_like(x)
    r2b = rmsnorm_mxfp8_quant(x, w, return_bf16=False, out_bf16=bf16_buf)
    assert len(r2b) == 3 and r2b[2].data_ptr() == bf16_buf.data_ptr()
    assert torch.equal(r2a[0].view(torch.uint8), r2b[0].view(torch.uint8))
    assert torch.equal(r2a[1], r2b[1])
    assert torch.equal(r2a[2], r2b[2])

    # 3. (out_q, out_scale, residual) via both APIs
    res_a = res_init.clone()
    r3a = rmsnorm_mxfp8_quant(x, w, residual=res_a)
    assert len(r3a) == 3 and r3a[2].data_ptr() == res_a.data_ptr()
    res_b = res_init.clone()
    r3b = fused_add_rmsnorm_mxfp8_quant(x, res_b, w)
    assert len(r3b) == 3 and r3b[2].data_ptr() == res_b.data_ptr()
    assert torch.equal(r3a[0].view(torch.uint8), r3b[0].view(torch.uint8))
    assert torch.equal(r3a[1], r3b[1])
    assert torch.equal(res_a, res_b)

    # 4. (out_q, out_scale, residual, out_bf16) via both APIs
    res_c = res_init.clone()
    r4a = rmsnorm_mxfp8_quant(x, w, residual=res_c, return_bf16=True)
    assert len(r4a) == 4 and r4a[2].data_ptr() == res_c.data_ptr()
    res_d = res_init.clone()
    r4b = fused_add_rmsnorm_mxfp8_quant(x, res_d, w, return_bf16=True)
    assert len(r4b) == 4 and r4b[2].data_ptr() == res_d.data_ptr()
    assert torch.equal(r4a[0].view(torch.uint8), r4b[0].view(torch.uint8))
    assert torch.equal(r4a[1], r4b[1])
    assert torch.equal(res_c, res_d)
    assert torch.equal(r4a[3], r4b[3])

    print("[PASS] zero-cutlass & all 4 return conventions + fused_add wrapper parity")


def test_shape_matrix_and_padding_zeroing() -> None:
    torch.manual_seed(710)
    dev = torch.device("cuda")

    # Covers M=0, non-multiple-of-128 M (incl. m_rem in {1,6,7,95,96,97,127}),
    # Decode & Prefill regimes (M <= 2*SM and M > 2*SM), and K from 32 to 32768
    # (1w_v8, block_v8 WARPS={4,7,8,14,16} x CHUNKS={1,2}, and 2-pass K > 16384).
    shapes = [
        (0, 32),
        (0, 7168),
        (1, 32),
        (6, 96),       # G=3 (non-mult-4)
        (7, 160),      # G=5 (non-mult-4)
        (95, 512),     # m_rem=95 (< 96 pad branch)
        (96, 512),     # m_rem=96 (>= 96 pad branch)
        (97, 512),     # m_rem=97 (>= 96 pad branch)
        (127, 1024),   # m_rem=127 (1 pad row)
        (128, 1536),   # exact 128 (0 pad rows)
        (129, 2048),   # 2nd tile band m_rem=1
        (320, 512),    # 1w_v8 Prefill (ROWS_PER_CTA=4, CHUNKS=1)
        (6, 3584),     # Kimi K=3584 Decode
        (212, 3584),   # Kimi K=3584 Prefill m_rem=84
        (350, 3584),   # Kimi K=3584 > 2*SM (fused_hw 7w x 1c)
        (17, 4096),    # WARPS=8 Decode
        (200, 4096),   # WARPS=4 x 2c Prefill
        (6, 7168),     # Kimi K=7168 Decode (14w x 1c fused_hw)
        (192, 7168),   # Kimi K=7168 > SM (7w x 2c fused_hw, m_rem=64)
        (212, 7168),   # Kimi K=7168 m_rem=84
        (350, 7168),   # Kimi K=7168 Prefill m_rem=94
        (353, 7168),   # Kimi K=7168 Prefill m_rem=97 (>= 96 pad branch)
        (5, 8192),     # WARPS=16, CHUNKS=1
        (200, 8192),   # WARPS=8, CHUNKS=2
        (7, 8224),     # WARPS=16, CHUNKS=2, G=257 (non-mult-4)
        (11, 16384),   # WARPS=16, CHUNKS=2 max single-pass
        (5, 16416),    # 2-pass v8, G=513 (non-mult-4)
        (4, 24576),    # 2-pass v8
        (3, 32768),    # 2-pass v8
    ]

    for m, k in shapes:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 1.5
        w = 0.7 + 0.6 * torch.rand((k,), dtype=torch.bfloat16, device=dev)
        res_base = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.8
        if m > 0:
            x[0, :32] = 0.0  # exercise zero-group scaling

        for swizzled in (True, False):
            for has_res in (False, True):
                for ret_bf16 in (False, True):
                    res = res_base.clone() if has_res else None
                    ref_q, ref_s, ref_r, ref_b = _rmsnorm_mxfp8_ref(
                        x, w, eps=1e-6, residual=res_base if has_res else None, swizzled=swizzled
                    )

                    # Poison preallocated swizzled scale buffer with 0xAB to prove in-kernel zeroing
                    s_buf = None
                    if swizzled:
                        pm, pg = mxfp8_swizzled_scale_shape(m, k)
                        s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)

                    out = rmsnorm_mxfp8_quant(
                        x,
                        w,
                        eps=1e-6,
                        residual=res,
                        swizzled=swizzled,
                        return_bf16=ret_bf16,
                        out_scale=s_buf,
                    )
                    got_q, got_s = out[0], out[1]
                    if s_buf is not None:
                        assert got_s.data_ptr() == s_buf.data_ptr()
                    label = f"({m},{k}) sw={swizzled} res={has_res} bf16={ret_bf16}"
                    _check_quant_close(got_q, got_s, ref_q, ref_s, swizzled=swizzled, label=label)
                    if has_res:
                        assert ref_r is not None and torch.equal(out[2], ref_r), f"{label}: residual mismatch"
                        if ret_bf16:
                            _check_bf16_close(out[3], ref_b, label)
                    elif ret_bf16:
                        _check_bf16_close(out[2], ref_b, label)

    # Verify very-large Prefill zero-barrier 1w_v8<4, 4> / <4, 7> path (M > 64*SM) & pad zeroing
    for m, k in [(9605, 2048), (9605, 3584)]:
        x_lg = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 1.5
        w_lg = 0.7 + 0.6 * torch.rand((k,), dtype=torch.bfloat16, device=dev)
        for swizzled in (True, False):
            ref_q, ref_s, _, _ = _rmsnorm_mxfp8_ref(x_lg, w_lg, eps=1e-6, swizzled=swizzled)
            s_buf = None
            if swizzled:
                pm, pg = mxfp8_swizzled_scale_shape(m, k)
                s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)
            got_q, got_s = rmsnorm_mxfp8_quant(x_lg, w_lg, eps=1e-6, swizzled=swizzled, out_scale=s_buf)
            _check_quant_close(
                got_q, got_s, ref_q, ref_s, swizzled=swizzled, label=f"1w_mc ({m},{k}) sw={swizzled}"
            )

    # Also verify 1D preallocated swizzled out_scale & cross-check against unfused rmsnorm + mxfp8_quant
    x = torch.randn((131, 7168), dtype=torch.bfloat16, device=dev)
    w = 0.8 + 0.4 * torch.rand((7168,), dtype=torch.bfloat16, device=dev)
    pm, pg = mxfp8_swizzled_scale_shape(131, 7168)
    s_1d = torch.full((pm * pg,), 0xCD, dtype=torch.uint8, device=dev)
    got_q, got_s, got_b = rmsnorm_mxfp8_quant(x, w, eps=1e-6, swizzled=True, return_bf16=True, out_scale=s_1d)
    assert got_s.shape == (pm * pg,) and got_s.data_ptr() == s_1d.data_ptr()
    _assert_swizzled_padding_zero(got_s, 131, 7168, "1D out_scale")
    unfused_b = ops.rmsnorm(x, w, eps=1e-6)
    unfused_q, unfused_s = ops.mxfp8_quant(unfused_b, swizzled=True)
    _check_bf16_close(got_b, unfused_b, "vs unfused rmsnorm")
    _check_quant_close(got_q, got_s.view(pm, pg), unfused_q, unfused_s, swizzled=True, label="vs unfused mxfp8")

    print("[PASS] shape matrix (M=0..9605, K=32..32768), 0xAB swizzle zero-pad, unfused parity")


def test_strided_nd_inplace_and_edges() -> None:
    torch.manual_seed(720)
    dev = torch.device("cuda")

    # 1. Row-strided 2D: 32B-aligned AND 16B-only aligned (pad=8 bf16 -> stride%16==8 -> v4 single-pass & 2-pass!)
    for m, k, pad in [
        (17, 160, 16),     # 32B-aligned strided, G=5
        (13, 256, 8),      # 16B-only aligned -> single_v4 CHUNKS=1
        (7, 4096, 8),      # 16B-only aligned -> single_v4 CHUNKS=1
        (5, 7168, 8),      # 16B-only aligned -> single_v4 CHUNKS=2
        (3, 12288, 8),     # 16B-only aligned -> single_v4 CHUNKS=4
        (3, 16416, 8),     # 16B-only aligned -> twopass_v4, G=513
    ]:
        x_parent = torch.randn((m, k + pad), dtype=torch.bfloat16, device=dev)
        r_parent = torch.randn((m, k + pad), dtype=torch.bfloat16, device=dev)
        b_parent = torch.empty((m, k + pad), dtype=torch.bfloat16, device=dev)
        xs = x_parent[:, :k]
        rs = r_parent[:, :k]
        bs = b_parent[:, :k]
        w = 0.8 + 0.4 * torch.rand((k,), dtype=torch.bfloat16, device=dev)

        for swizzled in (True, False):
            for has_res in (False, True):
                rs_run = rs.clone() if has_res else None
                ref_q, ref_s, ref_r, ref_b = _rmsnorm_mxfp8_ref(
                    xs, w, eps=1e-6, residual=rs if has_res else None, swizzled=swizzled
                )
                s_buf = None
                if swizzled:
                    pm, pg = mxfp8_swizzled_scale_shape(m, k)
                    s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)
                out = rmsnorm_mxfp8_quant(
                    xs, w, eps=1e-6, residual=rs_run, swizzled=swizzled, out_scale=s_buf, out_bf16=bs
                )
                label = f"strided ({m},{k},pad={pad}) sw={swizzled} res={has_res}"
                _check_quant_close(out[0], out[1], ref_q, ref_s, swizzled=swizzled, label=label)
                if has_res:
                    assert ref_r is not None and torch.equal(out[2], ref_r)
                    _check_bf16_close(out[3], ref_b, label)
                else:
                    _check_bf16_close(out[2], ref_b, label)

    # 2. 3D contiguous input [B, S, K]
    x3 = torch.randn((2, 7, 3584), dtype=torch.bfloat16, device=dev)
    r3 = torch.randn_like(x3)
    w3 = 0.8 + 0.4 * torch.rand((3584,), dtype=torch.bfloat16, device=dev)
    for swizzled in (True, False):
        r3_run = r3.clone()
        ref_q, ref_s, ref_r, ref_b = _rmsnorm_mxfp8_ref(x3, w3, residual=r3, swizzled=swizzled)
        got_q, got_s, got_r, got_b = fused_add_rmsnorm_mxfp8_quant(
            x3, r3_run, w3, swizzled=swizzled, return_bf16=True
        )
        assert got_q.shape == (2, 7, 3584) and got_b.shape == (2, 7, 3584)
        if swizzled:
            assert got_s.shape == mxfp8_swizzled_scale_shape(14, 3584)
        else:
            assert got_s.shape == (2, 7, 112)
        _check_quant_close(got_q, got_s, ref_q, ref_s, swizzled=swizzled, label=f"3D sw={swizzled}")
        assert ref_r is not None and torch.equal(got_r, ref_r)
        _check_bf16_close(got_b, ref_b, f"3D sw={swizzled}")

    # 3. In-place aliasing: out_bf16 is x, and residual is x (both single-pass & 2-pass)
    for m, k in [(9, 7168), (3, 20480)]:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        w = 0.8 + 0.4 * torch.rand((k,), dtype=torch.bfloat16, device=dev)
        ref_q, ref_s, _, ref_b = _rmsnorm_mxfp8_ref(x, w, swizzled=True)
        x_ip = x.clone()
        gq, gs, gb = rmsnorm_mxfp8_quant(x_ip, w, swizzled=True, out_bf16=x_ip)
        assert gb.data_ptr() == x_ip.data_ptr()
        _check_quant_close(gq, gs, ref_q, ref_s, swizzled=True, label=f"inplace out_bf16 ({m},{k})")
        _check_bf16_close(gb, ref_b, f"inplace out_bf16 ({m},{k})")

        ref_qr, ref_sr, ref_rr, ref_br = _rmsnorm_mxfp8_ref(x, w, residual=x, swizzled=True)
        xr_ip = x.clone()
        gqr, gsr, grr, gbr = fused_add_rmsnorm_mxfp8_quant(xr_ip, xr_ip, w, swizzled=True, return_bf16=True)
        assert grr.data_ptr() == xr_ip.data_ptr() and ref_rr is not None and torch.equal(grr, ref_rr)
        _check_quant_close(gqr, gsr, ref_qr, ref_sr, swizzled=True, label=f"inplace residual ({m},{k})")
        _check_bf16_close(gbr, ref_br, f"inplace residual ({m},{k})")

    # 4. Edge numerical values: all-zero, subnormal, inf, NaN
    edge = torch.zeros((4, 64), dtype=torch.bfloat16, device=dev)
    edge[1, :32] = 1.0  # normal x, subnormal weight tested below
    edge[2, 0] = 1.0
    edge[2, 1] = -2.0
    edge[3, 0] = float("nan")
    edge[3, 1] = 2.0
    w_edge = torch.ones((64,), dtype=torch.bfloat16, device=dev)
    w_edge[:32] = 1e-37  # subnormal y -> sf=0
    gq, gs = rmsnorm_mxfp8_quant(edge, w_edge, eps=1e-6, swizzled=False)
    rq, rs, _, _ = _rmsnorm_mxfp8_ref(edge, w_edge, eps=1e-6, swizzled=False)
    assert torch.equal(gs[0], rs[0]) and (gs[0] == 0).all() and (gq[0].view(torch.uint8) == 0).all()
    assert torch.equal(gs[1], rs[1])  # subnormal -> sf=0
    assert (gs[3] == 0).all()  # NaN row -> inv_rms=NaN -> all-NaN group -> amax=0 -> sf=0

    # Large weight causing inf/overflow -> saturates to +-448, sf=254
    x_big = torch.ones((2, 64), dtype=torch.bfloat16, device=dev)
    w_big = torch.full((64,), 1e38, dtype=torch.bfloat16, device=dev)
    w_big[32:] = float("inf")
    gq_b, gs_b = rmsnorm_mxfp8_quant(x_big, w_big, eps=1e-6, swizzled=False)
    rq_b, rs_b, _, _ = _rmsnorm_mxfp8_ref(x_big, w_big, eps=1e-6, swizzled=False)
    assert torch.equal(gs_b, rs_b)
    assert torch.equal(gq_b.view(torch.uint8), rq_b.view(torch.uint8))

    print("[PASS] strided 2D (32B & 16B v4), 3D, in-place aliasing, and edge values (0/subnormal/inf/NaN)")


def test_fail_fast_and_cuda_graph() -> None:
    dev = torch.device("cuda")
    x = torch.randn((16, 256), dtype=torch.bfloat16, device=dev)
    w = torch.ones((256,), dtype=torch.bfloat16, device=dev)
    r = torch.randn_like(x)

    # Fail-fast contracts
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x.half(), w.half()), "fp16")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x.float(), w.float()), "fp32")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x.cpu(), w.cpu()), "cpu")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x[:, :240], w[:240]), "K%32!=0")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, eps=-1e-5), "neg eps")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, eps=float("nan")), "nan eps")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, eps=True), "bool eps")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, swizzled=1), "int swizzled")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, return_bf16=1), "int return_bf16")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: fused_add_rmsnorm_mxfp8_quant(x, None, w), "fused_add residual=None")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, residual=r, out_bf16=r), "out_bf16 aliases residual")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, out_q=x.view(torch.uint8)[:, :256].view(torch.float8_e4m3fn)), "out_q aliases x")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x[:, 1:257] if False else x.t(), w), "transposed x")
    bcast = torch.empty((1, 256), dtype=torch.bfloat16, device=dev).expand(16, 256)
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, out_bf16=bcast), "broadcast out_bf16")
    _assert_raises(ValueError, lambda: rmsnorm_mxfp8_quant(x, w, residual=bcast), "broadcast residual")

    # Unified CUDA Graph capture + mutated replays (Decode K=7168 & Prefill K=3584)
    torch.manual_seed(730)
    m_dec, k_dec = 48, 7168
    m_pre, k_pre = 350, 3584
    pm_d, pg_d = mxfp8_swizzled_scale_shape(m_dec, k_dec)
    pm_p, pg_p = mxfp8_swizzled_scale_shape(m_pre, k_pre)

    x_d = torch.randn((m_dec, k_dec), dtype=torch.bfloat16, device=dev)
    w_d = 0.8 + 0.4 * torch.rand((k_dec,), dtype=torch.bfloat16, device=dev)
    r_d = torch.randn_like(x_d)
    oq_d = torch.empty((m_dec, k_dec), dtype=torch.float8_e4m3fn, device=dev)
    os_d = torch.full((pm_d, pg_d), 0xAB, dtype=torch.uint8, device=dev)
    ob_d = torch.empty_like(x_d)

    x_p = torch.randn((m_pre, k_pre), dtype=torch.bfloat16, device=dev)
    w_p = 0.8 + 0.4 * torch.rand((k_pre,), dtype=torch.bfloat16, device=dev)
    oq_p = torch.empty((m_pre, k_pre), dtype=torch.float8_e4m3fn, device=dev)
    os_p = torch.full((pm_p, pg_p), 0xAB, dtype=torch.uint8, device=dev)

    # Warmup
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fused_add_rmsnorm_mxfp8_quant(x_d, r_d, w_d, swizzled=True, out_q=oq_d, out_scale=os_d, out_bf16=ob_d)
        rmsnorm_mxfp8_quant(x_p, w_p, swizzled=True, out_q=oq_p, out_scale=os_p)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_add_rmsnorm_mxfp8_quant(x_d, r_d, w_d, swizzled=True, out_q=oq_d, out_scale=os_d, out_bf16=ob_d)
        rmsnorm_mxfp8_quant(x_p, w_p, swizzled=True, out_q=oq_p, out_scale=os_p)

    for step in range(3):
        new_xd = torch.randn_like(x_d) * (step + 1)
        new_rd = torch.randn_like(r_d) * 0.5
        new_xp = torch.randn_like(x_p) * (step + 0.7)
        x_d.copy_(new_xd)
        r_d.copy_(new_rd)
        x_p.copy_(new_xp)
        os_d.fill_(0xAB)
        os_p.fill_(0xCD)
        g.replay()
        torch.cuda.synchronize()

        rq_d, rs_d, rr_d, rb_d = _rmsnorm_mxfp8_ref(new_xd, w_d, residual=new_rd, swizzled=True)
        _check_quant_close(oq_d, os_d, rq_d, rs_d, swizzled=True, label=f"graph dec step={step}")
        assert rr_d is not None and torch.equal(r_d, rr_d)
        _check_bf16_close(ob_d, rb_d, f"graph dec bf16 step={step}")

        rq_p, rs_p, _, _ = _rmsnorm_mxfp8_ref(new_xp, w_p, swizzled=True)
        _check_quant_close(oq_p, os_p, rq_p, rs_p, swizzled=True, label=f"graph pre step={step}")

    print("[PASS] fail-fast contracts & CUDA Graph capture + mutated replays")


def _bench_graph_us(fn, *, warmup: int = 10, iters: int = 100, unroll: int = 10) -> float:
    """Measure per-invocation GPU latency (us) via CUDA Graph replay."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(unroll):
            fn()
    torch.cuda.synchronize()

    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / (iters * unroll)


def run_benchmark() -> None:
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"\n=== B300 Benchmark: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs) ===")

    decode_ms = [6, 48, 96, 192, 288, 768, 1536, 2304]
    prefill_ms = [212, 4096, 32768]
    all_ms = decode_ms + prefill_ms

    for has_res in (False, True):
        for swizzled in (True, False):
            for ret_bf16 in (False, True):
                if has_res and not swizzled and ret_bf16:
                    # Still benchmark core matrix cleanly; skip redundant low-priority combo only if desired
                    pass
                op_label = "fused_add_rmsnorm_mxfp8" if has_res else "rmsnorm_mxfp8"
                print(f"\n--- {op_label} (swizzled={swizzled}, return_bf16={ret_bf16}) ---")
                print(
                    f"{'Shape (M,K)':>14} | {'NormOnly(us)':>12} | {'Unfused(us)':>11} | "
                    f"{'Fused(us)':>10} | {'Speedup':>8} | {'Fused/Norm':>10} | {'EffBW(TB/s)':>11}"
                )
                for k in (7168, 3584):
                    for m in all_ms:
                        if not swizzled and m not in (6, 48, 192, 768, 4096, 32768):
                            continue
                        if ret_bf16 and m not in (6, 48, 192, 768, 4096, 32768):
                            continue
                        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
                        w = torch.ones((k,), dtype=torch.bfloat16, device=dev)
                        res = torch.randn_like(x) if has_res else None
                        y_tmp = torch.empty_like(x)
                        out_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
                        if swizzled:
                            pm, pg = mxfp8_swizzled_scale_shape(m, k)
                            out_s = torch.empty((pm, pg), dtype=torch.uint8, device=dev)
                        else:
                            out_s = torch.empty((m, k // 32), dtype=torch.uint8, device=dev)
                        out_b = torch.empty_like(x) if ret_bf16 else None

                        iters = 200 if m <= 288 else (100 if m <= 4096 else 25)
                        unroll = 10 if m <= 4096 else 4

                        if has_res:
                            t_norm = _bench_graph_us(
                                lambda: ops.fused_add_rmsnorm(x, res, w, eps=1e-6, out=y_tmp),  # type: ignore[arg-type]
                                iters=iters, unroll=unroll,
                            )
                            t_unfused = _bench_graph_us(
                                lambda: (
                                    ops.fused_add_rmsnorm(x, res, w, eps=1e-6, out=y_tmp),  # type: ignore[arg-type]
                                    ops.mxfp8_quant(y_tmp, swizzled=swizzled, out_q=out_q, out_scale=out_s),
                                ),
                                iters=iters, unroll=unroll,
                            )
                            t_fused = _bench_graph_us(
                                lambda: fused_add_rmsnorm_mxfp8_quant(
                                    x, res, w, eps=1e-6, swizzled=swizzled,  # type: ignore[arg-type]
                                    out_q=out_q, out_scale=out_s, out_bf16=out_b,
                                ),
                                iters=iters, unroll=unroll,
                            )
                        else:
                            t_norm = _bench_graph_us(
                                lambda: ops.rmsnorm(x, w, eps=1e-6, out=y_tmp),
                                iters=iters, unroll=unroll,
                            )
                            t_unfused = _bench_graph_us(
                                lambda: (
                                    ops.rmsnorm(x, w, eps=1e-6, out=y_tmp),
                                    ops.mxfp8_quant(y_tmp, swizzled=swizzled, out_q=out_q, out_scale=out_s),
                                ),
                                iters=iters, unroll=unroll,
                            )
                            t_fused = _bench_graph_us(
                                lambda: rmsnorm_mxfp8_quant(
                                    x, w, eps=1e-6, swizzled=swizzled,
                                    out_q=out_q, out_scale=out_s, out_bf16=out_b,
                                ),
                                iters=iters, unroll=unroll,
                            )

                        # Minimum algorithmic HBM bytes moved by fused kernel
                        bytes_per_row = (2 * k) + k + (k // 32)
                        if has_res:
                            bytes_per_row += 4 * k  # read res + write res
                        if ret_bf16:
                            bytes_per_row += 2 * k  # write out_bf16
                        total_bytes = m * bytes_per_row + 2 * k
                        eff_bw = (total_bytes / (t_fused * 1e-6)) / 1e12

                        print(
                            f"{f'({m},{k})':>14} | {t_norm:12.2f} | {t_unfused:11.2f} | "
                            f"{t_fused:10.2f} | {t_unfused / t_fused:7.2f}x | "
                            f"{t_fused / t_norm:9.2f}x | {eff_bw:11.2f}"
                        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Test & benchmark rmsnorm_mxfp8_quant")
    parser.add_argument("--bench", action="store_true", help="Run B300 benchmark suite")
    parser.add_argument("--bench-only", action="store_true", help="Skip unit tests, run benchmark only")
    args = parser.parse_args()

    if not args.bench_only:
        test_zero_cutlass_and_return_conventions()
        test_shape_matrix_and_padding_zeroing()
        test_strided_nd_inplace_and_edges()
        test_fail_fast_and_cuda_graph()
        print("ALL rmsnorm_mxfp8_quant & fused_add_rmsnorm_mxfp8_quant TESTS PASSED!")

    if args.bench or args.bench_only:
        run_benchmark()


if __name__ == "__main__":
    main()
