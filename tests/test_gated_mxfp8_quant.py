"""Comprehensive GPU tests & B300 benchmark harness for Gated MXFP8 Quantization.

Covers both SM100/SM103 standalone CUDA AOT TVM-FFI operators:
  1. `fused_rmsnorm_gated_mxfp8_quant` (P0-3b: KDA `o_proj` input prep)
  2. `mla_output_gate_mxfp8_quant` (P1-4: DSA/MLA `o_proj` input prep)

Run unit tests via pytest:
    pytest -v tests/test_gated_mxfp8_quant.py

Run B300 benchmark comparison vs unfused baselines:
    python tests/test_gated_mxfp8_quant.py --bench
"""

from __future__ import annotations

import argparse
import sys

import pytest
import torch

import laoyao_ops as ops
from laoyao_ops.api._gated_mxfp8 import (
    fused_rmsnorm_gated_mxfp8_quant,
    mla_output_gate_mxfp8_quant,
)
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape
from laoyao_ops.kernels.ref.basic import _mxfp8_quant_f32_2d_ref, mxfp8_quant_ref


def _rmsnorm_gated_f32_ref(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    activation: str = "sigmoid",
) -> torch.Tensor:
    """Exact FP32 per-head gated RMSNorm returning 2D `[M, K]` FP32."""
    d = weight.shape[0]
    if x.ndim == 3:
        m, h, _ = x.shape
        x_3d = x.float()
        g_3d = gate.float()
    else:
        m, k = x.shape
        h = k // d
        x_3d = x.reshape(m, h, d).float()
        g_3d = gate.reshape(m, h, d).float()
    rstd = torch.rsqrt(x_3d.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (x_3d * rstd) * weight.float()
    if activation == "sigmoid":
        y = y * torch.sigmoid(g_3d)
    elif activation in ("silu", "swish"):
        y = y * (g_3d * torch.sigmoid(g_3d))
    else:
        raise ValueError(f"Unsupported activation {activation!r}")
    return y.reshape(m, h * d)


def _dequant_mxfp8(q: torch.Tensor, scale: torch.Tensor, *, swizzled: bool) -> torch.Tensor:
    """Dequantize MXFP8 `(q [M, K], scale)` to FP32 `[M, K]`."""
    m, k = q.shape
    g = k // 32
    if m == 0:
        return torch.empty((0, k), dtype=torch.float32, device=q.device)
    if swizzled:
        pm, pg = mxfp8_swizzled_scale_shape(m, k)
        n_col_blocks = pg // 4
        r = torch.arange(m, device=q.device, dtype=torch.int64)[:, None]
        c = torch.arange(g, device=q.device, dtype=torch.int64)[None, :]
        off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
        s_lin = scale.view(-1)[off]
    else:
        s_lin = scale.reshape(m, g)
    s_i32 = s_lin.to(torch.int32)
    # UE8M0: 0 -> 2^-127 (0x00400000 subnormal), else (sf << 23)
    s_bits = torch.where(s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23)
    s_f32 = s_bits.view(torch.float32)
    return (q.float().view(m, g, 32) * s_f32.unsqueeze(-1)).reshape(m, k)


def _assert_swizzled_padding_zero(scale: torch.Tensor, m: int, k: int, label: str) -> None:
    pm, pg = mxfp8_swizzled_scale_shape(m, k)
    assert scale.dtype == torch.uint8 and scale.shape == (pm, pg), (
        f"{label}: expected scale shape ({pm}, {pg}) uint8, got {scale.shape} {scale.dtype}"
    )
    if m == 0:
        return
    g = k // 32
    n_col_blocks = pg // 4
    valid = torch.zeros((pm * pg,), dtype=torch.bool, device=scale.device)
    r = torch.arange(m, device=scale.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=scale.device, dtype=torch.int64)[None, :]
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    valid[off] = True
    pad_vals = scale.view(-1)[~valid]
    assert (pad_vals == 0).all(), f"{label}: found {(pad_vals != 0).sum().item()} non-zero pad bytes"


def _assert_mxfp8_parity(
    got_q: torch.Tensor,
    got_s: torch.Tensor,
    ref_q: torch.Tensor,
    ref_s: torch.Tensor,
    *,
    swizzled: bool,
    label: str,
    max_scale_diff: int = 1,
    atol: float = 2e-2,
    rtol: float = 1.5e-1,
    min_cos: float = 0.9995,
) -> None:
    assert got_q.dtype == torch.float8_e4m3fn and got_s.dtype == torch.uint8
    assert got_q.shape == ref_q.shape and got_s.shape == ref_s.shape, (
        f"{label}: shape mismatch got=({got_q.shape},{got_s.shape}) vs ref=({ref_q.shape},{ref_s.shape})"
    )
    if got_q.numel() == 0:
        return
    s_diff = (got_s.to(torch.int16) - ref_s.to(torch.int16)).abs().max().item()
    assert s_diff <= max_scale_diff, f"{label}: max UE8M0 scale diff={s_diff} > {max_scale_diff}"
    dq_got = _dequant_mxfp8(got_q.reshape(ref_q.shape[0], -1), got_s, swizzled=swizzled)
    dq_ref = _dequant_mxfp8(ref_q.reshape(ref_q.shape[0], -1), ref_s, swizzled=swizzled)
    assert torch.allclose(dq_got, dq_ref, atol=atol, rtol=rtol), (
        f"{label}: dequant mismatch max_abs={(dq_got - dq_ref).abs().max().item():.6g}"
    )
    if dq_ref.norm().item() > 1e-4:
        cos = torch.nn.functional.cosine_similarity(
            dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)
        ).item()
        assert cos >= min_cos, f"{label}: cosine similarity {cos:.6f} < {min_cos}"


# ---------------------------------------------------------------------------
# 1. Zero-cutlass check
# ---------------------------------------------------------------------------


def test_zero_cutlass_import() -> None:
    assert "cutlass" not in sys.modules


# ---------------------------------------------------------------------------
# 2. fused_rmsnorm_gated_mxfp8_quant correctness tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activation", ["sigmoid", "silu", "swish"])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("swizzled", [True, False])
def test_rmsnorm_gated_mxfp8_kda_and_dynamic(
    activation: str, w_dtype: torch.dtype, swizzled: bool
) -> None:
    torch.manual_seed(700)
    dev = torch.device("cuda")

    cases = [
        # (M, H, D) covering D=128 (v4 decode, v8 mid/prefill, M=0, M%128!=0) + dynamic D%32==0
        (0, 12, 128),
        (1, 12, 128),
        (7, 12, 128),
        (48, 12, 128),
        (96, 12, 128),
        (127, 12, 128),
        (128, 12, 128),
        (129, 12, 128),
        (192, 12, 128),
        (288, 12, 128),
        (512, 12, 128),
        (517, 12, 128),  # > sm_count*32 heads & non-mult-128 M -> exercises 2D v8 + 2D pad CTA
        # Dynamic D % 32 == 0, including non-mult-4 G = H*(D/32)
        (0, 1, 96),
        (5, 1, 32),
        (17, 3, 32),
        (13, 1, 96),
        (33, 2, 64),
        (19, 1, 160),
        (65, 4, 256),
        (7, 2, 2560),
    ]
    for m, h, d in cases:
        k = h * d
        x = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev) * 2.0
        gate = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev) * 2.0
        weight = (torch.randn((d,), dtype=w_dtype, device=dev) * 0.5 + 1.0).contiguous()
        if m > 0:
            x[0, 0, :32] = 0.0  # zero group edge case

        s_buf = None
        if swizzled:
            pm, pg = mxfp8_swizzled_scale_shape(m, k)
            s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)

        got_q, got_s = fused_rmsnorm_gated_mxfp8_quant(
            x, gate, weight, eps=1e-5, activation=activation, swizzled=swizzled, out_scale=s_buf
        )
        assert got_q.shape == (m, k)
        if swizzled:
            assert s_buf is not None and got_s.data_ptr() == s_buf.data_ptr()
            _assert_swizzled_padding_zero(got_s, m, k, f"rmsnorm_gated ({m},{h},{d})")

        # 1) Exact FP32 fused reference parity
        y_f32 = _rmsnorm_gated_f32_ref(x, gate, weight, eps=1e-5, activation=activation)
        ref_q, ref_s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=swizzled)
        _assert_mxfp8_parity(
            got_q, got_s, ref_q, ref_s,
            swizzled=swizzled,
            label=f"rmsnorm_gated_ref act={activation} w={w_dtype} sw={swizzled} ({m},{h},{d})",
        )

        # 2) Unfused laoyao_ops.fused_rmsnorm_gated + laoyao_ops.mxfp8_quant parity
        if m > 0 and m <= 288 and d <= 256:
            unfused_y = ops.fused_rmsnorm_gated(x, gate, weight, eps=1e-5, activation=activation)
            unf_q, unf_s = ops.mxfp8_quant(unfused_y.view(m, k), swizzled=swizzled)
            _assert_mxfp8_parity(
                got_q, got_s, unf_q, unf_s,
                swizzled=swizzled,
                label=f"rmsnorm_gated_unfused act={activation} w={w_dtype} sw={swizzled} ({m},{h},{d})",
                atol=3e-2,
                rtol=2e-1,
                min_cos=0.999,
            )


def test_rmsnorm_gated_mxfp8_strided_and_2d_and_edges() -> None:
    torch.manual_seed(710)
    dev = torch.device("cuda")

    # 1. Strided 3D gate from wider fused projection (both 32B-aligned and 16B-only aligned!)
    for m, h, d, offset in [(48, 12, 128, 0), (192, 12, 128, 8), (35, 3, 64, 8)]:
        wide_g = torch.randn((m, h, d + 64), dtype=torch.bfloat16, device=dev)
        gate_strided = wide_g[:, :, offset : offset + d]  # stride=(h*(d+64), d+64, 1), 16B aligned
        wide_x = torch.randn((m, h + 4, d), dtype=torch.bfloat16, device=dev)
        x_strided = wide_x[:, :h, :]  # token-strided 3D x
        weight = torch.randn((d,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0

        for swizzled in (True, False):
            s_buf = None
            if swizzled:
                pm, pg = mxfp8_swizzled_scale_shape(m, h * d)
                s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)
            got_q, got_s = fused_rmsnorm_gated_mxfp8_quant(
                x_strided, gate_strided, weight, swizzled=swizzled, out_scale=s_buf
            )
            if swizzled:
                _assert_swizzled_padding_zero(got_s, m, h * d, f"strided ({m},{h},{d},off={offset})")
            y_f32 = _rmsnorm_gated_f32_ref(x_strided, gate_strided, weight)
            ref_q, ref_s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=swizzled)
            _assert_mxfp8_parity(
                got_q, got_s, ref_q, ref_s, swizzled=swizzled, label=f"strided3d ({m},{h},{d})"
            )

    # 2. 2D inputs: [M, D] (H=1) and [M, H*D] with per-head weight [D], plus row-strided 2D & M=1
    for m, k, d in [(37, 128, 128), (53, 1536, 128), (19, 192, 64), (1, 128, 128)]:
        x_wide = torch.randn((m, k + 16), dtype=torch.bfloat16, device=dev)
        g_wide = torch.randn((m, k + 24), dtype=torch.bfloat16, device=dev)
        x_2d = x_wide[:, :k]
        g_2d = g_wide[:, :k]
        w = torch.randn((d,), dtype=torch.float32, device=dev) * 0.3 + 1.0
        got_q, got_s = fused_rmsnorm_gated_mxfp8_quant(x_2d, g_2d, w, activation="silu", swizzled=True)
        _assert_swizzled_padding_zero(got_s, m, k, f"2d ({m},{k},{d})")
        y_f32 = _rmsnorm_gated_f32_ref(x_2d, g_2d, w, activation="silu")
        ref_q, ref_s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=True)
        _assert_mxfp8_parity(got_q, got_s, ref_q, ref_s, swizzled=True, label=f"2d ({m},{k},{d})")

    # 1-row with non-8-aligned stride(0)
    x_1 = torch.randn((3, 132), dtype=torch.bfloat16, device=dev)[:1, :128]
    g_1 = torch.randn((3, 132), dtype=torch.bfloat16, device=dev)[:1, :128]
    w_1 = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    q1, s1 = fused_rmsnorm_gated_mxfp8_quant(x_1, g_1, w_1, swizzled=True)
    _assert_swizzled_padding_zero(s1, 1, 128, "m=1 non8-stride")
    rq1, rs1 = _mxfp8_quant_f32_2d_ref(_rmsnorm_gated_f32_ref(x_1, g_1, w_1), swizzled=True)
    _assert_mxfp8_parity(q1, s1, rq1, rs1, swizzled=True, label="m=1 non8-stride")

    # 3. Preallocated 3D out_q and 1D swizzled out_scale + unaligned linear out_scale
    m, h, d = 15, 12, 128
    x3 = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev)
    g3 = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev)
    w3 = torch.ones((d,), dtype=torch.bfloat16, device=dev)
    pm, pg = mxfp8_swizzled_scale_shape(m, h * d)
    oq_3d = torch.empty((m, h, d), dtype=torch.float8_e4m3fn, device=dev)
    os_1d = torch.full((pm * pg,), 0xAB, dtype=torch.uint8, device=dev)
    q3, s3 = fused_rmsnorm_gated_mxfp8_quant(x3, g3, w3, swizzled=True, out_q=oq_3d, out_scale=os_1d)
    assert q3.data_ptr() == oq_3d.data_ptr() and q3.shape == (m, h, d)
    assert s3.data_ptr() == os_1d.data_ptr() and s3.shape == (pm * pg,)
    _assert_swizzled_padding_zero(s3.view(pm, pg), m, h * d, "prealloc 3d/1d")

    os_unalign = torch.empty((m * h * 4 + 3,), dtype=torch.uint8, device=dev)[1 : 1 + m * h * 4].view(m, h * 4)
    q_u, s_u = fused_rmsnorm_gated_mxfp8_quant(x3, g3, w3, swizzled=False, out_scale=os_unalign)
    rq_u, rs_u = _mxfp8_quant_f32_2d_ref(_rmsnorm_gated_f32_ref(x3, g3, w3), swizzled=False)
    _assert_mxfp8_parity(q_u, s_u, rq_u, rs_u, swizzled=False, label="unaligned linear scale")

    # 4. Edge values: all-zero row, extreme gates (-50, +50), sf=254 subnormal inv_scale
    x_e = torch.ones((4, 1, 128), dtype=torch.bfloat16, device=dev)
    g_e = torch.zeros((4, 1, 128), dtype=torch.bfloat16, device=dev)
    w_e = torch.ones((128,), dtype=torch.float32, device=dev)
    x_e[0] = 0.0                  # all-zero -> sf=0, q=0
    g_e[1] = -50.0                # saturates sigmoid to 0 -> sf=0
    g_e[2] = 50.0                 # saturates sigmoid to 1
    qe, se = fused_rmsnorm_gated_mxfp8_quant(x_e, g_e, w_e, swizzled=False)
    rqe, rse = _mxfp8_quant_f32_2d_ref(_rmsnorm_gated_f32_ref(x_e, g_e, w_e), swizzled=False)
    assert (se[0] == 0).all() and (qe[0].view(torch.uint8) == 0).all()
    assert (se[1] == 0).all() and (qe[1].view(torch.uint8) == 0).all()
    assert torch.equal(se[2], rse[2])

    # Dedicated sf=254 test: proves mul.rn.f32x2 is strictly non-FTZ for subnormal inv_scale=2^-127!
    w_inf = torch.ones((128,), dtype=torch.float32, device=dev)
    w_inf[64] = float("inf")      # forces sf=254 & subnormal inv_scale=2^-127
    w_inf[65:96] = 1e38           # 1e38 * 2^-127 ~= 0.588 -> non-zero FP8 proves non-FTZ!
    q_inf, s_inf = fused_rmsnorm_gated_mxfp8_quant(x_e[2:3], g_e[2:3], w_inf, swizzled=False)
    _, rs_inf = _mxfp8_quant_f32_2d_ref(_rmsnorm_gated_f32_ref(x_e[2:3], g_e[2:3], w_inf), swizzled=False)
    assert s_inf[0, 2].item() == 254 and rs_inf[0, 2].item() == 254
    assert torch.equal(s_inf, rs_inf)
    assert (q_inf[0, 65:96].float() > 0).all()


# ---------------------------------------------------------------------------
# 3. mla_output_gate_mxfp8_quant correctness tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("swizzled", [True, False])
def test_mla_output_gate_mxfp8_shapes_and_padding(swizzled: bool) -> None:
    torch.manual_seed(800)
    dev = torch.device("cuda")

    # Cover DSA K=12288 (decode & prefill) + ALL M%128 padding regimes + non-mult-4 G
    cases = [
        (0, 12288),
        (1, 12288),
        (6, 12288),
        (31, 256),
        (32, 256),
        (33, 256),
        (48, 12288),
        (63, 160),
        (64, 160),
        (65, 160),
        (95, 96),
        (96, 12288),
        (97, 96),
        (127, 128),
        (128, 12288),
        (129, 224),
        (192, 12288),
        (212, 12288),
        (288, 12288),
        (17, 32),
        (19, 64),
    ]
    for m, k in cases:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 2.5
        gate = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 2.5
        if m > 0:
            x[0, :32] = 0.0

        s_buf = None
        if swizzled:
            pm, pg = mxfp8_swizzled_scale_shape(m, k)
            s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)

        got_q, got_s = mla_output_gate_mxfp8_quant(x, gate, swizzled=swizzled, out_scale=s_buf)
        assert got_q.shape == (m, k)
        if swizzled:
            assert s_buf is not None and got_s.data_ptr() == s_buf.data_ptr()
            _assert_swizzled_padding_zero(got_s, m, k, f"mla_gate ({m},{k})")

        # 1) Exact FP32 fused reference parity
        y_f32 = x.float() * torch.sigmoid(gate.float())
        ref_q, ref_s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=swizzled)
        _assert_mxfp8_parity(
            got_q, got_s, ref_q, ref_s, swizzled=swizzled, label=f"mla_gate_ref sw={swizzled} ({m},{k})"
        )

        # 2) Unfused laoyao_ops.mla_output_gate + laoyao_ops.mxfp8_quant parity
        if m > 0 and m <= 288:
            unfused_y = ops.mla_output_gate(x, gate)
            unf_q, unf_s = ops.mxfp8_quant(unfused_y, swizzled=swizzled)
            _assert_mxfp8_parity(
                got_q, got_s, unf_q, unf_s,
                swizzled=swizzled,
                label=f"mla_gate_unfused sw={swizzled} ({m},{k})",
                atol=3e-2,
                rtol=2e-1,
                min_cos=0.999,
            )


def test_mla_output_gate_mxfp8_3d_strided_and_edges() -> None:
    torch.manual_seed(810)
    dev = torch.device("cuda")

    # 1. Contiguous 3D [M, 96, 128] (DSA K=12288)
    for m in (6, 48, 212):
        x3 = torch.randn((m, 96, 128), dtype=torch.bfloat16, device=dev)
        g3 = torch.randn((m, 96, 128), dtype=torch.bfloat16, device=dev)
        pm, pg = mxfp8_swizzled_scale_shape(m, 12288)
        s_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)
        got_q, got_s = mla_output_gate_mxfp8_quant(x3, g3, swizzled=True, out_scale=s_buf)
        assert got_q.shape == (m, 12288)
        _assert_swizzled_padding_zero(got_s, m, 12288, f"mla 3d ({m},96,128)")
        ref_q, ref_s = _mxfp8_quant_f32_2d_ref(
            (x3.float() * torch.sigmoid(g3.float())).reshape(m, 12288), swizzled=True
        )
        _assert_mxfp8_parity(got_q, got_s, ref_q, ref_s, swizzled=True, label=f"mla 3d ({m},96,128)")

    # 2. Row-strided 2D (16B-only aligned & 32B aligned) and head-strided 3D
    x_w = torch.randn((75, 256), dtype=torch.bfloat16, device=dev)
    g_w = torch.randn((75, 256), dtype=torch.bfloat16, device=dev)
    x_s = x_w[:, 8:168]   # 16B-only aligned ptr, K=160 (G=5, non-mult-4)
    g_s = g_w[:, 16:176]
    for swizzled in (True, False):
        gq, gs = mla_output_gate_mxfp8_quant(x_s, g_s, swizzled=swizzled)
        rq, rs = _mxfp8_quant_f32_2d_ref(x_s.float() * torch.sigmoid(g_s.float()), swizzled=swizzled)
        _assert_mxfp8_parity(gq, gs, rq, rs, swizzled=swizzled, label=f"mla row-strided sw={swizzled}")

    # Head-strided 3D [M, H, D]
    x3_w = torch.randn((37, 8, 160), dtype=torch.bfloat16, device=dev)
    g3_w = torch.randn((37, 8, 160), dtype=torch.bfloat16, device=dev)
    x3_s = x3_w[:, :6, 8:136]  # stride=(1280, 160, 1), 16B-only aligned
    g3_s = g3_w[:, :6, :128]
    gq3, gs3 = mla_output_gate_mxfp8_quant(x3_s, g3_s, swizzled=True)
    _assert_swizzled_padding_zero(gs3, 37, 6 * 128, "mla head-strided 3d")
    rq3, rs3 = _mxfp8_quant_f32_2d_ref(
        (x3_s.float() * torch.sigmoid(g3_s.float())).reshape(37, 6 * 128), swizzled=True
    )
    _assert_mxfp8_parity(gq3, gs3, rq3, rs3, swizzled=True, label="mla head-strided 3d")

    # 3. Edge values: zero, extreme gates, large BF16 magnitude, NaN
    xe = torch.ones((4, 64), dtype=torch.bfloat16, device=dev)
    ge = torch.zeros((4, 64), dtype=torch.bfloat16, device=dev)
    xe[0, :32] = 0.0
    ge[1, :32] = -50.0
    ge[1, 32:] = 50.0
    xe[2, 0] = float("inf")
    xe[2, 1:32] = 1e38
    ge[2, :32] = 50.0
    xe[3, 0] = float("nan")
    xe[3, 1] = 2.0
    ge[3, :] = 0.0
    qe, se = mla_output_gate_mxfp8_quant(xe, ge, swizzled=False)
    rqe, rse = _mxfp8_quant_f32_2d_ref(xe.float() * torch.sigmoid(ge.float()), swizzled=False)
    assert se[0, 0].item() == 0 and (qe[0, :32].view(torch.uint8) == 0).all()
    assert se[2, 0].item() == 254 and rse[2, 0].item() == 254
    assert (qe[2, 1:32].float() > 0).all()
    assert abs(int(se[3, 0].item()) - int(rse[3, 0].item())) <= 1


# ---------------------------------------------------------------------------
# 4. End-to-End torch._scaled_mm MXFP8 GEMM Verification
# ---------------------------------------------------------------------------


def test_e2e_scaled_mm_mxfp8() -> None:
    torch.manual_seed(850)
    dev = torch.device("cuda")
    n_out = 512

    # 1. KDA o_proj: fused_rmsnorm_gated_mxfp8_quant -> torch._scaled_mm
    for m in (48, 128, 192):
        h, d = 12, 128
        k = h * d
        x = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev)
        gate = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev)
        norm_w = torch.randn((d,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0
        w_bf16 = torch.randn((n_out, k), dtype=torch.bfloat16, device=dev) * (k**-0.5)
        w_q, w_s = mxfp8_quant_ref(w_bf16, swizzled=True)

        a_q, a_s = fused_rmsnorm_gated_mxfp8_quant(x, gate, norm_w, swizzled=True)
        out_fused = torch._scaled_mm(
            a_q, w_q.t(),
            scale_a=a_s.view(torch.float8_e8m0fnu),
            scale_b=w_s.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # Unfused baseline: fused_rmsnorm_gated + mxfp8_quant -> _scaled_mm
        unf_y = ops.fused_rmsnorm_gated(x, gate, norm_w).view(m, k)
        unf_q, unf_s = ops.mxfp8_quant(unf_y, swizzled=True)
        out_unfused = torch._scaled_mm(
            unf_q, w_q.t(),
            scale_a=unf_s.view(torch.float8_e8m0fnu),
            scale_b=w_s.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # FP32 exact reference
        ref_fp32 = _rmsnorm_gated_f32_ref(x, gate, norm_w) @ w_bf16.float().t()

        cos_unf = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), out_unfused.float().flatten().unsqueeze(0)
        ).item()
        cos_fp32 = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), ref_fp32.flatten().unsqueeze(0)
        ).item()
        assert cos_unf > 0.9995, f"KDA _scaled_mm M={m}: cos vs unfused={cos_unf}"
        assert cos_fp32 > 0.995, f"KDA _scaled_mm M={m}: cos vs fp32={cos_fp32}"

    # 2. DSA o_proj: mla_output_gate_mxfp8_quant -> torch._scaled_mm
    for m in (6, 48, 128, 212):
        k = 12288
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        gate = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        w_bf16 = torch.randn((n_out, k), dtype=torch.bfloat16, device=dev) * (k**-0.5)
        w_q, w_s = mxfp8_quant_ref(w_bf16, swizzled=True)

        a_q, a_s = mla_output_gate_mxfp8_quant(x, gate, swizzled=True)
        out_fused = torch._scaled_mm(
            a_q, w_q.t(),
            scale_a=a_s.view(torch.float8_e8m0fnu),
            scale_b=w_s.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        unf_y = ops.mla_output_gate(x, gate)
        unf_q, unf_s = ops.mxfp8_quant(unf_y, swizzled=True)
        out_unfused = torch._scaled_mm(
            unf_q, w_q.t(),
            scale_a=unf_s.view(torch.float8_e8m0fnu),
            scale_b=w_s.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        ref_fp32 = (x.float() * torch.sigmoid(gate.float())) @ w_bf16.float().t()

        cos_unf = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), out_unfused.float().flatten().unsqueeze(0)
        ).item()
        cos_fp32 = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), ref_fp32.flatten().unsqueeze(0)
        ).item()
        assert cos_unf > 0.9995, f"DSA _scaled_mm M={m}: cos vs unfused={cos_unf}"
        assert cos_fp32 > 0.995, f"DSA _scaled_mm M={m}: cos vs fp32={cos_fp32}"


# ---------------------------------------------------------------------------
# 5. CUDA Graph Capture & Mutated Replays + Fail-Fast Contract Checks
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(900)
    dev = torch.device("cuda")

    # KDA M=48 (non-mult-128) + DSA M=6 (non-mult-128) captured in one graph
    m_kda, h_kda, d_kda = 48, 12, 128
    k_kda = h_kda * d_kda
    pm_kda, pg_kda = mxfp8_swizzled_scale_shape(m_kda, k_kda)

    x_kda = torch.randn((m_kda, h_kda, d_kda), dtype=torch.bfloat16, device=dev)
    g_kda_wide = torch.randn((m_kda, h_kda, 256), dtype=torch.bfloat16, device=dev)
    g_kda = g_kda_wide[:, :, :d_kda]
    w_kda = torch.randn((d_kda,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    q_kda = torch.empty((m_kda, k_kda), dtype=torch.float8_e4m3fn, device=dev)
    s_kda = torch.empty((pm_kda, pg_kda), dtype=torch.uint8, device=dev)

    m_dsa, k_dsa = 6, 12288
    pm_dsa, pg_dsa = mxfp8_swizzled_scale_shape(m_dsa, k_dsa)
    x_dsa = torch.randn((m_dsa, k_dsa), dtype=torch.bfloat16, device=dev)
    g_dsa = torch.randn((m_dsa, k_dsa), dtype=torch.bfloat16, device=dev)
    q_dsa = torch.empty((m_dsa, k_dsa), dtype=torch.float8_e4m3fn, device=dev)
    s_dsa = torch.empty((pm_dsa, pg_dsa), dtype=torch.uint8, device=dev)

    # Warmup
    fused_rmsnorm_gated_mxfp8_quant(x_kda, g_kda, w_kda, swizzled=True, out_q=q_kda, out_scale=s_kda)
    mla_output_gate_mxfp8_quant(x_dsa, g_dsa, swizzled=True, out_q=q_dsa, out_scale=s_dsa)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_rmsnorm_gated_mxfp8_quant(x_kda, g_kda, w_kda, swizzled=True, out_q=q_kda, out_scale=s_kda)
        mla_output_gate_mxfp8_quant(x_dsa, g_dsa, swizzled=True, out_q=q_dsa, out_scale=s_dsa)
    torch.cuda.synchronize()

    for _ in range(3):
        x_kda.copy_(torch.randn_like(x_kda) * 2.0)
        g_kda_wide.copy_(torch.randn_like(g_kda_wide) * 2.0)
        x_dsa.copy_(torch.randn_like(x_dsa) * 2.0)
        g_dsa.copy_(torch.randn_like(g_dsa) * 2.0)
        s_kda.fill_(0xAB)
        s_dsa.fill_(0xAB)
        graph.replay()
        torch.cuda.synchronize()

        _assert_swizzled_padding_zero(s_kda, m_kda, k_kda, "graph kda")
        rq_k, rs_k = _mxfp8_quant_f32_2d_ref(_rmsnorm_gated_f32_ref(x_kda, g_kda, w_kda), swizzled=True)
        _assert_mxfp8_parity(q_kda, s_kda, rq_k, rs_k, swizzled=True, label="graph kda")

        _assert_swizzled_padding_zero(s_dsa, m_dsa, k_dsa, "graph dsa")
        rq_d, rs_d = _mxfp8_quant_f32_2d_ref(x_dsa.float() * torch.sigmoid(g_dsa.float()), swizzled=True)
        _assert_mxfp8_parity(q_dsa, s_dsa, rq_d, rs_d, swizzled=True, label="graph dsa")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    x = torch.randn((16, 4, 128), dtype=torch.bfloat16, device=dev)
    g = torch.randn((16, 4, 128), dtype=torch.bfloat16, device=dev)
    w = torch.ones((128,), dtype=torch.bfloat16, device=dev)

    # fused_rmsnorm_gated_mxfp8_quant contracts
    with pytest.raises(ValueError, match="activation"):
        fused_rmsnorm_gated_mxfp8_quant(x, g, w, activation="relu")
    with pytest.raises(ValueError, match="eps"):
        fused_rmsnorm_gated_mxfp8_quant(x, g, w, eps=-1e-5)
    with pytest.raises(ValueError, match="swizzled"):
        fused_rmsnorm_gated_mxfp8_quant(x, g, w, swizzled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA"):
        fused_rmsnorm_gated_mxfp8_quant(x.cpu(), g.cpu(), w.cpu())
    with pytest.raises(ValueError, match="bfloat16"):
        fused_rmsnorm_gated_mxfp8_quant(x.float(), g.float(), w)
    with pytest.raises(ValueError, match="D % 32"):
        fused_rmsnorm_gated_mxfp8_quant(
            torch.randn((8, 2, 48), dtype=torch.bfloat16, device=dev),
            torch.randn((8, 2, 48), dtype=torch.bfloat16, device=dev),
            torch.ones((48,), dtype=torch.bfloat16, device=dev),
        )
    with pytest.raises(ValueError, match="overlap"):
        buf = torch.randn((16, 4, 128), dtype=torch.bfloat16, device=dev)
        fused_rmsnorm_gated_mxfp8_quant(
            buf,
            g,
            w,
            swizzled=False,
            out_q=buf[:8].view(torch.uint8).view(16, 4, 128).view(torch.float8_e4m3fn),
        )
    with pytest.raises(ValueError, match="overlap"):
        buf = torch.randn((16, 512), dtype=torch.bfloat16, device=dev)
        fused_rmsnorm_gated_mxfp8_quant(
            buf,
            torch.randn_like(buf),
            w,
            swizzled=False,
            out_q=buf[:8, :].view(torch.uint8).view(16, 512).view(torch.float8_e4m3fn),
        )

    # mla_output_gate_mxfp8_quant contracts
    xm = torch.randn((16, 256), dtype=torch.bfloat16, device=dev)
    gm = torch.randn((16, 256), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="swizzled"):
        mla_output_gate_mxfp8_quant(xm, gm, swizzled=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="K % 32"):
        mla_output_gate_mxfp8_quant(xm[:, :240], gm[:, :240])
    with pytest.raises(ValueError, match="bfloat16"):
        mla_output_gate_mxfp8_quant(xm.half(), gm.half())
    with pytest.raises(ValueError, match="16-byte aligned"):
        unaligned = torch.randn((16, 264), dtype=torch.bfloat16, device=dev)[:, 1:257]
        mla_output_gate_mxfp8_quant(unaligned, gm)
    with pytest.raises(ValueError, match="overlap"):
        mla_output_gate_mxfp8_quant(
            xm, gm, swizzled=False, out_q=xm[:8, :].view(torch.uint8).view(16, 256).view(torch.float8_e4m3fn)
        )


# ---------------------------------------------------------------------------
# 6. B300 Benchmark Harness (--bench)
# ---------------------------------------------------------------------------


def _bench_graph_us(fn, *, reps: int = 100, trials: int = 25) -> float:
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()

    times = []
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        s.record()
        graph.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / reps)
    times.sort()
    return times[len(times) // 2]


def run_benchmarks() -> None:
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print("Timing: CUDA Graph replay median GPU latency (us); BW = (5*M*K + pad_scale) / time.")
    print()

    # 1. fused_rmsnorm_gated_mxfp8_quant (KDA K=1536, H=12, D=128)
    print("=== P0-3b: fused_rmsnorm_gated_mxfp8_quant (K=1536, H=12, D=128, swizzled=True) ===")
    print(f"{'M':>7} {'Case':>10} | {'Unfused (us)':>12} {'Fused (us)':>11} {'Speedup':>8} {'Fused BW (TB/s)':>16}")
    print("-" * 74)
    for m in (48, 96, 192, 288, 768, 1536, 2304, 32768):
        h, d = 12, 128
        k = h * d
        pm, pg = mxfp8_swizzled_scale_shape(m, k)
        reps = 200 if m < 4096 else 30
        for case_name, strided in [("contig", False), ("strided_g", True)]:
            if strided and m not in (48, 288, 2304, 32768):
                continue
            x = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev)
            if strided:
                g_wide = torch.randn((m, h, 256), dtype=torch.bfloat16, device=dev)
                gate = g_wide[:, :, :d]
            else:
                gate = torch.randn((m, h, d), dtype=torch.bfloat16, device=dev)
            weight = torch.randn((d,), dtype=torch.bfloat16, device=dev)
            tmp_bf16 = torch.empty((m, h, d), dtype=torch.bfloat16, device=dev)
            out_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
            out_s = torch.empty((pm, pg), dtype=torch.uint8, device=dev)

            def unfused_fn():
                ops.fused_rmsnorm_gated(x, gate, weight, out=tmp_bf16)
                ops.mxfp8_quant(tmp_bf16.view(m, k), swizzled=True, out_q=out_q, out_scale=out_s)

            def fused_fn():
                fused_rmsnorm_gated_mxfp8_quant(
                    x, gate, weight, swizzled=True, out_q=out_q, out_scale=out_s
                )

            t_unf = _bench_graph_us(unfused_fn, reps=reps)
            t_fus = _bench_graph_us(fused_fn, reps=reps)
            nbytes = m * k * 5 + pm * pg
            bw_tbs = (nbytes / (t_fus * 1e-6)) / 1e12
            print(f"{m:7d} {case_name:>10} | {t_unf:12.2f} {t_fus:11.2f} {t_unf / t_fus:7.2f}x {bw_tbs:15.2f}")

    print()
    # 2. mla_output_gate_mxfp8_quant (DSA K=12288)
    print("=== P1-4: mla_output_gate_mxfp8_quant (K=12288, swizzled=True) ===")
    print(f"{'M':>7} {'Phase':>10} | {'Unfused (us)':>12} {'Fused (us)':>11} {'Speedup':>8} {'Fused BW (TB/s)':>16}")
    print("-" * 74)
    for m, phase in [(6, "decode"), (48, "decode"), (96, "decode"), (192, "decode"), (288, "decode"), (212, "prefill"), (4096, "prefill")]:
        k = 12288
        pm, pg = mxfp8_swizzled_scale_shape(m, k)
        reps = 200 if m < 1000 else 30
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        gate = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        tmp_bf16 = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
        out_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
        out_s = torch.empty((pm, pg), dtype=torch.uint8, device=dev)

        def unfused_fn():
            ops.mla_output_gate(x, gate, out=tmp_bf16)
            ops.mxfp8_quant(tmp_bf16, swizzled=True, out_q=out_q, out_scale=out_s)

        def fused_fn():
            mla_output_gate_mxfp8_quant(x, gate, swizzled=True, out_q=out_q, out_scale=out_s)

        t_unf = _bench_graph_us(unfused_fn, reps=reps)
        t_fus = _bench_graph_us(fused_fn, reps=reps)
        nbytes = m * k * 5 + pm * pg
        bw_tbs = (nbytes / (t_fus * 1e-6)) / 1e12
        print(f"{m:7d} {phase:>10} | {t_unf:12.2f} {t_fus:11.2f} {t_unf / t_fus:7.2f}x {bw_tbs:15.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run B300 benchmarks vs unfused")
    args = parser.parse_args()
    if args.bench:
        run_benchmarks()
    else:
        sys.exit(pytest.main(["-v", __file__]))
