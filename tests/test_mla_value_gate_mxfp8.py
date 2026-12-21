"""Comprehensive GPU tests & cold-L2 B300 benchmark for `mla_value_gate(..., out_mxfp8=True)`.

Covers Blackwell SM100/SM103 fused `latent @ W_UV` + optional `sigmoid(gate)` + OCP MXFP8
(`group_size=32`, E4M3FN + UE8M0 RCEIL `SWIZZLE_32_4_4` / linear) direct epilogue across all
execution paths:
  - `tc_128t` (`128_T x 128_V` & `128_T x 64_V`) Prefill / Large-T
  - `tc_64v` (`64_V x {16, 32, 64}_T`) Decode / Medium-T
  - Split-K (`tc_64v<kSplitK=true>` + `mla_value_gate_splitk_reduce_mxfp8_kernel`)
  - Generic unaligned / non-div-8 K fallback (`mla_value_gate_generic_mxfp8_kernel`)

Run unit tests:
    pytest -v tests/test_mla_value_gate_mxfp8.py

Run cold-L2 B300 benchmark vs unfused `mla_value_gate(BF16) + mla_output_gate_mxfp8_quant`:
    python tests/test_mla_value_gate_mxfp8.py --bench
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import pytest
import torch

import laoyao_ops as ops
from laoyao_ops.api._gated_mxfp8 import mla_output_gate_mxfp8_quant
from laoyao_ops.api._mla_helpers import mla_value_gate
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape
from laoyao_ops.kernels.ref import mla_value_gate_ref
from laoyao_ops.kernels.ref.basic import _mxfp8_quant_f32_2d_ref, mxfp8_quant_ref


def _mla_value_gate_f32_ref(
    latent_out: torch.Tensor,
    w_uv: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
    *,
    w_uv_transposed: bool = False,
) -> torch.Tensor:
    """Exact FP32 reference for `latent @ W_UV` * optional `sigmoid(gate)` returning `[T, H*V]`."""
    t, h, _ = latent_out.shape
    v = w_uv.shape[1] if w_uv_transposed else w_uv.shape[2]
    if t == 0:
        return torch.empty((0, h * v), dtype=torch.float32, device=latent_out.device)
    lat_h = latent_out.transpose(0, 1).float()  # [H, T, K]
    w_h = w_uv.transpose(1, 2).float() if w_uv_transposed else w_uv.float()  # [H, K, V]
    out_f32 = torch.bmm(lat_h, w_h).transpose(0, 1).contiguous()  # [T, H, V]
    if gate is not None:
        g_3d = gate.float().view(t, h, v) if gate.ndim == 2 else gate.float()
        out_f32 = out_f32 * torch.sigmoid(g_3d)
    return out_f32.reshape(t, h * v)


def _dequant_mxfp8(q: torch.Tensor, sf: torch.Tensor, *, swizzled: bool) -> torch.Tensor:
    """Dequantize MXFP8 `(q [T, K], sf)` to FP32 `[T, K]`."""
    t, k = q.shape
    g = k // 32
    if t == 0:
        return torch.empty((0, k), dtype=torch.float32, device=q.device)
    sf_u8 = sf.view(torch.uint8)
    if swizzled:
        pt, pg = mxfp8_swizzled_scale_shape(t, k)
        n_col_blocks = pg // 4
        r = torch.arange(t, device=q.device, dtype=torch.int64)[:, None]
        c = torch.arange(g, device=q.device, dtype=torch.int64)[None, :]
        off = (
            ((r // 128) * n_col_blocks + (c // 4)) * 512
            + (r % 32) * 16
            + ((r % 128) // 32) * 4
            + (c % 4)
        )
        s_lin = sf_u8.view(-1)[off]
    else:
        s_lin = sf_u8.reshape(t, g)
    s_i32 = s_lin.to(torch.int32)
    s_bits = torch.where(s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23)
    s_f32 = s_bits.view(torch.float32)
    return (q.float().view(t, g, 32) * s_f32.unsqueeze(-1)).reshape(t, k)


def _assert_swizzled_padding_zero(sf: torch.Tensor, t: int, k: int, label: str) -> None:
    pt, pg = mxfp8_swizzled_scale_shape(t, k)
    sf_u8 = sf.view(torch.uint8)
    assert sf_u8.numel() == pt * pg, f"{label}: expected {pt * pg} scale bytes, got {sf_u8.numel()}"
    if t == 0:
        return
    g = k // 32
    n_col_blocks = pg // 4
    valid = torch.zeros((pt * pg,), dtype=torch.bool, device=sf.device)
    r = torch.arange(t, device=sf.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=sf.device, dtype=torch.int64)[None, :]
    off = (
        ((r // 128) * n_col_blocks + (c // 4)) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (c % 4)
    )
    valid[off] = True
    pad_vals = sf_u8.view(-1)[~valid]
    assert (pad_vals == 0).all(), f"{label}: found {(pad_vals != 0).sum().item()} non-zero pad bytes"


def _assert_mxfp8_close(
    got_q: torch.Tensor,
    got_sf: torch.Tensor,
    ref_f32: torch.Tensor,
    *,
    swizzled: bool,
    label: str,
    max_rel_l2: float = 0.08,
    min_cos: float = 0.997,
) -> None:
    t, k = ref_f32.shape
    assert got_q.dtype == torch.float8_e4m3fn and got_q.shape == (t, k)
    if t == 0:
        return
    ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=swizzled)
    dq_got = _dequant_mxfp8(got_q, got_sf, swizzled=swizzled)
    dq_ref = _dequant_mxfp8(ref_q, ref_sf, swizzled=swizzled)

    # Compare dequantized output against exact FP32 reference AND quantized reference.
    ref_norm = ref_f32.norm().item()
    if ref_norm < 1e-6:
        assert dq_got.abs().max().item() < 1e-5, f"{label}: non-zero output for zero ref"
        return

    rel_l2_fp32 = (dq_got - ref_f32).norm().item() / ref_norm
    cos_fp32 = torch.nn.functional.cosine_similarity(
        dq_got.flatten().unsqueeze(0), ref_f32.flatten().unsqueeze(0)
    ).item()
    rel_l2_qref = (dq_got - dq_ref).norm().item() / max(dq_ref.norm().item(), 1e-12)
    cos_qref = torch.nn.functional.cosine_similarity(
        dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)
    ).item()
    assert rel_l2_fp32 < max_rel_l2 and cos_fp32 > min_cos, (
        f"{label} vs FP32: rel_l2={rel_l2_fp32:.5f}, cos={cos_fp32:.6f}"
    )
    assert rel_l2_qref < 0.04 and cos_qref > 0.999, (
        f"{label} vs MXFP8-ref: rel_l2={rel_l2_qref:.5f}, cos={cos_qref:.6f}"
    )


# ---------------------------------------------------------------------------
# 1. Zero-cutlass check
# ---------------------------------------------------------------------------


def test_zero_cutlass_runtime_import() -> None:
    assert "cutlass" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Core Shape, Layout, Gate, and Swizzle Sweep
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("swizzled", [True, False])
def test_mla_value_gate_mxfp8_shapes_and_layouts(swizzled: bool) -> None:
    torch.manual_seed(4100)
    dev = torch.device("cuda")

    # Covers ALL execution paths:
    # - T=0 empty
    # - tc_64v<16/32/64> (T=1,6,17,48 with H=64,96)
    # - tc_128t<64> (T=96 with H=96) and tc_128t<128> (T=128,192,288,513,4096 with H=64,96)
    # - Split-K (H=1,12 with T=1,6,17,48)
    # - All V % 32 == 0 (32, 64, 96, 128, 160) & pad_g in {0, 1, 2, 3}
    cases = [
        # (T, H, K, V)
        (0, 96, 512, 128),
        (1, 96, 512, 128),
        (6, 96, 512, 128),
        (17, 96, 512, 128),
        (48, 96, 512, 128),
        (96, 96, 512, 128),
        (128, 96, 512, 128),
        (192, 96, 512, 128),
        (288, 96, 512, 128),
        (513, 64, 512, 128),
        (4096, 96, 512, 128),
        # Split-K & non-128 V & non-mult-4 G = H*(V/32)
        (1, 1, 128, 32),      # G=1 (pad_g=3)
        (6, 12, 512, 128),    # Split-K H=12
        (17, 1, 512, 32),     # Split-K G=1 (pad_g=3)
        (17, 1, 128, 64),     # Split-K G=2 (pad_g=2)
        (17, 3, 128, 32),     # Split-K G=3 (pad_g=1)
        (48, 12, 128, 64),    # G=24
        (96, 64, 128, 64),    # tc_128t<64> V=64
        (192, 65, 128, 32),   # tc_128t<64> V=32, G=65 (pad_g=3)
        (192, 65, 128, 64),   # tc_128t<64> V=64, G=130 (pad_g=2)
        (192, 65, 128, 96),   # tc_128t<128> V=96 partial tile, G=195 (pad_g=1)
        (129, 33, 128, 160),  # tc_128t<128> V=160 multi-tile, G=165 (pad_g=3)
        # Pipeline stage boundary tests (num_tiles = 1, 3, 4 for kStages = 2 & 3)
        (96, 96, 64, 128),    # tc_128t<64, 3> num_tiles=1 (< kStages)
        (96, 96, 192, 128),   # tc_128t<64, 3> num_tiles=3 (== kStages)
        (192, 96, 64, 128),   # tc_128t<128, 2> num_tiles=1 (< kStages)
        (192, 96, 192, 128),  # tc_128t<128, 2> num_tiles=3 (> kStages)
    ]

    for t, h, k, v in cases:
        latent = torch.randn((t, h, k), dtype=torch.bfloat16, device=dev) * 0.4
        gate_3d = torch.randn((t, h, v), dtype=torch.bfloat16, device=dev) * 1.5
        gate_2d = gate_3d.reshape(t, h * v)
        w_vcontig = torch.randn((h, k, v), dtype=torch.bfloat16, device=dev) * 0.1
        w_kcontig = w_vcontig.transpose(1, 2).contiguous()  # [H, V, K]

        # Test all layout/gate combos on smaller cases; representative subset on T=4096.
        if t >= 4096:
            variants = [
                ("trans_k_gate3d", w_kcontig, True, gate_3d),
                ("trans_k_nogate", w_kcontig, True, None),
            ]
        else:
            variants = [
                ("vcontig_gate3d", w_vcontig, False, gate_3d),
                ("trans_k_gate2d", w_kcontig, True, gate_2d),
                ("trans_k_nogate", w_kcontig, True, None),
                ("trans_v_gate3d", w_vcontig.transpose(1, 2), True, gate_3d),
            ]

        for label, w_arg, is_trans, g_arg in variants:
            sf_buf = None
            if swizzled:
                pt, pg = mxfp8_swizzled_scale_shape(t, h * v)
                sf_buf = torch.full((pt, pg), 0xAB, dtype=torch.uint8, device=dev)

            got_q, got_sf = mla_value_gate(
                latent,
                w_arg,
                g_arg,
                w_uv_transposed=is_trans,
                out_mxfp8=True,
                swizzled=swizzled,
                out_sf=sf_buf,
            )
            if swizzled:
                assert sf_buf is not None and got_sf.data_ptr() == sf_buf.data_ptr()
                _assert_swizzled_padding_zero(got_sf, t, h * v, f"{label} ({t},{h},{k},{v})")

            ref_f32 = _mla_value_gate_f32_ref(latent, w_arg, g_arg, w_uv_transposed=is_trans)
            _assert_mxfp8_close(
                got_q,
                got_sf,
                ref_f32,
                swizzled=swizzled,
                label=f"{label} sw={swizzled} ({t},{h},{k},{v})",
            )


# ---------------------------------------------------------------------------
# 3. Strided Views, Preallocated Buffers, Generic Fallback, and Edge Cases
# ---------------------------------------------------------------------------


def test_strided_prealloc_generic_and_edges() -> None:
    torch.manual_seed(4200)
    dev = torch.device("cuda")

    # 1. Absorbed kv_b_proj K-contiguous view (w_uv_transposed=False) + transposed latent + unaligned gate
    #    Covers tc_64v (T=48), tc_128t<64> (T=96), and tc_128t<128> (T=192, gate_tma_ok=0 fallback!)
    for t in (48, 96, 192):
        h, k, v = 96, 128 if t > 48 else 512, 128
        latent_ht = torch.randn((h, t, k), dtype=torch.bfloat16, device=dev) * 0.4
        latent_s = latent_ht.transpose(0, 1)  # strided [T, H, K]
        kv_b_w = torch.randn((h * 256, k), dtype=torch.bfloat16, device=dev) * 0.1
        w_absorbed = kv_b_w.view(h, 256, k)[:, 128:, :].transpose(1, 2)  # K-contig [H, K, V]
        gate_wide = torch.randn((t, h, v + 32), dtype=torch.bfloat16, device=dev)
        gate_s = gate_wide[:, :, 1 : 1 + v]  # unaligned 3D gate!
        pt, pg = mxfp8_swizzled_scale_shape(t, h * v)
        out_q_pre = torch.empty((t, h * v), dtype=torch.float8_e4m3fn, device=dev)
        out_sf_1d_e8m0 = torch.full((pt * pg,), 0xAB, dtype=torch.uint8, device=dev).view(
            torch.float8_e8m0fnu
        )

        gq, gsf = mla_value_gate(
            latent_s,
            w_absorbed,
            gate_s,
            w_uv_transposed=False,
            out_mxfp8=True,
            swizzled=True,
            out_q=out_q_pre,
            out_sf=out_sf_1d_e8m0,
        )
        assert gq.data_ptr() == out_q_pre.data_ptr()
        assert gsf.data_ptr() == out_sf_1d_e8m0.data_ptr()
        assert gsf.dtype == torch.float8_e8m0fnu and gsf.shape == (pt * pg,)
        _assert_swizzled_padding_zero(gsf, t, h * v, f"absorbed+1d-e8m0 T={t}")
        ref = _mla_value_gate_f32_ref(latent_s, w_absorbed, gate_s, w_uv_transposed=False)
        _assert_mxfp8_close(gq, gsf, ref, swizzled=True, label=f"absorbed+unaligned-gate T={t}")

    # 2. Unaligned linear out_sf (byte offset +1) across tc_128t, tc_64v, and Split-K
    for tt, hh in ((6, 12), (48, 96), (192, 96)):
        lat = torch.randn((tt, hh, 128), dtype=torch.bfloat16, device=dev) * 0.4
        w = torch.randn((hh, 128, 128), dtype=torch.bfloat16, device=dev) * 0.1
        g = torch.randn((tt, hh, 128), dtype=torch.bfloat16, device=dev)
        g_tot = (hh * 128) // 32
        raw_sf = torch.empty((tt * g_tot + 3,), dtype=torch.uint8, device=dev)
        unaligned_sf = raw_sf[1 : 1 + tt * g_tot].view(tt, g_tot)
        oq, osf = mla_value_gate(
            lat, w, g, w_uv_transposed=True, out_mxfp8=True, swizzled=False, out_sf=unaligned_sf
        )
        assert osf.data_ptr() == unaligned_sf.data_ptr()
        _assert_mxfp8_close(
            oq, osf, _mla_value_gate_f32_ref(lat, w, g, w_uv_transposed=True),
            swizzled=False, label=f"unaligned_lin_sf T={tt} H={hh}",
        )

    # 3. Non-16B-aligned & non-div-8 K generic fallback (both swizzled=True/False, gate/None)
    generic_cases = [
        # (T, H, K, V, unalign_ptr)
        (5, 3, 100, 32, False),   # non-div-8 K, G=3 (pad_g=1)
        (17, 2, 77, 64, False),   # non-div-8 K, G=4
        (130, 1, 53, 32, False),  # T > 128 & T % 128 != 0, G=1 (pad_g=3)
        (9, 4, 128, 64, True),    # div-8 K but unaligned pointers -> forces generic!
    ]
    for tt, hh, kk, vv, unalign in generic_cases:
        if unalign:
            lat = torch.randn((tt, hh, kk + 2), dtype=torch.bfloat16, device=dev)[:, :, 1 : 1 + kk] * 0.4
            w = torch.randn((hh, vv, kk + 2), dtype=torch.bfloat16, device=dev)[:, :, 1 : 1 + kk] * 0.1
            is_trans = True
        else:
            lat = torch.randn((tt, hh, kk), dtype=torch.bfloat16, device=dev) * 0.4
            w = torch.randn((hh, kk, vv), dtype=torch.bfloat16, device=dev) * 0.1
            is_trans = False
        g = torch.randn((tt, hh, vv), dtype=torch.bfloat16, device=dev)
        for sw in (True, False):
            for g_arg in (g, None):
                sf_buf = None
                if sw:
                    pt, pg = mxfp8_swizzled_scale_shape(tt, hh * vv)
                    sf_buf = torch.full((pt, pg), 0xAB, dtype=torch.uint8, device=dev)
                oq, osf = mla_value_gate(
                    lat, w, g_arg, w_uv_transposed=is_trans,
                    out_mxfp8=True, swizzled=sw, out_sf=sf_buf,
                )
                if sw:
                    _assert_swizzled_padding_zero(osf, tt, hh * vv, f"generic ({tt},{hh},{kk},{vv})")
                _assert_mxfp8_close(
                    oq, osf, _mla_value_gate_f32_ref(lat, w, g_arg, w_uv_transposed=is_trans),
                    swizzled=sw, label=f"generic sw={sw} ({tt},{hh},{kk},{vv})",
                )

    # 4. Edge values: all-zero latent and extreme gates (-50, +50)
    lat_z = torch.zeros((4, 2, 128), dtype=torch.bfloat16, device=dev)
    w_z = torch.randn((2, 64, 128), dtype=torch.bfloat16, device=dev) * 0.1
    g_z = torch.randn((4, 2, 64), dtype=torch.bfloat16, device=dev)
    qz, sfz = mla_value_gate(lat_z, w_z, g_z, w_uv_transposed=True, out_mxfp8=True, swizzled=False)
    assert (sfz == 0).all() and (qz.view(torch.uint8) == 0).all()

    lat_e = torch.ones((4, 2, 128), dtype=torch.bfloat16, device=dev) * 0.2
    g_e = torch.zeros((4, 2, 64), dtype=torch.bfloat16, device=dev)
    g_e[0] = -50.0
    g_e[1] = 50.0
    qe, sfe = mla_value_gate(lat_e, w_z, g_e, w_uv_transposed=True, out_mxfp8=True, swizzled=False)
    assert (sfe[0] == 0).all() and (qe[0].float() == 0).all()
    _assert_mxfp8_close(
        qe, sfe, _mla_value_gate_f32_ref(lat_e, w_z, g_e, w_uv_transposed=True),
        swizzled=False, label="extreme_gates",
    )

    # 5. BF16 regression check (out_mxfp8=False unchanged)
    lat_r = torch.randn((19, 12, 512), dtype=torch.bfloat16, device=dev) * 0.4
    w_r = torch.randn((12, 128, 512), dtype=torch.bfloat16, device=dev) * 0.1
    g_r = torch.randn((19, 12, 128), dtype=torch.bfloat16, device=dev)
    got_bf16 = mla_value_gate(lat_r, w_r, g_r, w_uv_transposed=True)
    exp_bf16 = mla_value_gate_ref(lat_r, w_r, g_r, w_uv_transposed=True)
    assert got_bf16.dtype == torch.bfloat16 and got_bf16.shape == (19, 12, 128)
    rel_l2 = (got_bf16.float() - exp_bf16.float()).norm().item() / exp_bf16.float().norm().item()
    assert rel_l2 < 1e-2, f"BF16 regression rel_l2={rel_l2}"


# ---------------------------------------------------------------------------
# 4. End-to-End `torch._scaled_mm` MXFP8 o_proj GEMM Verification
# ---------------------------------------------------------------------------


def test_e2e_scaled_mm_o_proj() -> None:
    torch.manual_seed(4300)
    dev = torch.device("cuda")
    h, k_lat, v, n_out = 96, 512, 128, 512
    k_oproj = h * v  # 12288

    w_uv = torch.randn((h, v, k_lat), dtype=torch.bfloat16, device=dev) * (k_lat**-0.5)
    w_o_bf16 = torch.randn((n_out, k_oproj), dtype=torch.bfloat16, device=dev) * (k_oproj**-0.5)
    w_o_q, w_o_sf = mxfp8_quant_ref(w_o_bf16, swizzled=True)

    for t in (6, 48, 96, 128, 192, 288):
        latent = torch.randn((t, h, k_lat), dtype=torch.bfloat16, device=dev)
        gate = torch.randn((t, h, v), dtype=torch.bfloat16, device=dev)

        # Fused single-kernel path
        a_q, a_sf = mla_value_gate(
            latent, w_uv, gate, w_uv_transposed=True, out_mxfp8=True, swizzled=True
        )
        out_fused = torch._scaled_mm(
            a_q,
            w_o_q.t(),
            scale_a=a_sf.view(torch.float8_e8m0fnu),
            scale_b=w_o_sf.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # Unfused baseline: mla_value_gate(BF16, gate=None) + mla_output_gate_mxfp8_quant
        mid_bf16 = mla_value_gate(latent, w_uv, None, w_uv_transposed=True)
        unf_q, unf_sf = mla_output_gate_mxfp8_quant(mid_bf16, gate, swizzled=True)
        out_unfused = torch._scaled_mm(
            unf_q,
            w_o_q.t(),
            scale_a=unf_sf.view(torch.float8_e8m0fnu),
            scale_b=w_o_sf.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # Exact FP32 reference
        ref_fp32 = _mla_value_gate_f32_ref(latent, w_uv, gate, w_uv_transposed=True) @ w_o_bf16.float().t()

        cos_unf = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), out_unfused.float().flatten().unsqueeze(0)
        ).item()
        cos_fp32 = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), ref_fp32.flatten().unsqueeze(0)
        ).item()
        assert cos_unf > 0.999, f"o_proj _scaled_mm T={t}: cos vs unfused={cos_unf:.6f}"
        assert cos_fp32 > 0.995, f"o_proj _scaled_mm T={t}: cos vs fp32={cos_fp32:.6f}"


# ---------------------------------------------------------------------------
# 5. CUDA Graph Capture & Mutated Replay
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(4400)
    dev = torch.device("cuda")

    # Capture 3 paths together: tc_64v (Decode T=6, H=96), Split-K (T=6, H=12), tc_128t (T=192, H=96)
    configs = [
        ("decode_tc64v", 6, 96, 512, 128, True),
        ("splitk", 6, 12, 512, 128, True),
        ("prefill_tc128t", 192, 96, 512, 128, False),
    ]
    state = []
    for name, t, h, k, v, use_gate in configs:
        pt, pg = mxfp8_swizzled_scale_shape(t, h * v)
        lat = torch.randn((t, h, k), dtype=torch.bfloat16, device=dev) * 0.4
        w = torch.randn((h, v, k), dtype=torch.bfloat16, device=dev) * 0.1
        g = torch.randn((t, h, v), dtype=torch.bfloat16, device=dev) if use_gate else None
        oq = torch.empty((t, h * v), dtype=torch.float8_e4m3fn, device=dev)
        osf = torch.empty((pt, pg), dtype=torch.uint8, device=dev)
        state.append((name, t, h, k, v, lat, w, g, oq, osf))

    # Warmup
    for _, _, _, _, _, lat, w, g, oq, osf in state:
        mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=True, swizzled=True, out_q=oq, out_sf=osf)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _, _, _, _, _, lat, w, g, oq, osf in state:
            mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=True, swizzled=True, out_q=oq, out_sf=osf)
    torch.cuda.synchronize()

    for step in range(3):
        for _, _, _, _, _, lat, _, g, _, osf in state:
            lat.copy_(torch.randn_like(lat) * 0.4)
            if g is not None:
                g.copy_(torch.randn_like(g) * 1.5)
            osf.fill_(0xAB)
        graph.replay()
        torch.cuda.synchronize()

        for name, t, h, _, v, lat, w, g, oq, osf in state:
            _assert_swizzled_padding_zero(osf, t, h * v, f"graph {name} step={step}")
            ref = _mla_value_gate_f32_ref(lat, w, g, w_uv_transposed=True)
            _assert_mxfp8_close(oq, osf, ref, swizzled=True, label=f"graph {name} step={step}")


# ---------------------------------------------------------------------------
# 6. Fail-Fast Contract Checks
# ---------------------------------------------------------------------------


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    t, h, k, v = 16, 4, 128, 128
    lat = torch.randn((t, h, k), dtype=torch.bfloat16, device=dev)
    w = torch.randn((h, v, k), dtype=torch.bfloat16, device=dev)
    g = torch.randn((t, h, v), dtype=torch.bfloat16, device=dev)
    pt, pg = mxfp8_swizzled_scale_shape(t, h * v)
    oq = torch.empty((t, h * v), dtype=torch.float8_e4m3fn, device=dev)
    osf = torch.empty((pt, pg), dtype=torch.uint8, device=dev)
    obf = torch.empty((t, h, v), dtype=torch.bfloat16, device=dev)

    with pytest.raises(ValueError, match="out_mxfp8"):
        mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out_q and out_sf"):
        mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=False, out_q=oq)
    with pytest.raises(ValueError, match="out_q and out_sf"):
        mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=False, out_sf=osf)
    with pytest.raises(ValueError, match="out cannot be specified"):
        mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=True, out=obf)
    with pytest.raises(ValueError, match="swizzled"):
        mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=True, swizzled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="divisible by 32"):
        w48 = torch.randn((h, 48, k), dtype=torch.bfloat16, device=dev)
        mla_value_gate(lat, w48, w_uv_transposed=True, out_mxfp8=True)
    with pytest.raises(ValueError, match="16-byte aligned"):
        oq_bad = torch.empty((t * h * v + 1,), dtype=torch.float8_e4m3fn, device=dev)[1:].view(t, h * v)
        mla_value_gate(lat, w, w_uv_transposed=True, out_mxfp8=True, out_q=oq_bad)
    with pytest.raises(ValueError, match="16-byte aligned"):
        osf_bad = torch.empty((pt * pg + 1,), dtype=torch.uint8, device=dev)[1:].view(pt, pg)
        mla_value_gate(lat, w, w_uv_transposed=True, out_mxfp8=True, swizzled=True, out_sf=osf_bad)


def test_prime_shapes_and_aux_stream_contention() -> None:
    """Prime/non-divisible shapes + high-priority aux_stream (priority=-1) SM-contention hang stress."""
    torch.manual_seed(4500)
    dev = torch.device("cuda")

    prime_cases = [
        (3, 7, 128, 32),
        (7, 13, 192, 64),
        (17, 31, 512, 96),
        (63, 37, 64, 128),
        (65, 13, 128, 128),
        (127, 7, 256, 64),
        (131, 31, 512, 128),
        (257, 19, 128, 96),
        (13, 3, 37, 32),  # prime K generic fallback
    ]
    for t, h, k, v in prime_cases:
        lat = torch.randn((t, h, k), dtype=torch.bfloat16, device=dev) * 0.4
        w = torch.randn((h, v, k), dtype=torch.bfloat16, device=dev) * 0.1
        g = torch.randn((t, h, v), dtype=torch.bfloat16, device=dev)
        oq, osf = mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=True, swizzled=True)
        _assert_swizzled_padding_zero(osf, t, h * v, f"prime_mxfp8 ({t},{h},{k},{v})")
        _assert_mxfp8_close(
            oq, osf, _mla_value_gate_f32_ref(lat, w, g, w_uv_transposed=True),
            swizzled=True, label=f"prime_mxfp8 ({t},{h},{k},{v})",
        )
        ob = mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=False)
        eb = mla_value_gate_ref(lat, w, g, w_uv_transposed=True)
        rel_b = (ob.float() - eb.float()).norm().item() / max(eb.float().norm().item(), 1e-12)
        assert rel_b < 1e-2, f"prime_bf16 ({t},{h},{k},{v}): rel_l2={rel_b}"

    # High-priority aux_stream (priority=-1) concurrent SM-contention + back-to-back PDL TMEM stress
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    main_stream = torch.cuda.current_stream(dev)
    ma = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    mb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    work = [
        (torch.randn((6, 96, 512), dtype=torch.bfloat16, device=dev) * 0.4,
         torch.randn((96, 128, 512), dtype=torch.bfloat16, device=dev) * 0.1,
         torch.randn((6, 96, 128), dtype=torch.bfloat16, device=dev)),
        (torch.randn((6, 12, 512), dtype=torch.bfloat16, device=dev) * 0.4,
         torch.randn((12, 128, 512), dtype=torch.bfloat16, device=dev) * 0.1,
         torch.randn((6, 12, 128), dtype=torch.bfloat16, device=dev)),
        (torch.randn((192, 96, 512), dtype=torch.bfloat16, device=dev) * 0.4,
         torch.randn((96, 128, 512), dtype=torch.bfloat16, device=dev) * 0.1,
         torch.randn((192, 96, 128), dtype=torch.bfloat16, device=dev)),
    ]
    for _ in range(15):
        with torch.cuda.stream(aux_stream):
            _ = torch.mm(ma, mb)
            _ = torch.mm(ma, mb)
        with torch.cuda.stream(main_stream):
            for lat, w, g in work:
                mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=True, swizzled=True)
                mla_value_gate(lat, w, g, w_uv_transposed=True, out_mxfp8=False)
    torch.cuda.synchronize(dev)


# ---------------------------------------------------------------------------
# 7. Cold-L2 B300 Microbenchmark (`--bench`)
# ---------------------------------------------------------------------------


def _bench_cold_l2_us(fn, l2_flush: torch.Tensor, *, warmup: int = 10, iters: int = 100) -> float:
    """Measure cold-L2 GPU kernel latency using CUDA-Graph replay + interquartile trimmed mean."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    for _ in range(5):
        l2_flush.zero_()
        graph.replay()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_flush.zero_()
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()

    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    lo = iters // 4
    hi = iters - lo
    return sum(times_us[lo:hi]) / (hi - lo)


def run_benchmarks() -> None:
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print("Timing: Cold-L2 trimmed-mean GPU latency (256 MiB L2 flush before each CUDA-Graph replay).")
    print("Baseline: mla_value_gate(BF16, gate=None) + mla_output_gate_mxfp8_quant(swizzled=True)")
    print("Fused:    mla_value_gate(..., out_mxfp8=True, swizzled=True)")
    print()

    # 256 MiB flush buffer (> 2x B300 126 MiB L2 cache)
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)

    h, k, v = 96, 512, 128
    w_uv = torch.randn((h, v, k), dtype=torch.bfloat16, device=dev) * 0.05

    print(
        f"{'Phase':>8} {'T':>6} | {'Unfused 1L (us)':>15} {'Fused 1L (us)':>13} "
        f"{'Delta 1L (us)':>13} {'24L Save (ms)':>13} {'Speedup':>8}"
    )
    print("-" * 86)

    shapes = [
        ("Decode", 6),
        ("Decode", 48),
        ("Decode", 96),
        ("Decode", 192),
        ("Decode", 288),
        ("Prefill", 212),
        ("Prefill", 1024),
        ("Prefill", 4096),
        ("Prefill", 16384),
    ]
    for phase, t in shapes:
        pt, pg = mxfp8_swizzled_scale_shape(t, h * v)
        latent = torch.randn((t, h, k), dtype=torch.bfloat16, device=dev) * 0.4
        gate = torch.randn((t, h, v), dtype=torch.bfloat16, device=dev)
        tmp_bf16 = torch.empty((t, h, v), dtype=torch.bfloat16, device=dev)
        out_q = torch.empty((t, h * v), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = torch.empty((pt, pg), dtype=torch.uint8, device=dev)

        def unfused_fn():
            mla_value_gate(latent, w_uv, None, w_uv_transposed=True, out=tmp_bf16)
            mla_output_gate_mxfp8_quant(tmp_bf16, gate, swizzled=True, out_q=out_q, out_scale=out_sf)

        def fused_fn():
            mla_value_gate(
                latent,
                w_uv,
                gate,
                w_uv_transposed=True,
                out_mxfp8=True,
                swizzled=True,
                out_q=out_q,
                out_sf=out_sf,
            )

        iters = 100 if t <= 1024 else (40 if t <= 4096 else 20)
        t_unf = _bench_cold_l2_us(unfused_fn, l2_flush, iters=iters)
        t_fus = _bench_cold_l2_us(fused_fn, l2_flush, iters=iters)
        delta_us = t_unf - t_fus
        save_24l_ms = delta_us * 24.0 / 1000.0
        print(
            f"{phase:>8} {t:6d} | {t_unf:15.2f} {t_fus:13.2f} "
            f"{-delta_us:+13.2f} {-save_24l_ms:+13.3f} {t_unf / t_fus:7.2f}x"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run cold-L2 B300 benchmarks")
    args = parser.parse_args()
    if args.bench:
        run_benchmarks()
    else:
        sys.exit(pytest.main(["-v", __file__]))
