"""GPU verification suite for Phase 1 Quantization, Activation+FP8, and MoE Routing extensions.

Covers:
- P1-09: `fp8_static_quant` (BF16/FP32, 0D/1-elem tensor & float scales, strided/N-D, bit-exact)
- P1-10: `mxfp4_quant` (BF16/FP32, linear uint8 & `pack_scale_int32` UE8M0x4, bit-exact)
- P1-03: `situ_and_mul_mxfp8_quant` & `silu_and_mul_mxfp8_quant` (`group_size` 32/128,
         `scale_layout` in linear/swizzle_32_4_4/deepgemm_packed, `m_indices` O(1) padding skip)
- P1-04: `moe_topk_routing` with `is_padding` (`bool`/`uint8`/`int32`, K3 fast-path & general)
- Zero-`cutlass` runtime import, strict fail-fast validation, `M=0`, strided 2D, and CUDA Graph
  capture + mutated replays.
"""

from __future__ import annotations

import sys

import torch

from laoyao_ops import (
    deepgemm_packed_scale_shape,
    fp8_static_quant,
    moe_topk_routing,
    mxfp4_quant,
    mxfp8_swizzled_scale_shape,
    silu_and_mul_mxfp8_quant,
    situ_and_mul_mxfp8_quant,
)
from laoyao_ops.kernels.ref import (
    fp8_static_quant_ref,
    moe_topk_routing_ref,
    mxfp4_quant_ref,
    silu_and_mul_fp8_packed_ref,
    situ_and_mul_fp8_packed_ref,
    unswizzle_ue8m0_32_4_4_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _unpack_deepgemm_scales(packed: torch.Tensor, g: int) -> torch.Tensor:
    """Unpack DeepGEMM col-major `[M, packs]` int32 into `[M, g]` uint8."""
    m = packed.shape[0]
    if m == 0:
        return torch.empty((0, g), dtype=torch.uint8, device=packed.device)
    # Copy to contiguous before byte view (col-major has stride(1) != 1).
    u8 = packed.clone(memory_format=torch.contiguous_format).view(torch.uint8).view(m, -1)
    return u8[:, :g]


def _check_activation_fp8_close(
    got_q: torch.Tensor,
    got_s_lin: torch.Tensor,
    ref_q: torch.Tensor,
    ref_s_lin: torch.Tensor,
    group_size: int,
    label: str,
) -> None:
    m, d = got_q.shape
    if m == 0:
        return
    g = d // group_size
    scale_diff = (got_s_lin.to(torch.int16) - ref_s_lin.to(torch.int16)).abs().max().item()
    assert scale_diff <= 1, f"{label}: scale diff={scale_diff}"
    gs_f = torch.where(
        got_s_lin == 0,
        torch.full((m, g), 0x00400000, dtype=torch.int32, device=got_q.device),
        got_s_lin.to(torch.int32) << 23,
    ).view(torch.float32)
    rs_f = torch.where(
        ref_s_lin == 0,
        torch.full((m, g), 0x00400000, dtype=torch.int32, device=got_q.device),
        ref_s_lin.to(torch.int32) << 23,
    ).view(torch.float32)
    dq_got = got_q.float().view(m, g, group_size) * gs_f.unsqueeze(-1)
    dq_ref = ref_q.float().view(m, g, group_size) * rs_f.unsqueeze(-1)
    assert torch.allclose(dq_got, dq_ref, atol=1e-2, rtol=1.5e-1), (
        f"{label}: dequant mismatch max={(dq_got - dq_ref).abs().max().item()}"
    )


def test_fp8_static_quant() -> None:
    torch.manual_seed(900)
    dev = torch.device("cuda")

    for dtype in (torch.bfloat16, torch.float32):
        vec = 8 if dtype == torch.bfloat16 else 4
        shapes = [(0, 128), (1, vec), (7, vec * 3), (64, 3584), (256, 7168)]
        for m, k in shapes:
            x = torch.randn((m, k), dtype=dtype, device=dev) * 20.0
            for scale_val in (0.125, 1.0, 3.7):
                # 1. Python float scale
                got_f = fp8_static_quant(x, scale_val)
                ref_f = fp8_static_quant_ref(x, scale_val)
                assert got_f.dtype == torch.float8_e4m3fn and got_f.shape == (m, k)
                assert torch.equal(got_f.view(torch.uint8), ref_f.view(torch.uint8)), (
                    f"fp8_static float mismatch {dtype} ({m},{k}) s={scale_val}"
                )

                # 2. 0D & 1D (1,) CUDA FP32 tensor scale + preallocated out
                s0 = torch.tensor(scale_val, dtype=torch.float32, device=dev)
                s1 = torch.tensor([scale_val], dtype=torch.float32, device=dev)
                out_buf = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
                got_t0 = fp8_static_quant(x, s0, out=out_buf)
                assert got_t0.data_ptr() == out_buf.data_ptr()
                assert torch.equal(got_t0.view(torch.uint8), ref_f.view(torch.uint8)), (
                    f"fp8_static 0D tensor mismatch {dtype} ({m},{k})"
                )
                got_t1 = fp8_static_quant(x, s1)
                assert torch.equal(got_t1.view(torch.uint8), ref_f.view(torch.uint8)), (
                    f"fp8_static 1D tensor mismatch {dtype} ({m},{k})"
                )

        # 1D, 3D, strided 2D, and 1-row odd-stride slice
        x1 = torch.randn((64,), dtype=dtype, device=dev) * 10.0
        assert torch.equal(
            fp8_static_quant(x1, 0.5).view(torch.uint8),
            fp8_static_quant_ref(x1, 0.5).view(torch.uint8),
        )
        assert fp8_static_quant(torch.empty((0,), dtype=dtype, device=dev), 0.5).shape == (0,)

        x3 = torch.randn((2, 5, 128), dtype=dtype, device=dev)
        s_t = torch.tensor([[0.75]], dtype=torch.float32, device=dev)
        assert torch.equal(
            fp8_static_quant(x3, s_t).view(torch.uint8),
            fp8_static_quant_ref(x3, s_t).view(torch.uint8),
        )

        x_wide = torch.randn((13, 128), dtype=dtype, device=dev)
        x_slice = x_wide[:, : vec * 5]
        assert torch.equal(
            fp8_static_quant(x_slice, s_t).view(torch.uint8),
            fp8_static_quant_ref(x_slice, s_t).view(torch.uint8),
        )
        x_1row = torch.randn((4, 36), dtype=dtype, device=dev)[:1, : vec * 2]
        assert torch.equal(
            fp8_static_quant(x_1row, 0.5).view(torch.uint8),
            fp8_static_quant_ref(x_1row, 0.5).view(torch.uint8),
        )

        # Edge values: saturation, inf, NaN, tensor scale == 0.0
        edge = torch.zeros((4, 16), dtype=dtype, device=dev)
        edge[0, 0] = 1000.0
        edge[0, 1] = -1000.0
        edge[1, 0] = float("inf")
        edge[1, 1] = float("-inf")
        edge[2, 0] = float("nan")
        edge[2, 1] = 3.5
        s_pos = torch.tensor(0.5, dtype=torch.float32, device=dev)
        got_e = fp8_static_quant(edge, s_pos)
        ref_e = fp8_static_quant_ref(edge, s_pos)
        valid = ~torch.isnan(edge)
        assert torch.equal(got_e.view(torch.uint8)[valid], ref_e.view(torch.uint8)[valid])

        s_zero = torch.tensor(0.0, dtype=torch.float32, device=dev)
        zeros_in = torch.zeros((4, 16), dtype=dtype, device=dev)
        got_z = fp8_static_quant(zeros_in, s_zero)
        assert (got_z.view(torch.uint8) == 0).all()

    print("[PASS] test_fp8_static_quant (BF16/FP32, float & 0D/1D tensor scales, strided/N-D/edges, bit-exact)")


def test_mxfp4_quant() -> None:
    torch.manual_seed(910)
    dev = torch.device("cuda")

    for dtype in (torch.bfloat16, torch.float32):
        # 1. Linear uint8 scales (incl. G % 4 != 0 and prefill v256 trigger)
        for m, k in [(0, 128), (1, 32), (7, 96), (19, 160), (64, 3584), (256, 7168)]:
            x = torch.randn((m, k), dtype=dtype, device=dev) * 2.5
            if m > 0:
                x[0, :32] = 0.0  # all-zero group -> sf=1, q=0
            got_q, got_s = mxfp4_quant(x, pack_scale_int32=False)
            ref_q, ref_s = mxfp4_quant_ref(x, pack_scale_int32=False)
            assert got_q.dtype == torch.uint8 and got_s.dtype == torch.uint8
            assert got_q.shape == (m, k // 2) and got_s.shape == (m, k // 32)
            assert torch.equal(got_q, ref_q), f"mxfp4 q mismatch {dtype} ({m},{k})"
            assert torch.equal(got_s, ref_s), f"mxfp4 linear s mismatch {dtype} ({m},{k})"

        # 2. Packed int32 UE8M0x4 scales (K % 128 == 0) + cross-check with linear uint8
        for m, k in [(0, 128), (1, 128), (17, 256), (64, 3584), (256, 7168)]:
            x = torch.randn((m, k), dtype=dtype, device=dev) * 3.0
            if m > 0:
                x[0, :32] = 0.0
            got_qp, got_sp = mxfp4_quant(x, pack_scale_int32=True)
            ref_qp, ref_sp = mxfp4_quant_ref(x, pack_scale_int32=True)
            got_ql, got_sl = mxfp4_quant(x, pack_scale_int32=False)
            assert got_sp.dtype == torch.int32 and got_sp.shape == (m, k // 128)
            assert torch.equal(got_qp, ref_qp), f"mxfp4 packed q mismatch {dtype} ({m},{k})"
            assert torch.equal(got_sp, ref_sp), f"mxfp4 packed s mismatch {dtype} ({m},{k})"
            assert torch.equal(got_qp, got_ql)
            if m > 0:
                assert torch.equal(got_sp.view(torch.uint8).view(m, k // 32), got_sl)

        # 3. Strided 2D + 3D + preallocated outputs + E2M1 tie-to-even & edge values
        x_wide = torch.randn((11, 256), dtype=dtype, device=dev)
        x_slice = x_wide[:, :160]
        gq, gs = mxfp4_quant(x_slice)
        rq, rs = mxfp4_quant_ref(x_slice)
        assert torch.equal(gq, rq) and torch.equal(gs, rs)

        x3 = torch.randn((2, 5, 128), dtype=dtype, device=dev)
        q3_buf = torch.empty((2, 5, 64), dtype=torch.uint8, device=dev)
        s3_buf = torch.empty((2, 5, 1), dtype=torch.int32, device=dev)
        gq3, gs3 = mxfp4_quant(x3, out_q=q3_buf, out_scale=s3_buf, pack_scale_int32=True)
        rq3, rs3 = mxfp4_quant_ref(x3, pack_scale_int32=True)
        assert gq3.data_ptr() == q3_buf.data_ptr() and gs3.data_ptr() == s3_buf.data_ptr()
        assert torch.equal(gq3, rq3) and torch.equal(gs3, rs3)

        # Exact tie-to-even midpoints with scale=1 (amax=6.0 -> sf=127, inv_scale=1.0)
        edge = torch.zeros((4, 32), dtype=dtype, device=dev)
        midpoints = [6.0, -6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -2.5, -5.0, 0.0, -0.0]
        for idx, v in enumerate(midpoints):
            edge[0, idx] = v
        edge[1, :32] = 0.0  # amax=0 -> sf=1
        edge[2, 0] = 1e-37
        edge[3, 0] = float("inf")
        edge[3, 1] = float("-inf")
        edge[3, 2] = -3.0
        geq, ges = mxfp4_quant(edge)
        req, res = mxfp4_quant_ref(edge)
        assert torch.equal(ges, res), f"mxfp4 edge scale mismatch {dtype}: got={ges}, ref={res}"
        assert torch.equal(geq, req), f"mxfp4 edge q mismatch {dtype}"
        assert int(ges[1, 0].item()) == 1, f"expected sf=1 for all-zero MXFP4 block, got {ges[1, 0].item()}"

    print("[PASS] test_mxfp4_quant (BF16/FP32, linear & pack_scale_int32, strided/3D/edges, bit-exact)")


def test_activation_quant_extended() -> None:
    torch.manual_seed(920)
    dev = torch.device("cuda")

    # 1. Dense tests across group_size in (32, 128) and scale_layout in (linear, deepgemm_packed, swizzle_32_4_4)
    cases = [
        # (group_size, scale_layout, shapes)
        (32, "deepgemm_packed", [(0, 128), (1, 32), (7, 96), (19, 160), (64, 1536), (256, 3584)]),
        (128, "deepgemm_packed", [(0, 256), (1, 128), (7, 256), (13, 384), (64, 1536), (128, 3584)]),
        (128, "linear", [(0, 256), (1, 128), (7, 256), (64, 3072), (128, 4096)]),
        (32, "linear", [(7, 96), (64, 3072)]),
        (32, "swizzle_32_4_4", [(7, 96), (64, 3072)]),
    ]

    for gs, layout, shapes in cases:
        for m, d in shapes:
            gu = torch.randn((m, 2 * d), dtype=torch.bfloat16, device=dev) * 2.5
            if m > 0:
                gu[0, :gs] = 0.0
                gu[0, d : d + gs] = 0.0

            for label, fn, ref_fn in [
                (
                    f"situ_lb gs={gs} {layout}",
                    lambda x: situ_and_mul_mxfp8_quant(x, beta=4.0, linear_beta=25.0, group_size=gs, scale_layout=layout),
                    lambda x: situ_and_mul_fp8_packed_ref(x, beta=4.0, linear_beta=25.0, group_size=gs, scale_layout=layout),
                ),
                (
                    f"situ_nolb gs={gs} {layout}",
                    lambda x: situ_and_mul_mxfp8_quant(x, beta=4.0, linear_beta=None, group_size=gs, scale_layout=layout),
                    lambda x: situ_and_mul_fp8_packed_ref(x, beta=4.0, linear_beta=None, group_size=gs, scale_layout=layout),
                ),
                (
                    f"silu gs={gs} {layout}",
                    lambda x: silu_and_mul_mxfp8_quant(x, group_size=gs, scale_layout=layout),
                    lambda x: silu_and_mul_fp8_packed_ref(x, group_size=gs, scale_layout=layout),
                ),
            ]:
                got_q, got_s = fn(gu)
                ref_q, ref_s = ref_fn(gu)
                assert got_q.dtype == torch.float8_e4m3fn and got_q.shape == (m, d)
                assert got_s.dtype == ref_s.dtype and got_s.shape == ref_s.shape

                g = d // gs
                if layout == "deepgemm_packed":
                    aligned_m, packs = deepgemm_packed_scale_shape(m, d, group_size=gs)
                    assert got_s.shape == (m, packs) and (m == 0 or got_s.stride() == (1, aligned_m)), (
                        f"{label}: bad deepgemm scale shape/stride {got_s.shape}/{got_s.stride()}"
                    )
                    if m > 0 and (g % 4) != 0:
                        # Unused high bytes in last packed int32 must be strictly zero
                        s_bytes = (
                            got_s.clone(memory_format=torch.contiguous_format)
                            .view(torch.uint8)
                            .view(m, packs * 4)
                        )
                        assert (s_bytes[:, g:] == 0).all(), f"{label}: non-zero high bytes in last pack"
                    got_s_lin = _unpack_deepgemm_scales(got_s, g)
                    ref_s_lin = _unpack_deepgemm_scales(ref_s, g)
                elif layout == "swizzle_32_4_4":
                    got_s_lin = unswizzle_ue8m0_32_4_4_ref(got_s, m, g)
                    ref_s_lin = unswizzle_ue8m0_32_4_4_ref(ref_s, m, g)
                else:
                    got_s_lin, ref_s_lin = got_s, ref_s

                _check_activation_fp8_close(got_q, got_s_lin, ref_q, ref_s_lin, gs, f"{label} ({m},{d})")

    # 2. Strided 2D slice forcing v8 path for group_size=128 deepgemm_packed (stride(0) % 16 != 0)
    gu_wide = torch.randn((11, 776), dtype=torch.bfloat16, device=dev)  # stride=776 (div by 8, not 16)
    gu_strided = gu_wide[:, :768]  # D=384, gs=128 -> G=3, packs=1
    gq_st, gs_st = situ_and_mul_mxfp8_quant(gu_strided, group_size=128, scale_layout="deepgemm_packed")
    rq_st, rs_st = situ_and_mul_fp8_packed_ref(gu_strided, group_size=128, scale_layout="deepgemm_packed")
    _check_activation_fp8_close(
        gq_st, _unpack_deepgemm_scales(gs_st, 3), rq_st, _unpack_deepgemm_scales(rs_st, 3), 128, "strided g128"
    )

    # 3. `m_indices` O(1) padding-row skip across all layouts & group_sizes (pre-poisoned outputs!)
    m_tot = 128
    m_idx = torch.full((m_tot,), -1, dtype=torch.int32, device=dev)
    active_rows = torch.tensor([0, 1, 2, 15, 31, 32, 63, 64, 99, 127], dtype=torch.long, device=dev)
    m_idx[active_rows] = torch.arange(active_rows.numel(), dtype=torch.int32, device=dev)
    pad_mask = m_idx < 0

    for gs, layout in [
        (32, "deepgemm_packed"),
        (128, "deepgemm_packed"),
        (32, "linear"),
        (128, "linear"),
        (32, "swizzle_32_4_4"),
    ]:
        d = 384  # divisible by 32 & 128; G=12 for gs=32, G=3 (non-mult-4) for gs=128
        g = d // gs
        gu = torch.randn((m_tot, 2 * d), dtype=torch.bfloat16, device=dev) * 2.0
        gu[pad_mask] = float("nan")  # poison padding rows to prove kernel never reads them

        for op_name, fn, ref_fn in [
            ("situ", lambda x, oq, os: situ_and_mul_mxfp8_quant(x, beta=4.0, linear_beta=25.0, out_q=oq, out_scale=os, group_size=gs, scale_layout=layout, m_indices=m_idx),
             lambda x: situ_and_mul_fp8_packed_ref(x, beta=4.0, linear_beta=25.0, group_size=gs, scale_layout=layout)),
            ("silu", lambda x, oq, os: silu_and_mul_mxfp8_quant(x, out_q=oq, out_scale=os, group_size=gs, scale_layout=layout, m_indices=m_idx),
             lambda x: silu_and_mul_fp8_packed_ref(x, group_size=gs, scale_layout=layout)),
        ]:
            out_q_buf = torch.full((m_tot, d), 0x5A, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            if layout == "deepgemm_packed":
                am, pk = deepgemm_packed_scale_shape(m_tot, d, group_size=gs)
                out_s_buf = torch.full((pk, am), 0x5A5A5A5A, dtype=torch.int32, device=dev).T[:m_tot, :]
            elif layout == "swizzle_32_4_4":
                pm, pg = mxfp8_swizzled_scale_shape(m_tot, d)
                out_s_buf = torch.full((pm, pg), 0x5A, dtype=torch.uint8, device=dev)
            else:
                out_s_buf = torch.full((m_tot, g), 0x5A, dtype=torch.uint8, device=dev)

            got_q, got_s = fn(gu, out_q_buf, out_s_buf)
            # Padding rows must remain untouched (still poisoned)
            assert (got_q.view(torch.uint8)[pad_mask] == 0x5A).all(), f"{op_name} {layout} gs={gs}: pad q overwritten"
            if layout == "deepgemm_packed":
                assert (got_s[pad_mask] == 0x5A5A5A5A).all(), f"{op_name} {layout} gs={gs}: pad s overwritten"
            elif layout == "linear":
                assert (got_s[pad_mask] == 0x5A).all(), f"{op_name} {layout} gs={gs}: pad s overwritten"
            else:
                s_unsw = unswizzle_ue8m0_32_4_4_ref(got_s, m_tot, g)
                assert (s_unsw[pad_mask] == 0x5A).all(), f"{op_name} {layout} gs={gs}: pad s overwritten"

            # Active rows must match reference on active slice
            ref_qa, ref_sa = ref_fn(gu[active_rows])
            got_qa = got_q[active_rows]
            if layout == "deepgemm_packed":
                got_sa_lin = _unpack_deepgemm_scales(got_s[active_rows], g)
                ref_sa_lin = _unpack_deepgemm_scales(ref_sa, g)
            elif layout == "swizzle_32_4_4":
                got_sa_lin = unswizzle_ue8m0_32_4_4_ref(got_s, m_tot, g)[active_rows]
                ref_sa_lin = unswizzle_ue8m0_32_4_4_ref(ref_sa, active_rows.numel(), g)
            else:
                got_sa_lin = got_s[active_rows]
                ref_sa_lin = ref_sa

            _check_activation_fp8_close(got_qa, got_sa_lin, ref_qa, ref_sa_lin, gs, f"m_idx {op_name} {layout} gs={gs}")

    print("[PASS] test_activation_quant_extended (gs=32/128, linear/swizzle/deepgemm_packed, m_indices skip)")


def _assert_routing_det_match(
    ids: torch.Tensor,
    w: torch.Tensor,
    logits: torch.Tensor,
    top_k: int,
    *,
    bias: torch.Tensor | None = None,
    scoring_func: str = "sigmoid",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    mask_pad: torch.Tensor | None = None,
    label: str = "",
) -> None:
    """Verify routing matches exact deterministic `(score_for_choice, -expert_id)` order (safe on BF16 ties)."""
    t, e = logits.shape
    if t == 0:
        assert ids.shape == (0, top_k) and w.shape == (0, top_k)
        return
    x = logits.float()
    scores = torch.sigmoid(x) if scoring_func == "sigmoid" else torch.softmax(x, dim=-1)
    sfc = scores if bias is None else (scores + bias.float().unsqueeze(0))
    if num_expert_group > 1 and topk_group < num_expert_group:
        gs = e // num_expert_group
        grouped = sfc.view(t, num_expert_group, gs)
        g_scores = grouped.topk(2, dim=-1).values.sum(dim=-1) if gs >= 2 else grouped.squeeze(-1)
        g_idx = g_scores.sort(dim=-1, descending=True, stable=True).indices[:, :topk_group]
        g_mask = torch.zeros_like(g_scores, dtype=torch.bool).scatter_(1, g_idx, True)
        sfc = sfc.masked_fill(~g_mask.unsqueeze(-1).expand(t, num_expert_group, gs).reshape(t, e), float("-inf"))
    ids_ref = sfc.sort(dim=-1, descending=True, stable=True).indices[:, :top_k].to(torch.int32)
    w_ref = scores.gather(1, ids_ref.to(torch.long))
    if renormalize:
        w_ref = w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)
    if routed_scaling_factor != 1.0:
        w_ref = w_ref * float(routed_scaling_factor)
    if mask_pad is not None:
        w_ref = w_ref.masked_fill(mask_pad.unsqueeze(1), 0.0)
        ids_ref = ids_ref.masked_fill(mask_pad.unsqueeze(1), -1)
    assert torch.equal(ids, ids_ref), f"{label}: ids mismatch"
    assert torch.allclose(w, w_ref, atol=1e-6, rtol=1e-5), f"{label}: weights mismatch"


def test_moe_topk_routing_is_padding() -> None:
    torch.manual_seed(930)
    dev = torch.device("cuda")

    def _make_pad_tensor(mask_bool: torch.Tensor, pad_dtype: torch.dtype) -> torch.Tensor:
        if pad_dtype == torch.bool:
            return mask_bool
        if pad_dtype == torch.uint8:
            # Use non-1 non-zero values (e.g. 255) to verify != 0 semantics
            return torch.where(mask_bool, torch.full_like(mask_bool, 255, dtype=torch.uint8), torch.zeros_like(mask_bool, dtype=torch.uint8))
        # int32: use values > 255 and negative to verify full 32-bit != 0 check
        vals = torch.where(
            (torch.arange(mask_bool.numel(), device=mask_bool.device) % 2) == 0,
            torch.full((mask_bool.numel(),), 0x100, dtype=torch.int32, device=mask_bool.device),
            torch.full((mask_bool.numel(),), -1, dtype=torch.int32, device=mask_bool.device),
        )
        return torch.where(mask_bool, vals, torch.zeros_like(vals))

    # 1. K3 fast-path (E=896, K=16, sigmoid, fp32 bias) across all 3 is_padding dtypes & both logits dtypes
    bias_k3 = torch.randn((896,), dtype=torch.float32, device=dev) * 0.05
    for logits_dt in (torch.float32, torch.bfloat16):
        for pad_dt in (torch.bool, torch.uint8, torch.int32):
            for t in (0, 1, 17, 64):
                logits = torch.randn((t, 896), dtype=logits_dt, device=dev)
                mask_b = (torch.arange(t, device=dev) % 3) == 0
                is_pad = _make_pad_tensor(mask_b, pad_dt)

                # Pre-poison output buffers to confirm padding rows are explicitly written
                ow = torch.full((t, 16), 99.0, dtype=torch.float32, device=dev)
                oi = torch.full((t, 16), 77, dtype=torch.int32, device=dev)
                w, ids = moe_topk_routing(
                    logits,
                    16,
                    e_score_correction_bias=bias_k3,
                    scoring_func="sigmoid",
                    renormalize=True,
                    routed_scaling_factor=2.446,
                    is_padding=is_pad,
                    out_weights=ow,
                    out_ids=oi,
                )
                w_ref, ids_ref = moe_topk_routing_ref(
                    logits,
                    16,
                    e_score_correction_bias=bias_k3,
                    scoring_func="sigmoid",
                    renormalize=True,
                    routed_scaling_factor=2.446,
                )
                if t > 0:
                    w_ref = w_ref.masked_fill(mask_b.unsqueeze(1), 0.0)
                    ids_ref = ids_ref.masked_fill(mask_b.unsqueeze(1), -1)
                assert torch.equal(ids, ids_ref), f"k3 pad ids mismatch dt={logits_dt} pad={pad_dt} T={t}"
                assert torch.allclose(w, w_ref, atol=1e-6, rtol=1e-5), f"k3 pad w mismatch"

    # 2. General path (grouped + softmax + bias None/fp32/bf16 + large-E streaming E=5120)
    for scoring in ("sigmoid", "softmax"):
        for bias_dt in (None, torch.float32, torch.bfloat16):
            for pad_dt in (torch.bool, torch.uint8, torch.int32):
                t = 29
                logits = torch.randn((t, 256), dtype=torch.bfloat16, device=dev)
                bias = None if bias_dt is None else torch.randn((256,), dtype=bias_dt, device=dev) * 0.05
                mask_b = (torch.arange(t, device=dev) % 2) == 1
                is_pad = _make_pad_tensor(mask_b, pad_dt)
                w, ids = moe_topk_routing(
                    logits,
                    8,
                    e_score_correction_bias=bias,
                    scoring_func=scoring,
                    renormalize=True,
                    routed_scaling_factor=2.5,
                    num_expert_group=8,
                    topk_group=4,
                    is_padding=is_pad,
                )
                _assert_routing_det_match(
                    ids, w, logits, 8,
                    bias=bias, scoring_func=scoring, renormalize=True,
                    routed_scaling_factor=2.5, num_expert_group=8, topk_group=4,
                    mask_pad=mask_b, label=f"gen pad {scoring} {bias_dt} {pad_dt}",
                )

    # 3. Ungrouped warp-per-token streaming Top-K (E=384 K=8 across dec/pre T, edge E/K, ties & monotonic)
    for logits_dt in (torch.float32, torch.bfloat16):
        for scoring in ("sigmoid", "softmax"):
            for bias_dt in (None, torch.float32, torch.bfloat16):
                bias = None if bias_dt is None else torch.randn((384,), dtype=bias_dt, device=dev) * 0.05
                for t in (1, 16, 605):
                    logits = torch.randn((t, 384), dtype=logits_dt, device=dev)
                    mask_b = (torch.arange(t, device=dev) % 5) == 0
                    for use_pad in (False, True):
                        w, ids = moe_topk_routing(
                            logits,
                            8,
                            e_score_correction_bias=bias,
                            scoring_func=scoring,
                            renormalize=True,
                            routed_scaling_factor=2.5,
                            is_padding=mask_b if use_pad else None,
                        )
                        _assert_routing_det_match(
                            ids, w, logits, 8,
                            bias=bias, scoring_func=scoring, renormalize=True,
                            routed_scaling_factor=2.5,
                            mask_pad=mask_b if use_pad else None,
                            label=f"warp E=384 {logits_dt} {scoring} {bias_dt} T={t} pad={use_pad}",
                        )

    # Edge cases for pruned Top-K: E < 32, L == 0 (E=20, K=17), K=1, K=32, E=768 (m8), all-ties, monotonic
    for e_dim, k_dim, mode in [
        (17, 5, "rand"),
        (20, 17, "rand"),
        (384, 1, "rand"),
        (384, 32, "rand"),
        (384, 8, "zero"),
        (384, 8, "inc"),
        (768, 16, "rand"),
        (768, 16, "zero"),
    ]:
        if mode == "zero":
            el = torch.zeros((8, e_dim), dtype=torch.float32, device=dev)
        elif mode == "inc":
            el = torch.arange(e_dim, dtype=torch.float32, device=dev).unsqueeze(0).expand(8, e_dim).contiguous() * 0.01
        else:
            el = torch.randn((8, e_dim), dtype=torch.float32, device=dev)
        w, ids = moe_topk_routing(el, k_dim, scoring_func="sigmoid", renormalize=True)
        _assert_routing_det_match(
            ids, w, el, k_dim, scoring_func="sigmoid", renormalize=True,
            label=f"warp edge E={e_dim} K={k_dim} mode={mode}",
        )

    # Large-E streaming path with all-padding and mixed padding
    big_logits = torch.randn((5, 5120), dtype=torch.float32, device=dev)
    mask_big = torch.tensor([True, False, True, True, False], dtype=torch.bool, device=dev)
    w_big, ids_big = moe_topk_routing(
        big_logits, 16, num_expert_group=16, topk_group=4, is_padding=mask_big
    )
    w_big_ref, ids_big_ref = moe_topk_routing_ref(
        big_logits, 16, num_expert_group=16, topk_group=4
    )
    w_big_ref = w_big_ref.masked_fill(mask_big.unsqueeze(1), 0.0)
    ids_big_ref = ids_big_ref.masked_fill(mask_big.unsqueeze(1), -1)
    assert torch.equal(ids_big, ids_big_ref)
    assert torch.allclose(w_big, w_big_ref, atol=1e-6, rtol=1e-5)

    print("[PASS] test_moe_topk_routing_is_padding (K3 & general, bool/uint8/int32, grouped/softmax/large-E)")


def test_fail_fast_and_cuda_graph() -> None:
    dev = torch.device("cuda")
    x = torch.randn((16, 256), dtype=torch.bfloat16, device=dev)
    gu = torch.randn((16, 512), dtype=torch.bfloat16, device=dev)
    s_ok = torch.tensor(0.5, dtype=torch.float32, device=dev)

    # Fail-fast: fp8_static_quant
    _assert_raises(ValueError, lambda: fp8_static_quant(x.half(), 0.5), "static fp16")
    _assert_raises(ValueError, lambda: fp8_static_quant(x, 0.0), "static float scale=0")
    _assert_raises(ValueError, lambda: fp8_static_quant(x, -1.0), "static float scale<0")
    _assert_raises(ValueError, lambda: fp8_static_quant(x, True), "static bool scale")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: fp8_static_quant(x, torch.ones(2, device=dev)), "static 2-elem scale")
    _assert_raises(ValueError, lambda: fp8_static_quant(x, torch.tensor(0.5)), "static cpu scale")
    _assert_raises(ValueError, lambda: fp8_static_quant(x[:, :12], 0.5), "static bf16 K%8!=0")

    # Fail-fast: mxfp4_quant
    _assert_raises(ValueError, lambda: mxfp4_quant(x.half()), "mxfp4 fp16")
    _assert_raises(ValueError, lambda: mxfp4_quant(x[:, :48]), "mxfp4 K%32!=0")
    _assert_raises(ValueError, lambda: mxfp4_quant(x[:, :96], pack_scale_int32=True), "mxfp4 int32 K%128!=0")
    _assert_raises(ValueError, lambda: mxfp4_quant(x, pack_scale_int32=1), "mxfp4 non-bool pack")  # type: ignore[arg-type]

    # Fail-fast: activation_quant extensions
    _assert_raises(ValueError, lambda: situ_and_mul_mxfp8_quant(gu, group_size=64), "act bad group_size")
    _assert_raises(ValueError, lambda: situ_and_mul_mxfp8_quant(gu, group_size=128, scale_layout="swizzle_32_4_4"), "act swizzle g128")
    _assert_raises(ValueError, lambda: situ_and_mul_mxfp8_quant(gu, swizzled=True, scale_layout="deepgemm_packed"), "act conflict swizzled")
    nvr = torch.tensor([8], dtype=torch.int32, device=dev)
    midx = torch.zeros((16,), dtype=torch.int32, device=dev)
    _assert_raises(ValueError, lambda: situ_and_mul_mxfp8_quant(gu, swizzled=True, num_valid_rows=nvr, m_indices=midx), "act mutual excl")
    _assert_raises(ValueError, lambda: silu_and_mul_mxfp8_quant(gu, m_indices=midx[:8]), "act bad m_indices len")
    _assert_raises(ValueError, lambda: silu_and_mul_mxfp8_quant(gu, scale_layout="unknown"), "act bad scale_layout")

    # Fail-fast: moe_topk_routing is_padding
    logits = torch.randn((8, 64), dtype=torch.float32, device=dev)
    _assert_raises(ValueError, lambda: moe_topk_routing(logits, 4, is_padding=torch.zeros(8, dtype=torch.float32, device=dev)), "pad f32")
    _assert_raises(ValueError, lambda: moe_topk_routing(logits, 4, is_padding=torch.zeros(7, dtype=torch.bool, device=dev)), "pad wrong T")

    # Unified CUDA Graph capture + 2 mutated replays across all new ops
    m, k = 19, 3072
    x_g = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    s_g = torch.tensor(0.5, dtype=torch.float32, device=dev)
    gu_g = torch.randn((m, 2 * k), dtype=torch.bfloat16, device=dev)
    m_idx_g = torch.arange(m, dtype=torch.int32, device=dev)
    m_idx_g[1::3] = -1

    logits_k3 = torch.randn((m, 896), dtype=torch.bfloat16, device=dev)
    bias_k3 = torch.randn((896,), dtype=torch.float32, device=dev) * 0.05
    pad_k3 = torch.zeros((m,), dtype=torch.bool, device=dev)
    pad_k3[::4] = True

    out_stat = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    out_fp4_q = torch.empty((m, k // 2), dtype=torch.uint8, device=dev)
    out_fp4_s = torch.empty((m, k // 128), dtype=torch.int32, device=dev)

    am128, pk128 = deepgemm_packed_scale_shape(m, k, group_size=128)
    out_situ_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    out_situ_s = torch.empty((pk128, am128), dtype=torch.int32, device=dev).T[:m, :]

    am32, pk32 = deepgemm_packed_scale_shape(m, k, group_size=32)
    out_silu_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
    out_silu_s = torch.empty((pk32, am32), dtype=torch.int32, device=dev).T[:m, :]

    out_rw = torch.empty((m, 16), dtype=torch.float32, device=dev)
    out_ri = torch.empty((m, 16), dtype=torch.int32, device=dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fp8_static_quant(x_g, s_g, out=out_stat)
        mxfp4_quant(x_g, out_q=out_fp4_q, out_scale=out_fp4_s, pack_scale_int32=True)
        situ_and_mul_mxfp8_quant(
            gu_g, beta=4.0, linear_beta=25.0, out_q=out_situ_q, out_scale=out_situ_s,
            group_size=128, scale_layout="deepgemm_packed", m_indices=m_idx_g,
        )
        silu_and_mul_mxfp8_quant(
            gu_g, out_q=out_silu_q, out_scale=out_silu_s,
            group_size=32, scale_layout="deepgemm_packed", m_indices=m_idx_g,
        )
        moe_topk_routing(
            logits_k3, 16, e_score_correction_bias=bias_k3, routed_scaling_factor=2.446,
            is_padding=pad_k3, out_weights=out_rw, out_ids=out_ri,
        )
    torch.cuda.synchronize()

    for step in range(2):
        nx = torch.randn_like(x_g) * (1.5 + step)
        ns = torch.tensor(0.25 + 0.5 * step, dtype=torch.float32, device=dev)
        ngu = torch.randn_like(gu_g) * 2.0
        nmidx = torch.arange(m, dtype=torch.int32, device=dev)
        nmidx[(step + 1) :: 2] = -1
        nlog = torch.randn_like(logits_k3)
        npad = (torch.arange(m, device=dev) % 2) == step

        x_g.copy_(nx)
        s_g.copy_(ns)
        gu_g.copy_(ngu)
        m_idx_g.copy_(nmidx)
        logits_k3.copy_(nlog)
        pad_k3.copy_(npad)

        g.replay()
        torch.cuda.synchronize()

        assert torch.equal(out_stat.view(torch.uint8), fp8_static_quant_ref(nx, ns).view(torch.uint8))
        r4q, r4s = mxfp4_quant_ref(nx, pack_scale_int32=True)
        assert torch.equal(out_fp4_q, r4q) and torch.equal(out_fp4_s, r4s)

        act_mask = nmidx >= 0
        rsq128, rss128 = situ_and_mul_fp8_packed_ref(ngu[act_mask], beta=4.0, linear_beta=25.0, group_size=128, scale_layout="deepgemm_packed")
        _check_activation_fp8_close(
            out_situ_q[act_mask], _unpack_deepgemm_scales(out_situ_s[act_mask], k // 128),
            rsq128, _unpack_deepgemm_scales(rss128, k // 128), 128, f"graph situ step={step}",
        )
        rlq32, rls32 = silu_and_mul_fp8_packed_ref(ngu[act_mask], group_size=32, scale_layout="deepgemm_packed")
        _check_activation_fp8_close(
            out_silu_q[act_mask], _unpack_deepgemm_scales(out_silu_s[act_mask], k // 32),
            rlq32, _unpack_deepgemm_scales(rls32, k // 32), 32, f"graph silu step={step}",
        )

        rrw, rri = moe_topk_routing_ref(nlog, 16, e_score_correction_bias=bias_k3, routed_scaling_factor=2.446)
        rrw = rrw.masked_fill(npad.unsqueeze(1), 0.0)
        rri = rri.masked_fill(npad.unsqueeze(1), -1)
        assert torch.equal(out_ri, rri)
        assert torch.allclose(out_rw, rrw, atol=1e-6, rtol=1e-5)

    print("[PASS] test_fail_fast_and_cuda_graph (fail-fast + unified CUDA Graph capture & mutated replays)")


def main() -> None:
    test_fp8_static_quant()
    test_mxfp4_quant()
    test_activation_quant_extended()
    test_moe_topk_routing_is_padding()
    test_fail_fast_and_cuda_graph()
    assert "cutlass" not in sys.modules, "cutlass must not be imported at runtime!"
    print("[ALL PASS] Phase 1 quant / activation_quant / moe_topk_routing tests passed (zero cutlass runtime)!")


if __name__ == "__main__":
    main()
