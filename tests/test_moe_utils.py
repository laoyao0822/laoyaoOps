"""GPU verification suite for SM100/SM103 CuTe DSL AOT Wave 1 MoE Utility kernels.

Covers `moe_router_gemm`, `pack_fp32_router_weight_bf16x2`, `moe_topk_routing`,
`moe_align_permute_mxfp8`, `moe_unpermute_combine`, and `pack_mxfp4_moe_weights`:
- Zero-`cutlass` runtime loading & strict Fail-Fast contract checks.
- Exact accuracy against `laoyao_ops.kernels.ref.moe` across TP8 (E=896) and EP8 (E=112).
- Bit-exact OCP MXFP8 permute with pre-poisoned output buffers (zero `cudaMemset`).
- Chained Latent MoE front+permute+combine pipeline + unified CUDA Graph capture & replay.
"""

from __future__ import annotations

import sys

import torch

import laoyao_ops as ops
from laoyao_ops.kernels.ref import (
    dequantize_mxfp4_ref,
    moe_align_permute_mxfp8_ref,
    moe_router_gemm_ref,
    moe_topk_routing_ref,
    moe_unpermute_combine_ref,
    mxfp8_quant_ref,
    quantize_mxfp4_ref,
    unswizzle_ue8m0_32_4_4_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def test_moe_router_gemm() -> None:
    torch.manual_seed(700)
    dev = torch.device("cuda")

    # Kimi K3.1 Pro shape (K=7168, N=896) across AOT decode (<=32) and cuBLASLt/cat2N prefill (>32)
    w_bf16 = torch.randn((896, 7168), dtype=torch.bfloat16, device=dev) * (7168.0 ** -0.5)
    w_fp32 = torch.randn((896, 7168), dtype=torch.float32, device=dev) * (7168.0 ** -0.5)
    w_bf16x2 = ops.pack_fp32_router_weight_bf16x2(w_fp32)

    for m in (0, 1, 2, 4, 8, 16, 32, 33, 64, 128):
        x = torch.randn((m, 7168), dtype=torch.bfloat16, device=dev)
        # BF16 weight
        out_b = ops.moe_router_gemm(x, w_bf16)
        ref_b = moe_router_gemm_ref(x, w_bf16)
        if m > 0:
            rel_b = (out_b - ref_b).norm().item() / max(ref_b.norm().item(), 1e-12)
            assert rel_b < 2e-5, f"router bf16 M={m}: rel_l2={rel_b}"

        # FP32 weight (exact AOT path without weight_bf16x2)
        out_f = ops.moe_router_gemm(x, w_fp32)
        ref_f = moe_router_gemm_ref(x, w_fp32)
        if m > 0:
            rel_f = (out_f - ref_f).norm().item() / max(ref_f.norm().item(), 1e-12)
            assert rel_f < 2e-6, f"router fp32 exact M={m}: rel_l2={rel_f}"

        # FP32 weight with pre-packed bf16x2 (cat2N for M > 16)
        out_f2 = ops.moe_router_gemm(x, w_fp32, weight_bf16x2=w_bf16x2)
        if m > 0:
            rel_f2 = (out_f2 - ref_f).norm().item() / max(ref_f.norm().item(), 1e-12)
            assert rel_f2 < 2e-5, f"router fp32 bf16x2 M={m}: rel_l2={rel_f2}"

    # Strided 1-row odd-stride view + non-multiple-of-128 K
    x_buf = torch.randn((3, 137), dtype=torch.bfloat16, device=dev)
    x_1row = x_buf[:1, :136]
    w_small = torch.randn((19, 136), dtype=torch.float32, device=dev)
    out_small = ops.moe_router_gemm(x_1row, w_small)
    ref_small = moe_router_gemm_ref(x_1row, w_small)
    assert torch.allclose(out_small, ref_small, atol=1e-4, rtol=1e-5)

    # Broadcast (stride(0)==0) multi-row input across M > 32 & M > 16 (cuBLASLt guard regression)
    x_bcast = torch.randn((1, 7168), dtype=torch.bfloat16, device=dev).expand(64, 7168)
    out_bcast_bf16 = ops.moe_router_gemm(x_bcast, w_bf16)
    ref_bcast_bf16 = moe_router_gemm_ref(x_bcast, w_bf16)
    assert (out_bcast_bf16 - ref_bcast_bf16).norm().item() / max(ref_bcast_bf16.norm().item(), 1e-12) < 1e-6
    out_bcast_fp32 = ops.moe_router_gemm(x_bcast, w_fp32, weight_bf16x2=w_bf16x2)
    ref_bcast_fp32 = moe_router_gemm_ref(x_bcast, w_fp32)
    assert (out_bcast_fp32 - ref_bcast_fp32).norm().item() / max(ref_bcast_fp32.norm().item(), 1e-12) < 2e-5

    # Fail-fast checks (including P0/P1 regressions: odd multi-row stride, overlapping out, K==0)
    _assert_raises(ValueError, lambda: ops.moe_router_gemm(x_1row[:, :12], w_small[:, :12]), "K%8!=0")
    _assert_raises(ValueError, lambda: ops.moe_router_gemm(x_buf[:2, :136], w_small), "odd multi-row x stride")
    out_bcast = torch.empty((1, 19), dtype=torch.float32, device=dev).expand(2, 19)
    _assert_raises(
        ValueError,
        lambda: ops.moe_router_gemm(torch.randn((2, 136), dtype=torch.bfloat16, device=dev), w_small, out=out_bcast),
        "overlapping broadcast out rows",
    )
    out_k0 = ops.moe_router_gemm(x_buf[:2, 1:1], torch.empty((19, 0), dtype=torch.float32, device=dev))
    assert out_k0.shape == (2, 19) and (out_k0 == 0).all()
    _assert_raises(
        ValueError,
        lambda: ops.moe_router_gemm(torch.randn((2, 7168), dtype=torch.bfloat16, device=dev), w_bf16, weight_bf16x2=w_bf16x2),
        "bf16x2 with bf16 weight",
    )
    print("[PASS] test_moe_router_gemm")


def test_moe_topk_routing() -> None:
    torch.manual_seed(701)
    dev = torch.device("cuda")

    # 1. Kimi K3.1 Pro fast-path (E=896, K=16, sigmoid, fp32 bias)
    bias_k3 = torch.randn((896,), dtype=torch.float32, device=dev) * 0.05
    for logits_dt in (torch.float32, torch.bfloat16):
        for renorm in (True, False):
            for t in (0, 1, 7, 32, 128, 512):
                logits = torch.randn((t, 896), dtype=logits_dt, device=dev)
                w, ids = ops.moe_topk_routing(
                    logits,
                    16,
                    e_score_correction_bias=bias_k3,
                    scoring_func="sigmoid",
                    renormalize=renorm,
                    routed_scaling_factor=2.446,
                )
                w_ref, ids_ref = moe_topk_routing_ref(
                    logits,
                    16,
                    e_score_correction_bias=bias_k3,
                    scoring_func="sigmoid",
                    renormalize=renorm,
                    routed_scaling_factor=2.446,
                )
                assert torch.equal(ids, ids_ref), f"k3 ids mismatch dt={logits_dt} renorm={renorm} T={t}"
                assert torch.allclose(w, w_ref, atol=1e-6, rtol=1e-5), f"k3 weights mismatch"

    # 2. DeepSeek-V3 grouped top-k (E=256, K=8, G=8, topk_group=4) + softmax + no-bias
    for scoring in ("sigmoid", "softmax"):
        for bias_dt in (None, torch.float32, torch.bfloat16):
            bias = None if bias_dt is None else torch.randn((256,), dtype=bias_dt, device=dev) * 0.05
            logits = torch.randn((37, 256), dtype=torch.float32, device=dev)
            w, ids = ops.moe_topk_routing(
                logits,
                8,
                e_score_correction_bias=bias,
                scoring_func=scoring,
                renormalize=True,
                routed_scaling_factor=2.5,
                num_expert_group=8,
                topk_group=4,
            )
            w_ref, ids_ref = moe_topk_routing_ref(
                logits,
                8,
                e_score_correction_bias=bias,
                scoring_func=scoring,
                renormalize=True,
                routed_scaling_factor=2.5,
                num_expert_group=8,
                topk_group=4,
            )
            assert torch.equal(ids, ids_ref), f"grouped ids mismatch {scoring} {bias_dt}"
            assert torch.allclose(w, w_ref, atol=1e-6, rtol=1e-5)

    # 3. Deterministic 896-way tie-breaking + large-E streaming (E=5120)
    zero_logits = torch.zeros((4, 896), dtype=torch.float32, device=dev)
    zero_bias = torch.zeros((896,), dtype=torch.float32, device=dev)
    w_tie, ids_tie = ops.moe_topk_routing(zero_logits, 16, e_score_correction_bias=zero_bias)
    expected_tie = torch.arange(16, dtype=torch.int32, device=dev).unsqueeze(0).expand(4, 16)
    assert torch.equal(ids_tie, expected_tie), f"tie-break failed: {ids_tie[0]}"

    big_logits = torch.randn((3, 5120), dtype=torch.float32, device=dev)
    w_big, ids_big = ops.moe_topk_routing(big_logits, 16, num_expert_group=16, topk_group=4)
    w_big_ref, ids_big_ref = moe_topk_routing_ref(big_logits, 16, num_expert_group=16, topk_group=4)
    assert torch.equal(ids_big, ids_big_ref)
    assert torch.allclose(w_big, w_big_ref, atol=1e-6, rtol=1e-5)

    _assert_raises(ValueError, lambda: ops.moe_topk_routing(zero_logits, 0), "top_k=0")
    _assert_raises(ValueError, lambda: ops.moe_topk_routing(zero_logits, 16, scoring_func="gelu"), "bad scoring")
    print("[PASS] test_moe_topk_routing")


def test_moe_align_permute_mxfp8() -> None:
    torch.manual_seed(702)
    dev = torch.device("cuda")

    configs = [
        # (T, K, H, E_local, offset, swizzled)
        (0, 16, 3584, 896, 0, True),
        (1, 16, 3584, 896, 0, True),
        (17, 16, 3584, 896, 0, True),
        (64, 16, 3584, 896, 0, False),
        (64, 16, 3584, 112, 336, True),   # EP8 rank 3
        (128, 16, 160, 112, 0, True),     # G=5 -> padded_g=8 tail zeroing
        (32, 8, 256, 2500, 0, True),      # E_local > 2048 multi-CTA scan
    ]

    for t, k, h, e_local, offset, swizzled in configs:
        x = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        topk_ids = torch.randint(0, max(896, e_local + offset), (t, k), dtype=torch.int32, device=dev)
        m_max = ops.moe_max_padded_tokens(t, k, e_local, align=128)
        g = h // 32
        padded_g = ((g + 3) // 4) * 4

        # Pre-poison all outputs to prove zero-memset guarantee.
        out_fp8 = torch.full((m_max, h), 0xA5, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        out_sf = torch.full((m_max, padded_g if swizzled else g), 0xA5, dtype=torch.uint8, device=dev)
        out_m_idx = torch.full((m_max,), 0x5A5A5A5A, dtype=torch.int32, device=dev)
        out_offsets = torch.full((e_local + 1,), 0x5A5A5A5A, dtype=torch.int32, device=dev)
        out_tmap = torch.full((t, k), 0x5A5A5A5A, dtype=torch.int32, device=dev)
        out_num_pad = torch.full((1,), 0x5A5A5A5A, dtype=torch.int32, device=dev)

        x_fp8, x_sf, m_indices, offsets, tmap, num_pad = ops.moe_align_permute_mxfp8(
            x,
            topk_ids,
            e_local,
            expert_offset=offset,
            swizzled=swizzled,
            out_x_fp8=out_fp8,
            out_x_sf=out_sf,
            out_m_indices=out_m_idx,
            out_expert_offsets=out_offsets,
            out_token_map=out_tmap,
            out_num_padded=out_num_pad,
        )
        _, _, m_idx_ref, off_ref, _, num_pad_ref = moe_align_permute_mxfp8_ref(
            x, topk_ids, e_local, expert_offset=offset, align=128, swizzled=swizzled
        )

        assert torch.equal(offsets, off_ref), f"offsets mismatch cfg={(t,k,h,e_local,offset,swizzled)}"
        assert torch.equal(num_pad, num_pad_ref)
        assert torch.equal(m_indices, m_idx_ref)

        m_act = int(num_pad.item())
        if t == 0:
            continue

        local_ids = topk_ids - offset
        is_local = (local_ids >= 0) & (local_ids < e_local)
        assert torch.equal(tmap >= 0, is_local), "local/non-local mask mismatch"

        if m_act > 0:
            q_ref_all, s_ref_all = mxfp8_quant_ref(x, swizzled=False)
            s_lin_got = (
                unswizzle_ue8m0_32_4_4_ref(x_sf[:m_act], m_act, g)
                if swizzled
                else x_sf[:m_act]
            )
            valid_dst = tmap[is_local]
            assert valid_dst.numel() == valid_dst.unique().numel(), "duplicate dst rows in token_map"
            assert (valid_dst >= 0).all() and (valid_dst < m_act).all()

            tok_indices = torch.arange(t, device=dev).unsqueeze(1).expand(t, k)[is_local]
            exp_indices = local_ids[is_local]
            assert torch.equal(m_indices[valid_dst], exp_indices), "m_indices[dst] != local_expert"
            assert torch.equal(
                x_fp8.view(torch.uint8)[valid_dst], q_ref_all.view(torch.uint8)[tok_indices]
            ), "bit-exact x_fp8 mismatch"
            assert torch.equal(s_lin_got[valid_dst], s_ref_all[tok_indices]), "bit-exact x_sf mismatch"

            # Verify trailing padded scale columns (when G % 4 != 0) are zeroed on all valid rows.
            # (Intra-expert padding rows are intentionally untouched for speed, like vLLM ep_scatter.)
            if swizzled and padded_g > g:
                s_full = unswizzle_ue8m0_32_4_4_ref(x_sf[:m_act], m_act, padded_g)
                assert (s_full[valid_dst, g:] == 0).all(), "non-zero trailing swizzled scale columns on valid rows"

    # All-miss EP case (all topk_ids outside [offset, offset + e_local))
    x_miss = torch.randn((16, 3584), dtype=torch.bfloat16, device=dev)
    ids_miss = torch.zeros((16, 16), dtype=torch.int32, device=dev)
    _, _, m_idx_m, off_m, tmap_m, npad_m = ops.moe_align_permute_mxfp8(
        x_miss, ids_miss, 112, expert_offset=112, swizzled=True
    )
    assert int(npad_m.item()) == 0
    assert (off_m == 0).all()
    assert (m_idx_m == -1).all()
    assert (tmap_m == -1).all()
    print("[PASS] test_moe_align_permute_mxfp8")


def test_moe_unpermute_combine() -> None:
    torch.manual_seed(703)
    dev = torch.device("cuda")

    for w_dt in (torch.float32, torch.bfloat16):
        for t, k, h in ((0, 16, 3584), (1, 16, 3584), (32, 16, 3584), (160, 16, 3584), (16, 8, 7168)):
            slots = max(t * k, 1)
            expert_out = torch.randn((slots, h), dtype=torch.bfloat16, device=dev)
            weights = torch.rand((t, k), dtype=w_dt, device=dev)
            residual = torch.randn((t, h), dtype=torch.bfloat16, device=dev)

            # 1. Direct mode (3D [T, K, H])
            if t > 0:
                exp_3d = expert_out[: t * k].view(t, k, h)
                got_d = ops.moe_unpermute_combine(exp_3d, weights, routed_scaling_factor=2.446)
                ref_d = moe_unpermute_combine_ref(exp_3d, weights, routed_scaling_factor=2.446)
                assert torch.allclose(got_d, ref_d, atol=2e-2, rtol=1e-2)

            # 2. Mapped EP8 sparse mode (~12.5% active + guaranteed all-(-1) row)
            tmap = torch.randint(0, slots, (t, k), dtype=torch.int32, device=dev)
            mask = torch.rand((t, k), device=dev) < 0.85
            tmap = torch.where(mask, torch.full_like(tmap, -1), tmap)
            if t > 0:
                tmap[0] = -1

            got_m = ops.moe_unpermute_combine(expert_out, weights, token_map=tmap, residual=residual)
            ref_m = moe_unpermute_combine_ref(expert_out, weights, token_map=tmap, residual=residual)
            assert torch.allclose(got_m, ref_m, atol=2e-2, rtol=1e-2)

            # 3. In-place residual (out is residual)
            res_inplace = residual.clone()
            ops.moe_unpermute_combine(
                expert_out, weights, token_map=tmap, residual=res_inplace, out=res_inplace
            )
            assert torch.allclose(res_inplace, ref_m, atol=2e-2, rtol=1e-2)

    print("[PASS] test_moe_unpermute_combine")


def test_pack_mxfp4_moe_weights() -> None:
    torch.manual_seed(704)
    dev = torch.device("cuda")
    # Non-neat shapes covering swizzled=True/False and layout="mega_moe" across BOTH w13 and w2 + exact scale bits
    shapes = (
        (1, 128, 128),
        (3, 256, 384),
        (5, 384, 512),
        (7, 128, 640),
    )
    for e, inter, h in shapes:
        w1 = torch.randn((e, inter, h), dtype=torch.bfloat16, device=dev)
        w3 = torch.randn((e, inter, h), dtype=torch.bfloat16, device=dev)
        w2 = torch.randn((e, h, inter), dtype=torch.bfloat16, device=dev)
        w13_cat = torch.cat([w1, w3], dim=1).contiguous()

        for swizzled in (True, False):
            w13_q, w13_sf, w2_q, w2_sf = ops.pack_mxfp4_moe_weights(w1, w3, w2, swizzled=swizzled)
            ref_w13_q, ref_w13_sf = quantize_mxfp4_ref(w13_cat, swizzled=swizzled)
            ref_w2_q, ref_w2_sf = quantize_mxfp4_ref(w2, swizzled=swizzled)

            assert w13_q.shape == (e, 2 * inter, h // 2) and w13_q.dtype == torch.uint8
            assert w13_sf.shape == ref_w13_sf.shape and w13_sf.dtype == torch.uint8
            assert w2_q.shape == (e, h, inter // 2) and w2_q.dtype == torch.uint8
            assert w2_sf.shape == ref_w2_sf.shape and w2_sf.dtype == torch.uint8

            # Bit-exact packed FP4 nibbles & UE8M0 scale bits for BOTH w13 and w2
            assert torch.equal(w13_q, ref_w13_q), f"w13_q bit mismatch shape={(e, inter, h)} sw={swizzled}"
            assert torch.equal(w13_sf, ref_w13_sf), f"w13_sf exact scale bits mismatch shape={(e, inter, h)} sw={swizzled}"
            assert torch.equal(w2_q, ref_w2_q), f"w2_q bit mismatch shape={(e, inter, h)} sw={swizzled}"
            assert torch.equal(w2_sf, ref_w2_sf), f"w2_sf exact scale bits mismatch shape={(e, inter, h)} sw={swizzled}"

            # Dequantized round-trip fidelity (rel_l2) for both w13 and w2
            w13_deq = dequantize_mxfp4_ref(w13_q, w13_sf, swizzled=swizzled)
            w2_deq = dequantize_mxfp4_ref(w2_q, w2_sf, swizzled=swizzled)
            rel13 = (w13_deq - w13_cat.float()).norm().item() / w13_cat.float().norm().item()
            rel2 = (w2_deq - w2.float()).norm().item() / w2.float().norm().item()
            assert rel13 < 0.20 and rel2 < 0.20, f"roundtrip rel_l2 too high: w13={rel13:.4f} w2={rel2:.4f}"

        # Verify mega_moe 8-row interleaved [gate:8, up:8] + UTCCP MN-major int32 scale bits
        m_w13_q, m_w13_sf, m_w2_q, m_w2_sf = ops.pack_mxfp4_moe_weights(w1, w3, w2, layout="mega_moe")
        lin_w13_q, lin_w13_sf = quantize_mxfp4_ref(w13_cat, swizzled=False)
        lin_w2_q, lin_w2_sf = quantize_mxfp4_ref(w2, swizzled=False)
        assert m_w13_q.shape == (e, 2 * inter, h // 2) and m_w13_sf.dtype == torch.int32
        assert m_w13_sf.shape == (e, 2 * inter, h // 128)
        st0, st1, st2 = m_w13_sf.stride()
        assert st1 == 1 and (h // 128 == 1 or st2 == 2 * inter) and (e == 1 or st0 == 2 * inter * (h // 128))
        assert m_w2_q.shape == (e, h, inter // 2) and m_w2_sf.dtype == torch.int32
        assert m_w2_sf.shape == (e, h, inter // 128)
        st0, st1, st2 = m_w2_sf.stride()
        assert st1 == 1 and (inter // 128 == 1 or st2 == h) and (e == 1 or st0 == h * (inter // 128))
        def _unpack_utccp_sf(sf_i32: torch.Tensor) -> torch.Tensor:
            ee, nn, kp = sf_i32.shape
            return (
                sf_i32.contiguous()
                .reshape(ee, nn // 128, 32, 4, kp)
                .transpose(2, 3)
                .reshape(ee, nn, kp)
                .contiguous()
                .view(torch.uint8)
            )

        assert torch.equal(m_w2_q, lin_w2_q), f"mega_moe w2_q mismatch shape={(e, inter, h)}"
        # Unpack UTCCP int32 MN-major scale bits -> exact byte match against linear UE8M0 scales!
        assert torch.equal(_unpack_utccp_sf(m_w2_sf), lin_w2_sf), f"mega_moe w2_sf exact scale bits mismatch shape={(e, inter, h)}"
        # Uninterleave 8-row [gate:8, up:8] -> verify exact byte match for w13_q and w13_sf!
        unint_q = m_w13_q.view(e, inter // 8, 2, 8, h // 2)
        assert torch.equal(unint_q[:, :, 0].reshape(e, inter, h // 2), lin_w13_q[:, :inter])
        assert torch.equal(unint_q[:, :, 1].reshape(e, inter, h // 2), lin_w13_q[:, inter:])
        unint_sf = _unpack_utccp_sf(m_w13_sf).view(e, inter // 8, 2, 8, h // 32)
        assert torch.equal(unint_sf[:, :, 0].reshape(e, inter, h // 32), lin_w13_sf[:, :inter])
        assert torch.equal(unint_sf[:, :, 1].reshape(e, inter, h // 32), lin_w13_sf[:, inter:])

    print("[PASS] test_pack_mxfp4_moe_weights")


def test_unified_moe_wave1_cuda_graph() -> None:
    """Capture router_gemm -> topk_routing -> align_permute_mxfp8 -> unpermute_combine in 1 CUDA Graph."""
    torch.manual_seed(705)
    dev = torch.device("cuda")

    t, h_in, h_lat, e_total, e_local, offset, top_k = 16, 7168, 3584, 896, 112, 224, 16
    x_in = torch.randn((t, h_in), dtype=torch.bfloat16, device=dev)
    x_lat = torch.randn((t, h_lat), dtype=torch.bfloat16, device=dev)
    w_gate = torch.randn((e_total, h_in), dtype=torch.bfloat16, device=dev) * (h_in ** -0.5)
    bias = torch.randn((e_total,), dtype=torch.float32, device=dev) * 0.05
    residual = torch.randn((t, h_lat), dtype=torch.bfloat16, device=dev)

    m_max = ops.moe_max_padded_tokens(t, top_k, e_local, align=128)
    padded_g = ((h_lat // 32 + 3) // 4) * 4

    logits = torch.empty((t, e_total), dtype=torch.float32, device=dev)
    topk_w = torch.empty((t, top_k), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((t, top_k), dtype=torch.int32, device=dev)
    x_fp8 = torch.empty((m_max, h_lat), dtype=torch.float8_e4m3fn, device=dev)
    x_sf = torch.empty((m_max, padded_g), dtype=torch.uint8, device=dev)
    m_indices = torch.empty((m_max,), dtype=torch.int32, device=dev)
    offsets = torch.empty((e_local + 1,), dtype=torch.int32, device=dev)
    tmap = torch.empty((t, top_k), dtype=torch.int32, device=dev)
    num_pad = torch.empty((1,), dtype=torch.int32, device=dev)
    fake_expert_out = torch.randn((m_max, h_lat), dtype=torch.bfloat16, device=dev)
    out = torch.empty((t, h_lat), dtype=torch.bfloat16, device=dev)

    def run_chain() -> None:
        ops.moe_router_gemm(x_in, w_gate, out=logits)
        ops.moe_topk_routing(
            logits,
            top_k,
            e_score_correction_bias=bias,
            scoring_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=2.446,
            out_weights=topk_w,
            out_ids=topk_ids,
        )
        ops.moe_align_permute_mxfp8(
            x_lat,
            topk_ids,
            e_local,
            expert_offset=offset,
            swizzled=True,
            out_x_fp8=x_fp8,
            out_x_sf=x_sf,
            out_m_indices=m_indices,
            out_expert_offsets=offsets,
            out_token_map=tmap,
            out_num_padded=num_pad,
        )
        ops.moe_unpermute_combine(
            fake_expert_out,
            topk_w,
            token_map=tmap,
            residual=residual,
            out=out,
        )

    # Warmup on capture stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run_chain()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        run_chain()

    # Mutate inputs and replay twice
    for step in range(2):
        x_in.copy_(torch.randn_like(x_in))
        x_lat.copy_(torch.randn_like(x_lat))
        fake_expert_out.copy_(torch.randn_like(fake_expert_out))
        residual.copy_(torch.randn_like(residual))
        g.replay()
        torch.cuda.synchronize()

        ref_logits = moe_router_gemm_ref(x_in, w_gate)
        ref_w, ref_ids = moe_topk_routing_ref(
            ref_logits, top_k, e_score_correction_bias=bias, routed_scaling_factor=2.446
        )
        assert torch.equal(topk_ids, ref_ids), f"graph step {step}: topk_ids mismatch"
        ref_out = moe_unpermute_combine_ref(
            fake_expert_out, topk_w, token_map=tmap, residual=residual
        )
        assert torch.allclose(out, ref_out, atol=2e-2, rtol=1e-2), f"graph step {step}: combine mismatch"

    print("[PASS] test_unified_moe_wave1_cuda_graph")


def main() -> None:
    # Verify zero cutlass runtime import!
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    test_moe_router_gemm()
    test_moe_topk_routing()
    test_moe_align_permute_mxfp8()
    test_moe_unpermute_combine()
    test_pack_mxfp4_moe_weights()
    test_unified_moe_wave1_cuda_graph()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL WAVE 1 MOE TESTS PASSED!")


if __name__ == "__main__":
    main()
