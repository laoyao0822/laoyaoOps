"""GPU E2E verification suite for SM103 AOT Latent MoE MXFP4 x MXFP8 (Prefill & Decode, TP & EP).

Covers:
- `mxfp4_grouped_gemm_prefill` (`bn=128` & `bn=256`, `-1` skipping, CUDA Graph)
- `mxfp4_moe_prefill` (full chained Prefill routed experts: TP & EP, SiTU & SiLU, CUDA Graph)
- `mxfp4_moe_decode` (fused Swap-AB `tcgen05` Decode routed experts: BF16 & pre-quantized MXFP8,
  `combine=True/False`, TP8 `E=896, I=384` & EP8 `E=112, I=3072`, `T=300 > 256`, all-miss EP,
  single-expert hotspot, CUDA Graph)
- Full single-layer Kimi K3.1 Pro Latent MoE Prefill <-> Decode cross-consistency on the EXACT
  same unified non-interleaved `[gate; up]` MXFP4 weights (`router_gemm -> topk_routing ->
  routed_experts -> rmsnorm(3584)`).
- Strict zero-`cutlass` runtime import verification.
"""

from __future__ import annotations

import sys

import torch

import laoyao_ops as ops
from laoyao_ops.kernels.ref import (
    latent_moe_routed_ref,
    mxfp4_grouped_gemm_ref,
    quantize_mxfp4_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item() if a.numel() > 0 else 0.0


def _assert_parity(
    out: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    *,
    l2_thr: float = 2.5e-2,
    max_abs_rel: float = 0.25,
    max_abs_floor: float = 5e-2,
) -> None:
    assert torch.isfinite(out).all(), f"{label}: non-finite output"
    err = _rel_l2(out, ref)
    mabs = _max_abs(out, ref)
    peak = ref.float().abs().max().item() if ref.numel() > 0 else 0.0
    mabs_thr = max(max_abs_floor, max_abs_rel * peak)
    assert err < l2_thr and mabs < mabs_thr, (
        f"{label}: rel_l2={err:.5f} (thr={l2_thr}), max_abs={mabs:.5f} (thr={mabs_thr:.5f}, peak={peak:.4f})"
    )


def test_mxfp4_grouped_gemm_prefill() -> None:
    torch.manual_seed(800)
    dev = torch.device("cuda")

    # Test both bn=128 (N % 256 == 128) and bn=256 (N % 256 == 0) + trailing & non-trailing -1 holes
    for m_total, e, n, k in (
        (0, 4, 256, 128),
        (128, 1, 128, 128),
        (256, 4, 384, 256),   # bn=128
        (512, 8, 512, 256),   # bn=256
    ):
        x = torch.randn((m_total, k), dtype=torch.bfloat16, device=dev)
        x_fp8, x_sf = ops.mxfp8_quant(x, swizzled=True)
        w = torch.randn((e, n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
        w_q, w_sf = quantize_mxfp4_ref(w, swizzled=True)
        m_indices = torch.full((m_total,), -1, dtype=torch.int32, device=dev)
        for bm in range(m_total // 128):
            if bm % 2 == 0:
                m_indices[bm * 128 : (bm + 1) * 128] = bm % e

        sentinel = torch.full((m_total, n), 123.5, dtype=torch.bfloat16, device=dev)
        out = ops.mxfp4_grouped_gemm_prefill(x_fp8, x_sf, w_q, w_sf, m_indices, out=sentinel)
        if m_total == 0:
            assert out.shape == (0, n)
            continue

        ref = mxfp4_grouped_gemm_ref(x_fp8, x_sf, w_q, w_sf, m_indices, swizzled=True)
        active = m_indices >= 0
        inactive = ~active
        if active.any():
            err = _rel_l2(out[active], ref[active])
            assert err < 1e-3, f"prefill gemm {(m_total,e,n,k)}: rel_l2={err}"
        if inactive.any():
            assert torch.equal(out[inactive], torch.full_like(out[inactive], 123.5)), "touched -1 block!"

    # All -1 (M_actual == 0)
    x = torch.randn((256, 256), dtype=torch.bfloat16, device=dev)
    x_fp8, x_sf = ops.mxfp8_quant(x, swizzled=True)
    w_q, w_sf = quantize_mxfp4_ref(torch.randn((4, 256, 256), dtype=torch.bfloat16, device=dev), swizzled=True)
    m_all_neg = torch.full((256,), -1, dtype=torch.int32, device=dev)
    out_all_neg = torch.full((256, 256), -42.0, dtype=torch.bfloat16, device=dev)
    ops.mxfp4_grouped_gemm_prefill(x_fp8, x_sf, w_q, w_sf, m_all_neg, out=out_all_neg)
    assert (out_all_neg == -42.0).all()

    # Fail-fast checks
    _assert_raises(
        ValueError,
        lambda: ops.mxfp4_grouped_gemm_prefill(x_fp8[:64], x_sf, w_q, w_sf, m_all_neg[:64]),
        "M%128!=0",
    )
    # Fail-fast on I==0 and out-of-range beta even at T==0
    x_e = torch.empty((0, 256), dtype=torch.bfloat16, device=dev)
    ids_e = torch.empty((0, 4), dtype=torch.int32, device=dev)
    w_e = torch.empty((0, 4), dtype=torch.float32, device=dev)
    w13_i0 = torch.empty((2, 0, 128), dtype=torch.uint8, device=dev)
    w13_sf_i0 = torch.empty((2, 0, 8), dtype=torch.uint8, device=dev)
    w2_i0 = torch.empty((2, 256, 0), dtype=torch.uint8, device=dev)
    w2_sf_i0 = torch.empty((2, 256, 0), dtype=torch.uint8, device=dev)
    _assert_raises(
        ValueError,
        lambda: ops.mxfp4_moe_decode(x_e, ids_e, w13_i0, w13_sf_i0, w2_i0, w2_sf_i0, topk_weights=w_e),
        "decode I==0",
    )
    _assert_raises(
        ValueError,
        lambda: ops.mxfp4_moe_prefill(
            x_e, ids_e, w_e, w13_i0, w13_sf_i0, w2_i0, w2_sf_i0, beta=1e-300
        ),
        "prefill T==0 invalid beta/I==0",
    )
    print("[PASS] test_mxfp4_grouped_gemm_prefill")


def test_mxfp4_moe_prefill_and_decode_tp_ep() -> None:
    torch.manual_seed(801)
    dev = torch.device("cuda")

    # 1. Exact TP8-shaped (I=384, H=3584) and EP8-shaped (I=3072, H=3584, offset>0)
    #    Cross-check Prefill vs Decode vs PyTorch Ref on the EXACT SAME unified weights!
    cases = [
        # (name, E_local, offset, E_total, I, H, K, T_list, act, linear_beta)
        ("TP-SiTU", 32, 0, 32, 384, 3584, 8, (0, 1, 16, 64), "situ", 25.0),
        ("TP-SiTU-unclamped", 16, 0, 16, 256, 512, 4, (8,), "situ", None),
        ("TP-SiLU", 16, 0, 16, 384, 512, 4, (1, 17), "silu", None),
        ("EP-SiTU", 16, 16, 64, 3072, 3584, 16, (1, 16, 64), "situ", 25.0),
    ]

    for name, e_loc, offset, e_tot, inter, h, top_k, t_list, act, lin_beta in cases:
        w1 = torch.randn((e_loc, inter, h), dtype=torch.bfloat16, device=dev) * (h ** -0.5)
        w3 = torch.randn((e_loc, inter, h), dtype=torch.bfloat16, device=dev) * (h ** -0.5)
        w2 = torch.randn((e_loc, h, inter), dtype=torch.bfloat16, device=dev) * (inter ** -0.5)
        w13_q, w13_sf, w2_q, w2_sf = ops.pack_mxfp4_moe_weights(w1, w3, w2, swizzled=True)

        for t in t_list:
            x = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
            logits = torch.randn((t, e_tot), dtype=torch.float32, device=dev)
            topk_w, topk_ids = ops.moe_topk_routing(
                logits, top_k, scoring_func="sigmoid", renormalize=True, routed_scaling_factor=2.446
            )

            out_pre = ops.mxfp4_moe_prefill(
                x, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf,
                expert_offset=offset, activation=act, beta=4.0, linear_beta=lin_beta,
            )
            out_dec = ops.mxfp4_moe_decode(
                x, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
                topk_weights=topk_w, expert_offset=offset, activation=act, beta=4.0, linear_beta=lin_beta,
                combine=True,
            )
            ref = latent_moe_routed_ref(
                x, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf,
                expert_offset=offset, activation=act, beta=4.0, linear_beta=lin_beta,
                swizzled=True,
            )
            if t == 0:
                assert out_pre.shape == (0, h) and out_dec.shape == (0, h)
                continue

            # Prefill matches latent_moe_routed_ref (same BF16 FC1 boundary)
            _assert_parity(out_pre, ref, f"{name} T={t} prefill vs ref", l2_thr=2e-3, max_abs_rel=0.05, max_abs_floor=2e-2)

            # Decode (keeps FP32 FC1 -> activation without BF16 rounding) agrees closely with FP32 ref
            _assert_parity(out_dec, ref, f"{name} T={t} decode vs ref", l2_thr=2.5e-2, max_abs_rel=0.30, max_abs_floor=6e-2)

            # Also verify pre-quantized MXFP8 input + combine=False deferred-finalize exact match!
            x_fp8, x_sf_lin = ops.mxfp8_quant(x, swizzled=False)
            slots, tmap = ops.mxfp4_moe_decode(
                x_fp8, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
                x_sf=x_sf_lin, expert_offset=offset, activation=act, beta=4.0, linear_beta=lin_beta,
                combine=False,
            )
            out_dec_deferred = ops.moe_unpermute_combine(slots, topk_w, token_map=tmap)
            assert torch.equal(out_dec, out_dec_deferred), f"{name} T={t}: deferred combine mismatch"

    print("[PASS] test_mxfp4_moe_prefill_and_decode_tp_ep")


def test_kimi_k31p_full_shapes_and_edges() -> None:
    """Verify full Kimi K3.1 Pro TP8 (E=896, I=384) & EP8 (E=112, I=3072), T=300 > 256, all-miss, hotspot."""
    torch.manual_seed(802)
    dev = torch.device("cuda")
    h, top_k = 3584, 16

    # 1. Full Kimi K3.1 Pro TP8 weights: E=896, I=384, H=3584 (~1.94 GB MXFP4 packed!)
    w13_q = torch.randint(0, 256, (896, 768, h // 2), dtype=torch.uint8, device=dev)
    w13_sf = torch.randint(120, 126, (896, 768, h // 32), dtype=torch.uint8, device=dev)
    w2_q = torch.randint(0, 256, (896, h, 384 // 2), dtype=torch.uint8, device=dev)
    w2_sf = torch.randint(120, 126, (896, h, 384 // 32), dtype=torch.uint8, device=dev)

    # T = 300 > 256 proves kMaxM cap is lifted on full E=896 TP8!
    for t in (1, 16, 300):
        x = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
        logits = torch.randn((t, 896), dtype=torch.float32, device=dev)
        bias = torch.randn((896,), dtype=torch.float32, device=dev) * 0.05
        topk_w, topk_ids = ops.moe_topk_routing(logits, top_k, e_score_correction_bias=bias, routed_scaling_factor=2.446)

        out_pre = ops.mxfp4_moe_prefill(x, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf, expert_offset=0)
        out_dec = ops.mxfp4_moe_decode(x, topk_ids, w13_q, w13_sf, w2_q, w2_sf, topk_weights=topk_w, expert_offset=0)
        _assert_parity(out_dec, out_pre, f"K3 TP8 T={t} dec vs pre", l2_thr=3e-2, max_abs_rel=0.30)
        if t <= 16:
            ref_tp = latent_moe_routed_ref(x, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf, expert_offset=0, swizzled=True)
            _assert_parity(out_pre, ref_tp, f"K3 TP8 T={t} pre vs ref", l2_thr=2e-3, max_abs_rel=0.05)
            _assert_parity(out_dec, ref_tp, f"K3 TP8 T={t} dec vs ref", l2_thr=3e-2, max_abs_rel=0.30)

    del w13_q, w13_sf, w2_q, w2_sf

    # 2. Full Kimi K3.1 Pro EP8 weights: E_local=112, offset=336, I=3072, H=3584 (~1.94 GB MXFP4)
    w13_q = torch.randint(0, 256, (112, 6144, h // 2), dtype=torch.uint8, device=dev)
    w13_sf = torch.randint(120, 126, (112, 6144, h // 32), dtype=torch.uint8, device=dev)
    w2_q = torch.randint(0, 256, (112, h, 3072 // 2), dtype=torch.uint8, device=dev)
    w2_sf = torch.randint(120, 126, (112, h, 3072 // 32), dtype=torch.uint8, device=dev)

    for t in (1, 32, 300):
        x = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
        logits = torch.randn((t, 896), dtype=torch.float32, device=dev)
        topk_w, topk_ids = ops.moe_topk_routing(logits, top_k, routed_scaling_factor=2.446)
        out_pre = ops.mxfp4_moe_prefill(x, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf, expert_offset=336)
        out_dec = ops.mxfp4_moe_decode(x, topk_ids, w13_q, w13_sf, w2_q, w2_sf, topk_weights=topk_w, expert_offset=336)
        _assert_parity(out_dec, out_pre, f"K3 EP8 T={t} dec vs pre", l2_thr=3e-2, max_abs_rel=0.30)
        if t == 1:
            ref_ep = latent_moe_routed_ref(x, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf, expert_offset=336, swizzled=True)
            _assert_parity(out_pre, ref_ep, f"K3 EP8 T={t} pre vs ref", l2_thr=2e-3, max_abs_rel=0.05)
            _assert_parity(out_dec, ref_ep, f"K3 EP8 T={t} dec vs ref", l2_thr=3e-2, max_abs_rel=0.30)

    # All-miss EP (zero local experts hit) -> exact 0 output, no hang!
    x_miss = torch.randn((16, h), dtype=torch.bfloat16, device=dev)
    ids_miss = torch.zeros((16, top_k), dtype=torch.int32, device=dev)  # expert 0 < offset=336
    w_miss = torch.full((16, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
    out_miss_pre = ops.mxfp4_moe_prefill(x_miss, ids_miss, w_miss, w13_q, w13_sf, w2_q, w2_sf, expert_offset=336)
    out_miss_dec = ops.mxfp4_moe_decode(
        x_miss, ids_miss, w13_q, w13_sf, w2_q, w2_sf, topk_weights=w_miss, expert_offset=336
    )
    assert (out_miss_pre == 0).all() and (out_miss_dec == 0).all(), "all-miss EP must return exact 0"

    # Single-expert hotspot (all 64 tokens hit expert 336 -> forces multi-chunk virtual experts!)
    x_hot = torch.randn((64, h), dtype=torch.bfloat16, device=dev) * 0.5
    ids_hot = torch.full((64, top_k), 336, dtype=torch.int32, device=dev)
    w_hot = torch.full((64, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
    out_hot_pre = ops.mxfp4_moe_prefill(x_hot, ids_hot, w_hot, w13_q, w13_sf, w2_q, w2_sf, expert_offset=336)
    out_hot_dec = ops.mxfp4_moe_decode(
        x_hot, ids_hot, w13_q, w13_sf, w2_q, w2_sf, topk_weights=w_hot, expert_offset=336
    )
    ref_hot = latent_moe_routed_ref(x_hot, ids_hot, w_hot, w13_q, w13_sf, w2_q, w2_sf, expert_offset=336, swizzled=True)
    _assert_parity(out_hot_pre, ref_hot, "single-expert hotspot pre vs ref", l2_thr=2e-3, max_abs_rel=0.05)
    _assert_parity(out_hot_dec, ref_hot, "single-expert hotspot dec vs ref", l2_thr=3e-2, max_abs_rel=0.30)
    print("[PASS] test_kimi_k31p_full_shapes_and_edges")


def test_full_latent_moe_layer_cuda_graphs() -> None:
    """Capture complete Kimi K3.1 Pro Latent MoE layer (Decode & Prefill) in CUDA Graphs."""
    torch.manual_seed(803)
    dev = torch.device("cuda")
    t, h_in, h_lat, e_tot, e_loc, offset, inter, top_k = 16, 7168, 3584, 896, 112, 112, 3072, 16

    x_in = torch.randn((t, h_in), dtype=torch.bfloat16, device=dev)
    x_lat = torch.randn((t, h_lat), dtype=torch.bfloat16, device=dev) * 0.5
    w_gate = torch.randn((e_tot, h_in), dtype=torch.bfloat16, device=dev) * (h_in ** -0.5)
    bias = torch.randn((e_tot,), dtype=torch.float32, device=dev) * 0.05
    norm_w = torch.ones((h_lat,), dtype=torch.bfloat16, device=dev)

    w13_q = torch.randint(0, 256, (e_loc, 2 * inter, h_lat // 2), dtype=torch.uint8, device=dev)
    w13_sf = torch.randint(120, 126, (e_loc, 2 * inter, h_lat // 32), dtype=torch.uint8, device=dev)
    w2_q = torch.randint(0, 256, (e_loc, h_lat, inter // 2), dtype=torch.uint8, device=dev)
    w2_sf = torch.randint(120, 126, (e_loc, h_lat, inter // 32), dtype=torch.uint8, device=dev)

    logits = torch.empty((t, e_tot), dtype=torch.float32, device=dev)
    topk_w = torch.empty((t, top_k), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((t, top_k), dtype=torch.int32, device=dev)
    routed_dec = torch.empty((t, h_lat), dtype=torch.bfloat16, device=dev)
    normed_dec = torch.empty((t, h_lat), dtype=torch.bfloat16, device=dev)

    def run_decode_layer() -> None:
        ops.moe_router_gemm(x_in, w_gate, out=logits)
        ops.moe_topk_routing(
            logits, top_k, e_score_correction_bias=bias, routed_scaling_factor=2.446,
            out_weights=topk_w, out_ids=topk_ids,
        )
        ops.mxfp4_moe_decode(
            x_lat, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
            topk_weights=topk_w, expert_offset=offset, out=routed_dec,
        )
        ops.rmsnorm(routed_dec, norm_w, eps=1e-5, out=normed_dec)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run_decode_layer()
    torch.cuda.current_stream().wait_stream(s)

    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec, stream=s):
        run_decode_layer()

    for step in range(3):
        x_in.copy_(torch.randn_like(x_in))
        x_lat.copy_(torch.randn_like(x_lat) * 0.5)
        g_dec.replay()
        torch.cuda.synchronize()
        # Cross-check against FP32 latent_moe_routed_ref on the mutated inputs!
        ref_r = latent_moe_routed_ref(
            x_lat, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf, expert_offset=offset, swizzled=True
        )
        ref_norm = ops.rmsnorm(ref_r, norm_w, eps=1e-5)
        _assert_parity(normed_dec, ref_norm, f"Decode CUDA Graph step {step} vs ref", l2_thr=3e-2, max_abs_rel=0.30)

    # Also capture Prefill path in a CUDA Graph and replay with mutated inputs!
    routed_pre = torch.empty((t, h_lat), dtype=torch.bfloat16, device=dev)

    def run_prefill_layer() -> None:
        ops.moe_router_gemm(x_in, w_gate, out=logits)
        ops.moe_topk_routing(
            logits, top_k, e_score_correction_bias=bias, routed_scaling_factor=2.446,
            out_weights=topk_w, out_ids=topk_ids,
        )
        ops.mxfp4_moe_prefill(
            x_lat, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf,
            expert_offset=offset, out=routed_pre,
        )

    with torch.cuda.stream(s):
        for _ in range(2):
            run_prefill_layer()
    torch.cuda.current_stream().wait_stream(s)

    g_pre = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pre, stream=s):
        run_prefill_layer()

    for step in range(2):
        x_in.copy_(torch.randn_like(x_in))
        x_lat.copy_(torch.randn_like(x_lat) * 0.5)
        g_pre.replay()
        torch.cuda.synchronize()
        ref_r = latent_moe_routed_ref(
            x_lat, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf, expert_offset=offset, swizzled=True
        )
        _assert_parity(routed_pre, ref_r, f"Prefill CUDA Graph step {step} vs ref", l2_thr=2e-3, max_abs_rel=0.05)

    # Regression (P0-1 / P1-1): Multi-bucket CUDA Graph capture + workspace growth + clear_workspaces
    # Must NOT use-after-free G1's workspace when G2 grows workspaces or clear_workspaces() runs!
    from laoyao_ops._core.workspace import clear_workspaces

    x_big = torch.randn((64, h_lat), dtype=torch.bfloat16, device=dev) * 0.5
    ids_big = torch.randint(0, e_tot, (64, top_k), dtype=torch.int32, device=dev)
    w_big = torch.full((64, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
    out_big = torch.empty((64, h_lat), dtype=torch.bfloat16, device=dev)
    with torch.cuda.stream(s):
        ops.mxfp4_moe_decode(
            x_big, ids_big, w13_q, w13_sf, w2_q, w2_sf,
            topk_weights=w_big, expert_offset=0, num_global_experts=e_tot, out=out_big,
        )
        ops.mxfp4_moe_prefill(
            x_big, ids_big, w_big, w13_q, w13_sf, w2_q, w2_sf, expert_offset=0, out=out_big,
        )
    torch.cuda.current_stream().wait_stream(s)
    clear_workspaces()
    torch.cuda.empty_cache()

    # Replaying earlier G_dec and G_pre after workspace growth + clear_workspaces must still be exact!
    x_in.copy_(torch.randn_like(x_in))
    x_lat.copy_(torch.randn_like(x_lat) * 0.5)
    g_dec.replay()
    g_pre.replay()
    torch.cuda.synchronize()
    ref_uaf = latent_moe_routed_ref(
        x_lat, topk_ids, topk_w, w13_q, w13_sf, w2_q, w2_sf, expert_offset=offset, swizzled=True
    )
    _assert_parity(routed_pre, ref_uaf, "Multi-bucket CUDA Graph pre vs ref", l2_thr=2e-3, max_abs_rel=0.05)
    _assert_parity(routed_dec, ref_uaf, "Multi-bucket CUDA Graph dec vs ref", l2_thr=3e-2, max_abs_rel=0.30)

    # Fail-fast on invalid num_global_experts < expert_offset + num_local_experts
    _assert_raises(
        ValueError,
        lambda: ops.mxfp4_moe_decode(
            x_lat, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
            topk_weights=topk_w, expert_offset=offset, num_global_experts=offset + e_loc - 1,
        ),
        "num_global_experts too small",
    )

    print("[PASS] test_full_latent_moe_layer_cuda_graphs")


def test_mxfp4_moe_decode_concurrent_aux_and_pdl() -> None:
    """Bug 2 regression: 148-CTA cooperative + dynamic FC1 mxfp4_moe_decode concurrent with
    heavy aux_stream GEMMs and PDL-enabled upstream rmsnorm (Eager & CUDA Graph)."""
    torch.manual_seed(804)
    dev = torch.device("cuda")
    t, h, e_loc, offset, e_tot, inter, top_k = 192, 3584, 112, 112, 896, 3072, 16

    x_raw = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
    norm_w = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    x_norm = torch.empty_like(x_raw)
    logits = torch.randn((t, e_tot), dtype=torch.float32, device=dev)
    topk_w, topk_ids = ops.moe_topk_routing(logits, top_k, routed_scaling_factor=2.446)

    w13_q = torch.randint(0, 256, (e_loc, 2 * inter, h // 2), dtype=torch.uint8, device=dev)
    w13_sf = torch.randint(120, 126, (e_loc, 2 * inter, h // 32), dtype=torch.uint8, device=dev)
    w2_q = torch.randint(0, 256, (e_loc, h, inter // 2), dtype=torch.uint8, device=dev)
    w2_sf = torch.randint(120, 126, (e_loc, h, inter // 32), dtype=torch.uint8, device=dev)
    out_dec = torch.empty((t, h), dtype=torch.bfloat16, device=dev)

    # Golden solo output
    ops.rmsnorm(x_raw, norm_w, eps=1e-5, out=x_norm)
    ref_dec = ops.mxfp4_moe_decode(
        x_norm, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
        topk_weights=topk_w, expert_offset=offset, num_global_experts=e_tot,
    ).clone()

    big_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    big_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    big_c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    main_stream = torch.cuda.current_stream(dev)
    ev_s, ev_e = torch.cuda.Event(), torch.cuda.Event()

    # Eager contention: 30 cycles of PDL rmsnorm -> cooperative mxfp4_moe_decode || 2x heavy GEMM
    for _ in range(30):
        ev_s.record(main_stream)
        aux_stream.wait_event(ev_s)
        with torch.cuda.stream(aux_stream):
            torch.mm(big_a, big_b, out=big_c)
            torch.mm(big_a, big_b, out=big_c)
            ev_e.record(aux_stream)
        ops.rmsnorm(x_raw, norm_w, eps=1e-5, out=x_norm)
        ops.mxfp4_moe_decode(
            x_norm, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
            topk_weights=topk_w, expert_offset=offset, num_global_experts=e_tot, out=out_dec,
        )
        main_stream.wait_event(ev_e)
    torch.cuda.synchronize(dev)
    assert torch.equal(out_dec, ref_dec), "Eager concurrent mxfp4_moe_decode output mismatch"

    # CUDA Graph contention replay alongside aux_stream heavy GEMM
    g = torch.cuda.CUDAGraph()
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(main_stream)
    with torch.cuda.stream(s_cap):
        ops.rmsnorm(x_raw, norm_w, eps=1e-5, out=x_norm)
        ops.mxfp4_moe_decode(
            x_norm, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
            topk_weights=topk_w, expert_offset=offset, num_global_experts=e_tot, out=out_dec,
        )
    main_stream.wait_stream(s_cap)
    with torch.cuda.graph(g, stream=s_cap):
        ops.rmsnorm(x_raw, norm_w, eps=1e-5, out=x_norm)
        ops.mxfp4_moe_decode(
            x_norm, topk_ids, w13_q, w13_sf, w2_q, w2_sf,
            topk_weights=topk_w, expert_offset=offset, num_global_experts=e_tot, out=out_dec,
        )

    for _ in range(15):
        ev_s.record(main_stream)
        aux_stream.wait_event(ev_s)
        with torch.cuda.stream(aux_stream):
            torch.mm(big_a, big_b, out=big_c)
            ev_e.record(aux_stream)
        g.replay()
        main_stream.wait_event(ev_e)
    torch.cuda.synchronize(dev)
    assert torch.equal(out_dec, ref_dec), "CUDA Graph concurrent mxfp4_moe_decode output mismatch"
    print("[PASS] test_mxfp4_moe_decode_concurrent_aux_and_pdl")


def main() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    status = ops.aot_status()
    assert status["loaded"] and len(status["kernels"]) == 93, f"Expected 93 AOT kernels, got {status}"
    test_mxfp4_grouped_gemm_prefill()
    test_mxfp4_moe_prefill_and_decode_tp_ep()
    test_kimi_k31p_full_shapes_and_edges()
    test_full_latent_moe_layer_cuda_graphs()
    test_mxfp4_moe_decode_concurrent_aux_and_pdl()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL MXFP4 LATENT MOE E2E TESTS PASSED!")


if __name__ == "__main__":
    main()
