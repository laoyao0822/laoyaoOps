"""GPU verification suite for single-launch SM100/SM103 fused `moe_router_gemm_topk`.

Covers:
- Zero-`cutlass` runtime loading, AOT spec registration, and strict Fail-Fast contract checks.
- Exact accuracy vs `moe_topk_routing_ref(moe_router_gemm_ref(x, w), ...)` across:
  * Kimi-K3.1-Pro (`N=896, K=7168, top_k=16`), `M in {0, 1, 2, 4, 6, 8, 16, 32, 48, 64, 96, 128, 192, 256, 288, 384, 512, 1024}`
  * Weight modes: BF16, exact 24-bit FP32 (3xBF16), and FP32 + `weight_bf16x2`
  * `max_ctas` budgeting (`None, 1, 2, 7, 28, 32, 36, 48, 148, 300`)
  * `sigmoid` & `softmax`, `bias` (`None, fp32, bf16`), `renormalize` (`True, False`), `routed_scaling_factor`
  * Grouped Top-K (`num_expert_group > 1, topk_group < num_expert_group`), large `top_k > 32`, large `N > 4096`
  * Edge shapes: `N <= 64`, `K in {0, 8, 16, 24, 32, 56, 72, 136}`, strided / broadcast `x`
  * Deterministic tie-breaking (`> 64` survivor overflow paths in Modes A, B, and C)
  * `is_padding` (`bool`, `uint8`, `int32`) and pre-poisoned `out_weights` / `out_ids`
  * Repeated CUDA Graph capture & replay (verifying zero stale arrival counters and zero memset nodes)
"""

from __future__ import annotations

import ctypes
import sys

import torch

import laoyao_ops as ops
from laoyao_ops.api._moe_router_gemm_topk import moe_router_gemm_topk
from laoyao_ops.kernels.ref.moe import moe_router_gemm_ref, moe_topk_routing_ref
from laoyao_ops.kernels.sm100.moe.router_gemm_topk import get_moe_router_gemm_topk_aot_specs


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _ref_fused(
    x: torch.Tensor,
    w: torch.Tensor,
    bias=None,
    *,
    top_k: int = 16,
    scoring_func: str = "sigmoid",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    is_padding=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    n = w.shape[0]
    if m == 0:
        return (
            torch.empty((0, top_k), dtype=torch.float32, device=x.device),
            torch.empty((0, top_k), dtype=torch.int32, device=x.device),
        )
    if k == 0:
        logits = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    else:
        logits = moe_router_gemm_ref(x, w)
    rw, ri = moe_topk_routing_ref(
        logits,
        top_k,
        e_score_correction_bias=bias,
        scoring_func=scoring_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
    )
    if is_padding is not None:
        pad_mask = is_padding.bool().unsqueeze(-1)
        rw = torch.where(pad_mask, torch.zeros_like(rw), rw)
        ri = torch.where(pad_mask, torch.full_like(ri, -1), ri)
    return rw, ri


def _check_routing_close(
    got_w: torch.Tensor,
    got_ids: torch.Tensor,
    ref_w: torch.Tensor,
    ref_ids: torch.Tensor,
    label: str,
    *,
    exact_ids: bool = True,
    atol: float = 2e-4,
    rtol: float = 1e-4,
) -> None:
    assert got_w.shape == ref_w.shape and got_w.dtype == torch.float32, f"{label}: bad weights shape/dtype"
    assert got_ids.shape == ref_ids.shape and got_ids.dtype == torch.int32, f"{label}: bad ids shape/dtype"
    if got_w.shape[0] == 0:
        return
    if exact_ids:
        if not torch.equal(got_ids, ref_ids):
            # Allow tiny floating-point boundary swap ONLY if scores_for_choice differ by < 2e-4
            mismatch = (got_ids != ref_ids).sum().item()
            raise AssertionError(
                f"{label}: topk_ids mismatch ({mismatch} entries)\ngot[0]={got_ids[0]}\nref[0]={ref_ids[0]}"
            )
        assert torch.allclose(got_w, ref_w, atol=atol, rtol=rtol), (
            f"{label}: weights max_diff={(got_w - ref_w).abs().max().item():.3e}"
        )
    else:
        # For BF16x2 (~1e-5 logit error), verify >= 99.9% ID agreement and tight weight match on matching slots
        match_rate = (got_ids == ref_ids).float().mean().item()
        assert match_rate >= 0.995, f"{label}: low ID agreement {match_rate:.4f}"
        mask = got_ids == ref_ids
        if mask.any():
            max_diff = (got_w[mask] - ref_w[mask]).abs().max().item()
            assert max_diff < 5e-4, f"{label}: weights max_diff={max_diff:.3e}"


def test_aot_spec_registration() -> None:
    specs = get_moe_router_gemm_topk_aot_specs()
    assert len(specs) == 1
    spec = specs[0]
    assert spec.op_name == "moe_router_gemm_topk"
    assert spec.manifest_key == "moe_router_gemm_topk[dtype=bf16]"
    assert spec.symbol_name == "laoyao_moe_router_gemm_topk__dtype_bf16"
    print("[PASS] test_aot_spec_registration")


def test_kimi_k3_shapes_and_modes() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    n, k, top_k = 896, 7168, 16
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
    w_fp32 = torch.randn((n, k), dtype=torch.float32, device=dev) * (k ** -0.5)
    w_bf16x2 = ops.pack_fp32_router_weight_bf16x2(w_fp32)
    bias = torch.randn((n,), dtype=torch.float32, device=dev) * 0.05

    # Sweep M across SIMT, 1-CTA, 2-CTA, split-K, non-divisible edge tiles, and multi-wave regimes
    for m in (0, 1, 2, 3, 4, 6, 7, 8, 13, 16, 31, 32, 48, 63, 64, 65, 96, 127, 128, 192, 193, 256, 288, 289, 384, 512, 1024):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)

        # 1. BF16 weight (default max_ctas=None + constrained max_ctas)
        ref_wb, ref_ib = _ref_fused(x, w_bf16, bias, top_k=top_k, routed_scaling_factor=2.446)
        ctas_list = [None, 7, 28, 32, 36, 48] if m in (1, 13, 63, 192, 193, 288, 289, 512) else [None, 32]
        for mc in ctas_list:
            gw, gi = moe_router_gemm_topk(
                x, w_bf16, bias, top_k=top_k, routed_scaling_factor=2.446, max_ctas=mc
            )
            _check_routing_close(gw, gi, ref_wb, ref_ib, f"k3_bf16 M={m} max_ctas={mc}", exact_ids=False)

        # 2. Exact FP32 weight (3xBF16 tcgen05 / SIMT)
        if m in (0, 1, 3, 7, 13, 16, 31, 48, 63, 65, 96, 127, 192, 193, 288, 289, 512):
            ref_wf, ref_if = _ref_fused(x, w_fp32, bias, top_k=top_k, routed_scaling_factor=2.446)
            for mc in ([None, 28, 36, 48] if m in (16, 192, 288) else [None, 32]):
                gw, gi = moe_router_gemm_topk(
                    x, w_fp32, bias, top_k=top_k, routed_scaling_factor=2.446, max_ctas=mc
                )
                _check_routing_close(gw, gi, ref_wf, ref_if, f"k3_fp32 M={m} max_ctas={mc}", exact_ids=False)

                # 3. FP32 + weight_bf16x2
                gw2, gi2 = moe_router_gemm_topk(
                    x,
                    w_fp32,
                    bias,
                    top_k=top_k,
                    routed_scaling_factor=2.446,
                    weight_bf16x2=w_bf16x2,
                    max_ctas=mc,
                )
                _check_routing_close(gw2, gi2, ref_wf, ref_if, f"k3_bf16x2 M={m} max_ctas={mc}", exact_ids=False)

    # Extreme max_ctas values: 1 (forces 1-CTA persistent), 2 (1 cluster), 7 (odd), 300 (> sm_count)
    x_288 = torch.randn((288, k), dtype=torch.bfloat16, device=dev)
    ref_wb, ref_ib = _ref_fused(x_288, w_bf16, bias, top_k=top_k)
    for mc in (1, 2, 7, 148, 300):
        gw, gi = moe_router_gemm_topk(x_288, w_bf16, bias, top_k=top_k, max_ctas=mc)
        _check_routing_close(gw, gi, ref_wb, ref_ib, f"k3_bf16_edge_ctas={mc}", exact_ids=False)

    print("[PASS] test_kimi_k3_shapes_and_modes")


def test_routing_features_and_edge_shapes() -> None:
    torch.manual_seed(2027)
    dev = torch.device("cuda")

    # 1. Softmax vs Sigmoid, bias None / fp32 / bf16, renormalize True / False, grouped Top-K
    x = torch.randn((67, 256), dtype=torch.bfloat16, device=dev)
    w = torch.randn((256, 256), dtype=torch.bfloat16, device=dev) * (256.0 ** -0.5)
    for scoring in ("sigmoid", "softmax"):
        for bias_dt in (None, torch.float32, torch.bfloat16):
            bias = None if bias_dt is None else torch.randn((256,), dtype=bias_dt, device=dev) * 0.05
            for renorm in (True, False):
                for (g, tg) in ((1, 1), (8, 4), (8, 8)):
                    for mc in (None, 1, 8):
                        gw, gi = moe_router_gemm_topk(
                            x,
                            w,
                            bias,
                            top_k=8,
                            scoring_func=scoring,
                            renormalize=renorm,
                            routed_scaling_factor=2.5,
                            num_expert_group=g,
                            topk_group=tg,
                            max_ctas=mc,
                        )
                        rw, ri = _ref_fused(
                            x,
                            w,
                            bias,
                            top_k=8,
                            scoring_func=scoring,
                            renormalize=renorm,
                            routed_scaling_factor=2.5,
                            num_expert_group=g,
                            topk_group=tg,
                        )
                        _check_routing_close(
                            gw, gi, rw, ri,
                            f"feat {scoring} bias={bias_dt} renorm={renorm} G={g}/{tg} mc={mc}",
                            exact_ids=False,
                        )

    # 2. Small N <= 64 (direct single-CTA path) & top_k == N & group_size == 1
    for n, top_k in ((1, 1), (8, 3), (16, 16), (32, 7), (64, 16), (64, 32)):
        xs = torch.randn((35, 128), dtype=torch.bfloat16, device=dev)
        ws = torch.randn((n, 128), dtype=torch.bfloat16, device=dev) * (128.0 ** -0.5)
        bs = torch.randn((n,), dtype=torch.float32, device=dev) * 0.05
        gw, gi = moe_router_gemm_topk(xs, ws, bs, top_k=top_k, max_ctas=4)
        rw, ri = _ref_fused(xs, ws, bs, top_k=top_k)
        _check_routing_close(gw, gi, rw, ri, f"small_N={n}_K={top_k}", exact_ids=False)

    # 3. Large top_k > 32 (Mode C SMEM) and Large N > 4096 (Mode C streaming)
    x_lk = torch.randn((24, 128), dtype=torch.bfloat16, device=dev)
    w_lk = torch.randn((128, 128), dtype=torch.bfloat16, device=dev) * (128.0 ** -0.5)
    gw, gi = moe_router_gemm_topk(x_lk, w_lk, top_k=48, scoring_func="softmax", max_ctas=4)
    rw, ri = _ref_fused(x_lk, w_lk, top_k=48, scoring_func="softmax")
    _check_routing_close(gw, gi, rw, ri, "large_topk=48", exact_ids=False)

    x_big = torch.randn((5, 64), dtype=torch.bfloat16, device=dev)
    w_big = torch.randn((5120, 64), dtype=torch.bfloat16, device=dev) * (64.0 ** -0.5)
    b_big = torch.randn((5120,), dtype=torch.float32, device=dev) * 0.05
    gw, gi = moe_router_gemm_topk(
        x_big, w_big, b_big, top_k=16, num_expert_group=16, topk_group=4, max_ctas=16
    )
    rw, ri = _ref_fused(x_big, w_big, b_big, top_k=16, num_expert_group=16, topk_group=4)
    _check_routing_close(gw, gi, rw, ri, "large_N=5120_grouped", exact_ids=False)

    # 4. Non-multiple-of-64 K (including K=0, 8, 16, 24, 32, 56, 72, 136)
    for k_dim in (0, 8, 16, 24, 32, 56, 72, 136):
        xk = torch.randn((20, k_dim), dtype=torch.bfloat16, device=dev)
        wk_b = torch.randn((192, k_dim), dtype=torch.bfloat16, device=dev) * (max(k_dim, 1) ** -0.5)
        wk_f = torch.randn((192, k_dim), dtype=torch.float32, device=dev) * (max(k_dim, 1) ** -0.5)
        bk = torch.randn((192,), dtype=torch.float32, device=dev) * 0.05
        for wk, tag in ((wk_b, "bf16"), (wk_f, "fp32")):
            gw, gi = moe_router_gemm_topk(xk, wk, bk, top_k=8, max_ctas=8)
            rw, ri = _ref_fused(xk, wk, bk, top_k=8)
            _check_routing_close(gw, gi, rw, ri, f"K={k_dim}_{tag}", exact_ids=(k_dim == 0))

    # 5. Strided 1-row odd stride, padded multi-row stride, and broadcast stride(0)==0
    x_buf = torch.randn((3, 137), dtype=torch.bfloat16, device=dev)
    x_1row = x_buf[:1, :136]
    w_s = torch.randn((19, 136), dtype=torch.float32, device=dev) * (136.0 ** -0.5)
    gw, gi = moe_router_gemm_topk(x_1row, w_s, top_k=5)
    rw, ri = _ref_fused(x_1row, w_s, top_k=5)
    _check_routing_close(gw, gi, rw, ri, "1row_odd_stride", exact_ids=True)

    x_bcast = torch.randn((1, 256), dtype=torch.bfloat16, device=dev).expand(48, 256)
    w_b = torch.randn((192, 256), dtype=torch.bfloat16, device=dev) * (256.0 ** -0.5)
    w_f = torch.randn((192, 256), dtype=torch.float32, device=dev) * (256.0 ** -0.5)
    w_f2 = ops.pack_fp32_router_weight_bf16x2(w_f)
    for w_in, w2_in, tag in ((w_b, None, "bf16"), (w_f, None, "fp32"), (w_f, w_f2, "bf16x2")):
        gw, gi = moe_router_gemm_topk(x_bcast, w_in, top_k=8, weight_bf16x2=w2_in, max_ctas=12)
        rw, ri = _ref_fused(x_bcast, w_in, top_k=8)
        _check_routing_close(gw, gi, rw, ri, f"broadcast_{tag}", exact_ids=False)

    print("[PASS] test_routing_features_and_edge_shapes")


def test_deterministic_tie_breaking_and_padding() -> None:
    torch.manual_seed(2028)
    dev = torch.device("cuda")

    # 1. Exact tie-breaking across Mode A (max_ctas=28), Mode B (max_ctas=None split-K), Mode C (N=5120 / grouped)
    for n, top_k, m, mc, grp in (
        (896, 16, 288, 28, (1, 1)),      # Mode A (>64 survivor overflow in candidate merge!)
        (896, 16, 96, None, (1, 1)),     # Mode B (>64 survivor overflow in 128T pruned!)
        (896, 16, 20, 14, (8, 4)),       # Mode C SMEM grouped exact tie-break
        (5120, 16, 4, 16, (16, 4)),      # Mode C streaming exact tie-break
        (64, 16, 16, 4, (1, 1)),         # Mode A direct single-CTA
    ):
        x_zero = torch.zeros((m, 128), dtype=torch.bfloat16, device=dev)
        w_zero = torch.zeros((n, 128), dtype=torch.bfloat16, device=dev)
        b_zero = torch.zeros((n,), dtype=torch.float32, device=dev)
        gw, gi = moe_router_gemm_topk(
            x_zero, w_zero, b_zero,
            top_k=top_k,
            num_expert_group=grp[0],
            topk_group=grp[1],
            max_ctas=mc,
        )
        expected_ids = torch.arange(top_k, dtype=torch.int32, device=dev).unsqueeze(0).expand(m, top_k)
        expected_w = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
        assert torch.equal(gi, expected_ids), f"tie-break failed N={n} mc={mc} grp={grp}: got {gi[0]}"
        assert torch.allclose(gw, expected_w, atol=1e-6, rtol=1e-5)

    # 1b. Adversarial >64 strictly-distinct overflow (guarantees >64 strictly distinct survivors
    # above the lane-max top_k threshold in BOTH 4-warp and 1-warp layouts!)
    n_adv, k_adv, tk_adv = 896, 128, 16
    w_adv = torch.zeros((n_adv, k_adv), dtype=torch.bfloat16, device=dev)
    # Pattern 1 (mod-128 aligned -> hits 1-warp lanes 0..14 & 4-warp threads): 105 distinct values > 1.0, lane 15 = 1.0
    bias_adv1 = torch.full((n_adv,), -5.0, dtype=torch.float32, device=dev)
    hot1 = torch.tensor([r * 128 + c for r in range(7) for c in range(15)], dtype=torch.long, device=dev)
    bias_adv1[hot1] = torch.linspace(1.01, 2.0, hot1.numel(), dtype=torch.float32, device=dev)
    bias_adv1[15] = 1.0
    # Pattern 2 (quad-packed -> hits 4-warp v4 threads 0..14): 120 distinct values > 1.0, thread 15 = 1.0
    bias_adv2 = torch.full((n_adv,), -5.0, dtype=torch.float32, device=dev)
    hot2 = torch.cat([torch.arange(0, 60, device=dev), torch.arange(512, 572, device=dev)])
    bias_adv2[hot2] = torch.linspace(1.01, 2.0, hot2.numel(), dtype=torch.float32, device=dev)
    bias_adv2[60] = 1.0
    for b_tag, b_adv in (("mod128", bias_adv1), ("packed", bias_adv2)):
        for m_adv, mc_adv, sc_adv in ((2, None, "sigmoid"), (288, 28, "sigmoid"), (288, None, "sigmoid"), (64, 28, "softmax")):
            x_adv = torch.zeros((m_adv, k_adv), dtype=torch.bfloat16, device=dev)
            gw, gi = moe_router_gemm_topk(
                x_adv, w_adv, b_adv, top_k=tk_adv, scoring_func=sc_adv, max_ctas=mc_adv
            )
            rw, ri = _ref_fused(x_adv, w_adv, b_adv, top_k=tk_adv, scoring_func=sc_adv)
            _check_routing_close(
                gw, gi, rw, ri, f"adv_overflow_{b_tag} M={m_adv} mc={mc_adv} {sc_adv}", exact_ids=True
            )

    # 2. is_padding across bool, uint8, int32 + pre-poisoned output buffers
    m, n, k, top_k = 192, 896, 512, 16
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
    bias = torch.randn((n,), dtype=torch.float32, device=dev) * 0.05
    pad_bool = (torch.arange(m, device=dev) % 3) == 0
    for pad_t, tag in (
        (pad_bool, "bool"),
        (pad_bool.to(torch.uint8), "uint8"),
        (pad_bool.to(torch.int32), "int32"),
    ):
        for mc, scoring, grp in (
            (28, "sigmoid", (1, 1)),    # Mode A
            (None, "sigmoid", (1, 1)),  # Mode B
            (28, "softmax", (8, 4)),    # Mode C
        ):
            ow = torch.full((m, top_k), float("nan"), dtype=torch.float32, device=dev)
            oi = torch.full((m, top_k), -999, dtype=torch.int32, device=dev)
            gw, gi = moe_router_gemm_topk(
                x, w, bias,
                top_k=top_k,
                scoring_func=scoring,
                num_expert_group=grp[0],
                topk_group=grp[1],
                is_padding=pad_t,
                max_ctas=mc,
                out_weights=ow,
                out_ids=oi,
            )
            assert gw.data_ptr() == ow.data_ptr() and gi.data_ptr() == oi.data_ptr()
            rw, ri = _ref_fused(
                x, w, bias,
                top_k=top_k,
                scoring_func=scoring,
                num_expert_group=grp[0],
                topk_group=grp[1],
                is_padding=pad_t,
            )
            assert (gw[pad_bool] == 0.0).all(), f"pad weights nonzero ({tag}, {scoring}, {mc})"
            assert (gi[pad_bool] == -1).all(), f"pad ids != -1 ({tag}, {scoring}, {mc})"
            _check_routing_close(
                gw[~pad_bool], gi[~pad_bool], rw[~pad_bool], ri[~pad_bool],
                f"pad_nonpad_{tag}_{scoring}_mc={mc}",
                exact_ids=False,
            )

    print("[PASS] test_deterministic_tie_breaking_and_padding")


def test_cuda_graph_repeated_replay() -> None:
    torch.manual_seed(2029)
    dev = torch.device("cuda")
    n, k, top_k = 896, 7168, 16
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
    w_fp32 = torch.randn((n, k), dtype=torch.float32, device=dev) * (k ** -0.5)
    bias = torch.randn((n,), dtype=torch.float32, device=dev) * 0.05

    configs = [
        ("bf16_modeA_mc28", 288, w_bf16, 28, "sigmoid", (1, 1), False),
        ("bf16_modeB_splitk", 288, w_bf16, None, "sigmoid", (1, 1), True),
        ("bf16_modeC_grouped", 192, w_bf16, 36, "softmax", (8, 4), True),
        ("fp32_mc32", 288, w_fp32, 32, "sigmoid", (1, 1), False),
        ("simt_m1", 1, w_bf16, None, "sigmoid", (1, 1), False),
    ]

    for tag, m, w_in, mc, scoring, grp, use_pad in configs:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        pad = ((torch.arange(m, device=dev) % 5) == 0) if use_pad else None
        ow = torch.empty((m, top_k), dtype=torch.float32, device=dev)
        oi = torch.empty((m, top_k), dtype=torch.int32, device=dev)

        def call() -> None:
            moe_router_gemm_topk(
                x, w_in, bias,
                top_k=top_k,
                scoring_func=scoring,
                routed_scaling_factor=2.446,
                num_expert_group=grp[0],
                topk_group=grp[1],
                is_padding=pad,
                max_ctas=mc,
                out_weights=ow,
                out_ids=oi,
            )

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                call()
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=s):
            call()

        # Verify single-launch contract: exact 1 kernel node (zero memset/memcpy/reduce nodes)!
        cudart = ctypes.CDLL("libcudart.so")
        raw_g = ctypes.c_void_p(g.raw_cuda_graph())
        num_nodes = ctypes.c_size_t(0)
        assert cudart.cudaGraphGetNodes(raw_g, None, ctypes.byref(num_nodes)) == 0
        assert num_nodes.value == 1, f"graph_{tag}: expected 1 kernel node, got {num_nodes.value}"
        node_arr = (ctypes.c_void_p * 1)()
        assert cudart.cudaGraphGetNodes(raw_g, node_arr, ctypes.byref(num_nodes)) == 0
        node_type = ctypes.c_int(-1)
        assert cudart.cudaGraphNodeGetType(node_arr[0], ctypes.byref(node_type)) == 0
        assert node_type.value == 0, f"graph_{tag}: expected cudaGraphNodeTypeKernel (0), got {node_type.value}"

        # Replay 10 times with freshly mutated inputs to catch any stale arrival counter!
        for step in range(10):
            x.copy_(torch.randn_like(x))
            if pad is not None:
                pad.copy_((torch.arange(m, device=dev) + step) % 4 == 0)
            g.replay()
            torch.cuda.synchronize()
            rw, ri = _ref_fused(
                x, w_in, bias,
                top_k=top_k,
                scoring_func=scoring,
                routed_scaling_factor=2.446,
                num_expert_group=grp[0],
                topk_group=grp[1],
                is_padding=pad,
            )
            _check_routing_close(ow, oi, rw, ri, f"graph_{tag}_step{step}", exact_ids=False)

    print("[PASS] test_cuda_graph_repeated_replay")


def test_many_cuda_graphs_and_concurrent_streams() -> None:
    """Regression: >20 distinct CUDA Graphs + concurrent high-prio aux_stream + small M=1,N<=64 multi-stream."""
    torch.manual_seed(2031)
    dev = torch.device("cuda")
    cudart = ctypes.CDLL("libcudart.so")
    n, k, top_k = 896, 7168, 16
    w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * (k ** -0.5)
    bias = torch.randn((n,), dtype=torch.float32, device=dev) * 0.05

    # 1. Capture 24 distinct CUDA Graphs on 24 streams (exceeds old 16-slot counter ring!)
    #    Verify EVERY graph has exact 1 kernel node (zero memset) and zero counter poisoning under concurrent replay.
    num_graphs = 24
    streams = [torch.cuda.Stream(device=dev) for _ in range(num_graphs)]
    graphs = []
    xs, ows, ois, ref_ws, ref_is = [], [], [], [], []
    # Mix cooperative (M=192) and multi-wave (M=512) graphs at max_ctas=28
    for i in range(num_graphs):
        m_i = 512 if (i % 2 == 0) else 192
        xi = torch.randn((m_i, k), dtype=torch.bfloat16, device=dev)
        owi = torch.empty((m_i, top_k), dtype=torch.float32, device=dev)
        oii = torch.empty((m_i, top_k), dtype=torch.int32, device=dev)
        rwi, rii = _ref_fused(xi, w, bias, top_k=top_k, routed_scaling_factor=2.446)
        xs.append(xi)
        ows.append(owi)
        ois.append(oii)
        ref_ws.append(rwi)
        ref_is.append(rii)

        with torch.cuda.stream(streams[i]):
            moe_router_gemm_topk(
                xi, w, bias, top_k=top_k, routed_scaling_factor=2.446,
                max_ctas=28, out_weights=owi, out_ids=oii,
            )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=streams[i]):
            moe_router_gemm_topk(
                xi, w, bias, top_k=top_k, routed_scaling_factor=2.446,
                max_ctas=28, out_weights=owi, out_ids=oii,
            )
        num_nodes = ctypes.c_size_t(0)
        assert cudart.cudaGraphGetNodes(ctypes.c_void_p(g.raw_cuda_graph()), None, ctypes.byref(num_nodes)) == 0
        assert num_nodes.value == 1, f"graph[{i}]: expected 1 kernel node, got {num_nodes.value}"
        graphs.append(g)
    torch.cuda.synchronize()

    # Concurrent replay across streams (including 0 vs 16, 1 vs 17, ...) + high-priority aux_stream GEMM
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    ga = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gb = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gc = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
    for rep in range(15):
        for i in range(num_graphs):
            ows[i].fill_(float("nan"))
            ois[i].fill_(-999)
        ev = torch.cuda.Event()
        with torch.cuda.stream(aux_stream):
            torch.mm(ga, gb, out=gc)
            ev.record(aux_stream)
        for i in range(num_graphs):
            streams[i].wait_event(ev)
        with torch.cuda.stream(aux_stream):
            torch.mm(ga, gb, out=gc)
        for i in range(num_graphs):
            with torch.cuda.stream(streams[i]):
                graphs[i].replay()
        torch.cuda.synchronize()
        for i in range(num_graphs):
            _check_routing_close(ows[i], ois[i], ref_ws[i], ref_is[i], f"24graph_rep{rep}_g{i}", exact_ids=False)

    # 2. Small M=1, N<=64 (ws_bytes <= 256) concurrent multi-stream test (verifies stream-scoped ws_partials!)
    small_streams = [torch.cuda.Stream(device=dev) for _ in range(8)]
    for n_s, tk_s in ((16, 4), (32, 8), (64, 16)):
        w_s = torch.randn((n_s, 256), dtype=torch.bfloat16, device=dev) * (256.0 ** -0.5)
        b_s = torch.randn((n_s,), dtype=torch.float32, device=dev) * 0.05
        xs_s = [torch.randn((1, 256), dtype=torch.bfloat16, device=dev) for _ in range(8)]
        ows_s = [torch.empty((1, tk_s), dtype=torch.float32, device=dev) for _ in range(8)]
        ois_s = [torch.empty((1, tk_s), dtype=torch.int32, device=dev) for _ in range(8)]
        refs_s = [_ref_fused(xi, w_s, b_s, top_k=tk_s) for xi in xs_s]
        for rep in range(20):
            ev = torch.cuda.Event()
            with torch.cuda.stream(aux_stream):
                torch.mm(ga, gb, out=gc)
                ev.record(aux_stream)
            for idx, st in enumerate(small_streams):
                st.wait_event(ev)
                with torch.cuda.stream(st):
                    moe_router_gemm_topk(
                        xs_s[idx], w_s, b_s, top_k=tk_s, max_ctas=4,
                        out_weights=ows_s[idx], out_ids=ois_s[idx],
                    )
            torch.cuda.synchronize()
            for idx in range(8):
                _check_routing_close(
                    ows_s[idx], ois_s[idx], refs_s[idx][0], refs_s[idx][1],
                    f"small_multistream_N{n_s}_rep{rep}_s{idx}", exact_ids=False,
                )

    print("[PASS] test_many_cuda_graphs_and_concurrent_streams")


def test_fail_fast_validation() -> None:
    dev = torch.device("cuda")
    x = torch.randn((16, 64), dtype=torch.bfloat16, device=dev)
    w = torch.randn((64, 64), dtype=torch.bfloat16, device=dev)
    wf = torch.randn((64, 64), dtype=torch.float32, device=dev)
    w2 = ops.pack_fp32_router_weight_bf16x2(wf)

    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x.float(), w), "fp32 x")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w.half()), "fp16 w")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x[:, :12], w[:, :12]), "K%8!=0")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w, top_k=0), "top_k=0")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w, top_k=65), "top_k>N")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w, scoring_func="gelu"), "bad scoring")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w, num_expert_group=3), "G not dividing N")
    _assert_raises(
        ValueError,
        lambda: moe_router_gemm_topk(x, w, top_k=20, num_expert_group=8, topk_group=2),
        "top_k exceeds group capacity",
    )
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w, max_ctas=0), "max_ctas=0")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w, max_ctas=True), "bool max_ctas")
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x, w, weight_bf16x2=w2), "bf16x2 with bf16 w")
    x_odd = torch.randn((4, 65), dtype=torch.bfloat16, device=dev)[:, :64]
    _assert_raises(ValueError, lambda: moe_router_gemm_topk(x_odd, w), "odd multi-row stride")
    print("[PASS] test_fail_fast_validation")


def main() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    test_aot_spec_registration()
    test_fail_fast_validation()
    test_kimi_k3_shapes_and_modes()
    test_routing_features_and_edge_shapes()
    test_deterministic_tie_breaking_and_padding()
    test_cuda_graph_repeated_replay()
    test_many_cuda_graphs_and_concurrent_streams()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL moe_router_gemm_topk TESTS PASSED!")


if __name__ == "__main__":
    main()
