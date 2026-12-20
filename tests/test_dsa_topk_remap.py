"""GPU E2E verification suite for DSA Top-K Selection, Fused MQA+Top-K Prefill, and Sparse MLA Index Remap.

Covers:
1. `dsa_topk_select`:
   - FP32 & BF16 logits (including row-strided slices)
   - K in {64, 512, 1024, 2048} and non-power-of-2 K
   - Short-context bypass (L == 0, L < K, L == K)
   - Medium & long contexts (L = 4096, 32768, 65536) across both SM103 DSMEM cluster
     (T = 1, 4, 16) and 1-CTA (T = 128) regimes
   - NaN canonicalization (scattered NaNs, half-NaN, all-NaN rows)
   - Exact deterministic smallest-index tie breaking (all-equal, constant, K-boundary ties)
   - Prefill [row_starts, row_ends) with non-zero starts & OOB clamping
   - Empty T == 0 batch, fail-fast contract checks, CUDA Graph capture + mutated replay
2. `dsa_fused_mqa_topk_prefill`:
   - FP8 (UE8M0x4 k_scales with optional q_scales, and FP32 k_scales)
   - MXFP4 (packed E2M1FN uint8 + UE8M0x4 q_scales & k_scales)
   - K in {512, 1024, 2048}, short context (<= K) and long context (4096..65536)
   - Ragged multi-sequence causal/windowed [cu_seqlen_ks, cu_seqlen_ke)
   - Adversarial constant / all-ties inputs forcing Pass 3 streaming exact recovery
   - Empty M == 0 / N == 0, fail-fast checks, CUDA Graph capture + replay + workspace UAF check
3. `sparse_mla_index_remap`:
   - compact_to_front=True and False
   - Scattered -1s, OOB logical indices, negative/OOB req_ids
   - idx_mapping indirection, custom block_stride_rows, non-power-of-2 block_size
   - Strided block_table / topk_indices, exact in-place remap, K=0, T=0
   - Chained `dsa_topk_select -> sparse_mla_index_remap` PDL CUDA Graph capture + replay
"""

from __future__ import annotations

import sys

import torch

from laoyao_ops import (
    KVCacheFormat,
    aot_status,
    dsa_fused_mqa_topk_prefill,
    dsa_topk_select,
    sparse_mla_index_remap,
)
from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.kernels.ref import (
    dsa_fused_mqa_topk_prefill_ref,
    dsa_mqa_scores_ref,
    dsa_topk_select_ref,
    sparse_mla_index_remap_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _assert_topk_exact_set(
    got: torch.Tensor,
    ref: torch.Tensor,
    lengths: list[int],
    top_k: int,
    label: str,
) -> None:
    assert got.shape == ref.shape and got.dtype == torch.int32, (
        f"{label}: shape/dtype mismatch got={got.shape}/{got.dtype}, ref={ref.shape}/{ref.dtype}"
    )
    got_cpu = got.detach().cpu()
    ref_cpu = ref.detach().cpu()
    for r, length in enumerate(lengths):
        if length <= top_k:
            assert torch.equal(got_cpu[r], ref_cpu[r]), (
                f"{label} row {r} (short L={length} <= K={top_k}): got={got_cpu[r][:16]} ref={ref_cpu[r][:16]}"
            )
        else:
            g_sorted = torch.sort(got_cpu[r]).values
            r_sorted = torch.sort(ref_cpu[r]).values
            assert torch.equal(g_sorted, r_sorted), (
                f"{label} row {r} (L={length}, K={top_k}): index set mismatch "
                f"(diff count={(g_sorted != r_sorted).sum().item()})"
            )


def _assert_fused_topk_matches(
    got: torch.Tensor,
    ref: torch.Tensor,
    row_scores: list[torch.Tensor],
    top_k: int,
    label: str,
    *,
    require_exact_set: bool = False,
) -> None:
    assert got.shape == ref.shape and got.dtype == torch.int32
    got_cpu = got.detach().cpu()
    ref_cpu = ref.detach().cpu()
    for r, sc in enumerate(row_scores):
        length = sc.numel()
        if length <= top_k:
            assert torch.equal(got_cpu[r], ref_cpu[r]), (
                f"{label} row {r} short L={length}: got={got_cpu[r][:16]} ref={ref_cpu[r][:16]}"
            )
            continue

        g_row = got_cpu[r]
        r_row = ref_cpu[r]
        assert int(g_row.min().item()) >= 0 and int(g_row.max().item()) < length, (
            f"{label} row {r}: out-of-range index [{g_row.min().item()}, {g_row.max().item()}] for L={length}"
        )
        assert torch.unique(g_row).numel() == top_k, (
            f"{label} row {r}: duplicate indices ({torch.unique(g_row).numel()} unique != {top_k})"
        )

        if require_exact_set:
            assert torch.equal(torch.sort(g_row).values, torch.sort(r_row).values), (
                f"{label} row {r}: expected exact index set equality on deterministic tie/exact case"
            )
            continue

        sc_cpu = sc.detach().cpu().float()
        g_vals = sc_cpu[g_row.to(torch.long)]
        r_vals = sc_cpu[r_row.to(torch.long)]
        g_min = float(g_vals.min().item())
        r_min = float(r_vals.min().item())
        tol = max(1e-3, 1e-3 * abs(r_min))
        assert g_min >= r_min - tol, (
            f"{label} row {r}: K-th threshold too low: got_min={g_min:.6f}, ref_min={r_min:.6f}, tol={tol:.6f}"
        )
        g_sum = float(g_vals.sum().item())
        r_sum = float(r_vals.sum().item())
        rel_sum = abs(g_sum - r_sum) / max(abs(r_sum), 1.0)
        assert rel_sum < 1e-3, (
            f"{label} row {r}: top-K score sum mismatch got={g_sum:.4f} ref={r_sum:.4f} rel={rel_sum:.6f}"
        )


def _pack_ue8m0x4(exp_tensor: torch.Tensor) -> torch.Tensor:
    """Pack `[..., 4]` uint8 UE8M0 exponents into `[...]` int32."""
    assert exp_tensor.dtype == torch.uint8 and exp_tensor.shape[-1] == 4
    return exp_tensor.contiguous().view(torch.int32).squeeze(-1).contiguous()


def _make_fused_inputs(
    m: int,
    n: int,
    dev: torch.device,
    *,
    fmt: KVCacheFormat = KVCacheFormat.FP8_E4M3,
    scale_mode: str = "ue8m0_k",
    seed: int,
    constant: bool = False,
):
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    if fmt is KVCacheFormat.MXFP4:
        if constant:
            # 0x22 = two nibbles of code 2 (+1.0)
            q = torch.full((m, 32, 64), 0x22, dtype=torch.uint8, device=dev)
            k = torch.full((n, 64), 0x22, dtype=torch.uint8, device=dev)
            k_scales = torch.full((n,), 0x7F7F7F7F, dtype=torch.int32, device=dev)
            q_scales = torch.full((m, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
            weights = torch.ones((m, 32), dtype=torch.float32, device=dev)
            return q, k, k_scales, q_scales, weights
        q = torch.randint(0, 256, (m, 32, 64), generator=gen, device=dev, dtype=torch.uint8)
        k = torch.randint(0, 256, (n, 64), generator=gen, device=dev, dtype=torch.uint8)
        k_scales = _pack_ue8m0x4(torch.randint(123, 131, (n, 4), generator=gen, device=dev, dtype=torch.uint8))
        q_scales = _pack_ue8m0x4(torch.randint(124, 130, (m, 32, 4), generator=gen, device=dev, dtype=torch.uint8))
        weights = torch.randn((m, 32), generator=gen, device=dev, dtype=torch.float32) * 0.5 + 0.25
        return q, k, k_scales, q_scales, weights

    if constant:
        q = torch.ones((m, 32, 128), dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
        k = torch.ones((n, 128), dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
        weights = torch.ones((m, 32), dtype=torch.float32, device=dev)
        if scale_mode == "fp32":
            return q, k, torch.ones((n,), dtype=torch.float32, device=dev), None, weights
        k_scales = torch.full((n,), 0x7F7F7F7F, dtype=torch.int32, device=dev)
        q_scales = torch.full((m, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev) if scale_mode == "ue8m0_qk" else None
        return q, k, k_scales, q_scales, weights

    q = (torch.randn((m, 32, 128), generator=gen, device=dev, dtype=torch.float32) * 1.5).to(torch.float8_e4m3fn)
    k = (torch.randn((n, 128), generator=gen, device=dev, dtype=torch.float32) * 1.5).to(torch.float8_e4m3fn)
    weights = torch.randn((m, 32), generator=gen, device=dev, dtype=torch.float32) * 0.5 + 0.25
    if scale_mode == "fp32":
        k_scales = torch.rand((n,), generator=gen, device=dev, dtype=torch.float32) * 1.5 + 0.25
        q_scales = None
    elif scale_mode in ("ue8m0_k", "ue8m0_qk"):
        k_scales = _pack_ue8m0x4(torch.randint(123, 131, (n, 4), generator=gen, device=dev, dtype=torch.uint8))
        q_scales = (
            _pack_ue8m0x4(torch.randint(124, 130, (m, 32, 4), generator=gen, device=dev, dtype=torch.uint8))
            if scale_mode == "ue8m0_qk"
            else None
        )
    else:
        raise ValueError(f"unknown scale_mode={scale_mode}")
    return q, k, k_scales, q_scales, weights


def _check_fused_mqa_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_ks: torch.Tensor,
    cu_ke: torch.Tensor,
    *,
    q_scales: torch.Tensor | None = None,
    kv_format: KVCacheFormat,
    top_k: int,
    label: str,
    check_rows: list[int] | None = None,
    require_exact_set: bool = False,
    got: torch.Tensor | None = None,
) -> torch.Tensor:
    if got is None:
        got = dsa_fused_mqa_topk_prefill(
            q, k, k_scales, weights, cu_ks, cu_ke, q_scales=q_scales, kv_format=kv_format, top_k=top_k
        )
    if check_rows is not None:
        idx = torch.tensor(check_rows, dtype=torch.long, device=q.device)
        q_sub, w_sub = q[idx].contiguous(), weights[idx].contiguous()
        ks_sub, ke_sub = cu_ks[idx].contiguous(), cu_ke[idx].contiguous()
        qs_sub = q_scales[idx].contiguous() if q_scales is not None else None
        got_sub = got[idx].contiguous()
    else:
        q_sub, w_sub, ks_sub, ke_sub, qs_sub, got_sub = q, weights, cu_ks, cu_ke, q_scales, got
    row_scores = dsa_mqa_scores_ref(
        q_sub, k, k_scales, w_sub, ks_sub, ke_sub, q_scales=qs_sub, kv_format=kv_format
    )
    ref = dsa_fused_mqa_topk_prefill_ref(
        q_sub, k, k_scales, w_sub, ks_sub, ke_sub, q_scales=qs_sub, kv_format=kv_format, top_k=top_k
    )
    _assert_fused_topk_matches(got_sub, ref, row_scores, top_k, label, require_exact_set=require_exact_set)
    return got


# ---------------------------------------------------------------------------
# 1. dsa_topk_select Tests
# ---------------------------------------------------------------------------


def test_dsa_topk_select() -> None:
    torch.manual_seed(101)
    dev = torch.device("cuda")

    # (a) FP32 & BF16 across T={1, 4, 16, 128}, K={64, 512, 1024, 2048}, L={4096, 32768, 65536}
    configs = [
        # (T, max_cols, top_k, dtype, row_pad)
        (1, 4096, 64, torch.float32, 0),
        (1, 32768, 2048, torch.float32, 17),
        (1, 65536, 2048, torch.bfloat16, 0),
        (4, 32768, 512, torch.float32, 0),
        (4, 65536, 1024, torch.bfloat16, 13),
        (16, 32768, 2048, torch.float32, 0),
        (16, 65536, 2048, torch.bfloat16, 0),
        (128, 4096, 512, torch.float32, 0),
        (128, 32768, 2048, torch.float32, 7),
        (128, 32768, 1024, torch.bfloat16, 0),
    ]
    for idx, (t_rows, max_cols, top_k, dtype, pad) in enumerate(configs):
        raw = torch.randn((t_rows, max_cols + pad), dtype=dtype, device=dev) * 3.0
        logits = raw[:, :max_cols]  # row-strided when pad > 0
        # Mix short (L == 0, L < K, L == K) and long lengths
        lens = []
        for r in range(t_rows):
            if r == 0 and t_rows >= 4:
                lens.append(0)
            elif r == 1 and t_rows >= 4:
                lens.append(min(top_k // 2, max_cols))
            elif r == 2 and t_rows >= 4:
                lens.append(min(top_k, max_cols))
            else:
                lens.append(max_cols - ((r * 37) % max(1, max_cols // 4)))
        seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)

        got = dsa_topk_select(logits, seq_lens=seq_lens, top_k=top_k)
        ref = dsa_topk_select_ref(logits, seq_lens=seq_lens, top_k=top_k)
        _assert_topk_exact_set(got, ref, lens, top_k, f"topk_cfg[{idx}] T={t_rows} L={max_cols} K={top_k} {dtype}")

    # (b) NaN handling + all-equal ties + partial K-boundary ties (both cluster & 1-CTA, FP32 & BF16)
    for dtype in (torch.float32, torch.bfloat16):
        for t_rows, max_cols, top_k in ((6, 32768, 2048), (72, 24576, 512)):
            logits = torch.randn((t_rows, max_cols), dtype=dtype, device=dev)
            # Row 0: all equal constants (tests exact deterministic tie-breaking + overflow recovery)
            logits[0].fill_(1.25)
            # Row 1: all NaN (canonicalized to -inf -> picks 0..K-1)
            logits[1].fill_(float("nan"))
            # Row 2: half NaN, half finite
            logits[2, ::2] = float("nan")
            # Row 3: exact K-boundary tie: top 100 are 10.0, next 5000 are 5.0, rest -1.0
            logits[3].fill_(-1.0)
            logits[3, 1000:6000] = 5.0
            logits[3, 50:150] = 10.0
            # Row 4: -0.0 and +0.0 mixed with -inf and +inf
            logits[4].fill_(-0.0)
            logits[4, ::3] = 0.0
            logits[4, 10:20] = float("inf")
            logits[4, 20:40] = float("-inf")
            # Row 5: short L == top_k with NaNs (bypass should still emit 0..L-1)
            logits[5].fill_(float("nan"))

            lens = [max_cols] * t_rows
            lens[5] = top_k
            seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
            got = dsa_topk_select(logits, seq_lens=seq_lens, top_k=top_k)
            ref = dsa_topk_select_ref(logits, seq_lens=seq_lens, top_k=top_k)
            _assert_topk_exact_set(got, ref, lens, top_k, f"topk_nan_ties T={t_rows} {dtype}")

    # (c) Prefill [row_starts, row_ends) with non-zero starts & OOB clamping
    for dtype in (torch.float32, torch.bfloat16):
        t_rows, max_cols, top_k = 10, 12000, 512
        logits = torch.randn((t_rows, max_cols), dtype=dtype, device=dev)
        starts_list = [0, 100, 500, 2000, 11500, -10, 4000, 8000, 300, 1234]
        ends_list = [4000, 6000, 800, 9500, 13000, 5000, 4000, 7000, 10000, 12000]
        row_starts = torch.tensor(starts_list, dtype=torch.int32, device=dev)
        row_ends = torch.tensor(ends_list, dtype=torch.int32, device=dev)
        clamped_lens = [
            max(0, min(e, max_cols) - max(0, min(s, max_cols)))
            for s, e in zip(starts_list, ends_list)
        ]
        got = dsa_topk_select(logits, row_starts, row_ends, top_k=top_k)
        ref = dsa_topk_select_ref(logits, row_starts, row_ends, top_k=top_k)
        _assert_topk_exact_set(got, ref, clamped_lens, top_k, f"topk_prefill {dtype}")

    # (d) T == 0 empty batch & max_cols == 0
    empty_logits = torch.empty((0, 4096), dtype=torch.float32, device=dev)
    empty_lens = torch.empty((0,), dtype=torch.int32, device=dev)
    out0 = dsa_topk_select(empty_logits, seq_lens=empty_lens, top_k=2048)
    assert out0.shape == (0, 2048) and out0.dtype == torch.int32

    zero_cols = torch.empty((4, 0), dtype=torch.bfloat16, device=dev)
    out_zc = dsa_topk_select(zero_cols, top_k=64)
    assert out_zc.shape == (4, 64) and (out_zc == -1).all()

    # (e) Fail-fast contracts
    l_ok = torch.randn((4, 128), dtype=torch.float32, device=dev)
    s_ok = torch.full((4,), 100, dtype=torch.int32, device=dev)
    _assert_raises(ValueError, lambda: dsa_topk_select(l_ok, row_ends=s_ok, seq_lens=s_ok, top_k=16), "both ends & seq_lens")
    _assert_raises(ValueError, lambda: dsa_topk_select(l_ok, top_k=0), "top_k=0")
    _assert_raises(ValueError, lambda: dsa_topk_select(l_ok.half(), top_k=16), "fp16 unsupported")

    # (f) CUDA Graph capture + mutated replay (both cluster & single-CTA)
    for t_rows, max_cols, top_k in ((8, 32768, 2048), (72, 8192, 512)):
        g_logits = torch.randn((t_rows, max_cols), dtype=torch.float32, device=dev)
        g_lens = torch.full((t_rows,), max_cols - 100, dtype=torch.int32, device=dev)
        g_out = torch.empty((t_rows, top_k), dtype=torch.int32, device=dev)

        # Warmup
        dsa_topk_select(g_logits, seq_lens=g_lens, top_k=top_k, out=g_out)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsa_topk_select(g_logits, seq_lens=g_lens, top_k=top_k, out=g_out)

        # Mutate inputs and replay
        g_logits.normal_(mean=0.0, std=2.0)
        g_logits[0, :50] = float("nan")
        g_lens.fill_(max_cols - 500)
        g_lens[1] = top_k // 2
        graph.replay()
        torch.cuda.synchronize()

        ref = dsa_topk_select_ref(g_logits, seq_lens=g_lens, top_k=top_k)
        _assert_topk_exact_set(g_out, ref, g_lens.cpu().tolist(), top_k, f"topk_cudagraph T={t_rows}")

    print("[PASS] test_dsa_topk_select")


# ---------------------------------------------------------------------------
# 2. dsa_fused_mqa_topk_prefill Tests
# ---------------------------------------------------------------------------


def test_dsa_fused_mqa_topk_prefill() -> None:
    dev = torch.device("cuda")

    # (a) FP8 (UE8M0x4 & FP32 scales) across short/medium/long contexts and K={512, 1024, 2048}
    fp8_cases = [
        # (M, N, top_k, scale_mode)
        (6, 1024, 512, "fp32"),
        (10, 4096, 512, "fp32"),
        (10, 4096, 1024, "ue8m0_k"),
        (8, 20480, 2048, "fp32"),      # > 16384 -> Long-N sampled gate + scan
        (8, 20480, 1024, "ue8m0_k"),
        (8, 20480, 2048, "ue8m0_qk"),
        (5, 65536, 2048, "ue8m0_k"),   # 64K keys
        (5, 65536, 512, "fp32"),
    ]
    for ci, (m, n, top_k, smode) in enumerate(fp8_cases):
        q, k, k_scales, q_scales, weights = _make_fused_inputs(
            m, n, dev, fmt=KVCacheFormat.FP8_E4M3, scale_mode=smode, seed=200 + ci
        )
        # Mix short-context bypass rows, non-zero ks, causal/ragged ke
        ks_list, ke_list = [], []
        for r in range(m):
            if r == 0:
                ks_list.append(0)
                ke_list.append(min(top_k // 2, n))  # short bypass
            elif r == 1:
                ks_list.append(0)
                ke_list.append(min(top_k, n))       # exact L == K bypass
            elif r == 2:
                ks_list.append(128)
                ke_list.append(n)                   # non-zero ks
            else:
                ks_list.append((r * 64) % max(1, n // 4))
                ke_list.append(n - ((r * 37) % max(1, n // 8)))
        cu_ks = torch.tensor(ks_list, dtype=torch.int32, device=dev)
        cu_ke = torch.tensor(ke_list, dtype=torch.int32, device=dev)
        _check_fused_mqa_topk(
            q, k, k_scales, weights, cu_ks, cu_ke,
            q_scales=q_scales, kv_format=KVCacheFormat.FP8_E4M3, top_k=top_k,
            label=f"fused_fp8[{ci}] M={m} N={n} K={top_k} {smode}",
        )

    # (b) MXFP4 across short/medium/long contexts and K={512, 1024, 2048}
    mxfp4_cases = [
        (6, 4096, 512),
        (9, 20480, 1024),
        (5, 65536, 2048),
    ]
    for ci, (m, n, top_k) in enumerate(mxfp4_cases):
        q, k, k_scales, q_scales, weights = _make_fused_inputs(m, n, dev, fmt=KVCacheFormat.MXFP4, seed=300 + ci)
        ks_list = [0 if r < 2 else (r * 97) % (n // 4) for r in range(m)]
        ke_list = [min(top_k // 2, n) if r == 0 else n - ((r * 53) % (n // 8)) for r in range(m)]
        cu_ks = torch.tensor(ks_list, dtype=torch.int32, device=dev)
        cu_ke = torch.tensor(ke_list, dtype=torch.int32, device=dev)
        _check_fused_mqa_topk(
            q, k, k_scales, weights, cu_ks, cu_ke,
            q_scales=q_scales, kv_format=KVCacheFormat.MXFP4, top_k=top_k,
            label=f"fused_mxfp4[{ci}] M={m} N={n} K={top_k}",
        )

    # (c) Adversarial constant / all-equal ties across Short-N (24576 split) and Long-N (40960)
    for n_adv in (24576, 40960):
        for fmt, smode in ((KVCacheFormat.FP8_E4M3, "fp32"), (KVCacheFormat.FP8_E4M3, "ue8m0_k"), (KVCacheFormat.MXFP4, "mxfp4")):
            m, n, top_k = 4, n_adv, 1024
            q, k, k_scales, q_scales, weights = _make_fused_inputs(
                m, n, dev, fmt=fmt, scale_mode=smode, seed=400, constant=True
            )
            cu_ks = torch.tensor([0, 256, 512, 0], dtype=torch.int32, device=dev)
            cu_ke = torch.tensor([n, n, n - 100, 500], dtype=torch.int32, device=dev)
            _check_fused_mqa_topk(
                q, k, k_scales, weights, cu_ks, cu_ke,
                q_scales=q_scales, kv_format=fmt, top_k=top_k,
                label=f"fused_adversarial_{fmt.value}_{smode}_N{n}", require_exact_set=True,
            )

    # (c2) Large-M (M > 4 * sm_count -> exercises kMaxQBlk=6 persistent waves, Short-N, Long-N, and Pass 3)
    for fmt, smode, n, top_k, constant in (
        (KVCacheFormat.FP8_E4M3, "ue8m0_qk", 4096, 512, False),
        (KVCacheFormat.FP8_E4M3, "fp32", 20480, 1024, False),
        (KVCacheFormat.MXFP4, "mxfp4", 20480, 2048, False),
        (KVCacheFormat.MXFP4, "mxfp4", 20480, 512, True),
    ):
        m = 620  # > 4 * 148 = 592 -> kMaxQBlk=6, non-multiple of 6 (tail wave check)
        q, k, k_scales, q_scales, weights = _make_fused_inputs(
            m, n, dev, fmt=fmt, scale_mode=smode, seed=405, constant=constant
        )
        cu_ks = torch.zeros((m,), dtype=torch.int32, device=dev)
        cu_ke = torch.full((m,), n, dtype=torch.int32, device=dev)
        cu_ks[1] = 128
        cu_ke[0] = top_k // 2  # short bypass row inside a long Q-block
        cu_ke[m - 1] = n - 77  # tail Q-block non-aligned end
        check_rows = [0, 1, 2, 7, 8, 15, 296, 297, m - 5, m - 2, m - 1]
        _check_fused_mqa_topk(
            q, k, k_scales, weights, cu_ks, cu_ke,
            q_scales=q_scales, kv_format=fmt, top_k=top_k,
            label=f"fused_qblk6_{fmt.value}_{smode}_N{n}_const{constant}",
            check_rows=check_rows, require_exact_set=constant,
        )

    # (c3) Split-N (S in {2, 3, 4}), Short-N SMEM-sampled (N <= 16384), and Balanced Dynamic b_rows (1..6)
    opt_cases = [
        # (M, N, top_k, fmt, smode, constant, label)
        (12, 16384, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", False, "split2_shortn_fp8"),
        (12, 24576, 2048, KVCacheFormat.MXFP4, "mxfp4", False, "split3_mxfp4"),
        (212, 32768, 2048, KVCacheFormat.FP8_E4M3, "fp32", False, "split4_smallm_fp8_fp32"),
        (212, 32768, 2048, KVCacheFormat.MXFP4, "mxfp4", False, "split4_smallm_mxfp4"),
        (12, 32768, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", True, "split4_const_ties"),
        (10, 8192, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_qk", False, "shortn_8k_fp8"),
        (10, 12288, 2560, KVCacheFormat.FP8_E4M3, "fp32", False, "shortn_tk2560_nostage"),
        (512, 16384, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", False, "balanced_brows3_4_fp8"),
        (1024, 16384, 2048, KVCacheFormat.MXFP4, "mxfp4", False, "balanced_brows6_1_mxfp4"),
        # Multi-wave + balanced tail wave `b_rows in {2, 3}` (regression for cross-WG slab aliasing)
        (888, 32768, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", False, "multiwave_888_exact_fp8"),
        (1184, 32768, 2048, KVCacheFormat.FP8_E4M3, "fp32", False, "multiwave_tail2_fp8"),
        (1332, 32768, 2048, KVCacheFormat.MXFP4, "mxfp4", False, "multiwave_tail3_mxfp4"),
        (1500, 32768, 2048, KVCacheFormat.FP8_E4M3, "fp32", False, "multiwave_1500_tail_fp8"),
        (2048, 32768, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", False, "multiwave_2048_tail2_fp8"),
        (4096, 32768, 2048, KVCacheFormat.FP8_E4M3, "fp32", False, "multiwave_4096_tail3_fp8"),
    ]
    for ci, (m, n, top_k, fmt, smode, constant, label) in enumerate(opt_cases):
        q, k, k_scales, q_scales, weights = _make_fused_inputs(
            m, n, dev, fmt=fmt, scale_mode=smode, seed=450 + ci, constant=constant
        )
        cu_ks = torch.zeros((m,), dtype=torch.int32, device=dev)
        cu_ke = torch.full((m,), n, dtype=torch.int32, device=dev)
        cu_ke[0] = min(top_k // 2, n)   # short bypass row
        cu_ks[1] = 128                  # non-zero start
        cu_ke[m - 1] = n - 77           # non-aligned tail end
        if m >= 12:
            cu_ke[2] = top_k + 64       # barely > top_k (empty trailing splits in Split-N)
        check_rows = sorted({
            r for r in (
                0, 1, 2, 5, 6, m // 3, m // 2,
                2946, 2947, 2948, 2949,  # last full wave rows on tail-3 CTA at M=4096 (sm=148)
                m - 10, m - 5, m - 2, m - 1,
            )
            if 0 <= r < m
        })
        _check_fused_mqa_topk(
            q, k, k_scales, weights, cu_ks, cu_ke,
            q_scales=q_scales, kv_format=fmt, top_k=top_k,
            label=f"fused_{label}", check_rows=check_rows, require_exact_set=constant,
        )

    # (d) M == 0 and N == 0 edge cases
    q0, k0, ks0, _, w0 = _make_fused_inputs(0, 128, dev, scale_mode="fp32", seed=410)
    out_m0 = dsa_fused_mqa_topk_prefill(
        q0, k0, ks0, w0, torch.empty((0,), dtype=torch.int32, device=dev), torch.empty((0,), dtype=torch.int32, device=dev), top_k=512
    )
    assert out_m0.shape == (0, 512) and out_m0.dtype == torch.int32

    qn0, kn0, ksn0, _, wn0 = _make_fused_inputs(4, 0, dev, scale_mode="fp32", seed=411)
    out_n0 = dsa_fused_mqa_topk_prefill(
        qn0, kn0, ksn0, wn0, torch.zeros((4,), dtype=torch.int32, device=dev), torch.zeros((4,), dtype=torch.int32, device=dev), top_k=512
    )
    assert out_n0.shape == (4, 512) and (out_n0 == -1).all()

    # (e) Fail-fast contracts
    qm, km, ksm, qsm, wm = _make_fused_inputs(4, 256, dev, fmt=KVCacheFormat.MXFP4, seed=420)
    z4 = torch.zeros((4,), dtype=torch.int32, device=dev)
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_prefill(qm, km, ksm, wm, z4, z4, q_scales=None, kv_format=KVCacheFormat.MXFP4, top_k=64),
        "mxfp4 missing q_scales",
    )
    qf, kf, ksf, _, wf = _make_fused_inputs(4, 256, dev, scale_mode="fp32", seed=421)
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_prefill(qf, kf, ksf, wf, z4, z4, q_scales=qsm, kv_format=KVCacheFormat.FP8_E4M3, top_k=64),
        "fp8 fp32 k_scales with q_scales",
    )

    # (f) CUDA Graph capture + multiple replays + clear_workspaces() UAF check (Split-N & Single-Stage, FP8 & MXFP4)
    graph_cases = [
        (KVCacheFormat.FP8_E4M3, 12, 32768, 2048),   # Split-N (S=4) + 512t merge_splits
        (KVCacheFormat.MXFP4, 8, 20480, 1024),       # Split-N (S=2) MXFP4
        (KVCacheFormat.FP8_E4M3, 512, 8192, 1024),   # Single-stage Short-N balanced b_rows={3,4}
    ]
    for fmt, m, n, top_k in graph_cases:
        qg, kg, ksg, qsg, wg = _make_fused_inputs(m, n, dev, fmt=fmt, scale_mode="ue8m0_k", seed=500)
        ks_g = torch.zeros((m,), dtype=torch.int32, device=dev)
        ke_g = torch.full((m,), n, dtype=torch.int32, device=dev)
        out_g = torch.empty((m, top_k), dtype=torch.int32, device=dev)

        dsa_fused_mqa_topk_prefill(qg, kg, ksg, wg, ks_g, ke_g, q_scales=qsg, kv_format=fmt, top_k=top_k, out=out_g)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsa_fused_mqa_topk_prefill(qg, kg, ksg, wg, ks_g, ke_g, q_scales=qsg, kv_format=fmt, top_k=top_k, out=out_g)

        clear_workspaces()  # Verify graph uses its private pool without UAF.
        check_rows = list(range(m)) if m <= 16 else [0, 1, 2, 147, 148, 255, m - 2, m - 1]
        for rep in range(2):
            q2, k2, ks2, qs2, w2 = _make_fused_inputs(m, n, dev, fmt=fmt, scale_mode="ue8m0_k", seed=510 + rep)
            if qsg is not None:
                qsg.copy_(qs2)
            qg.copy_(q2)
            kg.copy_(k2)
            ksg.copy_(ks2)
            wg.copy_(w2)
            ke_g[0] = top_k // 2 if rep == 0 else n
            graph.replay()
            torch.cuda.synchronize()
            _check_fused_mqa_topk(
                qg, kg, ksg, wg, ks_g, ke_g,
                q_scales=qsg, kv_format=fmt, top_k=top_k,
                label=f"fused_cudagraph_{fmt.value}_M{m}_N{n}_rep{rep}",
                check_rows=check_rows, got=out_g,
            )

    print("[PASS] test_dsa_fused_mqa_topk_prefill")


def _make_skewed_inputs(
    dist_name: str,
    m: int,
    n: int,
    dev: torch.device,
    *,
    fmt: KVCacheFormat,
    scale_mode: str = "fp32",
    seed: int = 700,
):
    """Synthesize realistic LLM Indexer & adversarial skewed score distributions."""
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    is_fp32_scale = (fmt is KVCacheFormat.FP8_E4M3 and scale_mode == "fp32")
    if fmt is KVCacheFormat.MXFP4:
        q = torch.randint(0, 256, (m, 32, 64), generator=gen, device=dev, dtype=torch.uint8)
        k = torch.randint(0, 256, (n, 64), generator=gen, device=dev, dtype=torch.uint8)
        q_scales = torch.full((m, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    else:
        q = torch.randn((m, 32, 128), generator=gen, device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
        k = torch.randn((n, 128), generator=gen, device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
        q_scales = torch.full((m, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev) if scale_mode == "ue8m0_qk" else None
    weights = torch.rand((m, 32), generator=gen, device=dev, dtype=torch.float32) * 0.5 + 0.5
    k_scales = (
        torch.ones((n,), dtype=torch.float32, device=dev)
        if is_fp32_scale
        else torch.full((n,), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    )

    def _set_hot_mask(mask: torch.Tensor, scale_f32: float, exp_u8: int) -> None:
        nonlocal k_scales
        if is_fp32_scale:
            k_scales = k_scales.clone()
            k_scales[mask] = scale_f32
        else:
            exp = torch.full((n, 4), 125, dtype=torch.uint8, device=dev)
            exp[mask] = exp_u8
            k_scales = _pack_ue8m0x4(exp)

    if dist_name in ("rope_recency_2k", "rope_recency_8k"):
        win, lo_s, hi_s = (2048, 2.5, 25.0) if dist_name == "rope_recency_2k" else (8192, 2.0, 20.0)
        mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        mask[max(0, n - win):] = True
        if is_fp32_scale:
            k_scales = torch.linspace(0.5, 1.0, n, device=dev)
            k_scales[mask] = torch.linspace(lo_s, hi_s, int(mask.sum().item()), device=dev)
        else:
            _set_hot_mask(mask, hi_s, 132)
    elif dist_name == "sinks_plus_recency":
        if is_fp32_scale:
            k_scales = torch.ones((n,), dtype=torch.float32, device=dev)
            k_scales[:16] = 50.0
            k_scales[max(0, n - 2048):] = 12.0
        else:
            exp = torch.full((n, 4), 125, dtype=torch.uint8, device=dev)
            exp[:16] = 135
            exp[max(0, n - 2048):] = 131
            k_scales = _pack_ue8m0x4(exp)
    elif dist_name.startswith("zeros_"):
        # ReLU zero-value tie distributions: 60%, 90%, 99%, 100% exact 0.0f scores
        zero_pct = int(dist_name.split("_")[1].replace("pct", ""))
        pos_prob = max(0.0, 1.0 - zero_pct / 100.0)
        if fmt is KVCacheFormat.FP8_E4M3:
            q = (torch.rand((m, 32, 128), generator=gen, device=dev) * 2.0 + 0.5).to(torch.float8_e4m3fn)
            k_raw = -torch.abs(torch.randn((n, 128), generator=gen, device=dev)) - 0.5
            if pos_prob > 0.0:
                hot = torch.rand((n,), generator=gen, device=dev) < pos_prob
                k_raw[hot] = torch.abs(k_raw[hot])
            k = k_raw.to(torch.float8_e4m3fn)
        else:
            q = torch.full((m, 32, 64), 0x22, dtype=torch.uint8, device=dev)   # +1.0
            k = torch.full((n, 64), 0xAA, dtype=torch.uint8, device=dev)       # -1.0 -> ReLU = 0.0
            if pos_prob > 0.0:
                hot = torch.rand((n,), generator=gen, device=dev) < pos_prob
                k[hot] = (
                    torch.randint(0, 128, (int(hot.sum().item()), 64), generator=gen, device=dev, dtype=torch.uint8)
                    & 0x77
                )
    elif dist_name == "mixed_neg_zero_pos":
        # Negative head weights + ReLU zero plateau (exercises g_min < 0x80000000u path)
        q = (torch.rand((m, 32, 128), generator=gen, device=dev) * 1.5 + 0.5).to(torch.float8_e4m3fn)
        k_raw = -torch.abs(torch.randn((n, 128), generator=gen, device=dev)) - 0.5
        k_raw[:1500] = torch.abs(k_raw[:1500])  # early positive block -> negative when weights < 0
        k_raw[-600:] = torch.abs(k_raw[-600:])
        k = k_raw.to(torch.float8_e4m3fn)
        weights = torch.full((m, 32), -0.5, dtype=torch.float32, device=dev)
        weights[:, :8] = 0.25  # mixed sign -> negative early scores, exact 0.0f middle plateau
    elif dist_name == "bimodal_unsampled_gap":
        # Hot 8192-key cluster placed mid-context to trigger online adaptive tau raising & compaction
        mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        lo = min(n // 5, max(0, n - 8192))
        mask[lo:min(n, lo + 8192)] = True
        _set_hot_mask(mask, 16.0, 132)
    elif dist_name == "isolated_single_tile_spike":
        # Single 128-key hot spike landing directly on a sampled body tile (stresses anti-under-sampling)
        t_total = (n + 127) // 128
        near_len = min(64, max(4, (t_total - 4) >> 2)) if t_total > 24 else 0
        body_len = max(16, t_total - 4 - near_len)
        step_b = max(1, body_len >> 4)
        spike_t = 1 + ((step_b - 1) >> 1) + 5 * step_b
        mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        mask[spike_t * 128 : min(n, (spike_t + 1) * 128)] = True
        _set_hot_mask(mask, 25.0, 133)
    elif dist_name == "repeated_segments":
        # 5 repeated hot paragraphs of 1024 tokens scattered across context
        mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        for s in range(5):
            lo = int(n * (0.12 + 0.19 * s))
            mask[lo:min(n, lo + 1024)] = True
        _set_hot_mask(mask, 14.0, 131)
    elif dist_name == "stride128_single_warp_skew":
        # Only keys with (k % 128) < 32 are hot -> overloads Warp 0 alone (> 2048), exercising
        # heavy-to-light cross-warp rebalancing inside `compact_slab_128`.
        mask = (torch.arange(n, device=dev) % 128) < 32
        _set_hot_mask(mask, 20.0, 132)
    else:
        raise ValueError(f"unknown skewed distribution: {dist_name}")

    return q, k, k_scales, q_scales, weights


def test_dsa_fused_mqa_topk_prefill_skewed() -> None:
    """Verify exact top-K accuracy under realistic LLM skewed & adversarial distributions."""
    dev = torch.device("cuda")

    # (a) Comprehensive skewed distributions across Short-N (16k), Long-N (40k), Split-N, FP8 & MXFP4
    skewed_cases = [
        # (dist_name, M, N, top_k, fmt, scale_mode, require_exact)
        ("rope_recency_2k", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", False),
        ("rope_recency_8k", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", False),
        ("rope_recency_2k", 18, 40960, 2048, KVCacheFormat.MXFP4, "mxfp4", False),
        ("sinks_plus_recency", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", False),
        ("sinks_plus_recency", 18, 40960, 2048, KVCacheFormat.MXFP4, "mxfp4", False),
        ("zeros_60pct", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", False),
        ("zeros_90pct", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", False),
        ("zeros_99pct", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", True),
        ("zeros_100pct", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", True),
        ("zeros_99pct", 18, 16384, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", True),
        ("zeros_99pct", 18, 40960, 2048, KVCacheFormat.MXFP4, "mxfp4", True),
        ("zeros_100pct", 18, 40960, 2048, KVCacheFormat.MXFP4, "mxfp4", True),
        ("mixed_neg_zero_pos", 12, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", True),
        ("bimodal_unsampled_gap", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", False),
        ("bimodal_unsampled_gap", 18, 40960, 2048, KVCacheFormat.MXFP4, "mxfp4", False),
        ("isolated_single_tile_spike", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", False),
        ("repeated_segments", 18, 40960, 2048, KVCacheFormat.FP8_E4M3, "ue8m0_k", False),
        ("stride128_single_warp_skew", 12, 40960, 2048, KVCacheFormat.FP8_E4M3, "fp32", False),
        ("stride128_single_warp_skew", 12, 16384, 2048, KVCacheFormat.MXFP4, "mxfp4", False),
    ]
    for ci, (dname, m, n, top_k, fmt, smode, req_exact) in enumerate(skewed_cases):
        q, k, k_scales, q_scales, weights = _make_skewed_inputs(
            dname, m, n, dev, fmt=fmt, scale_mode=smode, seed=700 + ci
        )
        cu_ks = torch.zeros((m,), dtype=torch.int32, device=dev)
        cu_ke = torch.full((m,), n, dtype=torch.int32, device=dev)
        cu_ke[0] = min(top_k // 2, n)   # short bypass row
        cu_ks[1] = 256                  # non-zero start offset (verifies rel_idx tie-breaking)
        cu_ke[m - 1] = n - 93           # non-aligned tail
        _check_fused_mqa_topk(
            q, k, k_scales, weights, cu_ks, cu_ke,
            q_scales=q_scales, kv_format=fmt, top_k=top_k,
            label=f"skewed_{dname}_{fmt.value}_{smode}_N{n}", require_exact_set=req_exact,
        )

    # (b) 100k PCP8 Causal `cu_ke` Staircase (M=4096, N=100000, chunks 0..3) with recency + sinks + ReLU zeros
    m_pcp, n_pcp, top_k = 4096, 100000, 2048
    _, k_pcp, ks_pcp, _, w_pcp = _make_skewed_inputs(
        "sinks_plus_recency", m_pcp, n_pcp, dev, fmt=KVCacheFormat.FP8_E4M3, scale_mode="fp32", seed=800
    )
    # Zero out 60% of early keys to mimic realistic ReLU sparsity + sinks + recency tail
    gen_z = torch.Generator(device=dev)
    gen_z.manual_seed(801)
    q_pos = (torch.rand((m_pcp, 32, 128), generator=gen_z, device=dev) * 1.5 + 0.25).to(torch.float8_e4m3fn)
    k_raw = k_pcp.float()
    neg_mask = torch.rand((n_pcp,), generator=gen_z, device=dev) < 0.60
    neg_mask[:16] = False
    neg_mask[-4096:] = False
    k_raw[neg_mask] = -torch.abs(k_raw[neg_mask]) - 0.5
    k_pcp = k_raw.to(torch.float8_e4m3fn)
    cu_ks_pcp = torch.zeros((m_pcp,), dtype=torch.int32, device=dev)

    chunk_starts = [1, 25000, 50000, n_pcp - m_pcp + 1]  # PCP8 chunks 0, 1, 2, 3
    check_rows = [0, 1, 5, 6, 511, 1024, 2047, 2048, 2947, 2948, 4094, 4095]
    for chunk_id, ke0 in enumerate(chunk_starts):
        cu_ke_pcp = torch.arange(ke0, ke0 + m_pcp, dtype=torch.int32, device=dev).clamp(max=n_pcp).contiguous()
        got_pcp = _check_fused_mqa_topk(
            q_pos, k_pcp, ks_pcp, w_pcp, cu_ks_pcp, cu_ke_pcp,
            kv_format=KVCacheFormat.FP8_E4M3, top_k=top_k,
            label=f"pcp8_causal_100k_chunk{chunk_id}", check_rows=check_rows,
        )
        # Global bounds sanity across all 4096 rows
        long_mask = cu_ke_pcp > top_k
        if long_mask.any():
            got_long = got_pcp[long_mask]
            ke_long = cu_ke_pcp[long_mask].unsqueeze(1)
            assert int(got_long.min().item()) >= 0, f"pcp8_chunk{chunk_id}: negative index in long row"
            assert bool((got_long < ke_long).all().item()), f"pcp8_chunk{chunk_id}: OOB index >= cu_ke"

    print("[PASS] test_dsa_fused_mqa_topk_prefill_skewed")


def test_dsa_fused_mqa_topk_prefill_dynamic_lpt_and_t32() -> None:
    """Verify LPT dynamic work-stealing, short-row pre-pass, T=25..32 tau fix, and CUDA Graph replay."""
    torch.manual_seed(850)
    dev = torch.device("cuda")
    top_k = 2048
    m_pcp, n_pcp = 4096, 36864

    q = torch.randint(0, 256, (m_pcp, 32, 64), dtype=torch.uint8, device=dev)
    q_sc = torch.full((m_pcp, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    k = torch.randint(0, 256, (n_pcp, 64), dtype=torch.uint8, device=dev)
    k_sc = torch.full((n_pcp,), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    w = torch.rand((m_pcp, 32), dtype=torch.float32, device=dev) + 0.1
    cu_ks = torch.zeros((m_pcp,), dtype=torch.int32, device=dev)

    # 1. All-short (M=4096, all <= top_k): fast short-row pre-pass exits before dynamic queue
    ke_short = torch.randint(0, top_k + 1, (m_pcp,), dtype=torch.int32, device=dev)
    out_short = dsa_fused_mqa_topk_prefill(
        q, k, k_sc, w, cu_ks, ke_short, q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k
    )
    for r in (0, 1, 511, 2047, 4095):
        ln = int(ke_short[r].item())
        exp = torch.cat([torch.arange(ln, dtype=torch.int32, device=dev), torch.full((top_k - ln,), -1, dtype=torch.int32, device=dev)])
        assert torch.equal(out_short[r], exp), f"all-short row {r} mismatch"

    # 2. Single-active row surrounded by short rows (exercises [first_act, last_act] span = 1)
    ke_one = torch.full((m_pcp,), 500, dtype=torch.int32, device=dev)
    ke_one[2500] = 4096
    _check_fused_mqa_topk(
        q, k, k_sc, w, cu_ks, ke_one,
        q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k,
        label="single_active_t32", check_rows=[0, 2499, 2500, 2501, 4095],
    )

    # 3. T=25..32 (ke = 3200..4096) + mixed packed varlen + alternating short/long holes
    ke_t32 = torch.cat([
        torch.full((1024,), 3328, dtype=torch.int32, device=dev),   # T=26
        torch.full((1024,), 4096, dtype=torch.int32, device=dev),   # T=32
        torch.full((1024,), 1000, dtype=torch.int32, device=dev),   # short hole
        torch.full((1024,), n_pcp, dtype=torch.int32, device=dev),  # long tail
    ])
    _check_fused_mqa_topk(
        q, k, k_sc, w, cu_ks, ke_t32,
        q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k,
        label="packed_t26_t32_hole_long", check_rows=[0, 1023, 1024, 2047, 2048, 3071, 3072, 4095],
    )

    # 4. PCP8 Zigzag Rank0 & Rank1 (two separated causal intervals per rank)
    for rank in (0, 1):
        seg = 2048
        p0 = torch.arange(rank * seg, (rank + 1) * seg, dtype=torch.int32, device=dev) + 1
        p1 = torch.arange(32768 - (rank + 1) * seg, 32768 - rank * seg, dtype=torch.int32, device=dev) + 1
        ke_zig = torch.cat([p0, p1])
        _check_fused_mqa_topk(
            q, k, k_sc, w, cu_ks, ke_zig,
            q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k,
            label=f"pcp8_zigzag_rank{rank}", check_rows=[0, 1024, 2047, 2048, 3072, 4095],
        )

    # 5. CUDA Graph capture/replay with dynamic LPT queue mutated across replays
    g_ke = ke_t32.clone()
    g_out = torch.empty((m_pcp, top_k), dtype=torch.int32, device=dev)
    dsa_fused_mqa_topk_prefill(
        q, k, k_sc, w, cu_ks, g_ke, q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k, out=g_out
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsa_fused_mqa_topk_prefill(
            q, k, k_sc, w, cu_ks, g_ke, q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k, out=g_out
        )
    for new_ke in (ke_short, ke_one, ke_t32):
        g_ke.copy_(new_ke)
        graph.replay()
        torch.cuda.synchronize()
        eager = dsa_fused_mqa_topk_prefill(
            q, k, k_sc, w, cu_ks, new_ke, q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k
        )
        assert torch.equal(torch.sort(g_out, dim=-1).values, torch.sort(eager, dim=-1).values)

    # 6. Long-N (N=98304) multi-iteration high-compaction stress (guards compact_slab_128 SMEM WAR)
    n_long = 98304
    k_long = torch.randint(0, 256, (n_long, 64), dtype=torch.uint8, device=dev)
    k_sc_long = torch.full((n_long,), 0x7F7F7F7F, dtype=torch.int32, device=dev)
    q_long = torch.full((m_pcp, 32, 64), 0x22, dtype=torch.uint8, device=dev)
    # Mix positive/negative weights + concentrated spike so both rows in a WG compact repeatedly
    w_long = torch.randn((m_pcp, 32), dtype=torch.float32, device=dev) * 0.2 + 0.05
    pos0 = torch.arange(73728, 75776, dtype=torch.int32, device=dev) + 1
    pos1 = torch.arange(88064, 90112, dtype=torch.int32, device=dev) + 1
    ke_long = torch.cat([pos0, pos1]).contiguous()
    for _ in range(50):
        out_long = dsa_fused_mqa_topk_prefill(
            q_long, k_long, k_sc_long, w_long, cu_ks, ke_long,
            q_scales=q_sc, kv_format=KVCacheFormat.MXFP4, top_k=top_k,
        )
    torch.cuda.synchronize()
    assert int(out_long.min().item()) >= 0 and bool((out_long < ke_long.unsqueeze(1)).all().item())

    print("[PASS] test_dsa_fused_mqa_topk_prefill_dynamic_lpt_and_t32")


# ---------------------------------------------------------------------------
# 3. sparse_mla_index_remap Tests
# ---------------------------------------------------------------------------


def test_sparse_mla_index_remap() -> None:
    torch.manual_seed(600)
    dev = torch.device("cuda")

    num_reqs = 16
    max_blocks = 128
    # Strided block table (padded columns)
    bt_raw = torch.randint(1, 2000, (num_reqs, max_blocks + 7), dtype=torch.int32, device=dev)
    block_table = bt_raw[:, :max_blocks]

    for compact in (True, False):
        for block_size, block_stride_rows in ((64, None), (64, 96), (48, 64), (16, 16)):
            for k_cols in (0, 17, 512, 2048, 2500):
                t_rows = 24
                req_ids = torch.randint(0, num_reqs, (t_rows,), dtype=torch.int32, device=dev)
                req_ids[0] = -1          # negative req_id -> all invalid
                req_ids[1] = num_reqs    # OOB req_id -> all invalid

                max_tok = max_blocks * block_size
                tk_raw = torch.randint(-200, max_tok + 300, (t_rows, k_cols + 5), dtype=torch.int32, device=dev)
                topk_indices = tk_raw[:, :k_cols]  # row-strided
                if k_cols > 0:
                    # Scatter -1s and OOBs
                    topk_indices[:, ::5] = -1
                    topk_indices[2, :] = -1  # all invalid row

                got_idx, got_cnt = sparse_mla_index_remap(
                    req_ids,
                    block_table,
                    topk_indices,
                    block_size=block_size,
                    block_stride_rows=block_stride_rows,
                    compact_to_front=compact,
                )
                ref_idx, ref_cnt = sparse_mla_index_remap_ref(
                    req_ids,
                    block_table,
                    topk_indices,
                    block_size=block_size,
                    block_stride_rows=block_stride_rows,
                    compact_to_front=compact,
                )
                assert torch.equal(got_cnt, ref_cnt), (
                    f"remap count mismatch compact={compact} bs={block_size} stride={block_stride_rows} K={k_cols}"
                )
                assert torch.equal(got_idx, ref_idx), (
                    f"remap indices mismatch compact={compact} bs={block_size} stride={block_stride_rows} K={k_cols}"
                )

    # idx_mapping indirection (including negative mapped entry) + in-place out_indices
    idx_mapping = torch.randperm(num_reqs, dtype=torch.int32, device=dev)
    idx_mapping[3] = -1
    req_ids = torch.arange(num_reqs, dtype=torch.int32, device=dev)
    topk_orig = torch.randint(-10, max_blocks * 64 + 100, (num_reqs, 2048), dtype=torch.int32, device=dev)
    topk_inplace = topk_orig.clone()
    got_idx, got_cnt = sparse_mla_index_remap(
        req_ids,
        block_table,
        topk_inplace,
        block_size=64,
        block_stride_rows=80,
        compact_to_front=True,
        idx_mapping=idx_mapping,
        out_indices=topk_inplace,
    )
    ref_idx, ref_cnt = sparse_mla_index_remap_ref(
        req_ids,
        block_table,
        topk_orig,
        block_size=64,
        block_stride_rows=80,
        compact_to_front=True,
        idx_mapping=idx_mapping,
    )
    assert got_idx.data_ptr() == topk_inplace.data_ptr()
    assert torch.equal(got_cnt, ref_cnt) and torch.equal(got_idx, ref_idx)

    # T == 0 empty batch
    out_i0, out_c0 = sparse_mla_index_remap(
        torch.empty((0,), dtype=torch.int32, device=dev),
        block_table,
        torch.empty((0, 2048), dtype=torch.int32, device=dev),
    )
    assert out_i0.shape == (0, 2048) and out_c0.shape == (0,)

    # Fail-fast checks
    _assert_raises(
        ValueError,
        lambda: sparse_mla_index_remap(req_ids, block_table, topk_orig, block_size=0),
        "block_size=0",
    )
    _assert_raises(
        ValueError,
        lambda: sparse_mla_index_remap(req_ids.long(), block_table, topk_orig),
        "int64 req_ids",
    )

    # Chained PDL CUDA Graph: `dsa_topk_select` -> `sparse_mla_index_remap`
    t_rows, max_cols, top_k = 16, 16384, 2048
    g_logits = torch.randn((t_rows, max_cols), dtype=torch.bfloat16, device=dev)
    g_lens = torch.randint(500, max_cols, (t_rows,), dtype=torch.int32, device=dev)
    g_reqs = torch.randint(0, num_reqs, (t_rows,), dtype=torch.int32, device=dev)
    g_topk = torch.empty((t_rows, top_k), dtype=torch.int32, device=dev)
    g_phys = torch.empty((t_rows, top_k), dtype=torch.int32, device=dev)
    g_cnt = torch.empty((t_rows,), dtype=torch.int32, device=dev)

    # Warmup
    dsa_topk_select(g_logits, seq_lens=g_lens, top_k=top_k, out=g_topk)
    sparse_mla_index_remap(g_reqs, block_table, g_topk, block_size=64, out_indices=g_phys, out_valid_counts=g_cnt)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsa_topk_select(g_logits, seq_lens=g_lens, top_k=top_k, out=g_topk)
        sparse_mla_index_remap(
            g_reqs, block_table, g_topk, block_size=64, compact_to_front=True, out_indices=g_phys, out_valid_counts=g_cnt
        )

    g_logits.normal_(0.0, 1.0)
    g_lens[0] = 300
    g_lens[1] = 12000
    graph.replay()
    torch.cuda.synchronize()

    ref_tk = dsa_topk_select_ref(g_logits, seq_lens=g_lens, top_k=top_k)
    ref_phys, ref_cnt = sparse_mla_index_remap_ref(g_reqs, block_table, g_topk, block_size=64, compact_to_front=True)
    _assert_topk_exact_set(g_topk, ref_tk, g_lens.cpu().tolist(), top_k, "chained_graph topk")
    assert torch.equal(g_cnt, ref_cnt) and torch.equal(g_phys, ref_phys)

    print("[PASS] test_sparse_mla_index_remap")


def main() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    status = aot_status()
    expected = {
        "dsa_topk_select[dtype=fp32]",
        "dsa_topk_select[dtype=bf16]",
        "dsa_fused_mqa_topk_prefill[kv_format=fp8_e4m3]",
        "dsa_fused_mqa_topk_prefill[kv_format=mxfp4]",
        "sparse_mla_index_remap",
    }
    assert status["loaded"] and expected.issubset(set(status["kernels"])), (
        f"Missing DSA Top-K / Remap AOT kernels: {expected - set(status['kernels'])}"
    )
    test_dsa_topk_select()
    test_dsa_fused_mqa_topk_prefill()
    test_dsa_fused_mqa_topk_prefill_skewed()
    test_dsa_fused_mqa_topk_prefill_dynamic_lpt_and_t32()
    test_sparse_mla_index_remap()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL DSA TOPK & INDEX REMAP TESTS PASSED!")


if __name__ == "__main__":
    main()
