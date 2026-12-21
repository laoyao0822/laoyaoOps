"""KDA Parity & CUDA Graph E2E Verification Suite.

Covers:
- `kda_causal_conv1d_prefill` prefix-cache checkpoint export (`checkpoint_offsets` &
  `checkpoint_state_indices`):
  * `ckpt_off < W-1` (1, 2: blending `initial_conv_state` / zeros + raw `x`),
  * `ckpt_off >= W-1` (3, 16, 48, 64, 80), `ckpt_off == seqlen`,
  * `-1` and `0` skip, `ckpt_off > seqlen` skip, slot `0` skip (slot-0 NaN sink untouched),
  * mixed `has_initial_state`, COW & in-place slot aliasing (`in==out`, `in==ckpt`, `ckpt==out`),
  * BF16 & FP32 `conv_state`, SD & DS layouts, fast SD path & general (`bias`/`none`/`D%64`) path,
  * full 2-stage prefix-cache split equivalence (single-shot conv1d+chunk_prefill vs split at ckpt),
  * CUDA Graph capture & mutated replay, fail-fast contract checks.
- `kda_recoverssm_verify` fused `token_indx` gather/scatter & trailing padding zero-fill:
  * shuffled/scattered subset rows inside larger `[T_total, H, D]` buffers with untouched rows verified,
  * full-permutation KDA-over-DP mode with trailing padding zero-fill (balanced, unbalanced,
    `empty_all` `real_tokens==0`, and `B==0`),
  * both `int32` and `int64` `token_indx`, strided `in_proj` slices,
  * all 4 modes (BF16/FP32 ssm_state x SD/DS conv_state), Standard & Deferred Fused,
    `raw_g` & fused `f_b_proj`, with & without fused sigmoid-gated RMSNorm,
  * `Q in {2, 4, 5, 6, 8}`, slot-0 padding sink (NaN untouched, active slot-0 output rows zeroed),
  * exact parity with `index_select -> unindexed verify -> index_copy_`,
  * CUDA Graph capture & mutated replay, fail-fast contract checks.
- `kda_chunk_prefill` on-chip fused `f_b_proj` (`raw_g=None, f_a, f_b_weight`):
  * exact parity vs unfused `F.linear(f_a, f_b_weight) -> kda_chunk_prefill` AND PyTorch `kda_chunk_prefill_ref`,
  * single-seq (both direct & long segmented-scan path `T=1400 > 18*64`), varlen packed `cu_seqlens`
    with non-multiple-of-64 lengths,
  * contiguous 16B-aligned TMA `f_a` and unaligned row-strided `f_a`,
  * bounded (`-5.0`) and unbounded (`None`) gates, FP32 and BF16 `ssm_state`,
  * with/without `initial_state`, COW, slot-0 NaN sink, mid-chunk & boundary prefix checkpoints,
  * CUDA Graph capture & mutated replay (both direct and segmented-scan paths).
"""

from __future__ import annotations

import sys

import torch

import laoyao_ops as ops
from laoyao_ops.kernels.ref import (
    kda_causal_conv1d_prefill_ref,
    kda_chunk_prefill_ref,
    kda_recoverssm_verify_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        return 1.0
    return torch.nn.functional.cosine_similarity(af, bf, dim=0).item()


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return (a.float() - b.float()).abs().max().item()


def _make_conv_state(
    num_slots: int, state_len: int, dim3: int, dtype: torch.dtype, layout: str, dev: torch.device
) -> torch.Tensor:
    if layout == "SD":
        t = torch.randn((num_slots, state_len, dim3), dtype=dtype, device=dev) * 0.3
    else:
        t = torch.randn((num_slots, dim3, state_len), dtype=dtype, device=dev) * 0.3
    t[0].fill_(float("nan"))
    return t


def _make_ssm_state(num_slots: int, h: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    t = torch.randn((num_slots, h, 128, 128), dtype=dtype, device=dev) * 0.05
    t[0].fill_(float("nan"))
    return t


def _assert_slot0_nan_untouched(buf: torch.Tensor, label: str) -> None:
    assert torch.isnan(buf[0]).all(), f"{label}: slot 0 was mutated!"


# ---------------------------------------------------------------------------
# kda_causal_conv1d_prefill checkpoint export
# ---------------------------------------------------------------------------


def test_conv1d_prefill_checkpoint_boundaries() -> None:
    """Verify all checkpoint boundary cases across BF16/FP32 conv_state, SD/DS, fast & general paths."""
    torch.manual_seed(1050)
    dev = torch.device("cuda")

    # Sequence lengths and checkpoint cases:
    # seq 0: len=0  (empty seq, skip)
    # seq 1: len=1, ckpt_off=1  (< W-1, == seqlen, has_init=True)
    # seq 2: len=2, ckpt_off=1  (< W-1, has_init=False -> zeros + x[0])
    # seq 3: len=2, ckpt_off=2  (< W-1, == seqlen, has_init=True -> init[2], x[0], x[1])
    # seq 4: len=5, ckpt_off=1  (< W-1, in_slot == out_slot, has_init=True -> race-free!)
    # seq 5: len=5, ckpt_off=2  (< W-1, in_slot == ckpt_slot, has_init=True -> race-free!)
    # seq 6: len=4, ckpt_off=3  (== W-1, out_slot == 0 sink -> only ckpt written!)
    # seq 7: len=16, ckpt_off=-1 (negative skip)
    # seq 8: len=16, ckpt_off=0  (zero skip)
    # seq 9: len=16, ckpt_off=8, ckpt_slot=0 (slot-0 skip)
    # seq 10: len=16, ckpt_off=20 (> seqlen skip)
    # seq 11: len=65, ckpt_off=48 (mid multi-chunk, >= W-1, COW)
    # seq 12: len=65, ckpt_off=65 (== seqlen, multi-chunk)
    # seq 13: len=4, ckpt_off=2, ckpt_slot == out_slot (final out_slot wins!)
    seqlens = [0, 1, 2, 2, 5, 5, 4, 16, 16, 16, 16, 65, 65, 4]
    cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], dtype=torch.int32, device=dev)
    t_total = int(cu[-1].item())

    in_idx = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.int32, device=dev)
    out_idx = torch.tensor([15, 16, 17, 18, 5, 19, 0, 20, 21, 22, 23, 24, 25, 26], dtype=torch.int32, device=dev)
    has_init = torch.tensor(
        [True, True, False, True, True, True, False, True, True, True, True, True, False, True],
        device=dev,
    )
    ckpt_off = torch.tensor([1, 1, 1, 2, 1, 2, 3, -1, 0, 8, 20, 48, 65, 2], dtype=torch.int32, device=dev)
    ckpt_idx = torch.tensor([27, 28, 29, 30, 31, 6, 32, 33, 34, 0, 35, 36, 37, 26], dtype=torch.int32, device=dev)

    configs = [
        # (cs_dtype, layout, has_bias, act, d_proj)
        (torch.bfloat16, "SD", False, "silu", 12 * 128),  # fast SD BF16 path
        (torch.float32, "SD", False, "silu", 12 * 128),   # fast SD FP32 path
        (torch.bfloat16, "DS", False, "silu", 6 * 128),   # general n128 DS BF16
        (torch.float32, "DS", True, "none", 6 * 128),     # general n128 DS FP32 + bias + no-silu
        (torch.bfloat16, "SD", True, None, 3 * 64),       # general n64 (D%128!=0, D%64==0)
    ]

    for cs_dtype, layout, has_bias, act, d_proj in configs:
        dim3 = 3 * d_proj
        in_proj = torch.randn((t_total, dim3 + d_proj + 16), dtype=torch.bfloat16, device=dev) * 0.5
        qkv = in_proj[:, :dim3]
        w = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        bias = torch.randn((dim3,), dtype=torch.float32, device=dev) * 0.1 if has_bias else None

        cs = _make_conv_state(40, 5, dim3, cs_dtype, layout, dev)
        cs_ref = cs.clone()
        # Snapshot slots that must NOT be mutated (skipped checkpoints & read-only COW sources)
        untouched_slots = [1, 2, 3, 4, 7, 12, 27, 33, 34, 35]
        snaps = {s: cs[s].clone() for s in untouched_slots}

        q, k, v = ops.kda_causal_conv1d_prefill(
            qkv,
            w,
            cs,
            cu,
            out_idx,
            in_state_indices=in_idx,
            has_initial_state=has_init,
            bias=bias,
            activation=act,
            conv_layout=layout,
            checkpoint_offsets=ckpt_off,
            checkpoint_state_indices=ckpt_idx,
        )
        rq, rk, rv = kda_causal_conv1d_prefill_ref(
            qkv,
            w,
            cs_ref,
            cu,
            out_idx,
            in_state_indices=in_idx,
            has_initial_state=has_init,
            bias=bias,
            activation=act,
            conv_layout=layout,
            checkpoint_offsets=ckpt_off,
            checkpoint_state_indices=ckpt_idx,
        )
        tag = f"conv1d_ckpt({cs_dtype}/{layout}/bias={has_bias}/act={act}/D={d_proj})"
        for name, got, exp in (("q", q, rq), ("k", k, rk), ("v", v, rv)):
            assert _max_abs(got, exp) < 1e-2, f"{tag} {name}: {_max_abs(got, exp)}"
        _assert_slot0_nan_untouched(cs, tag)
        assert torch.equal(cs[1:], cs_ref[1:]), f"{tag}: conv_state mismatch vs ref"
        for s, orig in snaps.items():
            assert torch.equal(cs[s], orig), f"{tag}: slot {s} was unexpectedly mutated"
        # seq 12: ckpt_off == seqlen => checkpoint slot 37 must equal final slot 25 on active W-1=3 taps
        if layout == "SD":
            assert torch.equal(cs[37, :3, :], cs[25, :3, :]), f"{tag}: ckpt_off==seqlen mismatch"
        else:
            assert torch.equal(cs[37, :, :3], cs[25, :, :3]), f"{tag}: ckpt_off==seqlen mismatch"

    # Fail-fast contract checks
    qkv_s = torch.randn((8, 384), dtype=torch.bfloat16, device=dev)
    w_s = torch.randn((384, 4), dtype=torch.float32, device=dev)
    cs_s = _make_conv_state(4, 3, 384, torch.bfloat16, "SD", dev)
    cu_s = torch.tensor([0, 8], dtype=torch.int32, device=dev)
    idx_s = torch.tensor([1], dtype=torch.int32, device=dev)
    _assert_raises(
        ValueError,
        lambda: ops.kda_causal_conv1d_prefill(qkv_s, w_s, cs_s, cu_s, idx_s, checkpoint_offsets=idx_s),
        "only checkpoint_offsets",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_causal_conv1d_prefill(qkv_s, w_s, cs_s, cu_s, idx_s, checkpoint_state_indices=idx_s),
        "only checkpoint_state_indices",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_causal_conv1d_prefill(
            qkv_s,
            w_s,
            cs_s,
            cu_s,
            idx_s,
            checkpoint_offsets=torch.tensor([4, 4], dtype=torch.int32, device=dev),
            checkpoint_state_indices=idx_s,
        ),
        "checkpoint_offsets len mismatch",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_causal_conv1d_prefill(
            qkv_s,
            w_s,
            cs_s,
            cu_s,
            idx_s,
            checkpoint_offsets=torch.tensor([4], dtype=torch.int64, device=dev),
            checkpoint_state_indices=idx_s,
        ),
        "checkpoint_offsets non-int32",
    )
    print("[PASS] test_conv1d_prefill_checkpoint_boundaries")


def test_conv1d_prefill_2stage_prefix_cache_split() -> None:
    """Single-shot prefill (with conv+ssm checkpoints) == 2-stage split-at-checkpoint resume."""
    torch.manual_seed(1051)
    dev = torch.device("cuda")
    h = 8
    d_proj = h * 128
    dim3 = 3 * d_proj

    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.2
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2

    # Test both sub-window split (ckpt=2, mixing init_state + x) and 16-tok aligned split (ckpt=48, 64)
    for cs_dtype, layout in ((torch.bfloat16, "SD"), (torch.float32, "DS")):
        for total_len, split_at, use_init in ((10, 2, True), (10, 1, True), (112, 48, False), (130, 64, True)):
            qkv = torch.randn((total_len, dim3), dtype=torch.bfloat16, device=dev) * 0.4
            raw_g = torch.randn((total_len, h, 128), dtype=torch.bfloat16, device=dev) * 0.4
            raw_beta = torch.randn((total_len, h), dtype=torch.bfloat16, device=dev) * 0.4

            cs_one = _make_conv_state(6, 4, dim3, cs_dtype, layout, dev)
            ss_one = _make_ssm_state(6, h, torch.float32, dev)
            cs_two = cs_one.clone()
            ss_two = ss_one.clone()

            cu_full = torch.tensor([0, total_len], dtype=torch.int32, device=dev)
            in_slot = torch.tensor([1 if use_init else 0], dtype=torch.int32, device=dev)
            out_slot = torch.tensor([2], dtype=torch.int32, device=dev)
            ckpt_off = torch.tensor([split_at], dtype=torch.int32, device=dev)
            ckpt_slot = torch.tensor([3], dtype=torch.int32, device=dev)

            # Single-shot: run full sequence and export conv checkpoint at `split_at`
            q_full, k_full, v_full = ops.kda_causal_conv1d_prefill(
                qkv,
                w_conv,
                cs_one,
                cu_full,
                out_slot,
                in_state_indices=in_slot,
                conv_layout=layout,
                checkpoint_offsets=ckpt_off,
                checkpoint_state_indices=ckpt_slot,
            )

            # Resume stage-2 strictly from exported checkpoint slot 3 on qkv[split_at:]
            cu_tail = torch.tensor([0, total_len - split_at], dtype=torch.int32, device=dev)
            tail_out_slot = torch.tensor([4], dtype=torch.int32, device=dev)
            q_tail, k_tail, v_tail = ops.kda_causal_conv1d_prefill(
                qkv[split_at:],
                w_conv,
                cs_one,
                cu_tail,
                tail_out_slot,
                in_state_indices=ckpt_slot,
                conv_layout=layout,
            )
            assert torch.equal(q_tail, q_full[split_at:]), f"2-stage conv q mismatch (split={split_at})"
            assert torch.equal(k_tail, k_full[split_at:]), f"2-stage conv k mismatch (split={split_at})"
            assert torch.equal(v_tail, v_full[split_at:]), f"2-stage conv v mismatch (split={split_at})"
            if layout == "SD":
                assert torch.equal(cs_one[4, :3, :], cs_one[2, :3, :]), f"2-stage final conv_state mismatch (split={split_at})"
            else:
                assert torch.equal(cs_one[4, :, :3], cs_one[2, :, :3]), f"2-stage final conv_state mismatch (split={split_at})"

            # For 16-token-aligned splits, also verify full conv1d + kda_chunk_prefill 2-stage parity
            if (split_at % 16) == 0:
                o_full = ops.kda_chunk_prefill(
                    q_full.view(total_len, h, 128),
                    k_full.view(total_len, h, 128),
                    v_full.view(total_len, h, 128),
                    raw_g,
                    raw_beta,
                    a_log,
                    dt_bias,
                    ss_one,
                    cu_full,
                    out_slot,
                    in_state_indices=in_slot,
                    checkpoint_offsets=ckpt_off,
                    checkpoint_state_indices=ckpt_slot,
                )
                o_tail = ops.kda_chunk_prefill(
                    q_tail.view(total_len - split_at, h, 128),
                    k_tail.view(total_len - split_at, h, 128),
                    v_tail.view(total_len - split_at, h, 128),
                    raw_g[split_at:],
                    raw_beta[split_at:],
                    a_log,
                    dt_bias,
                    ss_one,
                    cu_tail,
                    tail_out_slot,
                    in_state_indices=ckpt_slot,
                )
                assert _cos_sim(o_tail, o_full[split_at:]) > 0.9999
                assert _rel_l2(o_tail, o_full[split_at:]) < 1e-3
                assert _rel_l2(ss_one[4], ss_one[2]) < 1e-3
                # Also verify against independent reference split
                o_ref = kda_chunk_prefill_ref(
                    q_full.view(total_len, h, 128),
                    k_full.view(total_len, h, 128),
                    v_full.view(total_len, h, 128),
                    raw_g,
                    raw_beta,
                    a_log,
                    dt_bias,
                    ss_two,
                    cu_full,
                    out_slot,
                    in_state_indices=in_slot,
                    checkpoint_offsets=ckpt_off,
                    checkpoint_state_indices=ckpt_slot,
                )
                assert _rel_l2(o_full, o_ref) < 1.5e-2
                assert _rel_l2(ss_one[3], ss_two[3]) < 1.5e-2

            _assert_slot0_nan_untouched(cs_one, "2-stage cs")
            _assert_slot0_nan_untouched(ss_one, "2-stage ss")
    print("[PASS] test_conv1d_prefill_2stage_prefix_cache_split")


def test_conv1d_prefill_checkpoint_cuda_graph() -> None:
    """CUDA Graph capture + mutated replay of `kda_causal_conv1d_prefill` with checkpoint export."""
    torch.manual_seed(1052)
    dev = torch.device("cuda")
    h = 8
    d_proj = h * 128
    dim3 = 3 * d_proj
    t_total = 98

    qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    cu = torch.tensor([0, 2, 34, 98], dtype=torch.int32, device=dev)
    in_idx = torch.tensor([1, 2, 3], dtype=torch.int32, device=dev)
    out_idx = torch.tensor([4, 5, 6], dtype=torch.int32, device=dev)
    ckpt_off = torch.tensor([1, 16, 48], dtype=torch.int32, device=dev)
    ckpt_idx = torch.tensor([7, 8, 9], dtype=torch.int32, device=dev)
    cs = _make_conv_state(12, 4, dim3, torch.bfloat16, "SD", dev)
    oq = torch.empty((t_total, d_proj), dtype=torch.bfloat16, device=dev)
    ok = torch.empty((t_total, d_proj), dtype=torch.bfloat16, device=dev)
    ov = torch.empty((t_total, d_proj), dtype=torch.bfloat16, device=dev)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ops.kda_causal_conv1d_prefill(
            qkv, w_conv, cs, cu, out_idx,
            in_state_indices=in_idx,
            checkpoint_offsets=ckpt_off,
            checkpoint_state_indices=ckpt_idx,
            out_q=oq, out_k=ok, out_v=ov,
        )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        ops.kda_causal_conv1d_prefill(
            qkv, w_conv, cs, cu, out_idx,
            in_state_indices=in_idx,
            checkpoint_offsets=ckpt_off,
            checkpoint_state_indices=ckpt_idx,
            out_q=oq, out_k=ok, out_v=ov,
        )

    qkv.copy_(torch.randn_like(qkv) * 0.4)
    cs_eager = cs.clone()
    g.replay()
    torch.cuda.synchronize()

    eq, ek, ev = ops.kda_causal_conv1d_prefill(
        qkv, w_conv, cs_eager, cu, out_idx,
        in_state_indices=in_idx,
        checkpoint_offsets=ckpt_off,
        checkpoint_state_indices=ckpt_idx,
    )
    assert torch.equal(oq, eq) and torch.equal(ok, ek) and torch.equal(ov, ev)
    assert torch.equal(cs[1:], cs_eager[1:])
    _assert_slot0_nan_untouched(cs, "conv1d ckpt graph")
    print("[PASS] test_conv1d_prefill_checkpoint_cuda_graph")


# ---------------------------------------------------------------------------
# kda_recoverssm_verify fused token_indx gather/scatter
# ---------------------------------------------------------------------------


def test_recoverssm_verify_token_indx_scattered_subset() -> None:
    """Scattered subset `token_indx` inside larger `[T_total, H, D]` buffers leaves untouched rows intact."""
    torch.manual_seed(1060)
    dev = torch.device("cuda")
    h = 8
    d_proj = h * 128
    dim3 = 3 * d_proj

    # Test ALL 4 modes (BF16/FP32 x SD/DS) across Q in {2, 4, 5, 6, 8}, both int32 & int64,
    # both Standard and Deferred Fused, and both small B (FP32 split) and large B (FP32 WS / BF16 DS WS).
    cases = [
        # (B, Q, s_dtype, c_dtype, layout, idx_dtype, fuse_fb, fuse_onorm, use_def)
        (4, 2, torch.bfloat16, torch.bfloat16, "SD", torch.int32, False, False, False),
        (4, 4, torch.bfloat16, torch.bfloat16, "DS", torch.int64, False, False, False),
        (32, 5, torch.bfloat16, torch.bfloat16, "DS", torch.int64, False, False, False),  # BF16 5-warp DS WS
        (64, 6, torch.bfloat16, torch.bfloat16, "DS", torch.int64, False, False, False),  # BF16 5-warp DS WS Q=6 multi-wave
        (64, 6, torch.bfloat16, torch.bfloat16, "DS", torch.int64, False, True, False),   # BF16 5-warp DS WS Q=6 + o_norm
        (64, 6, torch.bfloat16, torch.bfloat16, "DS", torch.int32, True, False, False),   # BF16 5-warp DS WS Q=6 + TMEM f_b
        (64, 6, torch.bfloat16, torch.bfloat16, "DS", torch.int64, True, True, False),    # BF16 5-warp DS WS Q=6 + TMEM f_b + o_norm
        (32, 5, torch.bfloat16, torch.bfloat16, "SD", torch.int32, False, False, False),  # BF16 4-warp SD kStdFast
        (6, 6, torch.bfloat16, torch.bfloat16, "SD", torch.int64, True, True, True),      # BF16 General Deferred Q=6
        (4, 8, torch.bfloat16, torch.float32, "DS", torch.int32, False, True, False),     # BF16 General Q=8 + o_norm
        (4, 2, torch.float32, torch.bfloat16, "SD", torch.int32, False, False, False),    # FP32 Split SD Q=2
        (6, 6, torch.float32, torch.float32, "DS", torch.int64, True, True, True),        # FP32 Split DS Deferred Q=6
        (32, 5, torch.float32, torch.bfloat16, "SD", torch.int64, True, True, True),      # FP32 WS SD Deferred Q=5
        (32, 8, torch.float32, torch.float32, "DS", torch.int32, False, False, False),    # FP32 WS DS Standard Q=8
    ]

    for b_size, q_len, s_dtype, c_dtype, layout, idx_dtype, fuse_fb, fuse_onorm, use_def in cases:
        n_active = b_size * q_len
        extra_untouched = 23
        t_total = n_active + extra_untouched

        # Random scattered subset of `n_active` physical rows inside `[0, t_total)`
        perm = torch.randperm(t_total, device=dev)
        token_indx = perm[:n_active].to(idx_dtype).contiguous()
        untouched_rows = perm[n_active:]

        # Strided in_proj buffer (16B-aligned stride)
        row_width = dim3 + d_proj + h + 8
        in_proj = torch.randn((t_total, row_width), dtype=torch.bfloat16, device=dev) * 0.4
        qkv = in_proj[:, :dim3]
        raw_beta = in_proj[:, dim3 + d_proj : dim3 + d_proj + h]
        raw_g = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
        f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
        o_gate = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev)
        w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.3 + 1.0

        num_slots = b_size + 4
        cs = _make_conv_state(num_slots, q_len + 3, dim3, c_dtype, layout, dev)
        ss = _make_ssm_state(num_slots, h, s_dtype, dev)
        cs_ref, ss_ref = cs.clone(), ss.clone()
        cs_gs, ss_gs = cs.clone(), ss.clone()

        state_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        state_idx[0] = 0  # slot-0 padding sink (output rows must be zeroed!)
        rec_rows = torch.arange(b_size, dtype=torch.int32, device=dev)
        rec_rows[1] = -1

        corr = torch.randn((b_size, h, q_len, 128), dtype=torch.float32, device=dev) * 0.1
        kg = torch.randn((b_size, h, q_len, 256), dtype=torch.bfloat16, device=dev) * 0.3
        corr_ref, kg_ref = corr.clone(), kg.clone()
        corr_gs, kg_gs = corr.clone(), kg.clone()

        pend = None
        if use_def:
            pend = torch.randint(0, q_len + 1, (b_size,), dtype=torch.int32, device=dev)
            pend[0] = 1

        # Fill output buffer with non-zero sentinel to prove active+slot0 written & untouched intact
        sentinel = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev)
        out = sentinel.clone()
        out_ref = sentinel.clone()

        common_kwargs = dict(
            pending_accepted=pend,
            lower_bound=-5.0,
            norm_eps=1e-5,
            conv_layout=layout,
        )
        if fuse_fb:
            common_kwargs["f_a"] = f_a
            common_kwargs["f_b_weight"] = f_b_w
        else:
            common_kwargs["raw_g"] = raw_g
        if fuse_onorm:
            common_kwargs["o_gate"] = o_gate
            common_kwargs["norm_weight"] = nw

        # 1. Indexed GPU kernel (uniform Q via query_start_loc=None!)
        ops.kda_recoverssm_verify(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg,
            token_indx=token_indx, out=out, **common_kwargs,
        )
        # 2. Indexed PyTorch math reference
        kda_recoverssm_verify_ref(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs_ref, ss_ref, state_idx, rec_rows, corr_ref, kg_ref,
            token_indx=token_indx, out=out_ref, **common_kwargs,
        )
        # 3. Explicit gather -> unindexed GPU verify -> scatter parity check
        idx64 = token_indx.to(torch.int64)
        gs_kwargs = dict(
            pending_accepted=pend,
            lower_bound=-5.0,
            norm_eps=1e-5,
            conv_layout=layout,
        )
        if fuse_fb:
            gs_kwargs["f_a"] = f_a.index_select(0, idx64)
            gs_kwargs["f_b_weight"] = f_b_w
        else:
            gs_kwargs["raw_g"] = raw_g.index_select(0, idx64)
        if fuse_onorm:
            gs_kwargs["o_gate"] = o_gate.index_select(0, idx64)
            gs_kwargs["norm_weight"] = nw
        out_compact = ops.kda_recoverssm_verify(
            qkv.index_select(0, idx64),
            raw_beta.index_select(0, idx64),
            w_conv, a_log, dt_bias, cs_gs, ss_gs, state_idx, rec_rows, corr_gs, kg_gs,
            **gs_kwargs,
        )
        out_gs = sentinel.clone()
        out_gs.index_copy_(0, idx64, out_compact)

        tag = f"verify_subset(B={b_size},Q={q_len},{s_dtype},{layout},{idx_dtype},fb={fuse_fb},on={fuse_onorm},def={use_def})"
        # Untouched rows MUST be bit-exact equal to sentinel!
        assert torch.equal(out.index_select(0, untouched_rows), sentinel.index_select(0, untouched_rows)), (
            f"{tag}: untouched rows were modified!"
        )
        # Slot-0 active output rows MUST be exactly zero!
        slot0_rows = idx64[:q_len]
        assert (out.index_select(0, slot0_rows) == 0).all(), f"{tag}: slot-0 active rows not zeroed!"
        # Math parity vs reference
        assert _cos_sim(out, out_ref) > 0.9995, f"{tag}: cos={_cos_sim(out, out_ref)}"
        assert _max_abs(out, out_ref) < (5e-3 if s_dtype == torch.float32 else 2.5e-2), (
            f"{tag}: max_abs={_max_abs(out, out_ref)}"
        )
        # Exact parity vs gather -> unindexed GPU -> scatter
        assert _max_abs(out, out_gs) <= (1e-3 if s_dtype == torch.float32 else 2e-3), (
            f"{tag}: indexed vs gather-scatter max_abs={_max_abs(out, out_gs)}"
        )
        assert _max_abs(cs[1:], cs_gs[1:]) == 0.0, f"{tag}: conv_state mismatch vs gather-scatter"
        assert _max_abs(ss[1:], ss_gs[1:]) <= 1e-4, f"{tag}: ssm_state mismatch vs gather-scatter"
        assert _max_abs(corr, corr_gs) <= 1e-4, f"{tag}: corr mismatch vs gather-scatter"
        assert _max_abs(kg, kg_gs) == 0.0, f"{tag}: kg mismatch vs gather-scatter"
        _assert_slot0_nan_untouched(cs, f"{tag} cs")
        _assert_slot0_nan_untouched(ss, f"{tag} ss")

    print("[PASS] test_recoverssm_verify_token_indx_scattered_subset")


def test_recoverssm_verify_token_indx_dp_trailing_zero_fill() -> None:
    """Match k31p commit 851e496e5b: full permutation with varlen + trailing padding zero-fill + empty_all + B==0."""
    torch.manual_seed(1061)
    dev = torch.device("cuda")
    h = 8
    d_proj = h * 128
    dim3 = 3 * d_proj
    window = 6

    for s_dtype in (torch.bfloat16, torch.float32):
        for layout in ("SD", "DS"):
            for row_pad in (0, 8):
                for pad_tokens, empty_all in ((0, False), (17, False), (12, True)):
                    b_size = 16
                    slots = 3 * b_size + 1
                    if empty_all:
                        lens = torch.zeros(b_size, dtype=torch.int32)
                        state_idx = torch.zeros(b_size, dtype=torch.int32, device=dev)
                    else:
                        lens = torch.full((b_size,), window, dtype=torch.int32)
                        lens[0] = window - 2
                        lens[1] = 0
                        lens[-2:] = 0
                        state_idx = torch.randperm(slots - 1, device=dev)[:b_size].to(torch.int32) + 1
                        state_idx[3] = 0
                        state_idx[-2:] = 0

                    qsl = torch.zeros(b_size + 1, dtype=torch.int32)
                    qsl[1:] = torch.cumsum(lens, 0)
                    real_tokens = int(qsl[-1].item())
                    total_tokens = real_tokens + pad_tokens
                    qsl = qsl.to(dev)

                    width = 4 * d_proj + 128 + h + row_pad
                    projected = torch.randn((total_tokens, width), device=dev, dtype=torch.bfloat16) * 0.4
                    qkv = projected[:, :dim3]
                    raw_beta = projected[:, 4 * d_proj + 128 : 4 * d_proj + 128 + h]
                    raw_g = torch.randn((total_tokens, d_proj), device=dev, dtype=torch.bfloat16) * 0.5
                    token_indx = torch.randperm(total_tokens, device=dev, dtype=torch.int64)

                    a_log = torch.randn((h,), device=dev, dtype=torch.float32) * 0.5 - 1.0
                    dt_bias = torch.randn((d_proj,), device=dev, dtype=torch.float32) * 0.2
                    w_conv = torch.randn((dim3, 4), device=dev, dtype=torch.float32) * 0.25
                    rec_rows = torch.arange(b_size, dtype=torch.int32, device=dev)

                    cs = _make_conv_state(slots, window + 2, dim3, torch.bfloat16, layout, dev)
                    ss = _make_ssm_state(slots, h, s_dtype, dev)
                    cs_ref, ss_ref = cs.clone(), ss.clone()
                    corr = torch.zeros((b_size, h, window, 128), dtype=torch.float32, device=dev)
                    kg = torch.zeros((b_size, h, window, 256), dtype=torch.bfloat16, device=dev)
                    corr_ref, kg_ref = corr.clone(), kg.clone()

                    # Reference: index_select -> unindexed verify -> index_copy_ into zeros
                    ref_spec_out = torch.zeros((total_tokens, d_proj), device=dev, dtype=torch.bfloat16)
                    ops.kda_recoverssm_verify(
                        qkv.index_select(0, token_indx),
                        raw_beta.index_select(0, token_indx),
                        w_conv, a_log, dt_bias, cs_ref, ss_ref, state_idx, rec_rows, corr_ref, kg_ref,
                        query_start_loc=qsl,
                        raw_g=raw_g.index_select(0, token_indx),
                        lower_bound=-5.0,
                        conv_layout=layout,
                        out=ref_spec_out,
                    )
                    ref_out = torch.zeros((total_tokens, d_proj), device=dev, dtype=torch.bfloat16)
                    ref_out.index_copy_(0, token_indx, ref_spec_out)

                    # Candidate: fill with sentinel 7.0 to prove EVERY active + padding row is written!
                    out = torch.full((total_tokens, d_proj), 7.0, device=dev, dtype=torch.bfloat16)
                    ops.kda_recoverssm_verify(
                        qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg,
                        query_start_loc=qsl,
                        raw_g=raw_g,
                        token_indx=token_indx,
                        lower_bound=-5.0,
                        conv_layout=layout,
                        out=out,
                    )
                    tag = f"dp_pad({s_dtype},{layout},pad={row_pad},tail={pad_tokens},empty={empty_all})"
                    assert torch.equal(out, ref_out), f"{tag}: out max_abs={_max_abs(out, ref_out)}"
                    assert torch.equal(cs[1:], cs_ref[1:]), f"{tag}: conv_state mismatch"
                    assert torch.equal(ss[1:], ss_ref[1:]), f"{tag}: ssm_state mismatch"
                    assert torch.equal(corr, corr_ref), f"{tag}: corr mismatch"
                    assert torch.equal(kg, kg_ref), f"{tag}: kg mismatch"
                    _assert_slot0_nan_untouched(cs, f"{tag} cs")
                    _assert_slot0_nan_untouched(ss, f"{tag} ss")

    # Edge case: B == 0 with non-empty token_indx & trailing padding rows
    for s_dtype in (torch.bfloat16, torch.float32):
        t_pad = 12
        qkv0 = torch.randn((t_pad, dim3), dtype=torch.bfloat16, device=dev)
        rb0 = torch.randn((t_pad, h), dtype=torch.bfloat16, device=dev)
        rg0 = torch.randn((t_pad, d_proj), dtype=torch.bfloat16, device=dev)
        w0 = torch.randn((dim3, 4), dtype=torch.float32, device=dev)
        al0 = torch.randn((h,), dtype=torch.float32, device=dev)
        db0 = torch.randn((d_proj,), dtype=torch.float32, device=dev)
        cs0 = _make_conv_state(4, 7, dim3, torch.bfloat16, "SD", dev)
        ss0 = _make_ssm_state(4, h, s_dtype, dev)
        idx0 = torch.empty((0,), dtype=torch.int32, device=dev)
        qsl0 = torch.zeros((1,), dtype=torch.int32, device=dev)
        corr0 = torch.zeros((1, h, 5, 128), dtype=torch.float32, device=dev)
        kg0 = torch.zeros((1, h, 5, 256), dtype=torch.bfloat16, device=dev)
        tok0 = torch.randperm(t_pad, dtype=torch.int32, device=dev)[:7].contiguous()
        out0 = torch.full((t_pad, h, 128), 5.0, dtype=torch.bfloat16, device=dev)
        ops.kda_recoverssm_verify(
            qkv0, rb0, w0, al0, db0, cs0, ss0, idx0, idx0, corr0, kg0,
            query_start_loc=qsl0, raw_g=rg0, token_indx=tok0, out=out0,
        )
        assert (out0.index_select(0, tok0.to(torch.int64)) == 0).all(), "B=0 indexed rows not zeroed"
        mask = torch.ones(t_pad, dtype=torch.bool, device=dev)
        mask[tok0.to(torch.int64)] = False
        assert (out0[mask] == 5.0).all(), "B=0 unreferenced rows mutated"

    print("[PASS] test_recoverssm_verify_token_indx_dp_trailing_zero_fill")


def test_recoverssm_verify_token_indx_cuda_graph_and_fail_fast() -> None:
    """CUDA Graph capture + mutated replay and fail-fast contract checks for `token_indx`."""
    torch.manual_seed(1062)
    dev = torch.device("cuda")
    h = 8
    d_proj = h * 128
    dim3 = 3 * d_proj
    b_size = 8
    q_len = 5
    t_total = b_size * q_len + 11

    qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    raw_g = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.4
    raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev)
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    state_idx = torch.tensor([1, 2, 0, 3, 4, 5, 6, 7], dtype=torch.int32, device=dev)
    rec_rows = torch.arange(b_size, dtype=torch.int32, device=dev)
    qsl = torch.arange(0, b_size * q_len + 1, q_len, dtype=torch.int32, device=dev)
    token_indx = torch.randperm(t_total, dtype=torch.int64, device=dev)

    for s_dtype, layout in ((torch.bfloat16, "DS"), (torch.float32, "SD")):
        cs = _make_conv_state(12, q_len + 3, dim3, torch.bfloat16, layout, dev)
        ss = _make_ssm_state(12, h, s_dtype, dev)
        corr = torch.zeros((b_size, h, q_len, 128), dtype=torch.float32, device=dev)
        kg = torch.zeros((b_size, h, q_len, 256), dtype=torch.bfloat16, device=dev)
        out = torch.full((t_total, h, 128), 3.0, dtype=torch.bfloat16, device=dev)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            ops.kda_recoverssm_verify(
                qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg,
                query_start_loc=qsl, raw_g=raw_g, token_indx=token_indx, conv_layout=layout, out=out,
            )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ops.kda_recoverssm_verify(
                qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg,
                query_start_loc=qsl, raw_g=raw_g, token_indx=token_indx, conv_layout=layout, out=out,
            )

        # Mutate inputs + permutation + sentinel output before replay!
        cs_e, ss_e = cs.clone(), ss.clone()
        corr_e, kg_e = corr.clone(), kg.clone()
        qkv.copy_(torch.randn_like(qkv) * 0.4)
        token_indx.copy_(torch.randperm(t_total, dtype=torch.int64, device=dev))
        out.fill_(9.0)
        out_e = torch.full_like(out, 9.0)
        g.replay()
        torch.cuda.synchronize()

        ops.kda_recoverssm_verify(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs_e, ss_e, state_idx, rec_rows, corr_e, kg_e,
            query_start_loc=qsl, raw_g=raw_g, token_indx=token_indx, conv_layout=layout, out=out_e,
        )
        assert torch.equal(out, out_e), f"graph replay out mismatch ({s_dtype}/{layout})"
        assert torch.equal(cs[1:], cs_e[1:])
        assert torch.equal(ss[1:], ss_e[1:])
        assert torch.equal(corr, corr_e)
        assert torch.equal(kg, kg_e)
        _assert_slot0_nan_untouched(cs, f"graph cs {s_dtype}/{layout}")
        _assert_slot0_nan_untouched(ss, f"graph ss {s_dtype}/{layout}")

    # Fail-fast contract checks
    _assert_raises(
        ValueError,
        lambda: ops.kda_recoverssm_verify(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg,
            query_start_loc=qsl, raw_g=raw_g,
            token_indx=torch.arange(t_total, dtype=torch.int16, device=dev),
        ),
        "token_indx bad dtype",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_recoverssm_verify(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg,
            query_start_loc=qsl, raw_g=raw_g,
            token_indx=torch.arange(t_total + 1, dtype=torch.int64, device=dev),
        ),
        "token_indx len > T_total",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_recoverssm_verify(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg,
            query_start_loc=qsl, raw_g=raw_g,
            token_indx=torch.arange(t_total * 2, dtype=torch.int64, device=dev)[::2],
        ),
        "token_indx non-contiguous",
    )
    print("[PASS] test_recoverssm_verify_token_indx_cuda_graph_and_fail_fast")


# ---------------------------------------------------------------------------
# kda_chunk_prefill fused on-chip f_b_proj parity & CUDA Graph
# ---------------------------------------------------------------------------


def test_chunk_prefill_fused_fb_proj_parity() -> None:
    """Verify fused on-chip `f_b_proj` parity vs unfused `f_b_proj -> kda_chunk_prefill` and PyTorch ref."""
    torch.manual_seed(1070)
    dev = torch.device("cuda")
    h = 12

    cases = [
        # (seqlens, state_dtype, lower_bound, unaligned_fa, use_init, use_ckpt)
        ([193], torch.float32, -5.0, False, False, True),                                  # single-seq non-mul64 cold
        ([193], torch.bfloat16, None, True, True, True),                                   # single-seq unbounded unaligned
        ([1400], torch.float32, -5.0, False, True, True),                                  # single-seq long segmented-scan!
        ([1400], torch.bfloat16, -5.0, True, False, True),                                 # segmented-scan BF16 unaligned!
        ([0, 1, 13, 31, 63, 64, 65, 127, 128, 129, 257], torch.float32, -5.0, False, True, True),   # varlen aligned
        ([0, 1, 13, 31, 63, 64, 65, 127, 128, 129, 257], torch.float32, None, True, True, True),    # varlen unbounded unaligned
        ([0, 1, 13, 31, 63, 64, 65, 127, 128, 129, 257], torch.bfloat16, -5.0, True, True, False),  # varlen BF16 no ckpt
    ]

    for seqlens, state_dtype, lb, unaligned_fa, use_init, use_ckpt in cases:
        cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], dtype=torch.int32, device=dev)
        t_total = int(cu[-1].item())
        n_seqs = len(seqlens)

        q = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
        if unaligned_fa:
            fa_buf = torch.randn((t_total, 128 + 13), dtype=torch.bfloat16, device=dev) * 0.4
            f_a = fa_buf[:, 3:131]  # odd offset AND odd row stride -> non-TMA path
        else:
            f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
        f_b_w = torch.randn((h * 128, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
        raw_g = torch.nn.functional.linear(f_a, f_b_w).view(t_total, h, 128).contiguous()
        raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev)
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2

        num_slots = 3 * n_seqs + 4
        ssm_f = _make_ssm_state(num_slots, h, state_dtype, dev)
        ssm_u = ssm_f.clone()
        ssm_r = ssm_f.clone()

        in_idx = torch.arange(1, n_seqs + 1, dtype=torch.int32, device=dev) if use_init else torch.zeros((n_seqs,), dtype=torch.int32, device=dev)
        out_idx = torch.arange(n_seqs + 1, 2 * n_seqs + 1, dtype=torch.int32, device=dev)
        has_init = torch.ones((n_seqs,), dtype=torch.bool, device=dev)
        if n_seqs >= 4:
            out_idx[2] = 0        # slot-0 sink (no output state write)
            if use_init:
                in_idx[1] = 0     # cold start
                has_init[3] = False
        cow_snaps = {int(s.item()): ssm_f[int(s.item())].clone() for s in in_idx if int(s.item()) > 0}

        ckpt_off = None
        ckpt_idx = None
        if use_ckpt:
            offs = []
            for sl in seqlens:
                if sl >= 160:
                    offs.append(80)   # mid-chunk checkpoint in chunk 1
                elif sl >= 64:
                    offs.append(64)   # exact chunk boundary
                elif sl >= 16:
                    offs.append(16)   # mid-chunk checkpoint in chunk 0
                else:
                    offs.append(0)
            ckpt_off = torch.tensor(offs, dtype=torch.int32, device=dev)
            ckpt_idx = torch.arange(2 * n_seqs + 1, 3 * n_seqs + 1, dtype=torch.int32, device=dev)

        o_fused = ops.kda_chunk_prefill(
            q, k, v, None, raw_beta, a_log, dt_bias, ssm_f, cu, out_idx,
            f_a=f_a, f_b_weight=f_b_w,
            in_state_indices=in_idx, has_initial_state=has_init, lower_bound=lb,
            checkpoint_offsets=ckpt_off, checkpoint_state_indices=ckpt_idx,
        )
        o_unfused = ops.kda_chunk_prefill(
            q, k, v, raw_g, raw_beta, a_log, dt_bias, ssm_u, cu, out_idx,
            in_state_indices=in_idx, has_initial_state=has_init, lower_bound=lb,
            checkpoint_offsets=ckpt_off, checkpoint_state_indices=ckpt_idx,
        )
        o_ref = kda_chunk_prefill_ref(
            q, k, v, None, raw_beta, a_log, dt_bias, ssm_r, cu, out_idx,
            f_a=f_a, f_b_weight=f_b_w,
            in_state_indices=in_idx, has_initial_state=has_init, lower_bound=lb,
            checkpoint_offsets=ckpt_off, checkpoint_state_indices=ckpt_idx,
        )

        tag = f"prefill_fb(N={n_seqs},T={t_total},{state_dtype},lb={lb},unal={unaligned_fa},init={use_init},ckpt={use_ckpt})"
        tol_ref = 1.5e-2 if state_dtype == torch.float32 else 3.0e-2
        assert _cos_sim(o_fused, o_unfused) > 0.9998, f"{tag}: fused vs unfused cos={_cos_sim(o_fused, o_unfused)}"
        assert _rel_l2(o_fused, o_unfused) < 8e-3, f"{tag}: fused vs unfused rel_l2={_rel_l2(o_fused, o_unfused)}"
        assert _cos_sim(o_fused, o_ref) > 0.9995, f"{tag}: fused vs ref cos={_cos_sim(o_fused, o_ref)}"
        assert _rel_l2(o_fused, o_ref) < tol_ref, f"{tag}: fused vs ref rel_l2={_rel_l2(o_fused, o_ref)}"
        assert _rel_l2(ssm_f[1:], ssm_u[1:]) < 5e-3, f"{tag}: ssm fused vs unfused rel_l2={_rel_l2(ssm_f[1:], ssm_u[1:])}"
        assert _rel_l2(ssm_f[1:], ssm_r[1:]) < tol_ref, f"{tag}: ssm fused vs ref rel_l2={_rel_l2(ssm_f[1:], ssm_r[1:])}"
        _assert_slot0_nan_untouched(ssm_f, tag)
        for slot, snap in cow_snaps.items():
            assert torch.equal(ssm_f[slot], snap), f"{tag}: COW source slot {slot} mutated!"

    print("[PASS] test_chunk_prefill_fused_fb_proj_parity")


def test_chunk_prefill_fused_fb_proj_cuda_graph() -> None:
    """CUDA Graph capture + mutated replay of fused `f_b_proj` `kda_chunk_prefill` (direct & segmented-scan)."""
    torch.manual_seed(1071)
    dev = torch.device("cuda")
    h = 12

    for t_total, seqlens, state_dtype, unaligned_fa in (
        (195, [65, 130], torch.float32, False),       # direct path, varlen non-mul64, FP32, aligned TMA
        (1280, [1280], torch.bfloat16, True),         # segmented-scan path (20 chunks >= 18), BF16, unaligned strided f_a
    ):
        cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], dtype=torch.int32, device=dev)
        n_seqs = len(seqlens)
        q = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.4
        k = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.4
        v = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.4
        if unaligned_fa:
            fa_buf = torch.randn((t_total, 128 + 11), dtype=torch.bfloat16, device=dev) * 0.4
            f_a = fa_buf[:, 5:133]
        else:
            f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
        f_b_w = torch.randn((h * 128, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
        raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev)
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        in_idx = torch.arange(1, n_seqs + 1, dtype=torch.int32, device=dev)
        out_idx = torch.arange(n_seqs + 1, 2 * n_seqs + 1, dtype=torch.int32, device=dev)
        ckpt_off = torch.full((n_seqs,), 48, dtype=torch.int32, device=dev)
        ckpt_idx = torch.arange(2 * n_seqs + 1, 3 * n_seqs + 1, dtype=torch.int32, device=dev)
        ssm = _make_ssm_state(3 * n_seqs + 4, h, state_dtype, dev)
        out = torch.empty((t_total, h, 128), dtype=torch.bfloat16, device=dev)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            ops.kda_chunk_prefill(
                q, k, v, None, raw_beta, a_log, dt_bias, ssm, cu, out_idx,
                f_a=f_a, f_b_weight=f_b_w, in_state_indices=in_idx,
                checkpoint_offsets=ckpt_off, checkpoint_state_indices=ckpt_idx, out=out,
            )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ops.kda_chunk_prefill(
                q, k, v, None, raw_beta, a_log, dt_bias, ssm, cu, out_idx,
                f_a=f_a, f_b_weight=f_b_w, in_state_indices=in_idx,
                checkpoint_offsets=ckpt_off, checkpoint_state_indices=ckpt_idx, out=out,
            )

        q.copy_(torch.randn_like(q) * 0.4)
        f_a.copy_(torch.randn_like(f_a) * 0.4)
        ssm_eager = ssm.clone()
        g.replay()
        torch.cuda.synchronize()

        out_eager = ops.kda_chunk_prefill(
            q, k, v, None, raw_beta, a_log, dt_bias, ssm_eager, cu, out_idx,
            f_a=f_a, f_b_weight=f_b_w, in_state_indices=in_idx,
            checkpoint_offsets=ckpt_off, checkpoint_state_indices=ckpt_idx,
        )
        assert torch.equal(out, out_eager), f"fused prefill graph out mismatch (T={t_total},{state_dtype})"
        assert torch.equal(ssm[1:], ssm_eager[1:]), f"fused prefill graph ssm mismatch (T={t_total},{state_dtype})"
        _assert_slot0_nan_untouched(ssm, f"fused prefill graph T={t_total}")

    print("[PASS] test_chunk_prefill_fused_fb_proj_cuda_graph")


def test_recoverssm_verify_persistent_variant1a_and_growing_smem() -> None:
    """Verify persistent Variant 1A kIndexed=True BF16 output (int32/int64) and growing conv_state_len CUDA Graph safety."""
    torch.manual_seed(1080)
    dev = torch.device("cuda")
    h = 12
    d_proj = h * 128
    dim3 = 3 * d_proj

    # 1. Persistent Variant 1A kIndexed=True (B*H=1536 > gridDim.x) with int32 & int64 token_indx and Deferred mode
    b_size, q_val = 128, 4
    t_tot = b_size * q_val
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    sidx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
    ridx = torch.arange(b_size, dtype=torch.int32, device=dev)

    for idx_dtype, deferred in ((torch.int32, False), (torch.int64, True)):
        perm = torch.randperm(t_tot, dtype=idx_dtype, device=dev)
        qkv = torch.randn((t_tot, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        rg = torch.randn((t_tot, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
        rb = torch.randn((t_tot, h), dtype=torch.bfloat16, device=dev)
        og = torch.randn((t_tot, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
        cs0 = _make_conv_state(b_size + 2, 3 + 2 * q_val, dim3, torch.bfloat16, "SD", dev)
        ss0 = _make_ssm_state(b_size + 2, h, torch.bfloat16, dev)
        corr0 = torch.randn((b_size, h, q_val, 128), dtype=torch.float32, device=dev) * 0.1
        kg0 = torch.randn((b_size, h, q_val, 256), dtype=torch.bfloat16, device=dev) * 0.2
        pend = torch.randint(0, q_val + 1, (b_size,), dtype=torch.int32, device=dev) if deferred else None

        qkv_g = qkv.index_select(0, perm.long())
        rg_g = rg.index_select(0, perm.long())
        rb_g = rb.index_select(0, perm.long())
        og_g = og.index_select(0, perm.long())
        cs_r, ss_r, corr_r, kg_r = cs0.clone(), ss0.clone(), corr0.clone(), kg0.clone()
        out_g = ops.kda_recoverssm_verify(
            qkv_g, rb_g, w_conv, a_log, dt_bias, cs_r, ss_r, sidx, ridx, corr_r, kg_r,
            raw_g=rg_g, o_gate=og_g, norm_weight=nw, pending_accepted=pend, conv_layout="SD",
        )
        ref = torch.empty_like(out_g)
        ref.index_copy_(0, perm.long(), out_g)

        cs_i, ss_i, corr_i, kg_i = cs0.clone(), ss0.clone(), corr0.clone(), kg0.clone()
        out_i = ops.kda_recoverssm_verify(
            qkv, rb, w_conv, a_log, dt_bias, cs_i, ss_i, sidx, ridx, corr_i, kg_i,
            raw_g=rg, o_gate=og, norm_weight=nw, pending_accepted=pend,
            token_indx=perm, conv_layout="SD",
        )
        assert _max_abs(out_i, ref) < 2e-2, f"Variant 1A persistent {idx_dtype}/def={deferred} max_abs={_max_abs(out_i, ref)}"
        assert torch.equal(cs_i[1:], cs_r[1:]), f"Variant 1A persistent {idx_dtype}/def={deferred} cs mismatch"
        assert torch.equal(corr_i, corr_r), f"Variant 1A persistent {idx_dtype}/def={deferred} corr mismatch"
        _assert_slot0_nan_untouched(cs_i, f"Variant 1A persistent {idx_dtype}/def={deferred}")

    # 2. Growing conv_state_len across eager + CUDA Graph capture (verifies one-time optin SMEM attr)
    s = torch.cuda.Stream(device=dev)
    for s_dtype in (torch.bfloat16, torch.float32):
        bg, qg = 32, 4
        tg = bg * qg
        qkv = torch.randn((tg, dim3), dtype=torch.bfloat16, device=dev) * 0.3
        rg = torch.randn((tg, d_proj), dtype=torch.bfloat16, device=dev) * 0.3
        rb = torch.randn((tg, h), dtype=torch.bfloat16, device=dev)
        si = torch.arange(1, bg + 1, dtype=torch.int32, device=dev)
        ri = torch.arange(bg, dtype=torch.int32, device=dev)
        corr = torch.zeros((bg, h, qg, 128), dtype=torch.float32, device=dev)
        kg = torch.zeros((bg, h, qg, 256), dtype=torch.bfloat16, device=dev)
        ss = _make_ssm_state(bg + 2, h, s_dtype, dev)

        # Warm up with small conv_state_len=6, then immediately capture CUDA Graph with larger conv_state_len=12!
        cs_small = _make_conv_state(bg + 2, 6, dim3, torch.bfloat16, "DS", dev)
        ops.kda_recoverssm_verify(qkv, rb, w_conv, a_log, dt_bias, cs_small, ss, si, ri, corr, kg, raw_g=rg, conv_layout="DS")
        torch.cuda.synchronize()

        cs_large = _make_conv_state(bg + 2, 12, dim3, torch.bfloat16, "DS", dev)
        out_large = torch.empty((tg, h, 128), dtype=torch.bfloat16, device=dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ops.kda_recoverssm_verify(
                qkv, rb, w_conv, a_log, dt_bias, cs_large, ss, si, ri, corr, kg,
                raw_g=rg, conv_layout="DS", out=out_large,
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_large).all()

    print("[PASS] test_recoverssm_verify_persistent_variant1a_and_growing_smem")


def main() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    test_conv1d_prefill_checkpoint_boundaries()
    test_conv1d_prefill_2stage_prefix_cache_split()
    test_conv1d_prefill_checkpoint_cuda_graph()
    test_recoverssm_verify_token_indx_scattered_subset()
    test_recoverssm_verify_token_indx_dp_trailing_zero_fill()
    test_recoverssm_verify_token_indx_cuda_graph_and_fail_fast()
    test_chunk_prefill_fused_fb_proj_parity()
    test_chunk_prefill_fused_fb_proj_cuda_graph()
    test_recoverssm_verify_persistent_variant1a_and_growing_smem()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL KDA PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
