"""GPU verification suite for Phase 1 P1-12 (RoPE / Index-RoPE) and P1-13 (DSpark Sampling).

Covers:
- `rotary_embedding` & `index_rope`: NeoX & GPT-J, int32/int64 positions + pos<0 skip,
  BF16/FP32 cos_sin_cache, 3D & 2D + head_size, key=None, partial rotary_dim / rope_dim,
  strided views (including 2-byte-only odd slices), T=0, single-head & multi-head paths.
- `gumbel_noised_argmax`: BF16/FP32, Split-V & Single-CTA, arbitrary V (incl. odd V),
  B=0, exact Murmur3 token match vs ref, greedy temp==0, mixed greedy+stochastic,
  NaN->-inf, lowest-index tie breaks, is_drafting salt, apply_temperature=False, TV check.
- `dspark_rejection_sample`: greedy token-ID, logits (mixed greedy/stochastic, BF16/FP32
  target & optional draft, sparse -inf draft, one-hot draft), probs (BF16/FP32 target &
  optional draft), all-accepted / 0-accepted / mid-rejected / -1 placeholder / variable
  num_draft_tokens / K_max=0 / B=0, exact match vs ref + target distribution TV check.
- Full CUDA Graph capture/replay across all 4 ops + fail-fast + zero `cutlass` runtime import.
"""

from __future__ import annotations

import sys

import torch

from laoyao_ops import (
    dspark_rejection_sample,
    gumbel_noised_argmax,
    index_rope,
    rotary_embedding,
)
from laoyao_ops.kernels.ref import (
    dspark_rejection_sample_ref,
    gumbel_noised_argmax_ref,
    index_rope_ref,
    rotary_embedding_ref,
)


def _assert_close(
    got: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float, label: str
) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape
        return
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        max_abs = (got.float() - ref.float()).abs().max().item()
        raise AssertionError(
            f"{label} mismatch: max_abs={max_abs:.6g} (atol={atol}, rtol={rtol})"
        )


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _make_cos_sin_cache(
    max_pos: int, rotary_dim: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    half = rotary_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).contiguous()


def test_rotary_embedding() -> None:
    torch.manual_seed(101)
    dev = torch.device("cuda")

    # 1. Exhaustive matrix: cache_dtype x pos_dtype x neox x shapes (single-head, MLA, GQA, odd half, T=0)
    for cache_dtype in (torch.bfloat16, torch.float32):
        for pos_dtype in (torch.int32, torch.int64):
            for is_neox in (True, False):
                for t, hq, hk, d, rot_dim in [
                    (0, 8, 2, 64, 64),
                    (1, 1, 0, 64, 64),      # single-head key=None (dspark_mla)
                    (19, 1, 0, 64, 64),     # multi-token single-head key=None
                    (17, 64, 1, 128, 64),   # MLA partial rope
                    (33, 32, 8, 128, 128),  # GQA full rope (vectorized bf16x2 path)
                    (512, 96, 1, 64, 64),   # Kimi K3.1P prefill multi-head vec path
                    (7, 5, 3, 140, 132),    # odd half (66) & partial
                    (9, 4, 2, 16, 6),       # small odd half (3)
                ]:
                    max_pos = 512
                    cache = _make_cos_sin_cache(max_pos, rot_dim, cache_dtype, dev)
                    pos = torch.randint(0, max_pos, (t,), dtype=pos_dtype, device=dev)
                    if t >= 3:
                        pos[0] = -1
                        pos[t // 2] = -7

                    q = torch.randn((t, hq, d), dtype=torch.bfloat16, device=dev)
                    k = torch.randn((t, hk, d), dtype=torch.bfloat16, device=dev) if hk > 0 else None
                    q_ref, k_ref = rotary_embedding_ref(
                        pos, q, k, cache, is_neox_style=is_neox
                    )

                    q_got = q.clone()
                    k_got = k.clone() if k is not None else None
                    rq, rk = rotary_embedding(pos, q_got, k_got, cache, is_neox_style=is_neox)
                    assert rq is q_got
                    assert rk is k_got
                    tag = f"rope({cache_dtype},{pos_dtype},neox={is_neox},{(t,hq,hk,d,rot_dim)})"
                    _assert_close(q_got, q_ref, atol=1.5e-2, rtol=1.5e-2, label=tag + ".q")
                    if rot_dim < d and t > 0:
                        assert torch.equal(q_got[:, :, rot_dim:], q[:, :, rot_dim:]), tag + ".q_tail"
                    if t >= 3:
                        assert torch.equal(q_got[0], q[0]), tag + ".neg_pos_q"
                    if k is not None:
                        assert k_got is not None and k_ref is not None
                        _assert_close(k_got, k_ref, atol=1.5e-2, rtol=1.5e-2, label=tag + ".k")
                        if rot_dim < d and t > 0:
                            assert torch.equal(k_got[:, :, rot_dim:], k[:, :, rot_dim:]), tag + ".k_tail"
                        if t >= 3:
                            assert torch.equal(k_got[0], k[0]), tag + ".neg_pos_k"

    # 2. 2D flat & strided QKV views + 2B-only odd-offset slice + strided positions/cache
    t, hq, hk, d, rot_dim = 24, 8, 2, 128, 64
    cache_full = _make_cos_sin_cache(256, rot_dim, torch.float32, dev)
    cache_strided = cache_full[::2]  # row-strided cache
    pos_full = torch.arange(2 * t, dtype=torch.int64, device=dev)
    pos_strided = pos_full[::2].clone()
    pos_strided[3] = -1

    # Fused QKV 2D row-strided slice
    qkv = torch.randn((t, (hq + hk + hk) * d), dtype=torch.bfloat16, device=dev)
    q2d = qkv[:, : hq * d]
    k2d = qkv[:, hq * d : (hq + hk) * d]
    v2d_before = qkv[:, (hq + hk) * d :].clone()
    q_ref, k_ref = rotary_embedding_ref(
        pos_strided, q2d, k2d, cache_strided, head_size=d, is_neox_style=True
    )
    rotary_embedding(pos_strided, q2d, k2d, cache_strided, head_size=d, is_neox_style=True)
    _assert_close(q2d, q_ref, atol=1.5e-2, rtol=1.5e-2, label="rope 2D strided q")
    _assert_close(k2d, k_ref, atol=1.5e-2, rtol=1.5e-2, label="rope 2D strided k")
    assert torch.equal(qkv[:, (hq + hk) * d :], v2d_before), "rope corrupted adjacent V slice!"

    # Odd 2-byte-aligned 3D slice (exercises unaligned scalar path for both NeoX & GPT-J)
    buf = torch.randn((t, 4, 67), dtype=torch.bfloat16, device=dev)
    for is_neox in (True, False):
        q_odd = buf[:, :, 1:65]  # storage_offset=1 -> 2B aligned, NOT 4B aligned!
        q_orig = q_odd.clone()
        q_ref, _ = rotary_embedding_ref(
            pos_strided, q_orig, None, cache_strided, is_neox_style=is_neox
        )
        rotary_embedding(pos_strided, q_odd, None, cache_strided, is_neox_style=is_neox)
        _assert_close(q_odd, q_ref, atol=1.5e-2, rtol=1.5e-2, label=f"rope odd-align neox={is_neox}")

    # 3. Fail-fast checks
    pos_ok = torch.arange(4, dtype=torch.int32, device=dev)
    q_ok = torch.randn((4, 2, 64), dtype=torch.bfloat16, device=dev)
    c_ok = _make_cos_sin_cache(32, 64, torch.float32, dev)
    _assert_raises(ValueError, lambda: rotary_embedding(pos_ok, q_ok.half(), None, c_ok), "fp16 query")
    _assert_raises(ValueError, lambda: rotary_embedding(pos_ok, q_ok.view(4, 128), None, c_ok), "2D no head_size")
    _assert_raises(ValueError, lambda: rotary_embedding(pos_ok, q_ok, q_ok, c_ok), "q aliases k")
    _assert_raises(
        ValueError,
        lambda: rotary_embedding(pos_ok, q_ok, None, _make_cos_sin_cache(32, 128, torch.float32, dev)),
        "rotary_dim > head_size",
    )
    print("[PASS] rotary_embedding (NeoX/GPT-J, int32/int64, pos<0, BF16/FP32 cache, 2D/3D strided, key=None)")


def test_index_rope() -> None:
    torch.manual_seed(102)
    dev = torch.device("cuda")

    for cache_dtype in (torch.bfloat16, torch.float32):
        for pos_dtype in (torch.int32, torch.int64):
            for is_neox in (True, False):
                for t, h, d, cache_dim, rope_dim, with_k in [
                    (0, 64, 128, 64, 64, True),
                    (1, 64, 128, 64, 64, True),
                    (23, 64, 128, 128, 64, True),   # rope_dim < cache_rotary_dim AND < D
                    (17, 16, 128, 128, 128, True),  # full D=128 vectorized path
                    (11, 8, 96, 64, 32, False),     # index_k=None
                    (9, 4, 64, 64, 0, True),        # rope_dim=0 no-op
                    (13, 3, 64, 66, 30, True),      # odd cache_half=33 & odd rope_half=15
                ]:
                    cache = _make_cos_sin_cache(256, cache_dim, cache_dtype, dev)
                    pos = torch.randint(0, 256, (t,), dtype=pos_dtype, device=dev)
                    if t >= 3:
                        pos[1] = -1

                    # Strided index_q and index_k (e.g., split from wider projection)
                    iq_full = torch.randn((t, h, d + 16), dtype=torch.bfloat16, device=dev)
                    iq = iq_full[:, :, :d]
                    iq_tail_before = iq_full[:, :, d:].clone()
                    ik_full = torch.randn((t, d + 16), dtype=torch.bfloat16, device=dev) if with_k else None
                    ik = ik_full[:, :d] if ik_full is not None else None
                    ik_tail_before = ik_full[:, d:].clone() if ik_full is not None else None

                    iq_orig = iq.clone()
                    ik_orig = ik.clone() if ik is not None else None
                    q_ref, k_ref = index_rope_ref(
                        iq_orig, ik_orig, pos, cache, rope_dim, is_neox_style=is_neox
                    )
                    rq, rk = index_rope(iq, ik, pos, cache, rope_dim, is_neox_style=is_neox)
                    assert rq is iq and rk is ik
                    tag = f"index_rope({cache_dtype},{pos_dtype},neox={is_neox},{(t,h,d,cache_dim,rope_dim,with_k)})"
                    _assert_close(iq, q_ref, atol=1.5e-2, rtol=1.5e-2, label=tag + ".q")
                    assert torch.equal(iq_full[:, :, d:], iq_tail_before), tag + ".q_stride_tail"
                    if rope_dim < d and t > 0:
                        assert torch.equal(iq[:, :, rope_dim:], iq_orig[:, :, rope_dim:]), tag + ".q_unrot"
                    if t >= 3:
                        assert torch.equal(iq[1], iq_orig[1]), tag + ".neg_pos_q"
                    if with_k:
                        assert ik is not None and k_ref is not None and ik_orig is not None and ik_full is not None
                        _assert_close(ik, k_ref, atol=1.5e-2, rtol=1.5e-2, label=tag + ".k")
                        assert torch.equal(ik_full[:, d:], ik_tail_before), tag + ".k_stride_tail"
                        if rope_dim < d and t > 0:
                            assert torch.equal(ik[:, rope_dim:], ik_orig[:, rope_dim:]), tag + ".k_unrot"
                        if t >= 3:
                            assert torch.equal(ik[1], ik_orig[1]), tag + ".neg_pos_k"

    # Fail-fast checks
    pos_ok = torch.arange(4, dtype=torch.int64, device=dev)
    iq_ok = torch.randn((4, 8, 64), dtype=torch.bfloat16, device=dev)
    ik_ok = torch.randn((4, 64), dtype=torch.bfloat16, device=dev)
    c_ok = _make_cos_sin_cache(32, 64, torch.float32, dev)
    _assert_raises(ValueError, lambda: index_rope(iq_ok, ik_ok, pos_ok, c_ok, 65), "odd rope_dim")
    _assert_raises(ValueError, lambda: index_rope(iq_ok, ik_ok, pos_ok, c_ok, 128), "rope_dim > cache")
    print("[PASS] index_rope (NeoX/GPT-J, partial rope_dim, strided Q/K, index_k=None, pos<0)")


def test_gumbel_noised_argmax() -> None:
    torch.manual_seed(201)
    dev = torch.device("cuda")

    # 1. Exact token match against Murmur3 reference across dtypes, Split-V & Single-CTA, odd V, B=0
    for dtype in (torch.bfloat16, torch.float32):
        for b, v in [
            (0, 16384),
            (1, 1),
            (1, 33),
            (4, 16384),
            (16, 128257),   # odd vocab size > 128k (Split-V)
            (1, 163840),    # max-split Split-V (splits=80, chunk=2048)
            (8, 163840),    # production V=163840 Split-V (splits=80)
            (64, 32768),    # Split-V vec16/vec8 path
            (520, 4096),    # Single-CTA (B > 512)
        ]:
            logits = torch.randn((b, v), dtype=dtype, device=dev) * 3.0
            temps = torch.full((b,), 0.85, dtype=torch.float32, device=dev)
            if b >= 4:
                temps[0] = 0.0   # greedy
                temps[1] = 1.0   # temp == 1 fast path
                temps[2] = -0.5  # negative -> greedy
            seeds = torch.randint(-(1 << 60), 1 << 60, (b,), dtype=torch.int64, device=dev)
            pos = torch.randint(0, 100000, (b,), dtype=torch.int64, device=dev)

            for is_drafting in (False, True):
                for apply_temp in (True, False):
                    got = gumbel_noised_argmax(
                        logits,
                        temps,
                        seeds,
                        pos,
                        apply_temperature=apply_temp,
                        is_drafting=is_drafting,
                    )
                    ref = gumbel_noised_argmax_ref(
                        logits,
                        temps,
                        seeds,
                        pos,
                        apply_temperature=apply_temp,
                        is_drafting=is_drafting,
                    )
                    assert got.dtype == torch.int32 and got.shape == (b,)
                    assert torch.equal(got, ref), (
                        f"gumbel mismatch {dtype} ({b},{v}) draft={is_drafting} apply_t={apply_temp}: "
                        f"{got[:8].tolist()} vs {ref[:8].tolist()}"
                    )

        # int32 pos & row-strided logits slice
        big = torch.randn((8, 4200), dtype=dtype, device=dev) * 2.0
        sub = big[:, :4099]  # strided & odd V
        temps = torch.full((8,), 0.7, dtype=torch.float32, device=dev)
        seeds = torch.arange(100, 108, dtype=torch.int64, device=dev)
        pos32 = torch.arange(50, 58, dtype=torch.int32, device=dev)
        got = gumbel_noised_argmax(sub, temps, seeds, pos32)
        ref = gumbel_noised_argmax_ref(sub, temps, seeds, pos32)
        assert torch.equal(got, ref), f"strided/int32-pos mismatch {dtype}"

        # Peaked logits exercising whole-chunk need_clz >= 33 pruning (0 Murmur3 calls)
        x_peak = torch.randn((4, 32768), dtype=dtype, device=dev) * 0.5 - 10.0
        x_peak[:, 12345] = 30.0
        t_peak = torch.full((4,), 0.6, dtype=torch.float32, device=dev)
        s_peak = torch.arange(70, 74, dtype=torch.int64, device=dev)
        p_peak = torch.arange(200, 204, dtype=torch.int64, device=dev)
        assert torch.equal(
            gumbel_noised_argmax(x_peak, t_peak, s_peak, p_peak),
            gumbel_noised_argmax_ref(x_peak, t_peak, s_peak, p_peak),
        ), f"peaked-prune mismatch {dtype}"

        # NaN -> -inf, all-NaN -> 0, -0.0/+0.0 & +inf lowest-index tie break, temp=NaN -> greedy
        x = torch.full((5, 512), -2.0, dtype=dtype, device=dev)
        x[0, :] = float("nan")                             # all-NaN -> 0
        x[1, :] = float("nan"); x[1, 211] = -3.0           # single finite -> 211
        x[2, 40] = -0.0; x[2, 80] = 0.0                    # tie -0.0 == +0.0 -> 40
        x[3, 400] = float("inf"); x[3, 19] = float("inf")  # +inf tie -> 19
        x[4, 77] = 5.0                                     # temp=NaN -> greedy 77
        t_edge = torch.tensor([0.0, 0.8, 0.0, 0.9, float("nan")], dtype=torch.float32, device=dev)
        s_edge = torch.arange(5, dtype=torch.int64, device=dev)
        p_edge = torch.arange(5, dtype=torch.int64, device=dev)
        got_e = gumbel_noised_argmax(x, t_edge, s_edge, p_edge)
        assert got_e.tolist() == [0, 211, 40, 19, 77], f"gumbel edge {dtype}: {got_e.tolist()}"

    # 2. Statistical distribution parity: Gumbel-max == exact softmax(logits / temp)
    base_logits = torch.tensor([2.2, 1.5, 0.8, 0.1, -0.5, -1.2, -2.0, -3.0], dtype=torch.float32, device=dev)
    temp_val = 0.9
    n_draws = 16384
    logits_mc = base_logits.unsqueeze(0).expand(n_draws, -1).contiguous()
    temps_mc = torch.full((n_draws,), temp_val, dtype=torch.float32, device=dev)
    seeds_mc = torch.full((n_draws,), 424242, dtype=torch.int64, device=dev)
    pos_mc = torch.arange(n_draws, dtype=torch.int64, device=dev)
    toks = gumbel_noised_argmax(logits_mc, temps_mc, seeds_mc, pos_mc).cpu()
    counts = torch.bincount(toks.long(), minlength=base_logits.numel()).double()
    emp = counts / counts.sum()
    exact_p = torch.softmax(base_logits.cpu().double() / temp_val, dim=-1)
    tv = 0.5 * (emp - exact_p).abs().sum().item()
    assert tv < 0.015, f"gumbel statistical TV={tv:.4f} >= 0.015"

    # 3. Fail-fast checks
    x_ok = torch.randn((4, 64), dtype=torch.bfloat16, device=dev)
    t_ok = torch.ones((4,), dtype=torch.float32, device=dev)
    s_ok = torch.ones((4,), dtype=torch.int64, device=dev)
    p_ok = torch.ones((4,), dtype=torch.int64, device=dev)
    _assert_raises(ValueError, lambda: gumbel_noised_argmax(x_ok.half(), t_ok, s_ok, p_ok), "fp16")
    _assert_raises(ValueError, lambda: gumbel_noised_argmax(x_ok, t_ok, s_ok.int(), p_ok), "int32 seeds")
    print("[PASS] gumbel_noised_argmax (BF16/FP32, Murmur3 exact, Split-V & Single-CTA, edges, TV<0.015)")


def test_dspark_rejection_sample() -> None:
    torch.manual_seed(301)
    dev = torch.device("cuda")

    # ------------------------------------------------------------------
    # Mode 1: Greedy token-ID mode
    # ------------------------------------------------------------------
    for id_dtype in (torch.int32, torch.int64):
        draft = torch.tensor(
            [
                [10, 20, 30, 40],  # all 4 accepted -> bonus
                [10, 20, 99, 40],  # 2 accepted, mismatch at k=2 -> recover 30
                [99, 20, 30, 40],  # 0 accepted, mismatch at k=0 -> recover 10
                [10, -1, 30, 40],  # -1 placeholder at k=1 -> reject -> recover 20
                [10, 20, 30, 40],  # variable num_draft_tokens=2 -> all 2 accepted -> bonus
                [10, 20, 30, 40],  # variable num_draft_tokens=0 -> 0 accepted -> bonus
            ],
            dtype=id_dtype,
            device=dev,
        )
        target_k = torch.tensor(
            [
                [10, 20, 30, 40],
                [10, 20, 30, 40],
                [10, 20, 30, 40],
                [10, 20, 30, 40],
                [10, 20, 99, 99],
                [99, 99, 99, 99],
            ],
            dtype=id_dtype,
            device=dev,
        )
        bonus = torch.tensor([500, 501, 502, 503, 504, 505], dtype=id_dtype, device=dev)
        num_draft = torch.tensor([4, 4, 4, 4, 2, 0], dtype=torch.int32, device=dev)

        tok, acc = dspark_rejection_sample(
            draft,
            target_token_ids=target_k,
            bonus_token_ids=bonus,
            num_draft_tokens=num_draft,
        )
        ref_tok, ref_acc = dspark_rejection_sample_ref(
            draft,
            target_token_ids=target_k,
            bonus_token_ids=bonus,
            num_draft_tokens=num_draft,
        )
        assert torch.equal(tok, ref_tok) and torch.equal(acc, ref_acc)
        assert acc.tolist() == [4, 2, 0, 1, 2, 0]
        assert tok[0].tolist() == [10, 20, 30, 40, 500]
        assert tok[1].tolist() == [10, 20, 30, -1, -1]
        assert tok[2].tolist() == [10, -1, -1, -1, -1]
        assert tok[3].tolist() == [10, 20, -1, -1, -1]
        assert tok[4].tolist() == [10, 20, 504, -1, -1]
        assert tok[5].tolist() == [505, -1, -1, -1, -1]

        # target_token_ids with embedded bonus column [B, K_max + 1]
        target_kp1 = torch.cat((target_k, bonus.unsqueeze(1)), dim=1)
        tok2, acc2 = dspark_rejection_sample(draft[:4], target_token_ids=target_kp1[:4])
        ref_tok2, ref_acc2 = dspark_rejection_sample_ref(draft[:4], target_token_ids=target_kp1[:4])
        assert torch.equal(tok2, ref_tok2) and torch.equal(acc2, ref_acc2)

    # K_max = 0 & B = 0 edge cases in greedy mode
    d_k0 = torch.empty((3, 0), dtype=torch.int32, device=dev)
    t_k0 = torch.tensor([[7], [8], [9]], dtype=torch.int32, device=dev)
    tok_k0, acc_k0 = dspark_rejection_sample(d_k0, target_token_ids=t_k0)
    assert tok_k0.tolist() == [[7], [8], [9]] and acc_k0.tolist() == [0, 0, 0]

    d_b0 = torch.empty((0, 4), dtype=torch.int32, device=dev)
    t_b0 = torch.empty((0, 5), dtype=torch.int32, device=dev)
    tok_b0, acc_b0 = dspark_rejection_sample(d_b0, target_token_ids=t_b0)
    assert tok_b0.shape == (0, 5) and acc_b0.shape == (0,)

    # ------------------------------------------------------------------
    # Mode 2: Logits mode (greedy + stochastic + mixed + BF16/FP32 + sparse draft + one-hot)
    # ------------------------------------------------------------------
    for t_dt, d_dt in [
        (torch.bfloat16, torch.float32),  # DSpark / DFlash2 production combo!
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ]:
        for b, k_max, v in [(4, 4, 4096), (2, 6, 16384), (2, 3, 163840), (72, 3, 513)]:
            t_logits = torch.randn((b, k_max + 1, v), dtype=t_dt, device=dev) * 2.5
            d_logits = torch.randn((b, k_max, v), dtype=d_dt, device=dev) * 2.5
            # Force some rows to match greedy argmax & some to have sparse -inf draft logits
            draft_ids = torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
            draft_ids[0] = t_logits[0, :k_max].argmax(dim=-1).to(torch.int32)  # greedy all-accept
            if b >= 4 and k_max >= 3:
                draft_ids[1, 1] = -1  # placeholder draft
                d_logits[2, :, 16:] = float("-inf")  # sparse top-k draft logits

            temps = torch.full((b,), 0.8, dtype=torch.float32, device=dev)
            temps[0] = 0.0  # mixed greedy + stochastic in same batch!
            seeds = torch.randint(1, 1 << 50, (b,), dtype=torch.int64, device=dev)
            pos = torch.randint(0, 4096, (b,), dtype=torch.int64, device=dev)
            num_draft = torch.full((b,), k_max, dtype=torch.int32, device=dev)
            if b >= 4:
                num_draft[3] = 0  # 0 draft tokens -> bonus only

            # 2a. With draft_logits & Murmur3 acceptance
            tok, acc = dspark_rejection_sample(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits,
                draft_logits=d_logits,
                temperatures=temps,
                seeds=seeds,
                pos=pos,
            )
            ref_tok, ref_acc = dspark_rejection_sample_ref(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits,
                draft_logits=d_logits,
                temperatures=temps,
                seeds=seeds,
                pos=pos,
            )
            assert torch.equal(acc, ref_acc), f"logits acc mismatch {(t_dt,d_dt,b,k_max,v)}: {acc[:8]} vs {ref_acc[:8]}"
            assert torch.equal(tok, ref_tok), f"logits tok mismatch {(t_dt,d_dt,b,k_max,v)}"

            # 2b. One-hot draft (draft_logits=None) + explicit uniform_rand + bonus_token_ids
            u_rand = torch.rand((b, k_max), dtype=torch.float32, device=dev)
            bonus_ids = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
            tok_oh, acc_oh = dspark_rejection_sample(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits[:, :k_max, :].contiguous(),
                bonus_token_ids=bonus_ids,
                temperatures=temps,
                seeds=seeds,
                pos=pos,
                uniform_rand=u_rand,
            )
            ref_tok_oh, ref_acc_oh = dspark_rejection_sample_ref(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits[:, :k_max, :].contiguous(),
                bonus_token_ids=bonus_ids,
                temperatures=temps,
                seeds=seeds,
                pos=pos,
                uniform_rand=u_rand,
            )
            assert torch.equal(acc_oh, ref_acc_oh) and torch.equal(tok_oh, ref_tok_oh)

        # 2c. Pure greedy logits mode (temperatures=None) & B=0 / K_max=0
        tl_g = torch.randn((4, 4, 256), dtype=t_dt, device=dev)
        d_g = tl_g[:, :3].argmax(dim=-1).to(torch.int32)
        d_g[2, 1] = (d_g[2, 1] + 1) % 256  # force mid rejection
        tok_g, acc_g = dspark_rejection_sample(d_g, target_logits=tl_g)
        ref_tok_g, ref_acc_g = dspark_rejection_sample_ref(d_g, target_logits=tl_g)
        assert torch.equal(tok_g, ref_tok_g) and torch.equal(acc_g, ref_acc_g)
        assert acc_g.tolist() == [3, 3, 1, 3]

    # B=0 logits mode
    tok_l0, acc_l0 = dspark_rejection_sample(
        torch.empty((0, 3), dtype=torch.int32, device=dev),
        target_logits=torch.empty((0, 4, 64), dtype=torch.bfloat16, device=dev),
    )
    assert tok_l0.shape == (0, 4) and acc_l0.shape == (0,)

    # ------------------------------------------------------------------
    # Mode 3: Probability-ratio mode (`target_probs`, optional `draft_probs`)
    # ------------------------------------------------------------------
    for p_dt in (torch.float32, torch.bfloat16):
        b, k_max, v = 6, 4, 4096
        tp = torch.softmax(torch.randn((b, k_max + 1, v), dtype=torch.float32, device=dev) * 2.0, dim=-1).to(p_dt)
        dp = torch.softmax(torch.randn((b, k_max, v), dtype=torch.float32, device=dev) * 2.0, dim=-1).to(p_dt)
        draft_ids = torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
        draft_ids[1, 2] = -1
        seeds = torch.arange(10, 10 + b, dtype=torch.int64, device=dev)
        pos = torch.arange(100, 100 + b, dtype=torch.int32, device=dev)
        num_draft = torch.tensor([4, 4, 4, 2, 0, 4], dtype=torch.int32, device=dev)
        u_rand = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],  # force accept all (where p > 0)
                [0.0, 0.0, 0.0, 0.0],  # hits -1 at k=2 -> accept 2
                [0.99, 0.5, 0.5, 0.5], # likely reject at k=0
                [0.0, 0.0, 0.9, 0.9],  # num_draft=2 -> accept 2 -> bonus
                [0.5, 0.5, 0.5, 0.5],  # num_draft=0 -> bonus
                [0.2, 0.8, 0.3, 0.6],
            ],
            dtype=torch.float32,
            device=dev,
        )

        tok, acc = dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_probs=tp,
            draft_probs=dp,
            seeds=seeds,
            pos=pos,
            uniform_rand=u_rand,
        )
        ref_tok, ref_acc = dspark_rejection_sample_ref(
            draft_ids,
            num_draft_tokens=num_draft,
            target_probs=tp,
            draft_probs=dp,
            seeds=seeds,
            pos=pos,
            uniform_rand=u_rand,
        )
        assert torch.equal(acc, ref_acc), f"probs acc mismatch {p_dt}: {acc} vs {ref_acc}"
        assert torch.equal(tok, ref_tok), f"probs tok mismatch {p_dt}"

        # Also test Murmur3 acceptance (uniform_rand=None) + one-hot draft (draft_probs=None)
        tok2, acc2 = dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_probs=tp,
            seeds=seeds,
            pos=pos,
        )
        ref_tok2, ref_acc2 = dspark_rejection_sample_ref(
            draft_ids,
            num_draft_tokens=num_draft,
            target_probs=tp,
            seeds=seeds,
            pos=pos,
        )
        assert torch.equal(acc2, ref_acc2) and torch.equal(tok2, ref_tok2)

    # ------------------------------------------------------------------
    # Statistical check: Leviathan stochastic rejection preserves target dist p EXACTLY!
    # ------------------------------------------------------------------
    v_mc = 8
    n_mc = 20000
    target_l_1d = torch.tensor([2.0, 1.4, 0.9, 0.4, -0.1, -0.7, -1.3, -2.0], dtype=torch.float32, device=dev)
    draft_l_1d = torch.tensor([1.0, 2.2, 0.2, 0.8, 0.1, -0.3, -1.5, -1.0], dtype=torch.float32, device=dev)
    p_exact = torch.softmax(target_l_1d, dim=-1)
    q_exact = torch.softmax(draft_l_1d, dim=-1)

    # Draw proposals x ~ q via gumbel_noised_argmax (is_drafting=True for disjoint noise!)
    seeds_mc = torch.full((n_mc,), 987654321, dtype=torch.int64, device=dev)
    pos_mc = torch.arange(n_mc, dtype=torch.int64, device=dev)
    temps_mc = torch.ones((n_mc,), dtype=torch.float32, device=dev)
    draft_mc = gumbel_noised_argmax(
        draft_l_1d.unsqueeze(0).expand(n_mc, v_mc).contiguous(),
        temps_mc,
        seeds_mc,
        pos_mc,
        is_drafting=True,
    ).unsqueeze(1)  # [N, 1]

    # Verify in logits mode
    tl_mc = target_l_1d.view(1, 1, v_mc).expand(n_mc, 2, v_mc).contiguous()
    dl_mc = draft_l_1d.view(1, 1, v_mc).expand(n_mc, 1, v_mc).contiguous()
    out_mc, _ = dspark_rejection_sample(
        draft_mc,
        target_logits=tl_mc,
        draft_logits=dl_mc,
        temperatures=temps_mc,
        seeds=seeds_mc,
        pos=pos_mc,
    )
    first_toks = out_mc[:, 0].cpu()
    emp_l = torch.bincount(first_toks.long(), minlength=v_mc).double() / n_mc
    tv_l = 0.5 * (emp_l - p_exact.cpu().double()).abs().sum().item()
    assert tv_l < 0.02, f"logits rejection target distribution TV={tv_l:.4f} >= 0.02"

    # Verify in probs mode
    tp_mc = p_exact.view(1, 1, v_mc).expand(n_mc, 2, v_mc).contiguous()
    dp_mc = q_exact.view(1, 1, v_mc).expand(n_mc, 1, v_mc).contiguous()
    out_p_mc, _ = dspark_rejection_sample(
        draft_mc,
        target_probs=tp_mc,
        draft_probs=dp_mc,
        seeds=seeds_mc,
        pos=pos_mc,
    )
    first_toks_p = out_p_mc[:, 0].cpu()
    emp_p = torch.bincount(first_toks_p.long(), minlength=v_mc).double() / n_mc
    tv_p = 0.5 * (emp_p - p_exact.cpu().double()).abs().sum().item()
    assert tv_p < 0.02, f"probs rejection target distribution TV={tv_p:.4f} >= 0.02"

    # Fail-fast checks
    d_ok = torch.zeros((2, 3), dtype=torch.int32, device=dev)
    t_ok = torch.zeros((2, 4), dtype=torch.int32, device=dev)
    tl_ok = torch.zeros((2, 4, 16), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: dspark_rejection_sample(d_ok), "no target given")
    _assert_raises(
        ValueError,
        lambda: dspark_rejection_sample(d_ok, target_token_ids=t_ok, target_logits=tl_ok),
        "multiple targets",
    )
    _assert_raises(
        ValueError,
        lambda: dspark_rejection_sample(
            d_ok, target_logits=tl_ok, temperatures=torch.ones(2, device=dev)
        ),
        "missing seeds/pos",
    )
    print(
        f"[PASS] dspark_rejection_sample (greedy/logits/probs exact vs ref + TV_logits={tv_l:.4f}, TV_probs={tv_p:.4f})"
    )


def test_cuda_graph_and_zero_cutlass() -> None:
    torch.manual_seed(401)
    dev = torch.device("cuda")

    # Static buffers for CUDA Graph capture & 2 mutated replays across all 4 ops
    t_tok, hq, hk, d, rot_dim = 16, 16, 2, 128, 64
    b, k_max, v = 8, 4, 8192

    cache = _make_cos_sin_cache(1024, rot_dim, torch.float32, dev)
    pos_r = torch.arange(t_tok, dtype=torch.int64, device=dev)
    q_buf = torch.randn((t_tok, hq, d), dtype=torch.bfloat16, device=dev)
    k_buf = torch.randn((t_tok, hk, d), dtype=torch.bfloat16, device=dev)
    iq_buf = torch.randn((t_tok, hq, d), dtype=torch.bfloat16, device=dev)
    ik_buf = torch.randn((t_tok, d), dtype=torch.bfloat16, device=dev)

    logits_g = torch.randn((b, v), dtype=torch.bfloat16, device=dev)
    temps = torch.full((b,), 0.8, dtype=torch.float32, device=dev)
    temps[0] = 0.0
    seeds = torch.arange(1, 1 + b, dtype=torch.int64, device=dev)
    pos_s = torch.arange(10, 10 + b, dtype=torch.int64, device=dev)
    out_gumbel = torch.empty((b,), dtype=torch.int32, device=dev)

    draft_ids = torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
    target_ids = torch.randint(0, v, (b, k_max + 1), dtype=torch.int32, device=dev)
    num_draft = torch.full((b,), k_max, dtype=torch.int32, device=dev)
    out_tok_g = torch.empty((b, k_max + 1), dtype=torch.int32, device=dev)
    out_acc_g = torch.empty((b,), dtype=torch.int32, device=dev)

    tl_buf = torch.randn((b, k_max + 1, v), dtype=torch.bfloat16, device=dev)
    dl_buf = torch.randn((b, k_max, v), dtype=torch.float32, device=dev)
    out_tok_l = torch.empty((b, k_max + 1), dtype=torch.int32, device=dev)
    out_acc_l = torch.empty((b,), dtype=torch.int32, device=dev)

    tp_buf = torch.softmax(tl_buf.float(), dim=-1)
    dp_buf = torch.softmax(dl_buf.float(), dim=-1)
    out_tok_p = torch.empty((b, k_max + 1), dtype=torch.int32, device=dev)
    out_acc_p = torch.empty((b,), dtype=torch.int32, device=dev)

    # Warmup before capture
    rotary_embedding(pos_r, q_buf.clone(), k_buf.clone(), cache, is_neox_style=True)
    index_rope(iq_buf.clone(), ik_buf.clone(), pos_r, cache, 32, is_neox_style=False)
    gumbel_noised_argmax(logits_g, temps, seeds, pos_s, out=out_gumbel)
    dspark_rejection_sample(
        draft_ids,
        target_token_ids=target_ids,
        num_draft_tokens=num_draft,
        out_token_ids=out_tok_g,
        out_accepted_counts=out_acc_g,
    )
    dspark_rejection_sample(
        draft_ids,
        num_draft_tokens=num_draft,
        target_logits=tl_buf,
        draft_logits=dl_buf,
        temperatures=temps,
        seeds=seeds,
        pos=pos_s,
        out_token_ids=out_tok_l,
        out_accepted_counts=out_acc_l,
    )
    dspark_rejection_sample(
        draft_ids,
        num_draft_tokens=num_draft,
        target_probs=tp_buf,
        draft_probs=dp_buf,
        seeds=seeds,
        pos=pos_s,
        out_token_ids=out_tok_p,
        out_accepted_counts=out_acc_p,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rotary_embedding(pos_r, q_buf, k_buf, cache, is_neox_style=True)
        index_rope(iq_buf, ik_buf, pos_r, cache, 32, is_neox_style=False)
        gumbel_noised_argmax(logits_g, temps, seeds, pos_s, out=out_gumbel)
        dspark_rejection_sample(
            draft_ids,
            target_token_ids=target_ids,
            num_draft_tokens=num_draft,
            out_token_ids=out_tok_g,
            out_accepted_counts=out_acc_g,
        )
        dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_logits=tl_buf,
            draft_logits=dl_buf,
            temperatures=temps,
            seeds=seeds,
            pos=pos_s,
            out_token_ids=out_tok_l,
            out_accepted_counts=out_acc_l,
        )
        dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_probs=tp_buf,
            draft_probs=dp_buf,
            seeds=seeds,
            pos=pos_s,
            out_token_ids=out_tok_p,
            out_accepted_counts=out_acc_p,
        )
    torch.cuda.synchronize()

    for step in range(2):
        new_pos_r = torch.randint(0, 1024, (t_tok,), dtype=torch.int64, device=dev)
        new_pos_r[0] = -1
        new_q = torch.randn_like(q_buf)
        new_k = torch.randn_like(k_buf)
        new_iq = torch.randn_like(iq_buf)
        new_ik = torch.randn_like(ik_buf)
        new_lg = torch.randn_like(logits_g) * (step + 1.5)
        new_pos_s = pos_s + (step + 1) * 7
        new_draft = torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
        new_target = new_draft.clone()
        new_target[:, -1] = (new_target[:, -1] + 1) % v
        new_target = torch.cat(
            (new_target, torch.randint(0, v, (b, 1), dtype=torch.int32, device=dev)), dim=1
        )
        new_tl = torch.randn_like(tl_buf) * 2.0
        new_dl = torch.randn_like(dl_buf) * 2.0
        new_tp = torch.softmax(new_tl.float(), dim=-1)
        new_dp = torch.softmax(new_dl.float(), dim=-1)

        pos_r.copy_(new_pos_r)
        q_buf.copy_(new_q)
        k_buf.copy_(new_k)
        iq_buf.copy_(new_iq)
        ik_buf.copy_(new_ik)
        logits_g.copy_(new_lg)
        pos_s.copy_(new_pos_s)
        draft_ids.copy_(new_draft)
        target_ids.copy_(new_target)
        tl_buf.copy_(new_tl)
        dl_buf.copy_(new_dl)
        tp_buf.copy_(new_tp)
        dp_buf.copy_(new_dp)

        graph.replay()
        torch.cuda.synchronize()

        ref_q, ref_k = rotary_embedding_ref(new_pos_r, new_q, new_k, cache, is_neox_style=True)
        _assert_close(q_buf, ref_q, atol=1.5e-2, rtol=1.5e-2, label=f"graph rope q step={step}")
        assert ref_k is not None
        _assert_close(k_buf, ref_k, atol=1.5e-2, rtol=1.5e-2, label=f"graph rope k step={step}")

        ref_iq, ref_ik = index_rope_ref(new_iq, new_ik, new_pos_r, cache, 32, is_neox_style=False)
        _assert_close(iq_buf, ref_iq, atol=1.5e-2, rtol=1.5e-2, label=f"graph index_rope q step={step}")
        assert ref_ik is not None
        _assert_close(ik_buf, ref_ik, atol=1.5e-2, rtol=1.5e-2, label=f"graph index_rope k step={step}")

        ref_gm = gumbel_noised_argmax_ref(new_lg, temps, seeds, new_pos_s)
        assert torch.equal(out_gumbel, ref_gm), f"graph gumbel mismatch step={step}"

        ref_tg, ref_ag = dspark_rejection_sample_ref(
            new_draft, target_token_ids=new_target, num_draft_tokens=num_draft
        )
        assert torch.equal(out_tok_g, ref_tg) and torch.equal(out_acc_g, ref_ag)

        ref_tl, ref_al = dspark_rejection_sample_ref(
            new_draft,
            num_draft_tokens=num_draft,
            target_logits=new_tl,
            draft_logits=new_dl,
            temperatures=temps,
            seeds=seeds,
            pos=new_pos_s,
        )
        assert torch.equal(out_tok_l, ref_tl) and torch.equal(out_acc_l, ref_al)

        ref_tp, ref_ap = dspark_rejection_sample_ref(
            new_draft,
            num_draft_tokens=num_draft,
            target_probs=new_tp,
            draft_probs=new_dp,
            seeds=seeds,
            pos=new_pos_s,
        )
        assert torch.equal(out_tok_p, ref_tp) and torch.equal(out_acc_p, ref_ap)

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print("[PASS] Unified CUDA Graph capture/replay across all 4 ops (zero cutlass)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_rotary_embedding()
    test_index_rope()
    test_gumbel_noised_argmax()
    test_dspark_rejection_sample()
    test_cuda_graph_and_zero_cutlass()
    print("ALL PHASE 1 ROPE & DSPARK SAMPLING AOT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
