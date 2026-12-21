"""Tests for `dspark_rejection_sample(..., method="block")` and fused zero-materialization top-k/top-p.

Covers:
1. Direct formula parity against vLLM `rejection_sampler_utils.py` (`use_block_verification=True`).
2. Exact deterministic parity between `dspark_rejection_sample(..., method="block")` and
   `dspark_rejection_sample_ref(..., method="block")` across BF16/FP32, with/without `draft_logits`,
   pure greedy / mixed greedy+stochastic, `apply_temperature=True/False`, `top_k`/`top_p`/both/none,
   ragged `num_draft_tokens`, `-1` placeholders, `bonus_token_ids`, all-accepted/all-rejected,
   non-monotonic block acceptance (`u_i > h_i` followed by `u_j <= h_j` -> accept `j + 1`),
   adversarial BF16 out-of-table zones & FP32 low-16-bit collisions, and `-inf` support invariance.
3. Statistical lossless distribution verification (Monte Carlo marginal AND 2-step joint prefix
   distribution under Sun et al. 2024 block verification, plus higher mean acceptance length than strict).
4. Fail-fast contract checks and CUDA Graph capture + mutated replay (zero `cutlass` import).
"""

from __future__ import annotations

import math
import sys
from typing import Optional

import pytest
import torch

from laoyao_ops.api.sampling import dspark_rejection_sample, gumbel_noised_argmax
from laoyao_ops.kernels.ref.dspark_sampling import (
    dspark_rejection_sample_ref,
    gumbel_noise_ref,
    top_k_top_p_mask_logits_ref,
)


def _vllm_block_verify_formula(
    draft_ids: torch.Tensor,          # [B, K]
    target_logits: torch.Tensor,      # [B, K+1, V] (already masked if top_k/top_p)
    draft_logits: Optional[torch.Tensor],  # [B, K, V] or None
    temperatures: torch.Tensor,       # [B]
    seeds: torch.Tensor,              # [B]
    pos: torch.Tensor,                # [B]
    uniform_rand: torch.Tensor,       # [B, K]
    *,
    num_draft_tokens: Optional[torch.Tensor] = None,
    apply_temperature: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct translation of vLLM `rejection_sampler_utils.py` (`USE_BLOCK_VERIFICATION=True`)."""
    b, k_max = draft_ids.shape
    v = target_logits.shape[2]
    dev = target_logits.device
    out_tok = torch.full((b, k_max + 1), -1, dtype=torch.int32, device=dev)
    out_acc = torch.zeros((b,), dtype=torch.int32, device=dev)
    offsets = torch.arange(v, dtype=torch.int64, device=dev)

    for bi in range(b):
        kb = k_max if num_draft_tokens is None else max(0, min(int(num_draft_tokens[bi].item()), k_max))
        temp = float(temperatures[bi].item())
        seed = int(seeds[bi].item())
        pos0 = int(pos[bi].item())

        if not (temp > 0.0):
            acc = 0
            rejected = False
            for k in range(kb):
                d = int(draft_ids[bi, k].item())
                t_arg = int(torch.argmax(target_logits[bi, k].float()).item())
                if d >= 0 and d == t_arg:
                    out_tok[bi, k] = d
                    acc = k + 1
                else:
                    out_tok[bi, k] = t_arg
                    rejected = True
                    break
            if not rejected:
                out_tok[bi, acc] = int(torch.argmax(target_logits[bi, kb].float()).item())
            out_acc[bi] = acc
            continue

        # 1. Pre-scale target and draft logits (vLLM scales target before kernel, draft on load)
        t_scaled = target_logits[bi, : kb + 1].float()
        if apply_temperature and temp != 1.0:
            t_scaled = t_scaled / temp
        d_scaled = None
        if draft_logits is not None:
            d_scaled = draft_logits[bi, :kb].float()
            if apply_temperature and temp != 1.0:
                d_scaled = d_scaled / temp

        # 2. _compute_cumulative_log_p_kernel (vLLM lines 379-414)
        t_lse = torch.logsumexp(t_scaled[:kb], dim=-1) if kb > 0 else torch.empty((0,), device=dev)
        d_lse = (
            torch.logsumexp(d_scaled, dim=-1)
            if (d_scaled is not None and kb > 0)
            else torch.zeros((kb,), device=dev)
        )
        cum_log_p = []
        log_p = 0.0
        for step in range(kb):
            d_tok = int(draft_ids[bi, step].item())
            if d_tok >= 0:
                t_lp = float(t_scaled[step, d_tok].item() - t_lse[step].item())
                d_lp = (
                    float(d_scaled[step, d_tok].item() - d_lse[step].item())
                    if d_scaled is not None
                    else 0.0
                )
                if math.isinf(t_lp) and t_lp < 0:
                    log_p = float("-inf")
                elif math.isinf(d_lp) and d_lp < 0:
                    log_p = 0.0 if log_p > float("-inf") else float("-inf")
                else:
                    log_p = min(log_p + (t_lp - d_lp), 0.0)
            cum_log_p.append(log_p)

        # 3. _compute_local_residual_mass_kernel + _rejection_kernel (vLLM lines 458-678)
        accepted_length = 0
        verifying = True
        for i in range(kb):
            d_i = int(draft_ids[bi, i].item())
            verifying = verifying and (d_i >= 0)
            if verifying:
                prefix_joint_ratio = math.exp(cum_log_p[i]) if cum_log_p[i] > float("-inf") else 0.0
                next_d = int(draft_ids[bi, i + 1].item()) if i < kb - 1 else -1
                if next_d >= 0:
                    if d_scaled is not None:
                        m_b = torch.exp(t_scaled[i + 1] - t_lse[i + 1])
                        m_s = torch.exp(d_scaled[i + 1] - d_lse[i + 1])
                        res_mass = float(torch.clamp(prefix_joint_ratio * m_b - m_s, min=0.0).sum().item())
                    else:
                        m_b_next = math.exp(float(t_scaled[i + 1, next_d].item() - t_lse[i + 1].item()))
                        res_mass = prefix_joint_ratio * max(1.0 - m_b_next, 0.0)
                    denom = res_mass + 1.0 - prefix_joint_ratio
                    h = (res_mass / denom) if denom > 0.0 else 1.0
                else:
                    h = prefix_joint_ratio
                u = float(uniform_rand[bi, i].item())
                if h > 0.0 and u <= h:
                    accepted_length = i + 1

        for k in range(accepted_length):
            out_tok[bi, k] = int(draft_ids[bi, k].item())
        out_acc[bi] = accepted_length

        # 4. _resample_kernel (vLLM lines 942-1045)
        is_bonus = accepted_length == kb
        rej_d = -1 if is_bonus else int(draft_ids[bi, accepted_length].item())
        t_row = t_scaled[accepted_length]
        if is_bonus or rej_d < 0:
            res_logits = t_row
        elif d_scaled is not None:
            t_lp_vec = t_row - t_lse[accepted_length]
            log_p_tau = cum_log_p[accepted_length - 1] if accepted_length > 0 else 0.0
            t_lp_vec = t_lp_vec + log_p_tau
            d_lp_vec = d_scaled[accepted_length] - d_lse[accepted_length]
            ratio = torch.exp(torch.clamp(d_lp_vec - t_lp_vec, max=0.0))
            res_logits = torch.where(
                (t_lp_vec > float("-inf")) & (d_lp_vec < t_lp_vec) & (ratio < 1.0),
                t_lp_vec + torch.log1p(-ratio),
                torch.tensor(float("-inf"), device=dev),
            )
        else:
            res_logits = t_row.clone()
            res_logits[rej_d] = float("-inf")

        noise = gumbel_noise_ref(
            torch.full((v,), seed, dtype=torch.int64, device=dev),
            torch.full((v,), pos0 + accepted_length, dtype=torch.int64, device=dev),
            offsets,
            domain=0,
        )
        if bool((res_logits > float("-inf")).any().item()):
            out_tok[bi, accepted_length] = int(torch.argmax(res_logits + noise).item())
        else:
            out_tok[bi, accepted_length] = int(torch.argmax(t_row + noise).item())

    return out_tok, out_acc


@pytest.mark.parametrize("t_dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_draft_logits", [False, True])
def test_block_verification_direct_vllm_formula_parity(
    t_dt: torch.dtype, use_draft_logits: bool
) -> None:
    """Bit-for-bit parity vs direct vLLM `rejection_sampler_utils.py` block verification formula."""
    torch.manual_seed(1101 + (1 if t_dt == torch.float32 else 0) + (2 if use_draft_logits else 0))
    dev = torch.device("cuda")
    b, k_max, v = 10, 5, 4096

    t_logits = torch.randn((b, k_max + 1, v), dtype=t_dt, device=dev) * 2.5
    d_logits = (
        torch.randn((b, k_max, v), dtype=t_dt, device=dev) * 2.5 if use_draft_logits else None
    )
    # Mix likely-accepted (near argmax) and random drafts so block ratios vary smoothly
    draft_ids = t_logits[:, :k_max].argmax(dim=-1).to(torch.int32)
    draft_ids[2, 1] = (draft_ids[2, 1] + 7) % v
    draft_ids[3, 0] = (draft_ids[3, 0] + 13) % v
    draft_ids[4, 2] = -1  # placeholder breaks block prefix cleanly
    draft_ids[5, 0] = -1  # placeholder at step 0
    draft_ids[6] = torch.randint(0, v, (k_max,), dtype=torch.int32, device=dev)

    temps = torch.tensor([0.0, 0.7, 1.0, 0.7, 0.85, 0.7, 1.2, 0.0, 0.7, 0.6], dtype=torch.float32, device=dev)
    top_k = torch.tensor([50, 32, 0, 16, 64, 10, 0, 5, 128, 20], dtype=torch.int32, device=dev)
    top_p = torch.tensor([0.95, 0.95, 0.9, 1.0, 0.85, 0.95, 0.95, 0.8, 0.95, 0.75], dtype=torch.float32, device=dev)
    seeds = torch.arange(1000, 1000 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(50, 50 + b, dtype=torch.int64, device=dev)
    num_draft = torch.tensor([k_max, k_max, k_max, 3, k_max, k_max, k_max, 2, 0, k_max], dtype=torch.int32, device=dev)
    # Uniform draws safely away from 0/1 boundaries
    u_rand = torch.rand((b, k_max), dtype=torch.float32, device=dev) * 0.9 + 0.05

    for use_mask in (False, True):
        got_tok, got_acc = dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_logits=t_logits,
            draft_logits=d_logits,
            temperatures=temps,
            top_k=top_k if use_mask else None,
            top_p=top_p if use_mask else None,
            seeds=seeds,
            pos=pos,
            uniform_rand=u_rand,
            method="block",
        )
        masked_t = (
            top_k_top_p_mask_logits_ref(t_logits, top_k=top_k, top_p=top_p, temperatures=temps)
            if use_mask
            else t_logits
        )
        vllm_tok, vllm_acc = _vllm_block_verify_formula(
            draft_ids,
            masked_t,
            d_logits,
            temps,
            seeds,
            pos,
            u_rand,
            num_draft_tokens=num_draft,
        )
        ref_tok, ref_acc = dspark_rejection_sample_ref(
            draft_ids,
            num_draft_tokens=num_draft,
            target_logits=t_logits,
            draft_logits=d_logits,
            temperatures=temps,
            top_k=top_k if use_mask else None,
            top_p=top_p if use_mask else None,
            seeds=seeds,
            pos=pos,
            uniform_rand=u_rand,
            method="block",
        )
        assert torch.equal(got_acc, vllm_acc), f"acc vs vLLM mismatch (mask={use_mask}): {got_acc} vs {vllm_acc}"
        assert torch.equal(got_tok, vllm_tok), f"tok vs vLLM mismatch (mask={use_mask})"
        assert torch.equal(got_acc, ref_acc) and torch.equal(got_tok, ref_tok)


@pytest.mark.parametrize("use_draft_logits", [False, True])
def test_block_non_monotonic_acceptance_override(use_draft_logits: bool) -> None:
    """Verify key Sun et al. block property: step i fails (u_i > h_i) yet step j > i passes (u_j <= h_j) -> accepts j + 1!"""
    dev = torch.device("cuda")
    b, k_max, v = 4, 4, 64

    # Construct clean known distributions where all 4 draft tokens have high joint ratio (p_k ~ 0.9)
    t_logits = torch.full((b, k_max + 1, v), -10.0, dtype=torch.float32, device=dev)
    t_logits[:, :, 10] = 4.0
    t_logits[:, :, 20] = 3.0
    t_logits[:, :, 30] = 2.0
    d_logits = None
    if use_draft_logits:
        d_logits = torch.full((b, k_max, v), -10.0, dtype=torch.float32, device=dev)
        d_logits[:, :, 10] = 4.5
        d_logits[:, :, 20] = 2.0
        d_logits[:, :, 30] = 1.0

    draft_ids = torch.full((b, k_max), 10, dtype=torch.int32, device=dev)
    temps = torch.ones((b,), dtype=torch.float32, device=dev)
    seeds = torch.arange(1, 1 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(10, 10 + b, dtype=torch.int64, device=dev)

    # Row 0: u = [0.9999, 0.9999, 0.01, 0.9999] -> fails i=0,1,3, PASSES i=2 -> MUST accept 3!
    # Row 1: u = [0.9999, 0.9999, 0.9999, 0.01] -> fails i=0,1,2, PASSES i=3 -> MUST accept 4 (all -> bonus)!
    # Row 2: u = [0.01, 0.9999, 0.9999, 0.9999] -> passes i=0 only -> accept 1!
    # Row 3: u = [0.9999, 0.9999, 0.9999, 0.9999] -> fails all -> accept 0!
    u_rand = torch.tensor(
        [
            [0.9999, 0.9999, 0.01, 0.9999],
            [0.9999, 0.9999, 0.9999, 0.01],
            [0.01, 0.9999, 0.9999, 0.9999],
            [0.9999, 0.9999, 0.9999, 0.9999],
        ],
        dtype=torch.float32,
        device=dev,
    )

    tok_blk, acc_blk = dspark_rejection_sample(
        draft_ids,
        target_logits=t_logits,
        draft_logits=d_logits,
        temperatures=temps,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method="block",
    )
    ref_tok, ref_acc = dspark_rejection_sample_ref(
        draft_ids,
        target_logits=t_logits,
        draft_logits=d_logits,
        temperatures=temps,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method="block",
    )
    assert torch.equal(acc_blk, ref_acc) and torch.equal(tok_blk, ref_tok)
    assert acc_blk.tolist() == [3, 4, 1, 0], f"Unexpected non-monotonic block accepts: {acc_blk.tolist()}"

    # Contrast with strict mode on Row 0 and Row 1: strict stops immediately at i=0!
    _, acc_strict = dspark_rejection_sample(
        draft_ids,
        target_logits=t_logits,
        draft_logits=d_logits,
        temperatures=temps,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method="strict",
    )
    assert acc_strict[0].item() == 0 and acc_strict[1].item() == 0


@pytest.mark.parametrize(
    "t_dt,d_dt",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
def test_block_parity_shapes_dtypes_and_options(
    t_dt: torch.dtype, d_dt: torch.dtype
) -> None:
    """Comprehensive deterministic parity across production & edge shapes, Murmur3 PRNG, top_k/top_p, bonus_token_ids."""
    torch.manual_seed(2202)
    dev = torch.device("cuda")

    for b, k_max, v in [
        (4, 4, 513),       # odd/unaligned V
        (8, 3, 4096),      # Split-V Stage 2b & Stage 3
        (2, 7, 163840),    # K3.1-Pro vocab
        (4, 1, 2048),      # K_max == 1 (Stage 2b skipped!)
        (4, 0, 2048),      # K_max == 0 (bonus only!)
        (3, 2, 1),         # V == 1
    ]:
        t_logits = torch.randn((b, k_max + 1, v), dtype=t_dt, device=dev) * 2.5
        t_orig = t_logits.clone()
        d_logits = torch.randn((b, k_max, v), dtype=d_dt, device=dev) * 2.5
        draft_ids = torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
        if k_max > 0:
            draft_ids[0] = t_logits[0, :k_max].argmax(dim=-1).to(torch.int32)
        if b >= 3 and k_max >= 3:
            draft_ids[1, 1] = -1
            draft_ids[2, 0] = -1

        temps = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
        temps[0] = 0.0  # mixed greedy + stochastic
        if b >= 4:
            temps[3] = 1.0
        top_k = torch.tensor([50, 1, 20, 0, 5, 100, 10, v][:b], dtype=torch.int32, device=dev)
        top_p = torch.tensor([0.95, 0.95, 0.85, 0.7, 0.5, 1.0, 0.0, 0.95][:b], dtype=torch.float32, device=dev)
        seeds = torch.randint(1, 1 << 50, (b,), dtype=torch.int64, device=dev)
        pos = torch.randint(0, 4096, (b,), dtype=torch.int32 if v == 513 else torch.int64, device=dev)
        num_draft = torch.full((b,), k_max, dtype=torch.int32, device=dev)
        if b >= 4 and k_max >= 2:
            num_draft[3] = 0
            num_draft[2] = k_max - 1

        for apply_temp in (True, False):
            # 1. With draft_logits + top_k + top_p + Murmur3
            tok, acc = dspark_rejection_sample(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits,
                draft_logits=d_logits,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
                method="block",
            )
            ref_tok, ref_acc = dspark_rejection_sample_ref(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits,
                draft_logits=d_logits,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
                method="block",
            )
            assert torch.equal(t_logits, t_orig), "target_logits mutated!"
            assert torch.equal(acc, ref_acc), f"acc mismatch {(t_dt, d_dt, b, k_max, v, apply_temp)}"
            assert torch.equal(tok, ref_tok), f"tok mismatch {(t_dt, d_dt, b, k_max, v, apply_temp)}"

            # 2. One-hot draft + top_p only + bonus_token_ids + [B, K_max, V]
            bonus = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
            tok_oh, acc_oh = dspark_rejection_sample(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits[:, :k_max, :].contiguous(),
                bonus_token_ids=bonus,
                temperatures=temps,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
                method="block",
            )
            ref_tok_oh, ref_acc_oh = dspark_rejection_sample_ref(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits[:, :k_max, :].contiguous(),
                bonus_token_ids=bonus,
                temperatures=temps,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
                method="block",
            )
            assert torch.equal(acc_oh, ref_acc_oh) and torch.equal(tok_oh, ref_tok_oh)

        # 3. Pure greedy (temperatures=None) with method="block"
        tok_g, acc_g = dspark_rejection_sample(draft_ids, target_logits=t_logits, method="block")
        ref_tok_g, ref_acc_g = dspark_rejection_sample_ref(draft_ids, target_logits=t_logits, method="block")
        assert torch.equal(acc_g, ref_acc_g) and torch.equal(tok_g, ref_tok_g)

    # B == 0 empty batch
    tok0, acc0 = dspark_rejection_sample(
        torch.empty((0, 3), dtype=torch.int32, device=dev),
        target_logits=torch.empty((0, 4, 64), dtype=t_dt, device=dev),
        temperatures=torch.empty((0,), dtype=torch.float32, device=dev),
        top_p=torch.empty((0,), dtype=torch.float32, device=dev),
        seeds=torch.empty((0,), dtype=torch.int64, device=dev),
        pos=torch.empty((0,), dtype=torch.int64, device=dev),
        method="block",
    )
    assert tok0.shape == (0, 4) and acc0.shape == (0,)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_block_adversarial_masking_and_support_invariance(dtype: torch.dtype) -> None:
    """Test adversarial logits (NaN, +/-inf, -0/+0, out-of-table zones, low-16 collisions, masked drafts)."""
    dev = torch.device("cuda")
    b, k_max, v = 10, 3, 4096

    t_logits = torch.full((b, k_max + 1, v), -5.0, dtype=dtype, device=dev)
    peaks = [123, 456, 789, 1024]
    for bi in range(b):
        for s in range(k_max + 1):
            t_logits[bi, s, peaks[s]] = 10.0

    # Row 0: top_k=1, draft proposes masked token 42 with u=0.0 -> MUST reject & emit peaks[0]!
    # Row 1: top_k=1, draft proposes peaks with u=1.0 -> block accepts all (h=1.0, u<=h), bonus=peaks[3]!
    # Row 2: all NaN row -> never OOB, matches ref
    t_logits[2, :, :] = float("nan")
    # Row 3: all -inf row -> never OOB, matches ref
    t_logits[3, :, :] = float("-inf")
    # Row 4: -0.0 / +0.0 ties (Zone 2 out-of-table for BF16 -> triggers Pass 2 exact refinement!)
    t_logits[4, :, :8] = -0.0
    t_logits[4, :, 8:16] = 0.0
    t_logits[4, :, 16:] = -10.0
    # Row 5: Zone 4 huge positive (+4096.0) + +inf
    t_logits[5, :, 7] = float("inf")
    t_logits[5, :, 99] = float("inf")
    t_logits[5, :, 100:] = 2.0
    # Row 6: Zone 2 tiny values in (0, 2^-7) -> forces BF16 Pass 2
    t_logits[6, :, :] = torch.linspace(1e-5, 5e-3, v, device=dev).to(dtype).unsqueeze(0)
    # Row 7: FP32 low-16-bit collision (all in [1.0, 1.0 + 2e-5))
    t_logits[7, :, :] = (1.0 + torch.linspace(0.0, 2e-5, v, device=dev)).to(dtype).unsqueeze(0)
    # Row 8: p <= 0.0 (tied max tokens)
    t_logits[8, :, 50] = 8.0
    t_logits[8, :, 250] = 8.0
    # Row 9: degenerate p == q on top-3 support -> forced reject must stay in support!
    t_logits[9, 0, 222] = 9.5
    t_logits[9, 0, 333] = 9.0

    draft_ids = torch.tensor(
        [
            [42, 42, 42],
            [peaks[0], peaks[1], peaks[2]],
            [0, 1, 2],
            [0, 1, 2],
            [0, 5, 10],
            [7, 99, 7],
            [v - 1, v - 2, v - 3],
            [v - 1, v - 2, v - 3],
            [50, 250, 50],
            [peaks[0], 42, 42],  # step 1 masked out so h_0 = 0 / (1 - 1) or low; let's force u > h
        ],
        dtype=torch.int32,
        device=dev,
    )
    u_rand = torch.full((b, k_max), 0.5, dtype=torch.float32, device=dev)
    u_rand[0] = 0.0   # even u=0 MUST reject masked-out draft 42!
    u_rand[1] = 1.0   # boundary accept h=1.0 -> accept all 3, bonus=peaks[3]!
    u_rand[9] = 0.9999

    temps = torch.full((b,), 0.8, dtype=torch.float32, device=dev)
    temps[7] = 1e-4 if dtype == torch.float32 else 0.8
    top_k = torch.tensor([1, 1, 5, 5, 5, 5, 16, 17, 10, 3], dtype=torch.int32, device=dev)
    top_p = torch.tensor([1.0, 1.0, 0.9, 0.9, 0.6, 0.8, 0.5, 0.5, 0.0, 1.0], dtype=torch.float32, device=dev)
    seeds = torch.arange(500, 500 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(20, 20 + b, dtype=torch.int64, device=dev)

    # One-hot draft
    tok_oh, acc_oh = dspark_rejection_sample(
        draft_ids,
        target_logits=t_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method="block",
    )
    ref_tok_oh, ref_acc_oh = dspark_rejection_sample_ref(
        draft_ids,
        target_logits=t_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method="block",
    )
    assert torch.equal(acc_oh, ref_acc_oh) and torch.equal(tok_oh, ref_tok_oh)
    assert acc_oh[0].item() == 0 and tok_oh[0, 0].item() == peaks[0]
    assert acc_oh[1].item() == 3 and tok_oh[1].tolist() == peaks

    # With draft_logits == masked target_logits (forces p == q on Row 9!)
    d_logits = top_k_top_p_mask_logits_ref(
        t_logits[:, :k_max, :].contiguous(), top_k=top_k, top_p=top_p, temperatures=temps
    )
    tok_dl, acc_dl = dspark_rejection_sample(
        draft_ids,
        target_logits=t_logits,
        draft_logits=d_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method="block",
    )
    ref_tok_dl, ref_acc_dl = dspark_rejection_sample_ref(
        draft_ids,
        target_logits=t_logits,
        draft_logits=d_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method="block",
    )
    assert torch.equal(acc_dl, ref_acc_dl) and torch.equal(tok_dl, ref_tok_dl)
    assert acc_dl[0].item() == 0 and tok_dl[0, 0].item() == peaks[0]
    assert acc_dl[1].item() == 3 and tok_dl[1].tolist() == peaks
    assert tok_dl[9, 0].item() in {peaks[0], 222, 333}

    # Regression guard: grammar-masked rows with num_finite < top_k and top_p=None (write-only LSE path)
    t_gram = torch.full((2, k_max + 1, v), float("-inf"), dtype=dtype, device=dev)
    t_gram[:, :, [10, 20, 30, 40, 50]] = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0], dtype=dtype, device=dev)
    d_gram = torch.tensor([[10, 20, 30], [20, 30, 40]], dtype=torch.int32, device=dev)
    k_gram = torch.tensor([16, 16], dtype=torch.int32, device=dev)
    t_g = torch.tensor([0.8, 1.0], dtype=torch.float32, device=dev)
    s_g = torch.tensor([77, 88], dtype=torch.int64, device=dev)
    p_g = torch.tensor([5, 6], dtype=torch.int64, device=dev)
    u_g = torch.full((2, k_max), 0.25, dtype=torch.float32, device=dev)
    for m in ("strict", "block"):
        tok_g, acc_g = dspark_rejection_sample(
            d_gram, target_logits=t_gram, temperatures=t_g, top_k=k_gram, seeds=s_g, pos=p_g,
            uniform_rand=u_g, method=m,
        )
        ref_tok_g, ref_acc_g = dspark_rejection_sample_ref(
            d_gram, target_logits=t_gram, temperatures=t_g, top_k=k_gram, seeds=s_g, pos=p_g,
            uniform_rand=u_g, method=m,
        )
        assert torch.equal(acc_g, ref_acc_g) and torch.equal(tok_g, ref_tok_g)


def test_block_verification_statistical_lossless_joint_distribution() -> None:
    """Monte Carlo proof that block verification preserves BOTH marginal M_b^(0) AND 2-step joint M_b^(0)*M_b^(1)."""
    dev = torch.device("cuda")
    v_mc = 8
    k_mc = 3
    n_mc = 40000
    temp_val = 0.7
    top_p_val = 0.92

    # Distinct per-step target & draft distributions (draft puts mass on tokens target masks out!)
    t_steps = torch.tensor(
        [
            [2.4, 1.8, 1.1, 0.5, -0.4, -1.5, -2.5, -3.5],  # step 0
            [1.6, 2.3, 1.3, 0.4, -0.6, -1.4, -2.6, -3.6],  # step 1
            [1.0, 1.5, 2.2, 0.8, -0.5, -1.5, -2.5, -3.5],  # step 2
            [2.0, 1.7, 1.2, 0.6, -0.2, -1.2, -2.2, -3.2],  # bonus
        ],
        dtype=torch.float32,
        device=dev,
    )
    d_steps = torch.tensor(
        [
            [1.3, 2.2, 1.5, 1.0, 0.6, 0.2, -0.5, -1.0],
            [2.1, 1.4, 1.8, 0.9, 0.4, 0.0, -0.6, -1.2],
            [1.6, 1.9, 1.2, 1.1, 0.5, 0.1, -0.5, -1.1],
        ],
        dtype=torch.float32,
        device=dev,
    )

    masked_steps = top_k_top_p_mask_logits_ref(
        t_steps,
        top_p=torch.full((k_mc + 1,), top_p_val, dtype=torch.float32, device=dev),
        temperatures=torch.full((k_mc + 1,), temp_val, dtype=torch.float32, device=dev),
    )
    p0_exact = torch.softmax(masked_steps[0] / temp_val, dim=-1).cpu().double()
    p1_exact = torch.softmax(masked_steps[1] / temp_val, dim=-1).cpu().double()
    support0 = set(torch.nonzero(~torch.isneginf(masked_steps[0]), as_tuple=False).flatten().tolist())
    support1 = set(torch.nonzero(~torch.isneginf(masked_steps[1]), as_tuple=False).flatten().tolist())
    assert len(support0) < v_mc and len(support1) < v_mc

    # Sample independent draft proposals x_k ~ M_s^(k) using disjoint positions per step
    seeds_mc = torch.full((n_mc,), 20261210, dtype=torch.int64, device=dev)
    pos_mc = torch.arange(n_mc, dtype=torch.int64, device=dev) * 8
    temps_mc = torch.full((n_mc,), temp_val, dtype=torch.float32, device=dev)
    top_p_mc = torch.full((n_mc,), top_p_val, dtype=torch.float32, device=dev)

    draft_cols = []
    for k in range(k_mc):
        dk = gumbel_noised_argmax(
            d_steps[k].unsqueeze(0).expand(n_mc, v_mc).contiguous(),
            temps_mc,
            seeds_mc,
            pos_mc + k,
            is_drafting=True,
        )
        draft_cols.append(dk)
    draft_mc = torch.stack(draft_cols, dim=1)  # [N, K]

    tl_mc = t_steps.unsqueeze(0).expand(n_mc, k_mc + 1, v_mc).contiguous()
    dl_mc = d_steps.unsqueeze(0).expand(n_mc, k_mc, v_mc).contiguous()

    out_blk, acc_blk = dspark_rejection_sample(
        draft_mc,
        target_logits=tl_mc,
        draft_logits=dl_mc,
        temperatures=temps_mc,
        top_p=top_p_mc,
        seeds=seeds_mc,
        pos=pos_mc,
        method="block",
    )
    out_str, acc_str = dspark_rejection_sample(
        draft_mc,
        target_logits=tl_mc,
        draft_logits=dl_mc,
        temperatures=temps_mc,
        top_p=top_p_mc,
        seeds=seeds_mc,
        pos=pos_mc,
        method="strict",
    )

    # 1. Zero out-of-support tokens on step 0 and emitted step 1
    tok0 = out_blk[:, 0].cpu()
    assert all(int(x) in support0 for x in tok0.unique().tolist())
    emitted1 = out_blk[acc_blk >= 1, 1].cpu()
    assert all(int(x) in support1 for x in emitted1.unique().tolist())

    # 2. Marginal distribution of first token matches M_b^(0)
    emp0 = torch.bincount(tok0.long(), minlength=v_mc).double() / n_mc
    tv0 = 0.5 * (emp0 - p0_exact).abs().sum().item()
    assert tv0 < 0.015, f"Block step-0 marginal TV={tv0:.4f} >= 0.015"

    # 3. Complete a full 2-token sequence (x_0, x_1): when acc_blk == 0 (only x_0 emitted),
    #    draw x_1 ~ M_b^(1) independently so the complete 2-token pair (x_0, x_1) must match
    #    the exact product joint M_b^(0)(x_0) * M_b^(1)(x_1)!
    x1_fill = torch.multinomial(p1_exact.float(), n_mc, replacement=True)
    tok1_full = torch.where(acc_blk.cpu() >= 1, out_blk[:, 1].cpu().long(), x1_fill)
    pair_idx = tok0.long() * v_mc + tok1_full
    emp_joint = torch.bincount(pair_idx, minlength=v_mc * v_mc).double() / n_mc
    exact_joint = (p0_exact.unsqueeze(1) * p1_exact.unsqueeze(0)).reshape(-1)
    tv_joint = 0.5 * (emp_joint - exact_joint).abs().sum().item()
    assert tv_joint < 0.02, f"Block 2-step joint TV={tv_joint:.4f} >= 0.02"

    # 4. Block verification achieves strictly higher mean accepted length than strict Leviathan!
    mean_blk = acc_blk.float().mean().item()
    mean_str = acc_str.float().mean().item()
    assert mean_blk > mean_str + 0.02, (
        f"Expected block mean accepted ({mean_blk:.4f}) > strict ({mean_str:.4f})"
    )


def test_block_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    d_ids = torch.zeros((4, 3), dtype=torch.int32, device=dev)
    t_ids = torch.zeros((4, 4), dtype=torch.int32, device=dev)
    tl = torch.zeros((4, 4, 16), dtype=torch.bfloat16, device=dev)
    tp = torch.full((4, 4, 16), 1.0 / 16.0, dtype=torch.float32, device=dev)
    seeds = torch.arange(4, dtype=torch.int64, device=dev)
    pos = torch.arange(4, dtype=torch.int64, device=dev)

    for bad_method in ("invalid", "", "BLOCK", 123):
        with pytest.raises(ValueError):
            dspark_rejection_sample(d_ids, target_logits=tl, method=bad_method)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dspark_rejection_sample_ref(d_ids, target_logits=tl, method=bad_method)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        dspark_rejection_sample(d_ids, target_token_ids=t_ids, method="block")
    with pytest.raises(ValueError):
        dspark_rejection_sample(d_ids, target_probs=tp, seeds=seeds, pos=pos, method="block")
    with pytest.raises(ValueError):
        dspark_rejection_sample_ref(d_ids, target_token_ids=t_ids, method="block")
    with pytest.raises(ValueError):
        dspark_rejection_sample_ref(d_ids, target_probs=tp, seeds=seeds, pos=pos, method="block")


def test_block_cuda_graph_capture_and_replay_zero_cutlass() -> None:
    torch.manual_seed(3303)
    dev = torch.device("cuda")
    b, k_max, v = 16, 7, 16384

    tl_bf16 = torch.randn((b, k_max + 1, v), dtype=torch.bfloat16, device=dev) * 2.5
    dl_bf16 = torch.randn((b, k_max, v), dtype=torch.bfloat16, device=dev) * 2.5
    draft_ids = torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
    num_draft = torch.full((b,), k_max, dtype=torch.int32, device=dev)
    num_draft[1] = 3
    num_draft[2] = 0
    temps = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
    temps[0] = 0.0
    top_p = torch.full((b,), 0.95, dtype=torch.float32, device=dev)
    top_k = torch.full((b,), 64, dtype=torch.int32, device=dev)
    seeds = torch.arange(10, 10 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(100, 100 + b, dtype=torch.int64, device=dev)

    out_tok_dl = torch.empty((b, k_max + 1), dtype=torch.int32, device=dev)
    out_acc_dl = torch.empty((b,), dtype=torch.int32, device=dev)
    out_tok_oh = torch.empty((b, k_max + 1), dtype=torch.int32, device=dev)
    out_acc_oh = torch.empty((b,), dtype=torch.int32, device=dev)

    # Warmup
    dspark_rejection_sample(
        draft_ids,
        num_draft_tokens=num_draft,
        target_logits=tl_bf16,
        draft_logits=dl_bf16,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        method="block",
        out_token_ids=out_tok_dl,
        out_accepted_counts=out_acc_dl,
    )
    dspark_rejection_sample(
        draft_ids,
        num_draft_tokens=num_draft,
        target_logits=tl_bf16,
        temperatures=temps,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        method="block",
        out_token_ids=out_tok_oh,
        out_accepted_counts=out_acc_oh,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_logits=tl_bf16,
            draft_logits=dl_bf16,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            seeds=seeds,
            pos=pos,
            method="block",
            out_token_ids=out_tok_dl,
            out_accepted_counts=out_acc_dl,
        )
        dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_logits=tl_bf16,
            temperatures=temps,
            top_p=top_p,
            seeds=seeds,
            pos=pos,
            method="block",
            out_token_ids=out_tok_oh,
            out_accepted_counts=out_acc_oh,
        )
    torch.cuda.synchronize()

    for step in range(2):
        new_tl = torch.randn_like(tl_bf16) * (step + 1.8)
        new_dl = torch.randn_like(dl_bf16) * (step + 1.8)
        new_draft = new_tl[:, :k_max].argmax(dim=-1).to(torch.int32)
        new_draft[3:, :] = torch.randint(0, v, (b - 3, k_max), dtype=torch.int32, device=dev)
        new_draft[4, 2] = -1
        new_pos = pos + (step + 1) * 19

        tl_bf16.copy_(new_tl)
        dl_bf16.copy_(new_dl)
        draft_ids.copy_(new_draft)
        pos.copy_(new_pos)

        graph.replay()
        torch.cuda.synchronize()

        ref_tok_dl, ref_acc_dl = dspark_rejection_sample_ref(
            new_draft,
            num_draft_tokens=num_draft,
            target_logits=new_tl,
            draft_logits=new_dl,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            seeds=seeds,
            pos=new_pos,
            method="block",
        )
        ref_tok_oh, ref_acc_oh = dspark_rejection_sample_ref(
            new_draft,
            num_draft_tokens=num_draft,
            target_logits=new_tl,
            temperatures=temps,
            top_p=top_p,
            seeds=seeds,
            pos=new_pos,
            method="block",
        )
        assert torch.equal(out_acc_dl, ref_acc_dl) and torch.equal(out_tok_dl, ref_tok_dl)
        assert torch.equal(out_acc_oh, ref_acc_oh) and torch.equal(out_tok_oh, ref_tok_oh)

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"


@pytest.mark.parametrize("method", ["strict", "block"])
@pytest.mark.parametrize("v", [4099, 16384])
def test_bf16_expanded_hot_table_zones_and_exact_zero_parity(method: str, v: int) -> None:
    """Bit-exact parity for BF16 expanded hot table [2^-23, 2^17) + dedicated exact ±0.0 register."""
    torch.manual_seed(4404 + v + (1 if method == "block" else 0))
    dev = torch.device("cuda")
    b, k_max = 12, 3

    tl = torch.empty((b, k_max + 1, v), dtype=torch.bfloat16, device=dev)
    # Row 0: High-entropy Zone 2 (std=0.35, mass crosses [-2^-7, +2^-7] & [-2^-15, +2^-15])
    tl[0] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 0.35
    # Row 1: Boundary values around ±2^-23 (0x3400/0xB400) + residual Zone 2+ / Zone 2-
    tl[1] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 0.25
    tl[1, :, :16] = float(2.0**-23)
    tl[1, :, 16:32] = float(-(2.0**-23))
    tl[1, :, 32:48] = float(2.0**-24)
    tl[1, :, 48:64] = float(-(2.0**-24))
    # Row 2: Formerly-cold Zone 4 (max=600.0, now 1-pass hot)
    tl[2] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 3.0
    tl[2, :, 0] = 600.0
    tl[2, :, 1:16] = 598.0
    # Row 3: Formerly-cold Zone 4 (max=20000.0, now 1-pass hot)
    tl[3] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 3.0
    tl[3, :, 0] = 20000.0
    tl[3, :, 1:16] = 19998.0
    # Row 4: Exact Zone 3 upper boundary 130560.0 (0x47FF)
    tl[4] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 3.0
    tl[4, :, 0] = 130560.0
    tl[4, :, 1:16] = 130048.0
    # Row 5: Exact Zone 4 lower boundary 131072.0 (0x4800 -> cold fallback)
    tl[5] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 3.0
    tl[5, :, 0] = 131072.0
    tl[5, :, 1:16] = 130560.0
    # Row 6: 50% exact +0.0 / -0.0 + high-entropy std=0.35
    tl[6] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 0.35
    tl[6, :, 0::4] = 0.0
    tl[6, :, 2::4] = -0.0
    # Row 7: top_p lands directly ON exact 0.0 (mass in +1.0, ±0.0, -1.0)
    tl[7] = -1.0
    tl[7, :, : v // 4] = 1.0
    tl[7, :, v // 4 : (3 * v) // 4] = 0.0
    tl[7, :, v // 4 : v // 2] = -0.0
    # Row 8: top_k lands directly ON exact 0.0 with residual Zone 2+ and Zone 2- tokens present
    tl[8] = -2.0
    tl[8, :, :20] = 1.5
    tl[8, :, 20:30] = float(2.0**-25)   # Zone 2+
    tl[8, :, 30:80] = 0.0               # exact zero (k=50 lands right here!)
    tl[8, :, 80:95] = float(-(2.0**-25))  # Zone 2-
    # Row 9: top_p <= 0.0 with ±0.0 as row max
    tl[9] = -4.0
    tl[9, :, 10:20] = 0.0
    tl[9, :, 20:30] = -0.0
    # Row 10: 100% exact ±0.0
    tl[10] = 0.0
    tl[10, :, 1::2] = -0.0
    # Row 11: 100% identical non-zero 1.0f
    tl[11] = 1.0

    dl = torch.randn((b, k_max, v), dtype=torch.bfloat16, device=dev) * 1.5
    draft_ids = tl[:, :k_max].argmax(dim=-1).to(torch.int32)
    draft_ids[6:, :] = torch.randint(0, v, (b - 6, k_max), dtype=torch.int32, device=dev)
    temps = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
    top_p = torch.tensor(
        [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.70, 0.95, 0.0, 0.95, 0.95],
        dtype=torch.float32,
        device=dev,
    )
    top_k = torch.tensor(
        [0, 0, 0, 0, 0, 0, 0, 0, 50, 0, 64, 50],
        dtype=torch.int32,
        device=dev,
    )
    seeds = torch.arange(7000, 7000 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(300, 300 + b, dtype=torch.int64, device=dev)
    u_rand = torch.rand((b, k_max), dtype=torch.float32, device=dev) * 0.8 + 0.1

    for use_tk in (False, True):
        for use_dl in (False, True):
            got_tok, got_acc = dspark_rejection_sample(
                draft_ids,
                target_logits=tl,
                draft_logits=dl if use_dl else None,
                temperatures=temps,
                top_k=top_k if use_tk else None,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                uniform_rand=u_rand,
                method=method,
            )
            ref_tok, ref_acc = dspark_rejection_sample_ref(
                draft_ids,
                target_logits=tl,
                draft_logits=dl if use_dl else None,
                temperatures=temps,
                top_k=top_k if use_tk else None,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                uniform_rand=u_rand,
                method=method,
            )
            assert torch.equal(got_acc, ref_acc), f"acc mismatch (method={method}, v={v}, tk={use_tk}, dl={use_dl})"
            assert torch.equal(got_tok, ref_tok), f"tok mismatch (method={method}, v={v}, tk={use_tk}, dl={use_dl})"


@pytest.mark.parametrize("method", ["strict", "block"])
def test_bf16_cold_512_adversarial_and_tail_branch2_parity(method: str) -> None:
    """Bit-exact parity for 512-thread cold BF16 kernel: mixed greedy/unmasked, true cold, and s_branch==2 tail."""
    torch.manual_seed(5505 + (1 if method == "block" else 0))
    dev = torch.device("cuda")
    b, k_max, v = 11, 3, 8192

    tl = torch.full((b, k_max + 1, v), -5.0, dtype=torch.bfloat16, device=dev)
    # Row 0: Mixed-batch greedy (T=0.0 -> kMaskNeedGreedyKey in 512-thread cold kernel)
    tl[0] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 2.5
    # Row 1: Mixed-batch unmasked (top_k=0, top_p=1.0 -> kMaskNeedUnmaskedKey in 512-thread cold kernel)
    tl[1] = torch.randn((k_max + 1, v), dtype=torch.bfloat16, device=dev) * 2.5
    # Row 2: Subnormals 1e-12 + 1e30 + T=1e-4
    tl[2] = 1e-12
    tl[2, :, :64] = 1e30
    # Row 3: All subnormals [1e-12, 2e-12] + T=1e-4 (heavy ties in cold Pass 2)
    tl[3] = 1e-12
    tl[3, :, :256] = 2e-12
    # Row 4: Huge 1e20 spread + T=1e19
    tl[4] = (torch.randn((k_max + 1, v), dtype=torch.float32, device=dev) * 1e19 + 1e20).to(torch.bfloat16)
    # Row 5: s_branch==2u (>16 coarse buckets + 8k ties at 1e-12 in tail, T=1e20)
    tl[5] = 1e-12
    for i in range(20):
        tl[5, :, i] = float(10.0 ** (20 - i))
    # Row 6: s_branch==2u (>16 coarse buckets + diverse multi-bucket tail across 30 exponents, T=1e20)
    exps = torch.linspace(-15.0, 0.0, v, device=dev)
    tl[6] = (2.0**exps).to(torch.bfloat16).unsqueeze(0).expand(k_max + 1, v)
    for i in range(20):
        tl[6, :, i] = float(10.0 ** (20 - i))
    # Row 7: s_branch==2u (>16 coarse buckets + pure exact ±0.0 tail -> w_max_tail==0 shortcut!)
    tl[7] = 0.0
    tl[7, :, 1::2] = -0.0
    for i in range(20):
        tl[7, :, i] = float(10.0 ** (20 - i))
    # Row 8: s_branch==2u (>16 coarse buckets + exact 0.0 mixed with positive subnormals in bucket 0x80)
    tl[8] = 0.0
    tl[8, :, 20:400] = float(2.0**-130)
    for i in range(20):
        tl[8, :, i] = float(10.0 ** (20 - i))
    # Row 9: Residual Zone 2 ambiguity with tiny T=1e-8 -> cold fallback
    tl[9] = torch.linspace(1e-10, 5e-8, v, device=dev).to(torch.bfloat16).unsqueeze(0)
    # Row 10: Negative Zone 0 (-1e20 spread) with T=1e19 -> z0_hi > 0 cold fallback
    tl[10] = (torch.randn((k_max + 1, v), dtype=torch.float32, device=dev) * 1e19 - 1e20).to(torch.bfloat16)

    draft_ids = tl[:, :k_max].argmax(dim=-1).to(torch.int32)
    draft_ids[2::2] = torch.randint(0, v, (5, k_max), dtype=torch.int32, device=dev)
    temps = torch.tensor(
        [0.0, 0.7, 1e-4, 1e-4, 1e19, 1e20, 1e20, 1e20, 1e20, 1e-8, 1e19],
        dtype=torch.float32,
        device=dev,
    )
    top_k = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=dev)
    top_p = torch.tensor([0.95, 1.0, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.5, 0.95], dtype=torch.float32, device=dev)
    seeds = torch.arange(8000, 8000 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(400, 400 + b, dtype=torch.int64, device=dev)
    u_rand = torch.full((b, k_max), 0.35, dtype=torch.float32, device=dev)

    got_tok, got_acc = dspark_rejection_sample(
        draft_ids,
        target_logits=tl,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method=method,
    )
    ref_tok, ref_acc = dspark_rejection_sample_ref(
        draft_ids,
        target_logits=tl,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
        method=method,
    )
    assert torch.equal(got_acc, ref_acc), f"cold acc mismatch ({method}): {got_acc} vs {ref_acc}"
    assert torch.equal(got_tok, ref_tok), f"cold tok mismatch ({method})"

    # Production vocab V=163840 parity across Zone 2, Zone 4, 50% zero, and s_branch==2u
    v_prod = 163840
    tl_p = torch.empty((4, 2, v_prod), dtype=torch.bfloat16, device=dev)
    tl_p[0] = torch.randn((2, v_prod), dtype=torch.bfloat16, device=dev) * 0.35
    tl_p[1] = torch.randn((2, v_prod), dtype=torch.bfloat16, device=dev) * 3.0
    tl_p[1, :, 0] = 20000.0
    tl_p[1, :, 1:16] = 19998.0
    tl_p[2] = torch.randn((2, v_prod), dtype=torch.bfloat16, device=dev) * 0.35
    tl_p[2, :, ::2] = 0.0
    tl_p[3] = 1e-12
    for i in range(20):
        tl_p[3, :, i] = float(10.0 ** (20 - i))

    d_p = tl_p[:, :1].argmax(dim=-1).to(torch.int32)
    t_p = torch.tensor([0.7, 0.7, 0.7, 1e20], dtype=torch.float32, device=dev)
    p_p = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    s_p = torch.arange(9000, 9004, dtype=torch.int64, device=dev)
    pos_p = torch.arange(500, 504, dtype=torch.int64, device=dev)
    u_p = torch.full((4, 1), 0.4, dtype=torch.float32, device=dev)
    got_tp, got_ap = dspark_rejection_sample(
        d_p, target_logits=tl_p, temperatures=t_p, top_p=p_p, seeds=s_p, pos=pos_p, uniform_rand=u_p, method=method
    )
    ref_tp, ref_ap = dspark_rejection_sample_ref(
        d_p, target_logits=tl_p, temperatures=t_p, top_p=p_p, seeds=s_p, pos=pos_p, uniform_rand=u_p, method=method
    )
    assert torch.equal(got_ap, ref_ap) and torch.equal(got_tp, ref_tp)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_dspark_prime_v_nondivisible_b_and_q1_to_8_parity(dtype: torch.dtype) -> None:
    """Verify exact parity across prime V, non-divisible B, and Q=1..8 (k_max=0..7) for block & strict."""
    torch.manual_seed(6606 if dtype == torch.bfloat16 else 7707)
    dev = torch.device("cuda")

    # Cover Q = 1..8 (k_max = 0..7) paired with non-divisible B and prime V (Single-CTA & Split-V)
    configs = [
        (1, 0, 1009),     # Q=1, B=1, prime V
        (3, 1, 4099),     # Q=2, B=3, prime V
        (5, 2, 16381),    # Q=3, B=5, prime V
        (7, 3, 65537),    # Q=4, B=7, prime V
        (9, 4, 1009),     # Q=5, B=9, prime V
        (11, 5, 4099),    # Q=6, B=11, prime V
        (13, 6, 16381),   # Q=7, B=13, prime V
        (3, 7, 151937),   # Q=8, B=3, Split-V prime V
    ]
    for b, k_max, v in configs:
        tl = torch.randn((b, k_max + 1, v), dtype=dtype, device=dev) * 2.0
        dl = torch.randn((b, k_max, v), dtype=dtype, device=dev) * 2.0 if k_max > 0 else None
        draft_ids = (
            torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
            if k_max > 0
            else torch.empty((b, 0), dtype=torch.int32, device=dev)
        )
        if k_max > 0:
            draft_ids[0] = tl[0, :k_max].argmax(dim=-1).to(torch.int32)
        temps = torch.full((b,), 0.75, dtype=torch.float32, device=dev)
        if b >= 3:
            temps[0] = 0.0
            temps[1] = 1.0
        top_p = torch.full((b,), 0.92, dtype=torch.float32, device=dev)
        top_k = torch.full((b,), min(32, v), dtype=torch.int32, device=dev)
        seeds = torch.arange(10000, 10000 + b, dtype=torch.int64, device=dev)
        pos = torch.arange(50, 50 + b, dtype=torch.int64, device=dev)

        for method in ("block", "strict"):
            got_tok, got_acc = dspark_rejection_sample(
                draft_ids,
                target_logits=tl,
                draft_logits=dl,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                method=method,
            )
            ref_tok, ref_acc = dspark_rejection_sample_ref(
                draft_ids,
                target_logits=tl,
                draft_logits=dl,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                method=method,
            )
            assert torch.equal(got_acc, ref_acc), f"acc mismatch {dtype} B={b} Q={k_max+1} V={v} {method}"
            assert torch.equal(got_tok, ref_tok), f"tok mismatch {dtype} B={b} Q={k_max+1} V={v} {method}"

        # Also verify gumbel_noised_argmax on prime V / non-divisible B (directly exercises block_max_f32!)
        x_g = tl[:, 0, :].contiguous()
        got_g = gumbel_noised_argmax(x_g, temps, seeds, pos)
        ref_g, _ = dspark_rejection_sample_ref(
            torch.empty((b, 0), dtype=torch.int32, device=dev),
            target_logits=x_g.unsqueeze(1),
            temperatures=temps,
            seeds=seeds,
            pos=pos,
            method="strict",
        )
        assert torch.equal(got_g, ref_g[:, 0]), f"gumbel mismatch {dtype} B={b} V={v}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_dspark_extreme_logits_and_block_max_smem_war_stress(dtype: torch.dtype) -> None:
    """Verify NaN / +/-Inf / all-equal extreme logits and repeated back-to-back block_max_f32 calls."""
    dev = torch.device("cuda")
    b, k_max, v = 9, 4, 65537

    tl = torch.full((b, k_max + 1, v), -4.0, dtype=dtype, device=dev)
    # Row 0: all NaN
    tl[0].fill_(float("nan"))
    # Row 1: all -Inf
    tl[1].fill_(float("-inf"))
    # Row 2: all +Inf
    tl[2].fill_(float("inf"))
    # Row 3: all equal finite (1.5)
    tl[3].fill_(1.5)
    # Row 4: all exact -0.0 / +0.0 mix
    tl[4].fill_(0.0)
    tl[4, :, 1::2] = -0.0
    # Row 5: single +Inf amidst NaNs and -Inf
    tl[5].fill_(float("nan"))
    tl[5, :, 0::3] = float("-inf")
    tl[5, :, 43211] = float("inf")
    # Row 6: single finite amidst NaN / -Inf
    tl[6].fill_(float("-inf"))
    tl[6, :, 17] = float("nan")
    tl[6, :, 54321] = -12.5
    # Row 7: alternating -Inf / +Inf / NaN / finite
    tl[7, :, 0::4] = float("nan")
    tl[7, :, 1::4] = float("-inf")
    tl[7, :, 2::4] = 3.0
    tl[7, :, 3::4] = float("inf")
    # Row 8: peaked normal distribution with NaN in first 512 seed slots (stresses block_max_f32!)
    torch.manual_seed(8808)
    tl[8] = torch.randn((k_max + 1, v), dtype=dtype, device=dev) * 2.5
    tl[8, :, :512] = float("nan")
    tl[8, :, 1000] = 12.0

    draft_ids = torch.full((b, k_max), 1000, dtype=torch.int32, device=dev)
    draft_ids[5] = 43211
    draft_ids[6] = 54321
    temps = torch.full((b,), 0.8, dtype=torch.float32, device=dev)
    top_p = torch.full((b,), 0.9, dtype=torch.float32, device=dev)
    seeds = torch.arange(20000, 20000 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(70, 70 + b, dtype=torch.int64, device=dev)
    u_rand = torch.full((b, k_max), 0.4, dtype=torch.float32, device=dev)

    for method in ("block", "strict"):
        got_tok, got_acc = dspark_rejection_sample(
            draft_ids,
            target_logits=tl,
            temperatures=temps,
            top_p=top_p,
            seeds=seeds,
            pos=pos,
            uniform_rand=u_rand,
            method=method,
        )
        ref_tok, ref_acc = dspark_rejection_sample_ref(
            draft_ids,
            target_logits=tl,
            temperatures=temps,
            top_p=top_p,
            seeds=seeds,
            pos=pos,
            uniform_rand=u_rand,
            method=method,
        )
        assert torch.equal(got_acc, ref_acc), f"extreme acc mismatch {dtype} {method}"
        assert torch.equal(got_tok, ref_tok), f"extreme tok mismatch {dtype} {method}"

    # Repeat gumbel_noised_argmax 20x to stress SMEM WAR safety in block_max_f32
    x_g = tl[:, 0, :].contiguous()
    ref_g = gumbel_noised_argmax(x_g, temps, seeds, pos)
    for it in range(20):
        got_g = gumbel_noised_argmax(x_g, temps, seeds, pos)
        assert torch.equal(got_g, ref_g), f"gumbel nondeterminism on iter {it} ({dtype})"


def test_dspark_high_priority_aux_stream_stress() -> None:
    """Concurrent stress on high-priority aux_stream (priority=-1) for gumbel & block rejection."""
    torch.manual_seed(9909)
    dev = torch.device("cuda")
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)

    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    b_mat = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)

    b, k_max, v = 13, 5, 65537
    tl = torch.randn((b, k_max + 1, v), dtype=torch.bfloat16, device=dev) * 2.5
    dl = torch.randn((b, k_max, v), dtype=torch.bfloat16, device=dev) * 2.5
    draft_ids = tl[:, :k_max].argmax(dim=-1).to(torch.int32)
    draft_ids[6:] = torch.randint(0, v, (b - 6, k_max), dtype=torch.int32, device=dev)
    temps = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
    temps[0] = 0.0
    top_p = torch.full((b,), 0.95, dtype=torch.float32, device=dev)
    top_k = torch.full((b,), 64, dtype=torch.int32, device=dev)
    seeds = torch.arange(30000, 30000 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(123, 123 + b, dtype=torch.int64, device=dev)

    ref_tok, ref_acc = dspark_rejection_sample_ref(
        draft_ids,
        target_logits=tl,
        draft_logits=dl,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        method="block",
    )
    x_g = tl[:, 0, :].contiguous()
    ref_g = gumbel_noised_argmax(x_g, temps, seeds, pos)
    torch.cuda.synchronize(dev)

    results = []
    g_results = []
    for _ in range(8):
        _ = a @ b_mat  # concurrent default-stream compute
        with torch.cuda.stream(aux_stream):
            g_results.append(gumbel_noised_argmax(x_g, temps, seeds, pos))
            results.append(
                dspark_rejection_sample(
                    draft_ids,
                    target_logits=tl,
                    draft_logits=dl,
                    temperatures=temps,
                    top_k=top_k,
                    top_p=top_p,
                    seeds=seeds,
                    pos=pos,
                    method="block",
                )
            )
    aux_stream.synchronize()
    torch.cuda.synchronize(dev)

    for it, (gt, ga) in enumerate(results):
        assert torch.equal(ga, ref_acc), f"aux-stream acc mismatch iter={it}"
        assert torch.equal(gt, ref_tok), f"aux-stream tok mismatch iter={it}"
    for it, gg in enumerate(g_results):
        assert torch.equal(gg, ref_g), f"aux-stream gumbel mismatch iter={it}"
