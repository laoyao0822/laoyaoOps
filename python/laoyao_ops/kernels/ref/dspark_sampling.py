"""Pure PyTorch reference implementations for DSpark sampling (`gumbel_noised_argmax`, `dspark_rejection_sample`).

Matches `vllm/v1/worker/gpu/sample/gumbel.py` and `kernels/sm100/basic/dspark_sampling.cu`
at the bit/algorithmic level using overflow-free 32-bit Murmur3 hashing.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

_MASK32 = 0xFFFFFFFF
_DRAFT_NOISE_SALT = 1 << 30
_ACCEPT_DOMAIN = 0x52454A43  # "REJC": disjoint from Gumbel domain 0


def _mul32(a: torch.Tensor, c: int) -> torch.Tensor:
    """Overflow-free 32-bit unsigned modular multiply in signed int64 (intermediate < 2^48)."""
    a32 = a & _MASK32
    c_lo = c & 0xFFFF
    c_hi = (c >> 16) & 0xFFFF
    return ((a32 * c_lo) + (((a32 * c_hi) & 0xFFFF) << 16)) & _MASK32


def _rotl32(val: torch.Tensor, shift: int) -> torch.Tensor:
    v = val & _MASK32
    return ((v << shift) | (v >> (32 - shift))) & _MASK32


def _murmur3_mix(h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    k = _mul32(key, 0xCC9E2D51)
    k = _rotl32(k, 15)
    k = _mul32(k, 0x1B873593)
    h = (h ^ k) & _MASK32
    h = _rotl32(h, 13)
    return (h * 5 + 0xE6546B64) & _MASK32


def _murmur3_fmix32(h: torch.Tensor) -> torch.Tensor:
    h = h & _MASK32
    h = h ^ (h >> 16)
    h = _mul32(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul32(h, 0xC2B2AE35)
    return (h ^ (h >> 16)) & _MASK32


def murmur3_hash32_ref(
    seed: torch.Tensor,
    pos: torch.Tensor,
    offset: torch.Tensor,
    domain: int = 0,
) -> torch.Tensor:
    """Exact 32-bit Murmur3 hash matching `vllm/v1/worker/gpu/sample/gumbel.py` (returns int64 in [0, 2^32-1])."""
    seed_i64 = seed.to(torch.int64)
    pos_i64 = pos.to(torch.int64)
    off_i64 = offset.to(torch.int64) & _MASK32

    h = torch.full_like(seed_i64, domain & _MASK32, dtype=torch.int64)
    h = _murmur3_mix(h, seed_i64 & _MASK32)
    h = _murmur3_mix(h, (seed_i64 >> 32) & _MASK32)
    h = _murmur3_mix(h, pos_i64 & _MASK32)
    h = _murmur3_mix(h, off_i64)
    return _murmur3_fmix32(h ^ 16)


def murmur3_uniform32_ref(
    seed: torch.Tensor,
    pos: torch.Tensor,
    offset: torch.Tensor,
    domain: int = 0,
) -> torch.Tensor:
    """Exact 32-bit Murmur3 -> FP32 uniform in (0, 1] matching `murmur3_uniform32`."""
    r = murmur3_hash32_ref(seed, pos, offset, domain=domain)
    hi16 = ((r >> 16) & 0xFFFF).to(torch.float32)
    lo16 = (r & 0xFFFF).to(torch.float32)
    return hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10


def _log1p_neg_stable_ref(value: torch.Tensor) -> torch.Tensor:
    """Exact degree-8 Horner series on [0, 0.25) + clamped log(1 - value) from `gumbel.py`."""
    p = torch.full_like(value, 1.0 / 8.0)
    p = (1.0 / 7.0) + value * p
    p = (1.0 / 6.0) + value * p
    p = (1.0 / 5.0) + value * p
    p = (1.0 / 4.0) + value * p
    p = (1.0 / 3.0) + value * p
    p = (1.0 / 2.0) + value * p
    p = 1.0 + value * p
    series = -value * p
    direct = torch.log(torch.clamp(1.0 - value, min=5.960464477539063e-08))
    return torch.where(value < 0.25, series, direct)


def gumbel_noise_ref(
    seed: torch.Tensor,
    pos: torch.Tensor,
    offset: torch.Tensor,
    domain: int = 0,
) -> torch.Tensor:
    """Exact `-log(-_log1p_neg_stable(murmur3_uniform32(...)))` matching `gumbel.py`."""
    u = murmur3_uniform32_ref(seed, pos, offset, domain=domain)
    return -torch.log(-_log1p_neg_stable_ref(u))


def _nan_safe_argmax_1d(scores: torch.Tensor) -> int:
    clean = torch.where(torch.isnan(scores), torch.tensor(float("-inf"), device=scores.device), scores)
    clean = clean + 0.0
    return int(torch.argmax(clean).item())


def _logsumexp_nan_safe(logits_1d: torch.Tensor) -> float:
    clean = torch.where(
        torch.isnan(logits_1d), torch.tensor(float("-inf"), device=logits_1d.device), logits_1d
    )
    m = float(clean.max().item())
    if not (m > float("-inf")):
        return float("-inf")
    if math.isinf(m):
        return m
    s = float(torch.exp(clean - m).sum().item())
    return m + math.log(s) if s > 0.0 else float("-inf")


def _safe_log_prob_scalar(val: float, lse: float) -> float:
    if not (lse > float("-inf")) or not (val > float("-inf")):
        return float("-inf")
    if math.isinf(lse):
        return 0.0 if math.isinf(val) else float("-inf")
    return val - lse


def _safe_log_prob_vec(vals: torch.Tensor, lse: float) -> torch.Tensor:
    neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=vals.device)
    if not (lse > float("-inf")):
        return torch.full_like(vals, float("-inf"))
    if math.isinf(lse):
        return torch.where(torch.isposinf(vals), torch.zeros_like(vals), neg_inf)
    return torch.where(vals > float("-inf"), vals - lse, neg_inf)


def gumbel_noised_argmax_ref(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    *,
    apply_temperature: bool = True,
    is_drafting: bool = False,
) -> torch.Tensor:
    """Pure PyTorch reference for `gumbel_noised_argmax` returning `[B]` int32."""
    b, v = logits.shape
    dev = logits.device
    if b == 0:
        return torch.empty((0,), dtype=torch.int32, device=dev)

    x = logits.float()
    neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=dev)
    x = torch.where(torch.isnan(x), neg_inf, x)

    temp = temperatures.float()
    is_greedy = ~(temp > 0.0)
    pos_eff = pos.to(torch.int64) + (_DRAFT_NOISE_SALT if is_drafting else 0)
    offsets = torch.arange(v, dtype=torch.int64, device=dev).unsqueeze(0)  # [1, V]

    noise = gumbel_noise_ref(
        seeds.to(torch.int64).unsqueeze(1),
        pos_eff.unsqueeze(1),
        offsets,
        domain=0,
    )

    if apply_temperature:
        safe_temp = torch.where(is_greedy, torch.ones_like(temp), temp).unsqueeze(1)
        scaled = torch.where(safe_temp == 1.0, x, x / safe_temp)
        scaled = torch.where(torch.isnan(scaled), neg_inf, scaled)
    else:
        scaled = x

    stochastic = scaled + noise
    scores = torch.where(is_greedy.unsqueeze(1), x, stochastic)
    scores = torch.where(torch.isnan(scores), neg_inf, scores) + 0.0
    return torch.argmax(scores, dim=-1).to(torch.int32)


def dspark_rejection_sample_ref(
    draft_token_ids: torch.Tensor,
    *,
    num_draft_tokens: Optional[torch.Tensor] = None,
    target_token_ids: Optional[torch.Tensor] = None,
    bonus_token_ids: Optional[torch.Tensor] = None,
    target_logits: Optional[torch.Tensor] = None,
    draft_logits: Optional[torch.Tensor] = None,
    target_probs: Optional[torch.Tensor] = None,
    draft_probs: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
    pos: Optional[torch.Tensor] = None,
    uniform_rand: Optional[torch.Tensor] = None,
    apply_temperature: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch ground-truth reference for `dspark_rejection_sample` (greedy, logits, probs)."""
    b, k_max = draft_token_ids.shape
    dev = draft_token_ids.device
    out_tok = torch.full((b, k_max + 1), -1, dtype=torch.int32, device=dev)
    out_acc = torch.zeros((b,), dtype=torch.int32, device=dev)
    if b == 0:
        return out_tok, out_acc

    # Mode 1: Greedy token-ID mode
    if target_token_ids is not None:
        for bi in range(b):
            kb = k_max if num_draft_tokens is None else int(num_draft_tokens[bi].item())
            kb = max(0, min(kb, k_max))
            accepted = 0
            rejected = False
            for k in range(kb):
                d = int(draft_token_ids[bi, k].item())
                t = int(target_token_ids[bi, k].item())
                if d >= 0 and d == t:
                    out_tok[bi, k] = d
                    accepted = k + 1
                else:
                    out_tok[bi, k] = t
                    rejected = True
                    break
            if not rejected:
                bonus = (
                    int(bonus_token_ids[bi].item())
                    if bonus_token_ids is not None
                    else int(target_token_ids[bi, kb].item())
                )
                out_tok[bi, accepted] = bonus
            out_acc[bi] = accepted
        return out_tok, out_acc

    # Mode 2: Logits mode
    if target_logits is not None:
        v = target_logits.shape[2]
        offsets = torch.arange(v, dtype=torch.int64, device=dev)
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=dev)

        for bi in range(b):
            kb = k_max if num_draft_tokens is None else int(num_draft_tokens[bi].item())
            kb = max(0, min(kb, k_max))
            temp = 0.0 if temperatures is None else float(temperatures[bi].item())
            is_greedy = not (temp > 0.0)
            do_div = (not is_greedy) and apply_temperature and (temp != 1.0)
            seed_val = 0 if seeds is None else int(seeds[bi].item())
            pos0 = 0 if pos is None else int(pos[bi].item())

            accepted = 0
            rej_t_lse = float("-inf")
            rej_d_lse = float("-inf")
            rejected_greedy_tok = 0

            for k in range(kb):
                d = int(draft_token_ids[bi, k].item())
                t_row = target_logits[bi, k].float()
                t_row = torch.where(torch.isnan(t_row), neg_inf, t_row)
                if is_greedy:
                    t_arg = _nan_safe_argmax_1d(t_row)
                    if d >= 0 and d == t_arg:
                        out_tok[bi, k] = d
                        accepted = k + 1
                    else:
                        rejected_greedy_tok = t_arg
                        break
                else:
                    if d < 0 or d >= v:
                        break
                    if do_div:
                        t_row = torch.where(torch.isnan(t_row / temp), neg_inf, t_row / temp)
                    t_lse = _logsumexp_nan_safe(t_row)
                    log_p = _safe_log_prob_scalar(float(t_row[d].item()), t_lse)

                    if draft_logits is not None:
                        d_row = draft_logits[bi, k].float()
                        d_row = torch.where(torch.isnan(d_row), neg_inf, d_row)
                        if do_div:
                            d_row = torch.where(torch.isnan(d_row / temp), neg_inf, d_row / temp)
                        d_lse = _logsumexp_nan_safe(d_row)
                        log_q = _safe_log_prob_scalar(float(d_row[d].item()), d_lse)
                    else:
                        d_lse = 0.0
                        log_q = 0.0

                    if uniform_rand is not None:
                        u_acc = float(uniform_rand[bi, k].item())
                    else:
                        u_acc = float(
                            murmur3_uniform32_ref(
                                torch.tensor(seed_val, dtype=torch.int64, device=dev),
                                torch.tensor(pos0 + k, dtype=torch.int64, device=dev),
                                torch.tensor(0, dtype=torch.int64, device=dev),
                                domain=_ACCEPT_DOMAIN,
                            ).item()
                        )
                    acc_k = (log_p > float("-inf")) if u_acc <= 0.0 else (log_p > math.log(u_acc) + log_q)
                    if acc_k:
                        out_tok[bi, k] = d
                        accepted = k + 1
                    else:
                        rej_t_lse = t_lse
                        rej_d_lse = d_lse
                        break

            out_acc[bi] = accepted
            is_bonus = accepted == kb
            if is_bonus and bonus_token_ids is not None:
                out_tok[bi, accepted] = int(bonus_token_ids[bi].item())
            elif is_greedy and not is_bonus:
                out_tok[bi, accepted] = rejected_greedy_tok
            else:
                t_row = target_logits[bi, accepted].float()
                t_row = torch.where(torch.isnan(t_row), neg_inf, t_row)
                if is_greedy:
                    out_tok[bi, accepted] = _nan_safe_argmax_1d(t_row)
                else:
                    if do_div:
                        t_row = torch.where(torch.isnan(t_row / temp), neg_inf, t_row / temp)
                    rej_d = -1 if is_bonus else int(draft_token_ids[bi, accepted].item())
                    if (not is_bonus) and (0 <= rej_d < v):
                        if draft_logits is not None:
                            d_row = draft_logits[bi, accepted].float()
                            d_row = torch.where(torch.isnan(d_row), neg_inf, d_row)
                            if do_div:
                                d_row = torch.where(torch.isnan(d_row / temp), neg_inf, d_row / temp)
                            log_p = _safe_log_prob_vec(t_row, rej_t_lse)
                            log_q = _safe_log_prob_vec(d_row, rej_d_lse)
                            ratio = torch.exp(torch.clamp(log_q - log_p, max=0.0))
                            both_valid = (log_p > float("-inf")) & (log_q > float("-inf"))
                            pos_diff = both_valid & (log_p > log_q) & (ratio < 1.0)
                            only_p = (log_p > float("-inf")) & ~(log_q > float("-inf"))
                            res_logits = torch.where(
                                pos_diff,
                                log_p + torch.log1p(-ratio),
                                torch.where(only_p, log_p, neg_inf),
                            )
                        else:
                            res_logits = t_row.clone()
                            res_logits[rej_d] = float("-inf")
                    else:
                        res_logits = t_row
                    noise = gumbel_noise_ref(
                        torch.full((v,), seed_val, dtype=torch.int64, device=dev),
                        torch.full((v,), pos0 + accepted, dtype=torch.int64, device=dev),
                        offsets,
                        domain=0,
                    )
                    out_tok[bi, accepted] = _nan_safe_argmax_1d(res_logits + noise)
        return out_tok, out_acc

    # Mode 3: Probability mode
    assert target_probs is not None and seeds is not None and pos is not None
    v = target_probs.shape[2]
    offsets = torch.arange(v, dtype=torch.int64, device=dev)
    neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=dev)

    for bi in range(b):
        kb = k_max if num_draft_tokens is None else int(num_draft_tokens[bi].item())
        kb = max(0, min(kb, k_max))
        seed_val = int(seeds[bi].item())
        pos0 = int(pos[bi].item())

        accepted = 0
        for k in range(kb):
            d = int(draft_token_ids[bi, k].item())
            if d < 0 or d >= v:
                break
            pv = float(target_probs[bi, k, d].float().item())
            pv = 0.0 if (math.isnan(pv) or pv < 0.0) else pv
            if draft_probs is not None:
                qv = float(draft_probs[bi, k, d].float().item())
                qv = 0.0 if (math.isnan(qv) or qv < 0.0) else qv
            else:
                qv = 1.0
            if uniform_rand is not None:
                u_acc = float(uniform_rand[bi, k].item())
            else:
                u_acc = float(
                    murmur3_uniform32_ref(
                        torch.tensor(seed_val, dtype=torch.int64, device=dev),
                        torch.tensor(pos0 + k, dtype=torch.int64, device=dev),
                        torch.tensor(0, dtype=torch.int64, device=dev),
                        domain=_ACCEPT_DOMAIN,
                    ).item()
                )
            acc_k = (pv > 0.0) if u_acc <= 0.0 else (pv > u_acc * qv)
            if acc_k:
                out_tok[bi, k] = d
                accepted = k + 1
            else:
                break

        out_acc[bi] = accepted
        is_bonus = accepted == kb
        if is_bonus and bonus_token_ids is not None:
            out_tok[bi, accepted] = int(bonus_token_ids[bi].item())
        else:
            p_row = target_probs[bi, accepted].float()
            p_row = torch.where(torch.isnan(p_row) | (p_row < 0.0), torch.zeros_like(p_row), p_row)
            rej_d = -1 if is_bonus else int(draft_token_ids[bi, accepted].item())
            if (not is_bonus) and (0 <= rej_d < v):
                if draft_probs is not None:
                    q_row = draft_probs[bi, accepted].float()
                    q_row = torch.where(
                        torch.isnan(q_row) | (q_row < 0.0), torch.zeros_like(q_row), q_row
                    )
                    r_row = torch.clamp(p_row - q_row, min=0.0)
                else:
                    r_row = p_row.clone()
                    r_row[rej_d] = 0.0
            else:
                r_row = p_row
            res_logits = torch.where(r_row > 0.0, torch.log(torch.clamp(r_row, min=1e-38)), neg_inf)
            noise = gumbel_noise_ref(
                torch.full((v,), seed_val, dtype=torch.int64, device=dev),
                torch.full((v,), pos0 + accepted, dtype=torch.int64, device=dev),
                offsets,
                domain=0,
            )
            out_tok[bi, accepted] = _nan_safe_argmax_1d(res_logits + noise)

    return out_tok, out_acc


__all__ = [
    "murmur3_hash32_ref",
    "murmur3_uniform32_ref",
    "gumbel_noise_ref",
    "gumbel_noised_argmax_ref",
    "dspark_rejection_sample_ref",
]
