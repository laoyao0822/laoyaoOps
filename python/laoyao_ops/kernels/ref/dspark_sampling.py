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


def top_k_top_p_mask_logits_ref(
    logits: torch.Tensor,
    *,
    top_k: Optional[torch.Tensor] = None,
    top_p: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure PyTorch ground-truth reference for `top_k_top_p_mask_logits`.

    Supports 2D `[N, V]` and 3D `[B, S, V]` BF16/FP32 tensors, optional `[B]` `top_k`/`top_p`/
    `temperatures` broadcast across `S`, and optional in-place or out-of-place `out`.
    """
    dev = logits.device
    orig_ndim = logits.ndim
    if orig_ndim == 2:
        b, v = logits.shape
        s = 1
        x3 = logits.unsqueeze(1)
    elif orig_ndim == 3:
        b, s, v = logits.shape
        x3 = logits
    else:
        raise ValueError(f"top_k_top_p_mask_logits_ref expects 2D or 3D logits, got {logits.ndim}D")

    res3 = torch.empty((b, s, v), dtype=logits.dtype, device=dev)
    neg_inf_out = torch.tensor(float("-inf"), dtype=logits.dtype, device=dev)
    neg_inf_f32 = torch.tensor(float("-inf"), dtype=torch.float32, device=dev)

    for bi in range(b):
        if temperatures is not None:
            temp = float(temperatures[bi].item())
            is_greedy = not (temp > 0.0)
            do_scale = (not is_greedy) and (temp != 1.0)
            inv_temp = (1.0 / temp) if do_scale else 1.0
            use_inv = (not do_scale) or (
                math.isfinite(inv_temp) and inv_temp > 0.0 and 1e-30 < temp < 1e30
            )
        else:
            temp = 1.0
            is_greedy = False
            do_scale = False
            inv_temp = 1.0
            use_inv = True

        k_val = 0 if top_k is None else int(top_k[bi].item())
        k_active = (not is_greedy) and (top_k is not None) and (0 < k_val < v)
        p_val = 1.0 if top_p is None else float(top_p[bi].item())
        p_active = (not is_greedy) and (top_p is not None) and (not math.isnan(p_val)) and (p_val < 1.0)

        for si in range(s):
            row_orig = x3[bi, si]
            sanitized = torch.where(torch.isnan(row_orig), neg_inf_out, row_orig)
            if not k_active and not p_active:
                res3[bi, si] = sanitized
                continue

            x_f32 = torch.where(torch.isnan(row_orig.float()), neg_inf_f32, row_orig.float()) + 0.0
            finite_mask = x_f32 > float("-inf")
            num_finite = int(finite_mask.sum().item())
            if num_finite == 0:
                res3[bi, si] = neg_inf_out
                continue

            if k_active and num_finite > k_val:
                vals_desc = torch.sort(x_f32[finite_mask], descending=True).values
                t_k = float(vals_desc[k_val - 1].item())
                survive = x_f32 >= t_k
            else:
                survive = finite_mask

            if p_active:
                surv_vals = x_f32[survive]
                max_v = float(surv_vals.max().item())
                if p_val <= 0.0:
                    survive = survive & (x_f32 >= max_v)
                else:
                    if do_scale:
                        scaled = (surv_vals * inv_temp) if use_inv else (surv_vals / temp)
                        scaled = torch.where(torch.isnan(scaled), neg_inf_f32, scaled)
                    else:
                        scaled = surv_vals
                    max_sc = float(scaled.max().item())
                    if not (max_sc > float("-inf")):
                        survive = survive & (x_f32 >= max_v)
                    else:
                        if math.isinf(max_sc) and max_sc > 0.0:
                            weights = torch.isposinf(scaled).double()
                        else:
                            diff = scaled - max_sc
                            weights = torch.where(
                                diff > -104.0,
                                torch.exp(diff).double(),
                                torch.zeros_like(diff, dtype=torch.float64),
                            )
                        z_sum = float(weights.sum().item())
                        if not (z_sum > 0.0):
                            survive = survive & (x_f32 >= max_v)
                        else:
                            uniq_vals, inv_idx = torch.unique(surv_vals, sorted=True, return_inverse=True)
                            uniq_desc = uniq_vals.flip(0)
                            inv_desc = (uniq_vals.numel() - 1) - inv_idx
                            group_mass = torch.zeros(uniq_vals.numel(), dtype=torch.float64, device=dev)
                            group_mass.scatter_add_(0, inv_desc, weights)
                            cum_mass = torch.cumsum(group_mass, dim=0)
                            target_mass = float(p_val) * z_sum
                            hits = torch.nonzero((group_mass > 0.0) & (cum_mass >= target_mass), as_tuple=False)
                            if hits.numel() > 0:
                                idx_p = int(hits[0].item())
                            else:
                                nz = torch.nonzero(group_mass > 0.0, as_tuple=False)
                                idx_p = int(nz[-1].item()) if nz.numel() > 0 else 0
                            t_p = float(uniq_desc[idx_p].item())
                            survive = survive & (x_f32 >= t_p)

            res3[bi, si] = torch.where(survive, sanitized, neg_inf_out)

    result = res3.squeeze(1) if orig_ndim == 2 else res3
    if out is not None:
        out.copy_(result)
        return out
    return result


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
    top_k: Optional[torch.Tensor] = None,
    top_p: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
    pos: Optional[torch.Tensor] = None,
    uniform_rand: Optional[torch.Tensor] = None,
    apply_temperature: bool = True,
    method: str = "strict",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch ground-truth reference for `dspark_rejection_sample` (greedy, logits, probs)."""
    if not isinstance(method, str) or method not in ("strict", "block"):
        raise ValueError(f"dspark_rejection_sample_ref: method must be 'strict' or 'block', got {method!r}")
    b, k_max = draft_token_ids.shape
    dev = draft_token_ids.device
    out_tok = torch.full((b, k_max + 1), -1, dtype=torch.int32, device=dev)
    out_acc = torch.zeros((b,), dtype=torch.int32, device=dev)
    if b == 0:
        return out_tok, out_acc

    # Mode 1: Greedy token-ID mode
    if target_token_ids is not None:
        if method != "strict":
            raise ValueError(f"dspark_rejection_sample_ref: method={method!r} is only supported with target_logits")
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

    def _accept_u(bi: int, step: int, seed_val: int, pos0: int) -> float:
        if uniform_rand is not None:
            return float(uniform_rand[bi, step].item())
        return float(
            murmur3_uniform32_ref(
                torch.tensor(seed_val, dtype=torch.int64, device=dev),
                torch.tensor(pos0 + step, dtype=torch.int64, device=dev),
                torch.tensor(0, dtype=torch.int64, device=dev),
                domain=_ACCEPT_DOMAIN,
            ).item()
        )

    # Mode 2: Logits mode
    if target_logits is not None:
        if top_k is not None or top_p is not None:
            target_logits = top_k_top_p_mask_logits_ref(
                target_logits,
                top_k=top_k,
                top_p=top_p,
                temperatures=temperatures if (temperatures is not None and apply_temperature) else None,
            )
        v = target_logits.shape[2]
        offsets = torch.arange(v, dtype=torch.int64, device=dev)
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=dev)

        def _prep_logits_row(row_1d: torch.Tensor, do_div: bool, temp: float) -> torch.Tensor:
            r = torch.where(torch.isnan(row_1d.float()), neg_inf, row_1d.float())
            if do_div:
                r = torch.where(torch.isnan(r / temp), neg_inf, r / temp)
            return r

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
            rej_log_p_tau = 0.0
            rejected_greedy_tok = 0

            if method == "block" and not is_greedy:
                # Joint-prefix block verification (Sun et al., 2024, arXiv:2403.10444)
                t_rows: list[torch.Tensor] = []
                d_rows: list[Optional[torch.Tensor]] = []
                t_lses: list[float] = []
                d_lses: list[float] = []
                cum_log_p: list[float] = []
                valid_k = 0
                for k in range(kb):
                    d = int(draft_token_ids[bi, k].item())
                    if d < 0 or d >= v:
                        break
                    valid_k = k + 1
                    t_row = _prep_logits_row(target_logits[bi, k], do_div, temp)
                    t_lse = _logsumexp_nan_safe(t_row)
                    t_lp = _safe_log_prob_scalar(float(t_row[d].item()), t_lse)

                    if draft_logits is not None:
                        d_row = _prep_logits_row(draft_logits[bi, k], do_div, temp)
                        d_lse = _logsumexp_nan_safe(d_row)
                        d_lp = _safe_log_prob_scalar(float(d_row[d].item()), d_lse)
                    else:
                        d_row, d_lse, d_lp = None, 0.0, 0.0

                    prev_lp = cum_log_p[-1] if cum_log_p else 0.0
                    if not (prev_lp > float("-inf")) or not (t_lp > float("-inf")):
                        cur_lp = float("-inf")
                    elif not (d_lp > float("-inf")):
                        cur_lp = 0.0
                    else:
                        cur_lp = min(prev_lp + (t_lp - d_lp), 0.0)
                    t_rows.append(t_row)
                    d_rows.append(d_row)
                    t_lses.append(t_lse)
                    d_lses.append(d_lse)
                    cum_log_p.append(cur_lp)

                for i in range(valid_k):
                    p_next = math.exp(cum_log_p[i]) if cum_log_p[i] > float("-inf") else 0.0
                    if i + 1 < valid_k:
                        if draft_logits is not None:
                            if p_next > 0.0 and t_lses[i + 1] > float("-inf"):
                                mb = torch.exp(_safe_log_prob_vec(t_rows[i + 1], t_lses[i + 1]))
                                d_row_next = d_rows[i + 1]
                                assert d_row_next is not None
                                ms = torch.exp(_safe_log_prob_vec(d_row_next, d_lses[i + 1]))
                                res_mass = float(torch.clamp(p_next * mb - ms, min=0.0).sum().item())
                            else:
                                res_mass = 0.0
                        else:
                            if p_next > 0.0 and t_lses[i + 1] > float("-inf"):
                                d_next = int(draft_token_ids[bi, i + 1].item())
                                t_lp_next = _safe_log_prob_scalar(
                                    float(t_rows[i + 1][d_next].item()), t_lses[i + 1]
                                )
                                m_b_next = math.exp(t_lp_next) if t_lp_next > float("-inf") else 0.0
                                res_mass = p_next * max(1.0 - m_b_next, 0.0)
                            else:
                                res_mass = 0.0
                        denom = res_mass + (1.0 - p_next)
                        h = (res_mass / denom) if denom > 0.0 else 1.0
                    else:
                        h = p_next

                    if h > 0.0 and _accept_u(bi, i, seed_val, pos0) <= h:
                        accepted = i + 1

                for k in range(accepted):
                    out_tok[bi, k] = int(draft_token_ids[bi, k].item())
                if accepted < valid_k:
                    rej_t_lse = t_lses[accepted]
                    rej_d_lse = d_lses[accepted]
                    rej_log_p_tau = cum_log_p[accepted - 1] if accepted > 0 else 0.0
            else:
                for k in range(kb):
                    d = int(draft_token_ids[bi, k].item())
                    if is_greedy:
                        t_row = _prep_logits_row(target_logits[bi, k], False, temp)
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
                        t_row = _prep_logits_row(target_logits[bi, k], do_div, temp)
                        t_lse = _logsumexp_nan_safe(t_row)
                        log_p = _safe_log_prob_scalar(float(t_row[d].item()), t_lse)

                        if draft_logits is not None:
                            d_row = _prep_logits_row(draft_logits[bi, k], do_div, temp)
                            d_lse = _logsumexp_nan_safe(d_row)
                            log_q = _safe_log_prob_scalar(float(d_row[d].item()), d_lse)
                        else:
                            d_lse, log_q = 0.0, 0.0

                        u_acc = _accept_u(bi, k, seed_val, pos0)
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
                t_row = _prep_logits_row(target_logits[bi, accepted], (not is_greedy) and do_div, temp)
                if is_greedy:
                    out_tok[bi, accepted] = _nan_safe_argmax_1d(t_row)
                else:
                    rej_d = -1 if is_bonus else int(draft_token_ids[bi, accepted].item())
                    if (not is_bonus) and (0 <= rej_d < v):
                        if draft_logits is not None:
                            d_row = _prep_logits_row(draft_logits[bi, accepted], do_div, temp)
                            log_p = _safe_log_prob_vec(t_row, rej_t_lse)
                            if method == "block":
                                if rej_log_p_tau > float("-inf"):
                                    log_p = torch.where(
                                        log_p > float("-inf"), log_p + rej_log_p_tau, neg_inf
                                    )
                                else:
                                    log_p = torch.full_like(log_p, float("-inf"))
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
                    if bool((res_logits > float("-inf")).any().item()):
                        out_tok[bi, accepted] = _nan_safe_argmax_1d(res_logits + noise)
                    else:
                        out_tok[bi, accepted] = _nan_safe_argmax_1d(t_row + noise)
        return out_tok, out_acc

    # Mode 3: Probability mode
    assert target_probs is not None and seeds is not None and pos is not None
    if method != "strict":
        raise ValueError(f"dspark_rejection_sample_ref: method={method!r} is only supported with target_logits")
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
            u_acc = _accept_u(bi, k, seed_val, pos0)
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
    "top_k_top_p_mask_logits_ref",
    "dspark_rejection_sample_ref",
]
