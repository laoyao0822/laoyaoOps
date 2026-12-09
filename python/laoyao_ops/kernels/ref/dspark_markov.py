"""Pure PyTorch mathematical reference for fused DSpark Markov sampling (`dspark_markov_sample_step`).

Computes exact BF16-rounded Markov step logits + Murmur3 32-bit Gumbel-noised (or greedy)
argmax matching `kernels/sm100/basic/dspark_markov.cu` and `kernels/ref/dspark_sampling.py`.
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops.kernels.ref.dspark_sampling import gumbel_noised_argmax_ref


def dspark_markov_sample_step_ref(
    prev_token_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    base_logits: torch.Tensor,
    *,
    temperatures: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
    pos: Optional[torch.Tensor] = None,
    apply_temperature: bool = True,
    is_drafting: bool = False,
    out_token_ids: Optional[torch.Tensor] = None,
    out_draft_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure PyTorch reference for `dspark_markov_sample_step` returning `[B]` int32.

    Math per batch row `b` and vocab column `v`:
      1. `idx = clamp(prev_token_ids[b], 0, V_in - 1)`
      2. `emb[b, :] = markov_w1[idx, :]`
      3. `dot[b, v] = sum_r float(emb[b, r]) * float(markov_w2[v, r])` (FP32)
      4. `logit_bf16[b, v] = bf16(float(base_logits[b, v]) + dot[b, v])`
      5. If `out_draft_logits is not None`: `out_draft_logits.copy_(logit_bf16)`
      6. Murmur3 32-bit Gumbel-noised argmax (or greedy when `temperatures is None` or
         `temperatures[b] <= 0` or NaN) over `float(logit_bf16)`, NaN -> `-inf`, lowest-index tie break.
    """
    b, v = base_logits.shape
    v_in = markov_w1.shape[0]
    dev = base_logits.device

    if b == 0:
        if out_token_ids is not None:
            return out_token_ids
        return torch.empty((0,), dtype=torch.int32, device=dev)

    clamped_ids = prev_token_ids.to(torch.int64).clamp(0, v_in - 1)
    emb = markov_w1[clamped_ids]  # [B, R] BF16
    dot = torch.matmul(emb.float(), markov_w2.float().t())  # [B, V] FP32
    draft_logits = (base_logits.float() + dot).to(torch.bfloat16)

    if out_draft_logits is not None:
        out_draft_logits.copy_(draft_logits)

    if temperatures is None:
        x = draft_logits.float()
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=dev)
        x = torch.where(torch.isnan(x), neg_inf, x) + 0.0
        sampled = torch.argmax(x, dim=-1).to(torch.int32)
    else:
        assert seeds is not None and pos is not None
        sampled = gumbel_noised_argmax_ref(
            draft_logits,
            temperatures,
            seeds,
            pos,
            apply_temperature=apply_temperature,
            is_drafting=is_drafting,
        )

    if out_token_ids is not None:
        out_token_ids.copy_(sampled)
        return out_token_ids
    return sampled


__all__ = ["dspark_markov_sample_step_ref"]
