"""Pure PyTorch mathematical reference implementations for Kimi-K3 specialized operators."""

from __future__ import annotations

from typing import Optional

import torch


def attn_residual_ref(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w: torch.Tensor,
    nvb: int,
    eps: float = 1e-5,
    write_prefix: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference Kimi-K3 Attention Residual (AttnRes) in FP32 with BF16 I/O.

    Computes for each token t in 0..T-1 and source j in 0..nvb:
      row_j = bank[t, j, :] if j < nvb else prefix[t, :]
      score_j = dot(row_j_f32, cw_f32) * rsqrt(mean(row_j_f32^2) + eps)
      p = softmax(scores, dim=-1)
      mixed = sum_j p_j * row_j_f32
      out = bf16(mixed * rsqrt(mean(mixed^2) + eps)) * out_norm_w

    If write_prefix is True, also snapshots prefix into bank[:, nvb, :] in-place.
    """
    if prefix.ndim != 2:
        raise ValueError(f"prefix must be 2D [T, H], got {tuple(prefix.shape)}")
    t, h = prefix.shape
    if bank.ndim != 3 or bank.shape[0] != t or bank.shape[2] != h:
        raise ValueError(f"bank must be [T, NB, H] matching prefix {tuple(prefix.shape)}, got {tuple(bank.shape)}")
    nb_total = bank.shape[1]
    if not (1 <= nvb <= nb_total):
        raise ValueError(f"nvb must be in [1, {nb_total}], got {nvb}")
    if write_prefix and nvb >= nb_total:
        raise ValueError(f"write_prefix=True requires nvb < NB_total ({nb_total}), got nvb={nvb}")
    if cw.shape != (h,) or out_norm_w.shape != (h,):
        raise ValueError(f"cw and out_norm_w must have shape ({h},), got {tuple(cw.shape)} and {tuple(out_norm_w.shape)}")

    if out is None:
        out_buf = torch.empty_like(prefix)
    else:
        if out.shape != prefix.shape or out.dtype != prefix.dtype or out.device != prefix.device:
            raise ValueError("out must match prefix in shape, dtype, and device")
        out_buf = out

    if t == 0:
        return out_buf

    if write_prefix:
        bank[:, nvb, :].copy_(prefix)

    # Stack [T, nvb + 1, H] in FP32
    rows = torch.cat([bank[:, :nvb, :], prefix.unsqueeze(1)], dim=1).float()
    cw_f32 = cw.float()

    row_inv_rms = torch.rsqrt(rows.pow(2).mean(dim=-1) + eps)
    scores = (rows * cw_f32).sum(dim=-1) * row_inv_rms
    probs = torch.softmax(scores, dim=-1)
    mixed = (probs.unsqueeze(-1) * rows).sum(dim=1)

    out_inv_rms = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
    res = (mixed * out_inv_rms).to(prefix.dtype) * out_norm_w
    out_buf.copy_(res)
    return out_buf
