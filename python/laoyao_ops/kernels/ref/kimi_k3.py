"""Pure PyTorch mathematical reference implementations for Kimi-K3 specialized operators."""

from __future__ import annotations

from typing import Optional

import torch


def attn_residual_ref(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w: Optional[torch.Tensor],
    nvb: int,
    eps: float = 1e-5,
    write_prefix: bool = False,
    out: Optional[torch.Tensor] = None,
    *,
    delta: Optional[torch.Tensor] = None,
    out_norm_eps: Optional[float] = None,
    block_write_idx: Optional[int] = None,
    aux_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference Kimi-K3 Attention Residual (AttnRes) in FP32 with BF16 I/O.

    Semantics:
      1. If `delta` is provided, updates `prefix` in-place:
         `prefix = (prefix.float() + delta.float()).to(prefix.dtype)`.
      2. If `eff_block_write_idx >= 0`, snapshots updated `prefix` to `bank[:, eff_block_write_idx, :]`.
      3. If `aux_out` is provided, snapshots updated `prefix` to `aux_out`.
      4. Computes AttnRes mixture:
         - If `nvb == 0`: `mixed = prefix.float()`.
         - Else for source `j in 0..nvb` (`bank[:, j, :]` if `j < nvb` else `prefix`):
           `score_j = dot(row_j_f32, cw_f32) * rsqrt(mean(row_j_f32^2) + eps)`
           `p = softmax(scores, dim=-1)`
           `mixed = sum_j p_j * row_j_f32`
      5. If `out_norm_w` is provided:
           `out = (mixed * rsqrt(mean(mixed^2) + eff_out_norm_eps)).to(prefix.dtype) * out_norm_w`
         Else:
           `out = mixed.to(prefix.dtype)`
    """
    eff_out_norm_eps = eps if out_norm_eps is None else out_norm_eps
    if prefix.ndim != 2:
        raise ValueError(f"prefix must be 2D [T, H], got {tuple(prefix.shape)}")
    t, h = prefix.shape
    if bank.ndim != 3 or bank.shape[0] != t or bank.shape[2] != h:
        raise ValueError(
            f"bank must be [T, NB, H] matching prefix {tuple(prefix.shape)}, got {tuple(bank.shape)}"
        )
    nb_total = bank.shape[1]
    if not (0 <= nvb <= nb_total):
        raise ValueError(f"nvb must be in [0, {nb_total}], got {nvb}")

    eff_block_write_idx = (
        (nvb if write_prefix else -1) if block_write_idx is None else int(block_write_idx)
    )
    if eff_block_write_idx < -1 or eff_block_write_idx >= nb_total:
        raise ValueError(
            f"block_write_idx must be -1 or in [0, NB_total={nb_total}), got {eff_block_write_idx}"
        )
    if cw.shape != (h,):
        raise ValueError(f"cw must have shape ({h},), got {tuple(cw.shape)}")
    if out_norm_w is not None and out_norm_w.shape != (h,):
        raise ValueError(f"out_norm_w must have shape ({h},), got {tuple(out_norm_w.shape)}")
    if delta is not None and delta.shape != prefix.shape:
        raise ValueError(f"delta must have shape {tuple(prefix.shape)}, got {tuple(delta.shape)}")
    if aux_out is not None and aux_out.shape != prefix.shape:
        raise ValueError(f"aux_out must have shape {tuple(prefix.shape)}, got {tuple(aux_out.shape)}")

    if out is None:
        out_buf = torch.empty_like(prefix)
    else:
        if out.shape != prefix.shape or out.dtype != prefix.dtype or out.device != prefix.device:
            raise ValueError("out must match prefix in shape, dtype, and device")
        out_buf = out

    if t == 0:
        return out_buf

    if delta is not None:
        updated = (prefix.float() + delta.float()).to(prefix.dtype)
        prefix.copy_(updated)

    if eff_block_write_idx >= 0:
        bank[:, eff_block_write_idx, :].copy_(prefix)

    if aux_out is not None:
        aux_out.copy_(prefix)

    if nvb == 0:
        mixed = prefix.float()
    else:
        rows = torch.cat([bank[:, :nvb, :], prefix.unsqueeze(1)], dim=1).float()
        cw_f32 = cw.float()
        row_inv_rms = torch.rsqrt(rows.pow(2).mean(dim=-1) + eps)
        scores = (rows * cw_f32).sum(dim=-1) * row_inv_rms
        probs = torch.softmax(scores, dim=-1)
        mixed = (probs.unsqueeze(-1) * rows).sum(dim=1)

    if out_norm_w is not None:
        out_inv_rms = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eff_out_norm_eps)
        res = (mixed * out_inv_rms).to(prefix.dtype) * out_norm_w
    else:
        res = mixed.to(prefix.dtype)
    out_buf.copy_(res)
    return out_buf
