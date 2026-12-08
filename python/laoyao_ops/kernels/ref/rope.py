"""Pure PyTorch reference implementations for RoPE (`rotary_embedding`, `index_rope`)."""

from __future__ import annotations

from typing import Optional

import torch


def _apply_rope_3d_ref(
    x_3d: torch.Tensor,           # [T, H, D]
    positions: torch.Tensor,      # [T] int32 or int64
    cos_sin_cache: torch.Tensor,  # [max_pos, cache_rotary_dim]
    rope_dim: int,
    is_neox_style: bool,
) -> torch.Tensor:
    out = x_3d.clone()
    t = x_3d.shape[0]
    if t == 0 or rope_dim == 0:
        return out

    half = rope_dim // 2
    cache_half = cos_sin_cache.shape[1] // 2
    pos_i64 = positions.to(torch.int64)
    valid = pos_i64 >= 0
    safe_pos = pos_i64.clamp(min=0)

    cos = cos_sin_cache[safe_pos, :half].float().unsqueeze(1)  # [T, 1, half]
    sin = cos_sin_cache[safe_pos, cache_half : cache_half + half].float().unsqueeze(1)

    x_rot = x_3d[:, :, :rope_dim].float()
    if is_neox_style:
        x1 = x_rot[:, :, :half]
        x2 = x_rot[:, :, half:]
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        rotated = torch.cat((y1, y2), dim=-1).to(x_3d.dtype)
    else:
        x1 = x_rot[:, :, 0::2]
        x2 = x_rot[:, :, 1::2]
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        rotated = torch.stack((y1, y2), dim=-1).flatten(-2).to(x_3d.dtype)

    mask = valid.view(t, 1, 1)
    out[:, :, :rope_dim] = torch.where(mask, rotated, x_3d[:, :, :rope_dim])
    return out


def rotary_embedding_ref(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    head_size: Optional[int] = None,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact FP32-compute reference for `rotary_embedding` (non-destructive)."""
    rotary_dim = cos_sin_cache.shape[1]
    if query.ndim == 3:
        d = query.shape[2]
        q_out = _apply_rope_3d_ref(query, positions, cos_sin_cache, rotary_dim, is_neox_style)
    elif query.ndim == 2:
        assert head_size is not None and head_size > 0
        d = head_size
        t = query.shape[0]
        h_q = query.shape[1] // d
        q_3d = query.contiguous().view(t, h_q, d)
        q_out = _apply_rope_3d_ref(q_3d, positions, cos_sin_cache, rotary_dim, is_neox_style).view(
            t, h_q * d
        )
    else:
        raise ValueError(f"query must be 2D or 3D, got shape {tuple(query.shape)}")

    if key is None:
        return q_out, None

    if key.ndim == 3:
        k_out = _apply_rope_3d_ref(key, positions, cos_sin_cache, rotary_dim, is_neox_style)
    elif key.ndim == 2:
        t = key.shape[0]
        h_k = key.shape[1] // d
        k_3d = key.contiguous().view(t, h_k, d)
        k_out = _apply_rope_3d_ref(k_3d, positions, cos_sin_cache, rotary_dim, is_neox_style).view(
            t, h_k * d
        )
    else:
        raise ValueError(f"key must be 2D or 3D, got shape {tuple(key.shape)}")
    return q_out, k_out


def index_rope_ref(
    index_q: torch.Tensor,
    index_k: Optional[torch.Tensor],
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_dim: int,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact FP32-compute reference for `index_rope` (non-destructive)."""
    q_out = _apply_rope_3d_ref(index_q, positions, cos_sin_cache, rope_dim, is_neox_style)
    if index_k is None:
        return q_out, None
    k_out = _apply_rope_3d_ref(
        index_k.unsqueeze(1), positions, cos_sin_cache, rope_dim, is_neox_style
    ).squeeze(1)
    return q_out, k_out


__all__ = ["rotary_embedding_ref", "index_rope_ref"]
