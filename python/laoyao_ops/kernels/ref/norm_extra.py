"""Pure PyTorch mathematical reference implementations for Phase 1 normalization operators."""

from __future__ import annotations

import torch


def _rmsnorm_fp32_cast(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-cast FP32 RMSNorm matching k31p Triton FusedQKV & MTP numerics."""
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms * weight.float()).to(x.dtype)


def rmsnorm_grouped_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Grouped 2D-weight RMSNorm reference for 3D `[L, T, H]` input and 2D `[L, H]` weight."""
    if x.ndim != 3:
        raise ValueError(f"rmsnorm_grouped_ref requires 3D x [L, T, H], got {tuple(x.shape)}")
    l, t, h = x.shape
    if weight.shape != (l, h):
        raise ValueError(f"weight must have shape ({l}, {h}), got {tuple(weight.shape)}")
    if l == 0 or t == 0:
        return torch.empty((l, t, h), dtype=x.dtype, device=x.device)
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(x.dtype) * weight.unsqueeze(1)


def fused_q_kv_rmsnorm_ref(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference fused Q+KV RMSNorm matching k31p `FusedQKVRMSNormKernel`."""
    if q.ndim != 2 or kv.ndim != 2 or q.shape[0] != kv.shape[0]:
        raise ValueError(f"q and kv must be 2D with matching T, got {tuple(q.shape)} and {tuple(kv.shape)}")
    if q.shape[0] == 0:
        return (
            torch.empty(q.shape, dtype=q.dtype, device=q.device),
            torch.empty(kv.shape, dtype=kv.dtype, device=kv.device),
        )
    return (
        _rmsnorm_fp32_cast(q, q_weight, eps),
        _rmsnorm_fp32_cast(kv, kv_weight, eps),
    )


def fused_mtp_input_ref(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden_states: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Reference Kimi-K3 fused MTP input preparation matching k31p `common/mtp.py`."""
    if inputs_embeds.ndim != 2 or previous_hidden_states.shape != inputs_embeds.shape:
        raise ValueError(
            f"inputs_embeds and previous_hidden_states must be matching 2D [T, H], got "
            f"{tuple(inputs_embeds.shape)} and {tuple(previous_hidden_states.shape)}"
        )
    t, h = inputs_embeds.shape
    if positions.shape != (t,):
        raise ValueError(f"positions must have shape ({t},), got {tuple(positions.shape)}")
    if t == 0:
        return torch.empty((0, 2 * h), dtype=inputs_embeds.dtype, device=inputs_embeds.device)

    pos_zero = (positions == 0).unsqueeze(-1)
    masked_embeds = torch.where(pos_zero, torch.zeros_like(inputs_embeds), inputs_embeds)
    left = torch.where(
        pos_zero,
        torch.zeros_like(inputs_embeds),
        _rmsnorm_fp32_cast(masked_embeds, enorm_weight, eps),
    )
    right = _rmsnorm_fp32_cast(previous_hidden_states, hnorm_weight, eps)
    return torch.cat([left, right], dim=-1)


__all__ = [
    "rmsnorm_grouped_ref",
    "fused_q_kv_rmsnorm_ref",
    "fused_mtp_input_ref",
]
