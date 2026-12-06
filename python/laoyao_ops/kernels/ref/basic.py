"""Reference PyTorch implementations for basic Stage 0 operators."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def mla_output_gate_ref(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Kimi-K3 MLA output gate: x * sigmoid(gate), preserving bf16 double rounding."""
    return x * torch.sigmoid(gate)


def situ_and_mul_ref(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Kimi-K3 SiTU-GLU (SoftCap-GLU) activation computed in FP32."""
    gate, up = gate_up.chunk(2, dim=-1)
    g = gate.float()
    u = up.float()
    gate_out = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    up_out = linear_beta * torch.tanh(u / linear_beta) if linear_beta is not None else u
    target_dtype = out_dtype if out_dtype is not None else (
        torch.bfloat16 if gate_up.dtype == torch.float32 else gate_up.dtype
    )
    return (gate_out * up_out).to(target_dtype)


def silu_and_mul_ref(gate_up: torch.Tensor) -> torch.Tensor:
    """Standard SwiGLU activation: silu(gate) * up computed in FP32."""
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm matching laoyaoInfer / Kimi-K3 numerics: (x_f32 * rsqrt(mean(x^2)+eps)).to(dtype) * w."""
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms).to(x.dtype) * weight


def fused_add_rmsnorm_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual addition followed by RMSNorm returning (normed, updated_residual)."""
    updated_residual = x + residual
    normed = rmsnorm_ref(updated_residual, weight, eps=eps)
    return normed, updated_residual
