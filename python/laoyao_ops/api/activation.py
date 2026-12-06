"""Public activation operator APIs (SiTU-GLU, SiLU-and-Mul)."""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops.kernels.triton.basic.situ_and_mul import (
    silu_and_mul_triton,
    situ_and_mul_triton,
)


def situ_and_mul(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 SiTU-GLU (SoftCap-GLU) activation.

    Computes:
        gate_out = beta * tanh(gate / beta) * sigmoid(gate)
        up_out   = linear_beta * tanh(up / linear_beta)  if linear_beta is not None else up
        out      = gate_out * up_out
    """
    if not gate_up.is_cuda:
        raise ValueError("situ_and_mul requires a CUDA tensor")
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    if linear_beta is not None and linear_beta <= 0.0:
        raise ValueError(f"linear_beta must be positive when provided, got {linear_beta}")
    return situ_and_mul_triton(gate_up, beta=beta, linear_beta=linear_beta, out=out)


def silu_and_mul(
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Standard SwiGLU activation: silu(gate) * up."""
    if not gate_up.is_cuda:
        raise ValueError("silu_and_mul requires a CUDA tensor")
    return silu_and_mul_triton(gate_up, out=out)
