"""Pure PyTorch mathematical reference implementations for unit-test verification."""

from laoyao_ops.kernels.ref.basic import (
    fused_add_rmsnorm_ref,
    mla_output_gate_ref,
    rmsnorm_ref,
    silu_and_mul_ref,
    situ_and_mul_ref,
)
from laoyao_ops.kernels.ref.kimi_k3 import attn_residual_ref

__all__ = [
    "attn_residual_ref",
    "fused_add_rmsnorm_ref",
    "mla_output_gate_ref",
    "rmsnorm_ref",
    "silu_and_mul_ref",
    "situ_and_mul_ref",
]
