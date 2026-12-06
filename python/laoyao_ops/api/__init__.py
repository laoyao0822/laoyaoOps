"""Public hardware-agnostic operator APIs."""

from laoyao_ops.api.activation import silu_and_mul, situ_and_mul
from laoyao_ops.api.attention import mla_output_gate
from laoyao_ops.api.gemm import bf16_gemm, bf16_gemm_decode
from laoyao_ops.api.norm import fused_add_rmsnorm, rmsnorm
from laoyao_ops.api.residual import attn_residual
from laoyao_ops.api.sampling import argmax_sample, top_k_top_p_sample, top_p_sample

__all__ = [
    "argmax_sample",
    "attn_residual",
    "bf16_gemm",
    "bf16_gemm_decode",
    "fused_add_rmsnorm",
    "mla_output_gate",
    "rmsnorm",
    "silu_and_mul",
    "situ_and_mul",
    "top_k_top_p_sample",
    "top_p_sample",
]
