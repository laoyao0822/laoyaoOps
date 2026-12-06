"""Public hardware-agnostic operator APIs."""

from laoyao_ops.api.activation import (
    silu_and_mul,
    silu_and_mul_mxfp8_quant,
    situ_and_mul,
    situ_and_mul_mxfp8_quant,
)
from laoyao_ops.api.attention import mla_output_gate
from laoyao_ops.api.gemm import bf16_gemm, bf16_gemm_decode
from laoyao_ops.api.norm import (
    fused_add_rmsnorm,
    fused_rmsnorm_gated,
    layernorm_fp32,
    rmsnorm,
)
from laoyao_ops.api.quant import fp8_quant, mxfp8_quant, mxfp8_swizzled_scale_shape
from laoyao_ops.api.residual import attn_residual
from laoyao_ops.api.sampling import argmax_sample, top_k_top_p_sample, top_p_sample

__all__ = [
    "argmax_sample",
    "attn_residual",
    "bf16_gemm",
    "bf16_gemm_decode",
    "fp8_quant",
    "fused_add_rmsnorm",
    "fused_rmsnorm_gated",
    "layernorm_fp32",
    "mla_output_gate",
    "mxfp8_quant",
    "mxfp8_swizzled_scale_shape",
    "rmsnorm",
    "silu_and_mul",
    "silu_and_mul_mxfp8_quant",
    "situ_and_mul",
    "situ_and_mul_mxfp8_quant",
    "top_k_top_p_sample",
    "top_p_sample",
]
