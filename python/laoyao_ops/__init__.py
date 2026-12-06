"""laoyaoOps: Standalone CuTe DSL (AOT) + Triton GPU kernel library for laoyaoInfer."""

from __future__ import annotations

from laoyao_ops._core.arch import get_arch_tag, get_device_arch
from laoyao_ops._core.dtypes import ExecPhase, KVCacheFormat
from laoyao_ops._core.loader import aot_status
from laoyao_ops.api import (
    argmax_sample,
    attn_residual,
    bf16_gemm,
    bf16_gemm_decode,
    fp8_quant,
    fused_add_rmsnorm,
    fused_rmsnorm_gated,
    layernorm_fp32,
    mla_output_gate,
    mxfp8_quant,
    mxfp8_swizzled_scale_shape,
    rmsnorm,
    silu_and_mul,
    silu_and_mul_mxfp8_quant,
    situ_and_mul,
    situ_and_mul_mxfp8_quant,
    top_k_top_p_sample,
    top_p_sample,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ExecPhase",
    "KVCacheFormat",
    "aot_status",
    "argmax_sample",
    "attn_residual",
    "bf16_gemm",
    "bf16_gemm_decode",
    "fp8_quant",
    "fused_add_rmsnorm",
    "fused_rmsnorm_gated",
    "get_arch_tag",
    "get_device_arch",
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
