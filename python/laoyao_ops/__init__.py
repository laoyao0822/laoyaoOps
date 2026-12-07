"""laoyaoOps: Standalone CuTe DSL (AOT) + Triton GPU kernel library for laoyaoInfer."""

from __future__ import annotations

from laoyao_ops._core.arch import get_arch_tag, get_device_arch
from laoyao_ops._core.dtypes import ExecPhase, KVCacheFormat
from laoyao_ops._core.loader import aot_status
from laoyao_ops.api import (
    argmax_sample,
    attn_residual,
    fp8_quant,
    fused_add_rmsnorm,
    fused_rmsnorm_gated,
    layernorm_fp32,
    mla_output_gate,
    moe_align_permute_mxfp8,
    moe_max_padded_tokens,
    moe_router_gemm,
    moe_topk_routing,
    moe_unpermute_combine,
    mxfp4_grouped_gemm_prefill,
    mxfp4_moe_decode,
    mxfp4_moe_prefill,
    mxfp8_quant,
    mxfp8_swizzled_scale_shape,
    pack_fp32_router_weight_bf16x2,
    pack_mxfp4_moe_weights,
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
    "fp8_quant",
    "fused_add_rmsnorm",
    "fused_rmsnorm_gated",
    "get_arch_tag",
    "get_device_arch",
    "layernorm_fp32",
    "mla_output_gate",
    "moe_align_permute_mxfp8",
    "moe_max_padded_tokens",
    "moe_router_gemm",
    "moe_topk_routing",
    "moe_unpermute_combine",
    "mxfp4_grouped_gemm_prefill",
    "mxfp4_moe_decode",
    "mxfp4_moe_prefill",
    "mxfp8_quant",
    "mxfp8_swizzled_scale_shape",
    "pack_fp32_router_weight_bf16x2",
    "pack_mxfp4_moe_weights",
    "rmsnorm",
    "silu_and_mul",
    "silu_and_mul_mxfp8_quant",
    "situ_and_mul",
    "situ_and_mul_mxfp8_quant",
    "top_k_top_p_sample",
    "top_p_sample",
]
