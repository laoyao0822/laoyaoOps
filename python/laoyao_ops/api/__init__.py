"""Public hardware-agnostic operator APIs."""

from laoyao_ops.api.activation import (
    silu_and_mul,
    silu_and_mul_mxfp8_quant,
    situ_and_mul,
    situ_and_mul_mxfp8_quant,
)
from laoyao_ops.api.attention import (
    mla_kv_cache_insert,
    mla_kv_gather_upconvert,
    mla_output_gate,
    mla_q_concat_quant,
    mla_value_gate,
)
from laoyao_ops.api.dsa import (
    dsa_indexer_mqa_logits_paged,
    dsa_indexer_mqa_logits_prefill,
)
from laoyao_ops.api.gemm import skinny_bf16_gemm
from laoyao_ops.api.kda import (
    KdaRecoverSsmCommitTable,
    KdaStateCopyTable,
    kda_causal_conv1d_prefill,
    kda_chunk_prefill,
    kda_chunk_prefill_workspace_bytes,
    kda_fused_decode,
    kda_recoverssm_commit,
    kda_recoverssm_verify,
    kda_state_copy,
    pack_kda_recoverssm_commit_table,
    pack_kda_state_copy_table,
)
from laoyao_ops.api.moe import (
    moe_align_permute_mxfp8,
    moe_max_padded_tokens,
    moe_router_gemm,
    moe_topk_routing,
    moe_unpermute_combine,
    mxfp4_grouped_gemm_prefill,
    mxfp4_moe_decode,
    mxfp4_moe_prefill,
    pack_fp32_router_weight_bf16x2,
    pack_mxfp4_moe_weights,
)
from laoyao_ops.api.norm import (
    fused_add_rmsnorm,
    fused_mtp_input,
    fused_q_kv_rmsnorm,
    fused_rmsnorm_gated,
    layernorm_fp32,
    rmsnorm,
)
from laoyao_ops.api.quant import fp8_quant, mxfp8_quant, mxfp8_swizzled_scale_shape
from laoyao_ops.api.residual import attn_residual
from laoyao_ops.api.sampling import argmax_sample, top_k_top_p_sample, top_p_sample

__all__ = [
    "KdaRecoverSsmCommitTable",
    "KdaStateCopyTable",
    "argmax_sample",
    "attn_residual",
    "dsa_indexer_mqa_logits_paged",
    "dsa_indexer_mqa_logits_prefill",
    "fp8_quant",
    "fused_add_rmsnorm",
    "fused_mtp_input",
    "fused_q_kv_rmsnorm",
    "fused_rmsnorm_gated",
    "kda_causal_conv1d_prefill",
    "kda_chunk_prefill",
    "kda_chunk_prefill_workspace_bytes",
    "kda_fused_decode",
    "kda_recoverssm_commit",
    "kda_recoverssm_verify",
    "kda_state_copy",
    "layernorm_fp32",
    "mla_kv_cache_insert",
    "mla_kv_gather_upconvert",
    "mla_output_gate",
    "mla_q_concat_quant",
    "mla_value_gate",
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
    "pack_kda_recoverssm_commit_table",
    "pack_kda_state_copy_table",
    "pack_mxfp4_moe_weights",
    "rmsnorm",
    "silu_and_mul",
    "silu_and_mul_mxfp8_quant",
    "situ_and_mul",
    "situ_and_mul_mxfp8_quant",
    "skinny_bf16_gemm",
    "top_k_top_p_sample",
    "top_p_sample",
]
