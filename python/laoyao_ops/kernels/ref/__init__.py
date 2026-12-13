"""Pure PyTorch mathematical reference implementations for unit-test verification."""

from laoyao_ops.kernels.ref.basic import (
    fp8_quant_ref,
    fused_add_rmsnorm_ref,
    fused_rmsnorm_gated_ref,
    layernorm_fp32_ref,
    mla_output_gate_ref,
    mxfp8_quant_ref,
    rmsnorm_ref,
    silu_and_mul_mxfp8_quant_ref,
    silu_and_mul_ref,
    situ_and_mul_mxfp8_quant_ref,
    situ_and_mul_ref,
)
from laoyao_ops.kernels.ref.dsa_indexer import dsa_indexer_mqa_logits_prefill_ref
from laoyao_ops.kernels.ref.dsa_mqa_paged import dsa_indexer_mqa_logits_paged_ref
from laoyao_ops.kernels.ref.dsa_prologue import (
    dequantize_mxfp4_indexer_ref,
    dsa_fused_prologue_ref,
    dsa_indexer_k_gather_ref,
    dsa_indexer_k_quant_insert_ref,
    dsa_indexer_q_quant_fold_ref,
)
from laoyao_ops.kernels.ref.dsa_topk import (
    dsa_fused_mqa_topk_prefill_ref,
    dsa_mqa_scores_ref,
    dsa_topk_select_ref,
    sparse_mla_index_remap_ref,
)
from laoyao_ops.kernels.ref.dspark_sampling import (
    dspark_rejection_sample_ref,
    gumbel_noised_argmax_ref,
)
from laoyao_ops.kernels.ref.gemm import skinny_bf16_gemm_ref
from laoyao_ops.kernels.ref.hisparse import (
    hisparse_gather_compact_ref,
    hisparse_gather_plan_ref,
    hisparse_invalidate_written_slots_ref,
    hisparse_resolve_residency_ref,
)
from laoyao_ops.kernels.ref.kda import (
    kda_causal_conv1d_prefill_ref,
    kda_chunk_prefill_ref,
    kda_fused_decode_ref,
    kda_gate_ref,
    kda_recoverssm_commit_ref,
    kda_recoverssm_verify_ref,
    kda_state_copy_ref,
)
from laoyao_ops.kernels.ref.kimi_k3 import attn_residual_ref
from laoyao_ops.kernels.ref.mla_attn import sparse_mla_fwd_ref
from laoyao_ops.kernels.ref.mla_dense_merge import (
    dense_mla_fwd_ref,
    merge_attn_states_ref,
    pack_fp8_ds_mla_kv_ref,
    sparse_mla_fwd_fp8_ds_ref,
)
from laoyao_ops.kernels.ref.mla_helpers import (
    mla_kv_cache_insert_ref,
    mla_kv_gather_upconvert_ref,
    mla_q_concat_quant_ref,
    mla_value_gate_ref,
)
from laoyao_ops.kernels.ref.norm_extra import (
    fused_mtp_input_ref,
    fused_q_kv_rmsnorm_ref,
    rmsnorm_grouped_ref,
)
from laoyao_ops.kernels.ref.moe import (
    dequantize_mxfp4_ref,
    dequantize_mxfp8_ref,
    latent_moe_routed_ref,
    moe_align_permute_mxfp8_ref,
    moe_max_padded_tokens,
    moe_router_gemm_ref,
    moe_topk_routing_ref,
    moe_unpermute_combine_ref,
    mxfp4_grouped_gemm_ref,
    pack_mxfp4_moe_weights_ref,
    quantize_mxfp4_ref,
    unswizzle_ue8m0_32_4_4_ref,
)
from laoyao_ops.kernels.ref.quant_extra import (
    fp8_static_quant_ref,
    mxfp4_quant_ref,
    silu_and_mul_fp8_packed_ref,
    situ_and_mul_fp8_packed_ref,
)
from laoyao_ops.kernels.ref.rope import index_rope_ref, rotary_embedding_ref

__all__ = [
    "attn_residual_ref",
    "dequantize_mxfp4_indexer_ref",
    "dequantize_mxfp4_ref",
    "dequantize_mxfp8_ref",
    "dense_mla_fwd_ref",
    "dsa_fused_mqa_topk_prefill_ref",
    "dsa_fused_prologue_ref",
    "dsa_indexer_k_gather_ref",
    "dsa_indexer_k_quant_insert_ref",
    "dsa_indexer_mqa_logits_paged_ref",
    "dsa_indexer_mqa_logits_prefill_ref",
    "dsa_indexer_q_quant_fold_ref",
    "dsa_mqa_scores_ref",
    "dsa_topk_select_ref",
    "dspark_rejection_sample_ref",
    "fp8_quant_ref",
    "fp8_static_quant_ref",
    "fused_add_rmsnorm_ref",
    "fused_mtp_input_ref",
    "fused_q_kv_rmsnorm_ref",
    "fused_rmsnorm_gated_ref",
    "gumbel_noised_argmax_ref",
    "hisparse_gather_compact_ref",
    "hisparse_gather_plan_ref",
    "hisparse_invalidate_written_slots_ref",
    "hisparse_resolve_residency_ref",
    "index_rope_ref",
    "kda_causal_conv1d_prefill_ref",
    "kda_chunk_prefill_ref",
    "kda_fused_decode_ref",
    "kda_gate_ref",
    "kda_recoverssm_commit_ref",
    "kda_recoverssm_verify_ref",
    "kda_state_copy_ref",
    "latent_moe_routed_ref",
    "layernorm_fp32_ref",
    "merge_attn_states_ref",
    "mla_kv_cache_insert_ref",
    "mla_kv_gather_upconvert_ref",
    "mla_output_gate_ref",
    "mla_q_concat_quant_ref",
    "mla_value_gate_ref",
    "moe_align_permute_mxfp8_ref",
    "moe_max_padded_tokens",
    "moe_router_gemm_ref",
    "moe_topk_routing_ref",
    "moe_unpermute_combine_ref",
    "mxfp4_grouped_gemm_ref",
    "mxfp4_quant_ref",
    "mxfp8_quant_ref",
    "pack_fp8_ds_mla_kv_ref",
    "pack_mxfp4_moe_weights_ref",
    "quantize_mxfp4_ref",
    "rmsnorm_grouped_ref",
    "rmsnorm_ref",
    "rotary_embedding_ref",
    "silu_and_mul_fp8_packed_ref",
    "silu_and_mul_mxfp8_quant_ref",
    "silu_and_mul_ref",
    "situ_and_mul_fp8_packed_ref",
    "situ_and_mul_mxfp8_quant_ref",
    "situ_and_mul_ref",
    "skinny_bf16_gemm_ref",
    "sparse_mla_fwd_fp8_ds_ref",
    "sparse_mla_fwd_ref",
    "sparse_mla_index_remap_ref",
    "unswizzle_ue8m0_32_4_4_ref",
]
