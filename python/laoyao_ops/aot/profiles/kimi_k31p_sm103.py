"""AOT build profile for Kimi K3.1 Pro on NVIDIA Blackwell B300 (SM103)."""

from __future__ import annotations

from laoyao_ops._core.registry import AotSpec, CuteAotSpec, PROFILE_REGISTRY, canonicalize_key


def _compile_mla_output_gate_bf16(arch: str):
    from laoyao_ops.kernels.sm100.basic.mla_output_gate import compile_mla_output_gate_sm100

    return compile_mla_output_gate_sm100(arch, vec_size=8, threads=256, use_pdl=True)


@PROFILE_REGISTRY.register("kimi_k31p_sm103")
def kimi_k31p_sm103_specs() -> list[AotSpec]:
    """Static CuTe DSL + CUDA AOT kernel specialization matrix for Kimi K3.1 Pro @ SM103."""
    from laoyao_ops.kernels.sm100.basic.activation import get_activation_aot_specs
    from laoyao_ops.kernels.sm100.basic.activation_quant import get_activation_quant_aot_specs
    from laoyao_ops.kernels.sm100.basic.compute_logprobs import get_compute_logprobs_aot_specs
    from laoyao_ops.kernels.sm100.basic.dspark_markov import get_dspark_markov_aot_specs
    from laoyao_ops.kernels.sm100.basic.dspark_sampling import get_dspark_sampling_aot_specs
    from laoyao_ops.kernels.sm100.basic.fused_mtp_input import get_fused_mtp_input_aot_specs
    from laoyao_ops.kernels.sm100.basic.fused_q_kv_rmsnorm import get_fused_q_kv_rmsnorm_aot_specs
    from laoyao_ops.kernels.sm100.basic.gated_mxfp8_quant import get_gated_mxfp8_quant_aot_specs
    from laoyao_ops.kernels.sm100.basic.gelu import get_gelu_aot_specs
    from laoyao_ops.kernels.sm100.basic.layernorm import get_layernorm_aot_specs
    from laoyao_ops.kernels.sm100.basic.logit_penalties import get_logit_penalties_aot_specs
    from laoyao_ops.kernels.sm100.basic.mxfp8_gemm import get_mxfp8_gemm_aot_specs
    from laoyao_ops.kernels.sm100.basic.quant import get_quant_aot_specs
    from laoyao_ops.kernels.sm100.basic.quant_extra import get_quant_extra_aot_specs
    from laoyao_ops.kernels.sm100.basic.rmsnorm import get_rmsnorm_aot_specs
    from laoyao_ops.kernels.sm100.basic.rmsnorm_gated import get_rmsnorm_gated_aot_specs
    from laoyao_ops.kernels.sm100.basic.rmsnorm_mxfp8_quant import (
        get_rmsnorm_mxfp8_quant_aot_specs,
    )
    from laoyao_ops.kernels.sm100.basic.rope import get_rope_aot_specs
    from laoyao_ops.kernels.sm100.basic.sampling import get_sampling_aot_specs
    from laoyao_ops.kernels.sm100.basic.skinny_bf16_gemm import (
        get_skinny_bf16_gemm_aot_specs,
    )
    from laoyao_ops.kernels.sm100.basic.token_bitmask import get_token_bitmask_aot_specs
    from laoyao_ops.kernels.sm100.basic.topk_topp_mask import get_topk_topp_mask_aot_specs
    from laoyao_ops.kernels.sm100.basic.vision_patch_merge import (
        get_vision_patch_merge_aot_specs,
    )
    from laoyao_ops.kernels.sm100.comm import (
        get_gemm_rs_aot_specs,
        get_lamport_ag_2d_batch_aot_specs,
        get_lamport_ag_mxfp8_aot_specs,
        get_lamport_comm_aot_specs,
        get_mxfp8_gemm_rs_aot_specs,
    )
    from laoyao_ops.kernels.sm100.full_attn import (
        get_paged_gqa_aot_specs,
        get_paged_kv_cache_aot_specs,
        get_varlen_mha_aot_specs,
    )
    from laoyao_ops.kernels.sm100.hisparse import get_hisparse_aot_specs
    from laoyao_ops.kernels.sm100.kda.decode.fused_decode import get_kda_fused_decode_aot_specs
    from laoyao_ops.kernels.sm100.kda.prefill.chunk_kda import get_kda_chunk_prefill_aot_specs
    from laoyao_ops.kernels.sm100.kda.prefill.conv1d import get_kda_conv1d_prefill_aot_specs
    from laoyao_ops.kernels.sm100.kda.state_copy import get_kda_state_copy_aot_specs
    from laoyao_ops.kernels.sm100.kda.verify.recoverssm_commit import (
        get_kda_recoverssm_commit_aot_specs,
    )
    from laoyao_ops.kernels.sm100.kda.verify.recoverssm_verify import (
        get_kda_recoverssm_verify_aot_specs,
    )
    from laoyao_ops.kernels.sm100.kimi_k3.attn_res import get_attn_res_aot_specs
    from laoyao_ops.kernels.sm100.mla_dsa.cache.mla_kv_cache import get_mla_kv_cache_aot_specs
    from laoyao_ops.kernels.sm100.mla_dsa.cache.mla_q_value import get_mla_q_value_aot_specs
    from laoyao_ops.kernels.sm100.mla_dsa.cache.pcp_dsa_ws import get_pcp_dsa_ws_aot_specs
    from laoyao_ops.kernels.sm100.mla_dsa.indexer.fused_mqa_topk_paged import (
        get_dsa_fused_mqa_topk_paged_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.indexer.fused_mqa_topk_prefill import (
        get_dsa_fused_mqa_topk_prefill_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.indexer.index_remap import (
        get_sparse_mla_index_remap_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.indexer.mqa_logits_paged import (
        get_dsa_mqa_logits_paged_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.indexer.mqa_logits_prefill import (
        get_dsa_mqa_logits_prefill_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.indexer.topk_select import (
        get_dsa_topk_select_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.prologue import get_dsa_prologue_aot_specs
    from laoyao_ops.kernels.sm100.mla_dsa.dense_mla import get_dense_mla_aot_specs
    from laoyao_ops.kernels.sm100.mla_dsa.merge_attn_states import (
        get_merge_attn_states_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_bf16 import (
        get_sparse_mla_bf16_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_fp8 import (
        get_sparse_mla_fp8_aot_specs,
    )
    from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_fp8_ds import (
        get_sparse_mla_fp8_ds_aot_specs,
    )
    from laoyao_ops.kernels.sm100.moe.combine import get_moe_combine_aot_specs
    from laoyao_ops.kernels.sm100.moe.decode.mxfp4_moe_decode import get_mxfp4_moe_decode_aot_specs
    from laoyao_ops.kernels.sm100.moe.mega_moe.mxfp4_mega_moe import get_mxfp4_mega_moe_aot_specs
    from laoyao_ops.kernels.sm100.moe.permute import get_moe_permute_aot_specs
    from laoyao_ops.kernels.sm100.moe.prefill.grouped_gemm_mxfp4 import (
        get_mxfp4_grouped_gemm_prefill_aot_specs,
    )
    from laoyao_ops.kernels.sm100.moe.router_gemm import get_moe_router_gemm_aot_specs
    from laoyao_ops.kernels.sm100.moe.router_gemm_topk import (
        get_moe_router_gemm_topk_aot_specs,
    )
    from laoyao_ops.kernels.sm100.moe.routing import get_moe_routing_aot_specs

    specs: list[AotSpec] = [
        CuteAotSpec(
            op_name="mla_output_gate",
            static_key=canonicalize_key(dtype="bf16"),
            compile_fn=_compile_mla_output_gate_bf16,
            description=(
                "Kimi-K3.1 MLA output gate bf16(x * bf16(sigmoid(gate))), "
                "dynamic SymInt length (div by 8)"
            ),
        ),
    ]
    specs.extend(get_rmsnorm_aot_specs())
    specs.extend(get_rmsnorm_mxfp8_quant_aot_specs())
    specs.extend(get_gated_mxfp8_quant_aot_specs())
    specs.extend(get_fused_q_kv_rmsnorm_aot_specs())
    specs.extend(get_fused_mtp_input_aot_specs())
    specs.extend(get_layernorm_aot_specs())
    specs.extend(get_rmsnorm_gated_aot_specs())
    specs.extend(get_activation_aot_specs())
    specs.extend(get_gelu_aot_specs())
    specs.extend(get_activation_quant_aot_specs())
    specs.extend(get_quant_aot_specs())
    specs.extend(get_quant_extra_aot_specs())
    specs.extend(get_attn_res_aot_specs())
    specs.extend(get_rope_aot_specs())
    specs.extend(get_sampling_aot_specs())
    specs.extend(get_logit_penalties_aot_specs())
    specs.extend(get_compute_logprobs_aot_specs())
    specs.extend(get_token_bitmask_aot_specs())
    specs.extend(get_dspark_sampling_aot_specs())
    specs.extend(get_dspark_markov_aot_specs())
    specs.extend(get_topk_topp_mask_aot_specs())
    specs.extend(get_skinny_bf16_gemm_aot_specs())
    specs.extend(get_mxfp8_gemm_aot_specs())
    specs.extend(get_lamport_comm_aot_specs())
    specs.extend(get_lamport_ag_mxfp8_aot_specs())
    specs.extend(get_lamport_ag_2d_batch_aot_specs())
    specs.extend(get_gemm_rs_aot_specs())
    specs.extend(get_mxfp8_gemm_rs_aot_specs())
    specs.extend(get_paged_gqa_aot_specs())
    specs.extend(get_paged_kv_cache_aot_specs())
    specs.extend(get_varlen_mha_aot_specs())
    specs.extend(get_vision_patch_merge_aot_specs())
    specs.extend(get_hisparse_aot_specs())
    specs.extend(get_moe_router_gemm_aot_specs())
    specs.extend(get_moe_router_gemm_topk_aot_specs())
    specs.extend(get_moe_routing_aot_specs())
    specs.extend(get_moe_permute_aot_specs())
    specs.extend(get_moe_combine_aot_specs())
    specs.extend(get_mxfp4_grouped_gemm_prefill_aot_specs())
    specs.extend(get_mxfp4_moe_decode_aot_specs())
    specs.extend(get_mxfp4_mega_moe_aot_specs())
    specs.extend(get_kda_conv1d_prefill_aot_specs())
    specs.extend(get_kda_chunk_prefill_aot_specs())
    specs.extend(get_kda_fused_decode_aot_specs())
    specs.extend(get_kda_recoverssm_verify_aot_specs())
    specs.extend(get_kda_recoverssm_commit_aot_specs())
    specs.extend(get_kda_state_copy_aot_specs())
    specs.extend(get_mla_kv_cache_aot_specs())
    specs.extend(get_mla_q_value_aot_specs())
    specs.extend(get_pcp_dsa_ws_aot_specs())
    specs.extend(get_dsa_prologue_aot_specs())
    specs.extend(get_dsa_mqa_logits_prefill_aot_specs())
    specs.extend(get_dsa_mqa_logits_paged_aot_specs())
    specs.extend(get_dsa_topk_select_aot_specs())
    specs.extend(get_dsa_fused_mqa_topk_prefill_aot_specs())
    specs.extend(get_dsa_fused_mqa_topk_paged_aot_specs())
    specs.extend(get_sparse_mla_index_remap_aot_specs())
    specs.extend(get_sparse_mla_fp8_aot_specs())
    specs.extend(get_sparse_mla_bf16_aot_specs())
    specs.extend(get_sparse_mla_fp8_ds_aot_specs())
    specs.extend(get_dense_mla_aot_specs())
    specs.extend(get_merge_attn_states_aot_specs())
    return specs
