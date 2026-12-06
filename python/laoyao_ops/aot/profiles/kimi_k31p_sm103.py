"""AOT build profile for Kimi K3.1 Pro on NVIDIA Blackwell B300 (SM103)."""

from __future__ import annotations

from laoyao_ops._core.registry import CuteAotSpec, PROFILE_REGISTRY, canonicalize_key


def _compile_mla_output_gate_bf16(arch: str):
    from laoyao_ops.kernels.sm100.basic.mla_output_gate import compile_mla_output_gate_sm100

    return compile_mla_output_gate_sm100(arch, vec_size=8, threads=256, use_pdl=True)


@PROFILE_REGISTRY.register("kimi_k31p_sm103")
def kimi_k31p_sm103_specs() -> list[CuteAotSpec]:
    """Static CuTe DSL kernel specialization matrix for Kimi K3.1 Pro @ SM103."""
    from laoyao_ops.kernels.sm100.basic.activation import get_activation_aot_specs
    from laoyao_ops.kernels.sm100.basic.activation_quant import get_activation_quant_aot_specs
    from laoyao_ops.kernels.sm100.basic.bf16_gemm import get_bf16_gemm_decode_aot_specs
    from laoyao_ops.kernels.sm100.basic.layernorm import get_layernorm_aot_specs
    from laoyao_ops.kernels.sm100.basic.quant import get_quant_aot_specs
    from laoyao_ops.kernels.sm100.basic.rmsnorm import get_rmsnorm_aot_specs
    from laoyao_ops.kernels.sm100.basic.rmsnorm_gated import get_rmsnorm_gated_aot_specs
    from laoyao_ops.kernels.sm100.basic.sampling import get_sampling_aot_specs
    from laoyao_ops.kernels.sm100.kimi_k3.attn_res import get_attn_res_aot_specs

    specs: list[CuteAotSpec] = [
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
    specs.extend(get_layernorm_aot_specs())
    specs.extend(get_rmsnorm_gated_aot_specs())
    specs.extend(get_activation_aot_specs())
    specs.extend(get_activation_quant_aot_specs())
    specs.extend(get_quant_aot_specs())
    specs.extend(get_attn_res_aot_specs())
    specs.extend(get_sampling_aot_specs())
    specs.extend(get_bf16_gemm_decode_aot_specs())
    return specs
