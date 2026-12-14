"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for Gated MXFP8 Quantization.

Provides `get_gated_mxfp8_quant_aot_specs()` returning 2 standalone TVM-FFI `CudaAotSpec` units:
- `fused_rmsnorm_gated_mxfp8_quant[dtype=bf16]`: Fused per-head RMSNorm + sigmoid/silu gate +
  OCP MXFP8 (group_size=32, E4M3FN + UE8M0 RCEIL, SWIZZLE_32_4_4 / linear) targeting KDA `o_proj`.
- `mla_output_gate_mxfp8_quant[dtype=bf16]`: Fused `x * sigmoid(gate)` + OCP MXFP8 quantization
  targeting DSA/MLA `o_proj`.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("gated_mxfp8_quant.cu")


def get_gated_mxfp8_quant_aot_specs(*, use_pdl: bool = True) -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `fused_rmsnorm_gated_mxfp8_quant` and `mla_output_gate_mxfp8_quant`."""
    pdl_flag = "-DLAOYAO_GATED_MXFP8_USE_PDL=1" if use_pdl else "-DLAOYAO_GATED_MXFP8_USE_PDL=0"
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="fused_rmsnorm_gated_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_GATED_MXFP8_OP=0", pdl_flag),
            description=(
                "Blackwell SM100/SM103 CUDA AOT Fused Gated RMSNorm + OCP MXFP8 Quantization "
                "(D=128 0-SMEM v4/v8 warp-packed u32 scale + universal dynamic D%32==0, "
                "SWIZZLE_32_4_4 zero-pad & linear, strided 3D gate, BF16/FP32 weight, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="mla_output_gate_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_GATED_MXFP8_OP=1", pdl_flag),
            description=(
                "Blackwell SM100/SM103 CUDA AOT Fused MLA Output Gate + OCP MXFP8 Quantization "
                "(wave-aware 256b v8 / 128b v4 L2::evict_first, warp-packed u32 scale, "
                "SWIZZLE_32_4_4 zero-pad & linear, 2D row-strided & 3D support, PDL)"
            ),
        ),
    ]


get_aot_specs = get_gated_mxfp8_quant_aot_specs

__all__ = [
    "get_gated_mxfp8_quant_aot_specs",
    "get_aot_specs",
]
