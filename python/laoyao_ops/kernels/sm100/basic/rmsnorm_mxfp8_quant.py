"""Blackwell SM100/SM103 offline-compiled CUDA AOT spec for fused RMSNorm + MXFP8 quantization.

Fuses optional in-place residual add (`residual += x`), FP32 RMSNorm, optional BF16 normed output
write, and OCP MXFP8 (`group_size=32`, E4M3FN + exact UE8M0 RCEIL, linear or Blackwell
`SWIZZLE_32_4_4` with in-kernel zero-padding) into a single AOT TVM-FFI kernel launch.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("rmsnorm_mxfp8_quant.cu")


def get_rmsnorm_mxfp8_quant_aot_specs(*, use_pdl: bool = True) -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `rmsnorm_mxfp8_quant` / `fused_add_rmsnorm_mxfp8_quant`."""
    pdl_flag = "-DLAOYAO_RNMX8_USE_PDL=1" if use_pdl else "-DLAOYAO_RNMX8_USE_PDL=0"
    return [
        CudaAotSpec(
            op_name="rmsnorm_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            extra_nvcc_flags=(pdl_flag,),
            description=(
                "Blackwell SM100/SM103 CUDA AOT fused [Add+]RMSNorm+MXFP8 quant "
                "(optional residual add & BF16 output, linear & SWIZZLE_32_4_4 in-kernel zero-pad, "
                "single-pass v8 K<=16384 + universal 2-pass, PDL)"
            ),
        )
    ]


get_aot_specs = get_rmsnorm_mxfp8_quant_aot_specs

__all__ = [
    "get_rmsnorm_mxfp8_quant_aot_specs",
    "get_aot_specs",
]
