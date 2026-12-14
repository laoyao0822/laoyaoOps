"""Blackwell SM100/SM103 offline-compiled CUDA AOT spec for BF16 GELU (`gelu`).

Supports both `approximate="none"` (exact `0.5 * x * (1 + erf(x * rsqrt(2)))`, <= 1 ULP across
all 65,536 BF16 values) and `approximate="tanh"` (PyTorch `gelu_pytorch_tanh`, 0 ULP bit-exact
across all 65,536 BF16 values) with 256-bit `v8` / 128-bit `v4` vectorization, packed SM103
FP32x2 arithmetic, row-major strided 2D support, and Blackwell PDL.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("gelu.cu")


def get_gelu_aot_specs(*, use_pdl: bool = True) -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `gelu`."""
    pdl_flag = "-DLAOYAO_GELU_USE_PDL=1" if use_pdl else "-DLAOYAO_GELU_USE_PDL=0"
    return [
        CudaAotSpec(
            op_name="gelu",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            extra_nvcc_flags=(pdl_flag,),
            description=(
                "Blackwell SM100/SM103 CUDA AOT BF16 GELU "
                "(approximate='none' <=1 ULP & approximate='tanh' 0 ULP across all 65536 BF16 values, "
                "256-bit v8 / 128-bit v4 / exact tail, row-strided 2D, packed FP32x2, PDL)"
            ),
        )
    ]


get_aot_specs = get_gelu_aot_specs

__all__ = [
    "get_gelu_aot_specs",
    "get_aot_specs",
]
