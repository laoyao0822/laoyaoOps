"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `apply_token_bitmask_inplace`.

Provides:
- `get_token_bitmask_aot_specs()`: returns 2 `CudaAotSpec` build units compiled via `nvcc`
  into `liblaoyao_ops.so` with TVM-FFI exports (zero `cutlass` / `torch` imports):
  1. `apply_token_bitmask_inplace[dtype=bf16]`
  2. `apply_token_bitmask_inplace[dtype=fp32]`
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("token_bitmask.cu")


def get_token_bitmask_aot_specs(*, use_pdl: bool = True) -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `apply_token_bitmask_inplace` (BF16 and FP32)."""
    src = str(_CU_PATH)
    pdl_flag = "-DLAOYAO_TOKEN_BITMASK_USE_PDL=1" if use_pdl else "-DLAOYAO_TOKEN_BITMASK_USE_PDL=0"
    return [
        CudaAotSpec(
            op_name="apply_token_bitmask_inplace",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_TOKEN_BITMASK_BF16=1", pdl_flag),
            description=(
                "Blackwell SM100/SM103 in-place grammar token bitmasking "
                "(BF16, 2D/3D, warp-coalesced ILP-2 256-bit v8 / 128-bit v4 / scalar tail, "
                "all-1 skip + all-0 write-only, CUDA-Graph-safe row_indices, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="apply_token_bitmask_inplace",
            static_key=canonicalize_key(dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_TOKEN_BITMASK_BF16=0", pdl_flag),
            description=(
                "Blackwell SM100/SM103 in-place grammar token bitmasking "
                "(FP32, 2D/3D, warp-coalesced ILP-2 256-bit v8 / 128-bit v4 / scalar tail, "
                "all-1 skip + all-0 write-only, CUDA-Graph-safe row_indices, PDL)"
            ),
        ),
    ]


get_aot_specs = get_token_bitmask_aot_specs

__all__ = [
    "get_token_bitmask_aot_specs",
    "get_aot_specs",
]
