"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `gemm_reduce_scatter`.

Provides `get_gemm_rs_aot_specs()` returning the standalone BF16 fused GEMM +
ReduceScatter `CudaAotSpec` build unit (`gemm_reduce_scatter[dtype=bf16]`),
reusing `LamportCommBuffer` for zero-copy MNNVL P2P communication.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_gemm_rs_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("gemm_rs.cu")


def get_gemm_rs_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for Blackwell SM100/SM103 fused GEMM + ReduceScatter."""
    return [
        CudaAotSpec(
            op_name="gemm_reduce_scatter",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 fused persistent 2-SM/1-SM tcgen05 BF16 GEMM + "
                "NVSwitch multimem.ld_reduce / P2P ReduceScatter (FP32 accum, W in {2,4,6,8}, "
                "LamportCommBuffer interop, max_ctas, PDL, CUDA Graph safe)"
            ),
        ),
    ]
