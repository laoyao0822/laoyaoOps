"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `mxfp8_gemm_reduce_scatter`.

Provides `get_mxfp8_gemm_rs_aot_specs()` returning the standalone MXFP8 fused GEMM +
ReduceScatter `CudaAotSpec` build unit (`mxfp8_gemm_reduce_scatter[dtype=mxfp8]`),
reusing `LamportCommBuffer` for zero-copy MNNVL P2P / NVSwitch communication.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_mxfp8_gemm_rs_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("mxfp8_gemm_rs.cu")


def get_mxfp8_gemm_rs_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for Blackwell SM100/SM103 fused MXFP8 GEMM + ReduceScatter."""
    return [
        CudaAotSpec(
            op_name="mxfp8_gemm_reduce_scatter",
            static_key=canonicalize_key(dtype="mxfp8"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 fused persistent 2-SM/1-SM tcgen05 MXFP8 "
                "(E4M3FN + UE8M0 SWIZZLE_32_4_4) GEMM + NVSwitch multimem.ld_reduce / "
                "P2P ReduceScatter (FP32 accum, BF16 out, W in {2,4,6,8}, "
                "LamportCommBuffer interop, max_ctas, PDL, CUDA Graph safe)"
            ),
        ),
    ]
