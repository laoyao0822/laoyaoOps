"""Blackwell SM100/SM103 offline-compiled CUDA AOT spec for `dsa_fused_prologue` (P2-01).

Provides `get_dsa_fused_prologue_aot_specs()` returning the `CudaAotSpec` build unit
covering all 6 `(mla_kv_format, index_kv_format)` combinations (`FP8_E4M3`, `FP8_DS_MLA`,
`BF16` x `FP8_E4M3`, `MXFP4`) compiled via `nvcc -arch=sm_103a` into `liblaoyao_ops.so`
with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_dsa_fused_prologue_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("dsa_prologue.cu")


def get_dsa_fused_prologue_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for `dsa_fused_prologue`."""
    return [
        CudaAotSpec(
            op_name="dsa_fused_prologue",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 fused 4-CTA/token DSA prologue with PDL "
                "(q_c/kv_c RMSNorm + MLA FP8_E4M3/FP8_DS_MLA/BF16 cache insert + "
                "Indexer K LayerNorm & FP8/MXFP4 block-planar insert + vectorized topk -1 fill)"
            ),
        ),
    ]
