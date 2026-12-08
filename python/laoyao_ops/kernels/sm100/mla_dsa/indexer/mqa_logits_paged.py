"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dsa_indexer_mqa_logits_paged`.

Provides `get_dsa_mqa_logits_paged_aot_specs()` returning the 2 `CudaAotSpec` build units
(`kv_format="fp8_e4m3"` and `kv_format="mxfp4"`) compiled via `nvcc -arch=sm_103a` into
`liblaoyao_ops.so` with TVM-FFI exports (`RunDsaMqaLogitsPaged`).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("mqa_logits_paged.cu")

__all__ = ["get_dsa_mqa_logits_paged_aot_specs"]


def get_dsa_mqa_logits_paged_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `dsa_indexer_mqa_logits_paged` (FP8 E4M3 and MXFP4)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="dsa_indexer_mqa_logits_paged",
            static_key=canonicalize_key(kv_format="fp8_e4m3"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_MQA_FP4=0",),
            description=(
                "Blackwell SM100/SM103 DSA Indexer Paged Decode & Verify MQA Logits "
                "(FP8 E4M3 132B block-planar, verify-packed tcgen05 kind::f8f6f4 + 3D/4D SW128 TMA)"
            ),
        ),
        CudaAotSpec(
            op_name="dsa_indexer_mqa_logits_paged",
            static_key=canonicalize_key(kv_format="mxfp4"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_MQA_FP4=1",),
            description=(
                "Blackwell SM100/SM103 DSA Indexer Paged Decode & Verify MQA Logits "
                "(MXFP4 68B block-planar, verify-packed tcgen05 kind::mxf4.block_scale + 3D/4D SW64 TMA)"
            ),
        ),
    ]
