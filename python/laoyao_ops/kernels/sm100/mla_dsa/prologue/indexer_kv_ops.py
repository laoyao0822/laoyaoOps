"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for DSA Indexer KV & Q ops.

Provides `get_dsa_indexer_kv_ops_aot_specs()` returning the 3 `CudaAotSpec` build units:
- `dsa_indexer_k_quant_insert` (P2-02)
- `dsa_indexer_k_gather`       (P2-03)
- `dsa_indexer_q_quant_fold`   (P2-04)

Compiled via `nvcc -arch=sm_103a` into `liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_dsa_indexer_kv_ops_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("indexer_kv_ops.cu")


def get_dsa_indexer_kv_ops_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for Indexer K quant/insert, K gather, and Q quant/fold."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="dsa_indexer_k_quant_insert",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_INDEXER_OP=0",),
            description=(
                "Blackwell SM100/SM103 standalone DSA Indexer K LayerNorm + FP8_E4M3/MXFP4 "
                "quantization + block-planar paged insert + optional topk -1 fill (PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="dsa_indexer_k_gather",
            static_key=canonicalize_key(mode="paged"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_INDEXER_OP=1",),
            description=(
                "Blackwell SM100/SM103 high-bandwidth vectorized uint4 gather from paged "
                "block-planar FP8_E4M3/MXFP4 Indexer K cache with arbitrary block_stride_bytes (PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="dsa_indexer_q_quant_fold",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_DSA_INDEXER_OP=2",),
            description=(
                "Blackwell SM100/SM103 DSA Indexer Q per-head FP8_E4M3 (with UE8M0 scale fold) "
                "and MXFP4 quantization with in-kernel padded_num_heads zeroing (PDL)"
            ),
        ),
    ]
