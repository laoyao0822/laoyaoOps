"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `sparse_mla_index_remap`."""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_sparse_mla_index_remap_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("index_remap.cu")


def get_sparse_mla_index_remap_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `sparse_mla_index_remap`."""
    return [
        CudaAotSpec(
            op_name="sparse_mla_index_remap",
            static_key=canonicalize_key(),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 PDL-enabled sparse MLA Top-K logical-to-physical "
                "index remap with optional order-preserving SMEM prefix compaction"
            ),
        ),
    ]
