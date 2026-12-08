"""Blackwell SM100/SM103 DSA Prologue & Indexer KV/Q AOT specifications (P2-01..P2-04)."""

from __future__ import annotations

from laoyao_ops._core.registry import CudaAotSpec
from laoyao_ops.kernels.sm100.mla_dsa.prologue.dsa_prologue import (
    get_dsa_fused_prologue_aot_specs,
)
from laoyao_ops.kernels.sm100.mla_dsa.prologue.indexer_kv_ops import (
    get_dsa_indexer_kv_ops_aot_specs,
)


def get_dsa_prologue_aot_specs() -> list[CudaAotSpec]:
    """Return all 4 Phase 2 DSA prologue & indexer KV/Q offline CUDA AOT specs."""
    return [
        *get_dsa_fused_prologue_aot_specs(),
        *get_dsa_indexer_kv_ops_aot_specs(),
    ]


__all__ = [
    "get_dsa_fused_prologue_aot_specs",
    "get_dsa_indexer_kv_ops_aot_specs",
    "get_dsa_prologue_aot_specs",
]
