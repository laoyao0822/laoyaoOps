"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for HiSparse operators.

Provides `get_hisparse_aot_specs()` returning the 4 `CudaAotSpec` build units:
- `hisparse_resolve_residency`: GPU resident + hot-LRU resolution & per-row compact miss plan
- `hisparse_invalidate_written_slots`: multi-group hot-cache slot invalidation
- `hisparse_gather_compact`: UVA Host->GPU compact miss gather (`__ldcg`/`__stcg` 128-bit)
- `hisparse_gather_plan`: UVA Host->GPU masked staging plan gather (`__ldcg`/`__stcg` 128-bit)
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_hisparse_aot_specs"]

_DIR = Path(__file__).resolve().parent
_RESOLVE_CU = _DIR / "resolve_residency.cu"
_GATHER_CU = _DIR / "uva_gather.cu"


def get_hisparse_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for all 4 HiSparse operators."""
    return [
        CudaAotSpec(
            op_name="hisparse_resolve_residency",
            static_key=canonicalize_key(),
            source_path=str(_RESOLVE_CU),
            extra_nvcc_flags=("-DLAOYAO_HISPARSE_OP=0",),
            description=(
                "Blackwell SM100/SM103 HiSparse fused GPU-resident + on-chip SMEM "
                "hot-LRU residency resolver with per-row compact miss plan & PDL"
            ),
        ),
        CudaAotSpec(
            op_name="hisparse_invalidate_written_slots",
            static_key=canonicalize_key(),
            source_path=str(_RESOLVE_CU),
            extra_nvcc_flags=("-DLAOYAO_HISPARSE_OP=1",),
            description=(
                "Blackwell SM100/SM103 HiSparse multi-group SMEM hash-set written-slot "
                "invalidator with vectorized 128-bit dgi scan & PDL"
            ),
        ),
        CudaAotSpec(
            op_name="hisparse_gather_compact",
            static_key=canonicalize_key(),
            source_path=str(_GATHER_CU),
            extra_nvcc_flags=("-DLAOYAO_HISPARSE_GATHER_OP=0",),
            description=(
                "Blackwell SM100/SM103 HiSparse UVA pinned-Host->GPU compact miss gather "
                "(1 warp/row, 128-bit ldcg/stcg, CUDA Graph safe, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="hisparse_gather_plan",
            static_key=canonicalize_key(),
            source_path=str(_GATHER_CU),
            extra_nvcc_flags=("-DLAOYAO_HISPARSE_GATHER_OP=1",),
            description=(
                "Blackwell SM100/SM103 HiSparse UVA pinned-Host->GPU masked staging plan "
                "gather (1 warp/row, 128-bit ldcg/stcg, CUDA Graph safe, PDL)"
            ),
        ),
    ]
