"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `pcp_dsa_ws_scatter_persist`.

Provides `get_pcp_dsa_ws_aot_specs()` returning the standalone fused PCP DSA workspace
scatter + PDL-chained owned-page persist `CudaAotSpec` build unit
(`pcp_dsa_ws_scatter_persist[]`).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_pcp_dsa_ws_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("pcp_dsa_ws.cu")


def get_pcp_dsa_ws_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for Blackwell SM100/SM103 fused PCP DSA WS scatter + persist."""
    return [
        CudaAotSpec(
            op_name="pcp_dsa_ws_scatter_persist",
            static_key=canonicalize_key(),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 fused PCP DSA workspace scatter (MLA + optional indexer "
                "data/scale) + PDL-chained L2-hot owned-page persist (int32/int64 indices, "
                "arbitrary byte layouts, CUDA Graph safe)"
            ),
        ),
    ]
