"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `lamport_all_gather_mxfp8`.

Provides `get_lamport_ag_mxfp8_aot_specs()` returning the standalone native joint
MXFP8 AllGather `CudaAotSpec` build unit (`lamport_all_gather_mxfp8[]`), reusing
`LamportCommBuffer` for zero-copy MNNVL NVLink/NVSwitch communication.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_lamport_ag_mxfp8_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("lamport_ag_mxfp8.cu")


def get_lamport_ag_mxfp8_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for Blackwell SM100/SM103 native joint MXFP8 AllGather."""
    return [
        CudaAotSpec(
            op_name="lamport_all_gather_mxfp8",
            static_key=canonicalize_key(),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 native joint MXFP8 AllGather: FP8 E4M3FN + linear UE8M0 "
                "scales -> Direct 3-stage multicast + Large 1-Hop Latin-Square TMA / 2-Lane Ring, "
                "optional in-place SWIZZLE_32_4_4 (zero-padded) & fused dst_row_indices Direct-Scatter "
                "(world_size in {2,4,6,8}, LamportCommBuffer interop, PDL, CUDA Graph safe)"
            ),
        ),
    ]
