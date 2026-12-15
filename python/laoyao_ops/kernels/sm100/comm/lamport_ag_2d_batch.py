"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `lamport_all_gather_2d_batch`.

Provides `get_lamport_ag_2d_batch_aot_specs()` returning the standalone batched 2D-strided
NVSwitch multicast AllGather `CudaAotSpec` build unit (`lamport_all_gather_2d_batch[]`),
reusing `LamportCommBuffer` (`num_stages in {2, 3}`, `mc_base != 0`).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_lamport_ag_2d_batch_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("lamport_ag_2d_batch.cu")


def get_lamport_ag_2d_batch_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT spec for Blackwell SM100/SM103 batched 2D-strided MC AllGather."""
    return [
        CudaAotSpec(
            op_name="lamport_all_gather_2d_batch",
            static_key=canonicalize_key(),
            source_path=str(_CU_PATH),
            description=(
                "Blackwell SM100/SM103 persistent 24-CTA batched 2D-strided NVSwitch multicast "
                "AllGather (1..8 segments, per-tensor dim in {0, 1}, L1::no_allocate.L2::evict_first "
                "256-bit streaming, single fused NVSwitch exit barrier, LamportCommBuffer interop, "
                "PDL, CUDA Graph safe)"
            ),
        ),
    ]
