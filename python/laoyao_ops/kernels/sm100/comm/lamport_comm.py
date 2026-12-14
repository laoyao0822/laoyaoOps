"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for MNNVL Lamport AG / RS.

Provides `get_lamport_comm_aot_specs()` returning 4 `CudaAotSpec` build units:
- `lamport_all_gather[]`: dtype-agnostic 128-bit bitwise 3-stage Lamport AllGather
  (BF16 / FP16 / FP32, NVSwitch `multimem.st` + P2P unicast, PDL, auto-chunked).
- `lamport_reduce_scatter[dtype=bf16|fp16|fp32]`: 3-stage Lamport P2P ReduceScatter
  with FP32 accumulation, PDL, and auto-chunking.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["SUPPORTED_WORLD_SIZES", "get_lamport_comm_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("lamport_comm.cu")
SUPPORTED_WORLD_SIZES: tuple[int, ...] = (2, 4, 6, 8)

_RS_DTYPES: tuple[tuple[str, int], ...] = (
    ("bf16", 0),
    ("fp16", 1),
    ("fp32", 2),
)


def get_lamport_comm_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for MNNVL Lamport AllGather & ReduceScatter."""
    src = str(_CU_PATH)
    specs: list[CudaAotSpec] = [
        CudaAotSpec(
            op_name="lamport_all_gather",
            static_key=canonicalize_key(),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_LAMPORT_OP=0",),
            description=(
                "Blackwell SM100/SM103 MNNVL Lamport AllGather: 3-stage Direct multicast + "
                "Large 2-Lane Pipelined TMA Ring + optional fused Direct-Scatter "
                "(BF16/FP16/FP32, world_size in {2,4,6,8}, PDL)"
            ),
        ),
    ]
    for dtype_key, dtype_id in _RS_DTYPES:
        specs.append(
            CudaAotSpec(
                op_name="lamport_reduce_scatter",
                static_key=canonicalize_key(dtype=dtype_key),
                source_path=src,
                extra_nvcc_flags=(
                    "-DLAOYAO_LAMPORT_OP=1",
                    f"-DLAOYAO_LAMPORT_DTYPE={dtype_id}",
                ),
                description=(
                    f"Blackwell SM100/SM103 3-stage lock-free MNNVL Lamport ReduceScatter ({dtype_key}, "
                    "FP32 accumulate, world_size in {2,4,6,8}, P2P one-shot, PDL)"
                ),
            )
        )
    return specs
