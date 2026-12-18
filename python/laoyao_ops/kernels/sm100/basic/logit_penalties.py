"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `apply_logit_penalties`.

Provides:
- `get_logit_penalties_aot_specs()`: returns 2 `CudaAotSpec` build units compiled via
  `nvcc` into `liblaoyao_ops.so` with TVM-FFI exports:
  1. `apply_logit_penalties[dtype=bf16]`
  2. `apply_logit_penalties[dtype=fp32]`
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_CU_PATH = Path(__file__).resolve().with_name("logit_penalties.cu")


def get_logit_penalties_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `apply_logit_penalties` (BF16 and FP32)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="apply_logit_penalties",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_LOGIT_PENALTIES_BF16=1",),
            description=(
                "Blackwell SM100/SM103 sparse-CSR repetition/frequency/presence penalties + "
                "race-free min_tokens EOS masking (BF16, 2D/3D, in-place, skew-resilient, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="apply_logit_penalties",
            static_key=canonicalize_key(dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_LOGIT_PENALTIES_BF16=0",),
            description=(
                "Blackwell SM100/SM103 sparse-CSR repetition/frequency/presence penalties + "
                "race-free min_tokens EOS masking (FP32, 2D/3D, in-place, skew-resilient, PDL)"
            ),
        ),
    ]


get_aot_specs = get_logit_penalties_aot_specs

__all__ = [
    "get_logit_penalties_aot_specs",
    "get_aot_specs",
]
