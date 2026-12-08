"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `dsa_topk_select`."""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_dsa_topk_select_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("topk_select.cu")


def get_dsa_topk_select_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `dsa_topk_select` (FP32 and BF16 logits)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="dsa_topk_select",
            static_key=canonicalize_key(dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_TOPK_BF16=0",),
            description=(
                "Blackwell SM100/SM103 NaN-safe deterministic per-row Top-K selection "
                "(SM103 DSMEM cluster CS=2/4/8 for small-batch + 1-CTA radix select, FP32)"
            ),
        ),
        CudaAotSpec(
            op_name="dsa_topk_select",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_TOPK_BF16=1",),
            description=(
                "Blackwell SM100/SM103 NaN-safe deterministic per-row Top-K selection "
                "(SM103 DSMEM cluster CS=2/4/8 for small-batch + 1-CTA radix select, BF16)"
            ),
        ),
    ]
