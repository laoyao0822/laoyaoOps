"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for MLA Q concat/quant and Value+Gate.

Provides `get_mla_q_value_aot_specs()` returning the 4 `CudaAotSpec` build units:
- `mla_q_concat_quant` x (`out_dtype="bf16"`, `out_dtype="fp8_e4m3"`)
- `mla_value_gate` x (`dtype="bf16"`, `dtype="bf16", out_dtype="mxfp8"`)
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = [
    "get_mla_q_value_aot_specs",
    "mla_value_gate_split_k",
    "mla_value_gate_workspace_elems",
]

_CU_PATH = Path(__file__).resolve().with_name("mla_q_value.cu")

_VALUE_GATE_BK = 64
_VALUE_GATE_MAX_SPLIT_K = 8


def mla_value_gate_split_k(t: int, h: int, k: int, v: int, sm_count: int) -> int:
    """Return Split-K factor for `mla_value_gate` (> 1 ONLY when smallest MMA grid < sm_count)."""
    if t <= 0 or h <= 0 or k <= 0 or v <= 0 or sm_count <= 0:
        return 1
    num_k_tiles = (k + _VALUE_GATE_BK - 1) // _VALUE_GATE_BK
    if num_k_tiles < 2:
        return 1
    base_grid = ((t + 15) // 16) * ((v + 63) // 64) * h
    if base_grid >= sm_count:
        return 1
    target = (sm_count + base_grid - 1) // base_grid
    return min(_VALUE_GATE_MAX_SPLIT_K, num_k_tiles, max(2, target))


def mla_value_gate_workspace_elems(t: int, h: int, k: int, v: int, sm_count: int) -> int:
    """Return FP32 workspace element count required by `mla_value_gate` Split-K."""
    sk = mla_value_gate_split_k(t, h, k, v, sm_count)
    return sk * t * h * v if sk > 1 else 0


def get_mla_q_value_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `mla_q_concat_quant` and `mla_value_gate`."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="mla_q_concat_quant",
            static_key=canonicalize_key(out_dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=(
                "-DLAOYAO_MLA_QV_OP=0",
                "-DLAOYAO_MLA_Q_FP8=0",
            ),
            description=(
                "Blackwell SM100/SM103 vectorized 256b/128b MLA query concat "
                "(q_nope + q_pe -> BF16, zero-copy strided transpose support)"
            ),
        ),
        CudaAotSpec(
            op_name="mla_q_concat_quant",
            static_key=canonicalize_key(out_dtype="fp8_e4m3"),
            source_path=src,
            extra_nvcc_flags=(
                "-DLAOYAO_MLA_QV_OP=0",
                "-DLAOYAO_MLA_Q_FP8=1",
            ),
            description=(
                "Blackwell SM100/SM103 fused vectorized 256b/128b MLA query concat + "
                "static FP8 E4M3FN quant (q_nope + q_pe -> FP8, zero-copy strided transpose support)"
            ),
        ),
        CudaAotSpec(
            op_name="mla_value_gate",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=(
                "-DLAOYAO_MLA_QV_OP=1",
                "-DLAOYAO_MLA_VG_MXFP8=0",
            ),
            description=(
                "Blackwell SM100/SM103 fused MLA value projection + sigmoid output gate "
                "(5th-gen tcgen05.mma + 3D TMA with adaptive (BT,BV) tiling + optional Split-K)"
            ),
        ),
        CudaAotSpec(
            op_name="mla_value_gate",
            static_key=canonicalize_key(dtype="bf16", out_dtype="mxfp8"),
            source_path=src,
            extra_nvcc_flags=(
                "-DLAOYAO_MLA_QV_OP=1",
                "-DLAOYAO_MLA_VG_MXFP8=1",
            ),
            description=(
                "Blackwell SM100/SM103 fused MLA value projection + optional sigmoid gate + "
                "OCP MXFP8 (E4M3FN + UE8M0 RCEIL SWIZZLE_32_4_4 / linear) direct epilogue"
            ),
        ),
    ]
