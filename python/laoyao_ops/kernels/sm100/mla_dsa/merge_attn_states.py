"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `merge_attn_states`.

Provides `get_merge_attn_states_aot_specs()` returning the 2 `CudaAotSpec` build units
(`dtype="bf16"` and `dtype="fp32"`) compiled via `nvcc -arch=sm_103a` into
`liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_merge_attn_states_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("merge_attn_states.cu")


def get_merge_attn_states_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `merge_attn_states` (BF16 and FP32)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="merge_attn_states",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_MERGE_ATTN_FP32=0",),
            description=(
                "Blackwell SM100/SM103 vectorized LSE online-softmax merge_attn_states "
                "(BF16, 128-bit uint4 + fma.rn.f32x2, -inf/NaN safe, in-place safe)"
            ),
        ),
        CudaAotSpec(
            op_name="merge_attn_states",
            static_key=canonicalize_key(dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_MERGE_ATTN_FP32=1",),
            description=(
                "Blackwell SM100/SM103 vectorized LSE online-softmax merge_attn_states "
                "(FP32, 128-bit float4 + fma.rn.f32x2, -inf/NaN safe, in-place safe)"
            ),
        ),
    ]
