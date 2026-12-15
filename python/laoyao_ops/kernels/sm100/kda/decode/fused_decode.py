"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `kda_fused_decode`.

Provides:
- `get_kda_fused_decode_aot_specs()`: returns the 4 `CudaAotSpec` build units
  (`state_dtype in {"fp32", "bf16"}` x BF16 / direct OCP MXFP8 output) compiled via
  `nvcc -arch=sm_103a` into `liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_kda_fused_decode_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("fused_decode.cu")


def get_kda_fused_decode_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `kda_fused_decode` (FP32/BF16 state x BF16/MXFP8 out)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="kda_fused_decode",
            static_key=canonicalize_key(state_dtype="fp32"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=0",),
            description=(
                "Blackwell SM100/SM103 fused 1-step KDA decode (optional f_b_proj MMA + "
                "conv1d SiLU + KDA gate + L2Norm + delta-rule recurrence + sigmoid RMSNorm, "
                "FP32 ssm_state, BF16 out)"
            ),
        ),
        CudaAotSpec(
            op_name="kda_fused_decode",
            static_key=canonicalize_key(state_dtype="bf16"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=1",),
            description=(
                "Blackwell SM100/SM103 fused 1-step KDA decode (optional f_b_proj MMA + "
                "conv1d SiLU + KDA gate + L2Norm + delta-rule recurrence + sigmoid RMSNorm, "
                "BF16 ssm_state, BF16 out)"
            ),
        ),
        CudaAotSpec(
            op_name="kda_fused_decode",
            static_key=canonicalize_key(state_dtype="fp32", out_dtype="mxfp8"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=0", "-DLAOYAO_KDA_OUT_MXFP8=1"),
            description=(
                "Blackwell SM100/SM103 fused 1-step KDA decode (FP32 ssm_state, "
                "direct OCP MXFP8 E4M3FN + UE8M0 SWIZZLE_32_4_4/linear epilogue)"
            ),
        ),
        CudaAotSpec(
            op_name="kda_fused_decode",
            static_key=canonicalize_key(state_dtype="bf16", out_dtype="mxfp8"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_KDA_STATE_BF16=1", "-DLAOYAO_KDA_OUT_MXFP8=1"),
            description=(
                "Blackwell SM100/SM103 fused 1-step KDA decode (BF16 ssm_state, "
                "direct OCP MXFP8 E4M3FN + UE8M0 SWIZZLE_32_4_4/linear epilogue)"
            ),
        ),
    ]
