"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `attn_residual` and `attn_residual_mxfp8_quant`.

Provides `get_attn_res_aot_specs()` returning 6 `CudaAotSpec` build units
compiled via `nvcc -gencode=arch=compute_103a,code=sm_103a` into `liblaoyao_ops.so`:
  - `attn_residual` (BF16 output):
      1. `hidden_size="dynamic"` (MODE 0): universal dynamic-H kernel (any H % 8 == 0,
         0 <= nvb <= 255, full delta/block_write_idx/aux_out/out_norm_w).
      2. `hidden_size=7168, phase="decode"` (MODE 1): adaptive C=7 / C=4
         128-bit scatter-reduce cooperative cluster kernel for low-latency small-T.
      3. `hidden_size=7168, phase="prefill"` (MODE 2): adaptive persistent warp-specialized
         1D TMA + Blackwell TMEM online-softmax kernel.
  - `attn_residual_mxfp8_quant` (fused OCP MXFP8 1x32 UE8M0 RCEIL output + optional BF16):
      4. `hidden_size="dynamic"` (MODE 0): universal dynamic-H kernel (any H % 32 == 0,
         0 <= nvb <= 255, linear & SWIZZLE_32_4_4 in-kernel zero-padding).
      5. `hidden_size=7168, phase="decode"` (MODE 1): adaptive C=7 / C=4 cluster kernel
         with zero-SMEM warp-native MXFP8 epilogue & DSMEM-overlapped padding zeroing.
      6. `hidden_size=7168, phase="prefill"` (MODE 2): adaptive nvb==0 v8 + persistent
         1D TMA + TMEM kernel with warp-native MXFP8 epilogue & zero-CTA padding zeroing.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["HIDDEN_SIZE", "MAX_NVB", "DYNAMIC_MAX_NVB", "get_attn_res_aot_specs"]

HIDDEN_SIZE: int = 7168
MAX_NVB: int = 8
DYNAMIC_MAX_NVB: int = 255

_CU_PATH = Path(__file__).resolve().with_name("attn_res.cu")
_MXFP8_CU_PATH = Path(__file__).resolve().with_name("attn_res_mxfp8.cu")


def get_attn_res_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `attn_residual` and `attn_residual_mxfp8_quant`."""
    src = str(_CU_PATH)
    src_mxfp8 = str(_MXFP8_CU_PATH)
    return [
        CudaAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=0",),
            description=(
                "Kimi-K3 AttnRes Universal Dynamic-H CUDA AOT (any H % 8 == 0, dynamic T/NB/nvb in 0..255, "
                "fused delta/delta2/block_write_idx/aux_out/optional out_norm_w, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="decode"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=1", "--use_fast_math"),
            description=(
                "Kimi-K3.1 AttnRes Decode CUDA AOT (adaptive C=7/4 scatter-reduce cluster, 128-bit v4, "
                "H=7168, compile-time N=1..9, fused delta/delta2/block_write_idx/aux_out/optional out_norm_w, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="prefill"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=2", "--use_fast_math"),
            description=(
                "Kimi-K3.1 AttnRes Prefill CUDA AOT (adaptive persistent 1D TMA + TMEM online-softmax, "
                "H=7168, 2-CTA/SM NC=2 + 1-CTA/SM NC=3/4/5, compile-time N=1..9, fused delta/delta2/snapshots/out_norm, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="attn_residual_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            source_path=src_mxfp8,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=0",),
            description=(
                "Kimi-K3 AttnRes + MXFP8 Universal Dynamic-H CUDA AOT (any H % 32 == 0, dynamic T/NB/nvb in 0..255, "
                "linear & SWIZZLE_32_4_4 zero-pad, optional out_norm_w/return_bf16/delta/delta2/snapshots, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="attn_residual_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="decode"),
            source_path=src_mxfp8,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=1", "--use_fast_math"),
            description=(
                "Kimi-K3.1 AttnRes + MXFP8 Decode CUDA AOT (adaptive C=7/4 scatter-reduce cluster, H=7168, "
                "compile-time N=1..9, DSMEM-overlapped non-FTZ MXFP8 + SWIZZLE_32_4_4 zero-pad, optional return_bf16, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="attn_residual_mxfp8_quant",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="prefill"),
            source_path=src_mxfp8,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=2", "--use_fast_math"),
            description=(
                "Kimi-K3.1 AttnRes + MXFP8 Prefill CUDA AOT (adaptive nvb=0 14w/7w v8 + persistent 1D TMA + TMEM, "
                "H=7168, compile-time N=1..9, fused-hw non-FTZ MXFP8 + SWIZZLE_32_4_4 zero-pad, optional return_bf16, PDL)"
            ),
        ),
    ]
