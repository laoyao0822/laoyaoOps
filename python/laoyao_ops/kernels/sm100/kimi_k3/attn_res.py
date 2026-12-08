"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for `attn_residual`.

Provides `get_attn_res_aot_specs()` returning the 3 `CudaAotSpec` build units
compiled via `nvcc -gencode=arch=compute_103a,code=sm_103a` into `liblaoyao_ops.so`:
  1. `hidden_size="dynamic"` (MODE 0): universal dynamic-H kernel (any H % 8 == 0,
     0 <= nvb <= 255, full delta/block_write_idx/aux_out/out_norm_w).
  2. `hidden_size=7168, phase="decode"` (MODE 1): adaptive C=7 / C=4
     128-bit scatter-reduce cooperative cluster kernel for low-latency small-T.
  3. `hidden_size=7168, phase="prefill"` (MODE 2): adaptive persistent warp-specialized
     1D TMA + Blackwell TMEM online-softmax kernel (ported & enhanced from vLLM).
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["HIDDEN_SIZE", "MAX_NVB", "DYNAMIC_MAX_NVB", "get_attn_res_aot_specs"]

HIDDEN_SIZE: int = 7168
MAX_NVB: int = 8
DYNAMIC_MAX_NVB: int = 255

_CU_PATH = Path(__file__).resolve().with_name("attn_res.cu")


def get_attn_res_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `attn_residual` (dynamic, decode, prefill)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size="dynamic"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=0",),
            description=(
                "Kimi-K3 AttnRes Universal Dynamic-H CUDA AOT (any H % 8 == 0, dynamic T/NB/nvb in 0..255, "
                "fused delta/block_write_idx/aux_out/optional out_norm_w, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="decode"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=1", "--use_fast_math"),
            description=(
                "Kimi-K3.1 AttnRes Decode CUDA AOT (adaptive C=7/4 scatter-reduce cluster, 128-bit v4, "
                "H=7168, compile-time N=1..9, fused delta/block_write_idx/aux_out/optional out_norm_w, PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="attn_residual",
            static_key=canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="prefill"),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_ATTN_RES_MODE=2", "--use_fast_math"),
            description=(
                "Kimi-K3.1 AttnRes Prefill CUDA AOT (adaptive persistent 1D TMA + TMEM online-softmax, "
                "H=7168, 2-CTA/SM NC=2 + 1-CTA/SM NC=3/4/5, compile-time N=1..9, fused delta/snapshots/out_norm, PDL)"
            ),
        ),
    ]
