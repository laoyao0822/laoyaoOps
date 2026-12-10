"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for GQA paged KV cache insert.

Provides `get_paged_kv_cache_aot_specs()` returning the 4 `CudaAotSpec` build units:
- `paged_kv_cache_insert[mode=copy]`: pure BF16 streaming copy (256b/128b, PDL)
- `paged_kv_cache_insert[mode=fused]`: fused K-RMSNorm + RoPE + optional v_scale + BF16 insert
- `paged_kv_cache_insert[mode=copy_fp8]`: BF16 -> FP8 E4M3 quantized streaming copy (256b->128b, PDL)
- `paged_kv_cache_insert[mode=fused_fp8]`: fused K-RMSNorm + RoPE + optional v_scale + FP8 E4M3 insert
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_paged_kv_cache_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("paged_kv_cache.cu")

_MODES: tuple[tuple[str, int, str], ...] = (
    (
        "copy",
        0,
        "Blackwell SM100/SM103 GQA paged KV cache BF16 streaming copy "
        "(single-layer & grouped multi-layer, strided views, int32/int64 slots, PDL)",
    ),
    (
        "fused",
        1,
        "Blackwell SM100/SM103 GQA paged KV cache BF16 fused K-RMSNorm + RoPE + v_scale + insert "
        "(single-layer & grouped multi-layer, zero SMEM on D in {64, 128} & generic D%8==0, PDL)",
    ),
    (
        "copy_fp8",
        2,
        "Blackwell SM100/SM103 GQA paged KV cache FP8 E4M3 quantized streaming copy "
        "(single-layer & grouped multi-layer, scalar/per-layer FP32 scales, strided views, PDL)",
    ),
    (
        "fused_fp8",
        3,
        "Blackwell SM100/SM103 GQA paged KV cache FP8 E4M3 fused K-RMSNorm + RoPE + v_scale + quant insert "
        "(single-layer & grouped multi-layer, scalar/per-layer FP32 scales, zero SMEM on D in {64, 128}, PDL)",
    ),
)


def get_paged_kv_cache_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `paged_kv_cache_insert`."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="paged_kv_cache_insert",
            static_key=canonicalize_key(mode=mode_key),
            source_path=src,
            extra_nvcc_flags=(f"-DLAOYAO_PAGED_KV_MODE={mode_id}",),
            description=desc,
        )
        for mode_key, mode_id, desc in _MODES
    ]
