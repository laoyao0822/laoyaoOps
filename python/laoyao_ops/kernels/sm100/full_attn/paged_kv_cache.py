"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for GQA paged KV cache insert.

Provides `get_paged_kv_cache_aot_specs()` returning the 2 `CudaAotSpec` build units:
- `paged_kv_cache_insert[mode=copy]`: pure streaming copy (256b/128b, PDL)
- `paged_kv_cache_insert[mode=fused]`: fused K-RMSNorm + RoPE + optional v_scale + insert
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
        "Blackwell SM100/SM103 GQA paged KV cache streaming copy "
        "(single-layer & grouped multi-layer, strided views, int32/int64 slots, PDL)",
    ),
    (
        "fused",
        1,
        "Blackwell SM100/SM103 GQA paged KV cache fused K-RMSNorm + RoPE + v_scale + insert "
        "(single-layer & grouped multi-layer, zero SMEM on D in {64, 128} & generic D%8==0, PDL)",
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
