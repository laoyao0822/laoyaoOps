"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs for MLA KV cache ops.

Provides `get_mla_kv_cache_aot_specs()` returning the 6 `CudaAotSpec` build units:
- `mla_kv_cache_insert` x (`bf16`, `fp8_e4m3`, `fp8_ds_mla`)
- `mla_kv_gather_upconvert` x (`bf16`, `fp8_e4m3`, `fp8_ds_mla`)
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = ["get_mla_kv_cache_aot_specs"]

_CU_PATH = Path(__file__).resolve().with_name("mla_kv_cache.cu")

_FORMATS: tuple[tuple[str, int, str], ...] = (
    ("bf16", 0, "BF16"),
    ("fp8_e4m3", 1, "FP8 E4M3"),
    ("fp8_ds_mla", 2, "FlashMLA FP8_DS_MLA"),
)


def get_mla_kv_cache_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `mla_kv_cache_insert` and `mla_kv_gather_upconvert`."""
    src = str(_CU_PATH)
    specs: list[CudaAotSpec] = []
    for fmt_key, fmt_id, fmt_label in _FORMATS:
        specs.append(
            CudaAotSpec(
                op_name="mla_kv_cache_insert",
                static_key=canonicalize_key(kv_format=fmt_key),
                source_path=src,
                extra_nvcc_flags=(
                    "-DLAOYAO_MLA_CACHE_OP=0",
                    f"-DLAOYAO_MLA_KV_FMT={fmt_id}",
                ),
                description=(
                    f"Blackwell SM100/SM103 MLA paged KV cache insert ({fmt_label}; "
                    f"single-layer & grouped multi-layer, int32/int64 slots, custom byte strides)"
                ),
            )
        )
    for fmt_key, fmt_id, fmt_label in _FORMATS:
        specs.append(
            CudaAotSpec(
                op_name="mla_kv_gather_upconvert",
                static_key=canonicalize_key(kv_format=fmt_key),
                source_path=src,
                extra_nvcc_flags=(
                    "-DLAOYAO_MLA_CACHE_OP=1",
                    f"-DLAOYAO_MLA_KV_FMT={fmt_id}",
                ),
                description=(
                    f"Blackwell SM100/SM103 MLA paged KV gather & upconvert to BF16 ({fmt_label}; "
                    f"O(1) token_to_seq lookup, custom byte strides)"
                ),
            )
        )
    return specs
