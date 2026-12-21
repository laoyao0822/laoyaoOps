"""Blackwell SM100/SM103 Offline CUDA AOT specification for fused MoE Router GEMM + Top-K Routing.

Provides:
- `moe_router_gemm_topk_workspace_bytes(...)`: exact scratchpad upper bound (pure Python, zero cutlass).
- `get_moe_router_gemm_topk_aot_specs()`: single `CudaAotSpec` build unit (`moe_router_gemm_topk[dtype=bf16]`)
  compiling `router_gemm_topk.cu` offline for SM100/SM103 with TVM-FFI export.
"""

from __future__ import annotations

from pathlib import Path

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

_BK = 64
_MAX_SPLIT_K = 56
_MAX_PARTIALS_BYTES = 32 * 1024 * 1024


def moe_router_gemm_topk_workspace_bytes(
    m: int,
    n: int,
    k: int,
    top_k: int,
    weight_mode: int,
    sm_count: int,
    max_ctas: int = 0,
) -> int:
    """Return a tight byte upper bound for the L2-hot FP32 partials scratchpad `[split_k, M, N]`."""
    del top_k
    if m <= 0 or n <= 0:
        return 256

    cta_cap = min(max_ctas, sm_count) if (max_ctas > 0 and max_ctas < sm_count) else sm_count
    cta_cap = max(1, cta_cap)

    k_tiles = (k + _BK - 1) // _BK if k > 0 else 0
    max_sk_k = min(_MAX_SPLIT_K, k_tiles // 2) if k_tiles >= 4 else 1

    if weight_mode == 2:
        min_base = (n + 127) // 128
    elif n <= 64 or cta_cap < 2:
        min_base = (n + 63) // 64
    else:
        min_base = (n + 127) // 128

    row_bytes = m * n * 4
    sk_by_mem = max(1, _MAX_PARTIALS_BYTES // max(row_bytes, 1))
    sk_by_cta = max(1, cta_cap // max(min_base, 1))
    sk_upper = 1 if k == 0 else min(max_sk_k, sk_by_cta, sk_by_mem)
    return max(256, sk_upper * row_bytes)


def moe_router_gemm_topk_counter_bytes(
    m: int,
    weight_mode: int,
    tma_ok: bool,
) -> int:
    """Return exact byte upper bound for self-resetting per-M-tile arrival counters `[num_m_tiles, 4] u32`."""
    if m <= 0:
        return 256
    if not tma_ok:
        min_tile_m = 1 if m == 1 else 4
    elif weight_mode == 2:
        min_tile_m = 8
    else:
        min_tile_m = 16
    max_m_tiles = (m + min_tile_m - 1) // min_tile_m
    return max(256, max_m_tiles * 16)


def get_moe_router_gemm_topk_aot_specs() -> list[CudaAotSpec]:
    """Return the offline CUDA AOT spec for single-launch fused `moe_router_gemm_topk`."""
    return [
        CudaAotSpec(
            op_name="moe_router_gemm_topk",
            static_key=canonicalize_key(dtype="bf16"),
            source_path=str(Path(__file__).resolve().with_name("router_gemm_topk.cu")),
            description=(
                "Blackwell SM100/SM103 single-launch fused MoE Router GEMM + Top-K Routing "
                "(BF16 / BF16x2 / exact 24-bit FP32 3xBF16 tcgen05 + low-M SIMT, persistent max_ctas, "
                "lock-free last-CTA vectorized Top-K fusion, sigmoid/softmax, grouped, is_padding, PDL)"
            ),
        )
    ]


get_aot_specs = get_moe_router_gemm_topk_aot_specs
