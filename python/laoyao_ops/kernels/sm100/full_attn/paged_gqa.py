"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs & launch planner for `paged_gqa_fwd`.

Provides:
- `paged_gqa_workspace_bytes(...)`: exact workspace byte requirement matching `paged_gqa.cu`.
- `paged_gqa_launch_config(...)`: deterministic CUDA-Graph-safe `(bm, num_splits, workspace_bytes)`
  planner (window-aware Split-KV, zero host `.item()`).
- `get_paged_gqa_aot_specs()`: returns the 2 `CudaAotSpec` build units
  (`dtype="bf16", head_dim=64` and `dtype="bf16", head_dim=128`) compiled via `nvcc`
  into `liblaoyao_ops.so` with TVM-FFI exports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from laoyao_ops._core.registry import CudaAotSpec, canonicalize_key

__all__ = [
    "paged_gqa_workspace_bytes",
    "paged_gqa_launch_config",
    "get_paged_gqa_aot_specs",
]

_CU_PATH = Path(__file__).resolve().with_name("paged_gqa.cu")
_BM = 128
_BN = 64
_MAX_SPLITS = 64
_VARLEN_HDR_BYTES = 16
_VARLEN_TILE_META_BYTES = 16


def _align_up_256(x: int) -> int:
    return (x + 255) & ~255


def paged_gqa_workspace_bytes(
    *,
    batch_size: int,
    total_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    bm: int = _BM,
    num_splits: int = 1,
    is_varlen: bool = False,
) -> int:
    """Return exact uint8 workspace byte size required by `paged_gqa.cu`."""
    if batch_size <= 0 or total_tokens <= 0:
        return 0
    ws_off = 0
    if is_varlen:
        gqa = num_q_heads // num_kv_heads
        max_varlen_tiles = (total_tokens * gqa + (bm - 1) * batch_size) // bm
        ws_off = _align_up_256(ws_off + _VARLEN_HDR_BYTES)
        ws_off = _align_up_256(ws_off + max_varlen_tiles * _VARLEN_TILE_META_BYTES)
    if num_splits > 1:
        total_rows = total_tokens * num_q_heads
        ws_off = _align_up_256(ws_off + total_rows * num_splits * head_dim * 4)
        ws_off = _align_up_256(ws_off + total_rows * num_splits * 4)
    return (ws_off + 256) if ws_off > 0 else 0


def paged_gqa_launch_config(
    *,
    batch_size: int,
    total_tokens: int,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_blocks: int,
    page_size: int,
    sliding_window: Optional[int],
    causal: bool,
    is_varlen: bool,
    max_q_len: Optional[int],
    sm_count: int,
) -> tuple[int, int, int]:
    """Return deterministic, CUDA-Graph-safe `(bm, num_splits, workspace_bytes)`.

    Uses only host-visible shape metadata (never reads GPU `seq_lens` or `cu_seqlens_q`).
    Window-aware: caps estimated active KV span by `sliding_window` so SWA does not
    over-split into empty CTAs when `max_blocks * page_size >> sliding_window`.
    """
    if batch_size <= 0 or total_tokens <= 0:
        return _BM, 1, 0

    bm = _BM
    gqa = num_q_heads // num_kv_heads

    if not is_varlen:
        m_req = q_len * gqa
        num_m_tiles = (m_req + bm - 1) // bm
        base_ctas = batch_size * num_kv_heads * num_m_tiles
        q_per_cta = min(q_len, (bm + gqa - 1) // gqa + 1)
    else:
        est_m_tiles = max(batch_size, (total_tokens * gqa + bm - 1) // bm)
        base_ctas = est_m_tiles * num_kv_heads
        est_q = (
            max_q_len
            if (max_q_len is not None and max_q_len > 0)
            else max(1, (total_tokens + batch_size - 1) // batch_size)
        )
        q_per_cta = min(est_q, (bm + gqa - 1) // gqa + 1)

    max_possible_kv = max_blocks * page_size
    if sliding_window is not None and sliding_window > 0:
        if causal:
            win_span = sliding_window + max(0, q_per_cta - 1)
        else:
            win_span = 2 * sliding_window - 1 + max(0, q_per_cta - 1)
        eff_kv = min(max_possible_kv, win_span)
    else:
        eff_kv = max_possible_kv

    k_tiles = (eff_kv + _BN - 1) // _BN
    num_splits = 1

    # D=64 runs 2 CTAs/SM (target 2*sm_count CTAs); D=128 runs 1 CTA/SM (target sm_count CTAs).
    target_ctas = (sm_count * 2) if head_dim == 64 else sm_count
    if base_ctas < target_ctas and k_tiles >= 2:
        max_wave_splits = max(1, target_ctas // max(1, base_ctas))
        min_tiles_per_split = 1 if base_ctas <= max(1, sm_count // 4) else 4
        max_by_work = max(1, k_tiles // min_tiles_per_split)
        max_useful = min(_MAX_SPLITS, k_tiles, max_wave_splits, max_by_work)
        if max_useful > 1:
            tps = (k_tiles + max_useful - 1) // max_useful
            num_splits = max(1, (k_tiles + tps - 1) // tps)

    ws_bytes = paged_gqa_workspace_bytes(
        batch_size=batch_size,
        total_tokens=total_tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        bm=bm,
        num_splits=num_splits,
        is_varlen=is_varlen,
    )
    return bm, num_splits, ws_bytes


def get_paged_gqa_aot_specs() -> list[CudaAotSpec]:
    """Return offline CUDA AOT specs for `paged_gqa_fwd` (BF16 head_dim=64 and head_dim=128)."""
    src = str(_CU_PATH)
    return [
        CudaAotSpec(
            op_name="paged_gqa_fwd",
            static_key=canonicalize_key(dtype="bf16", head_dim=64),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_PAGED_GQA_HEAD_DIM=64",),
            description=(
                "Blackwell SM100/SM103 Paged GQA & Sliding-Window Attention Forward "
                "(BF16, head_dim=64: warp-specialized tcgen05.mma M=128 2-CTA/SM 256-col TMEM, "
                "5-stage SW128 async KV pipeline, double-buffered S/P, window-aware Split-KV + PDL)"
            ),
        ),
        CudaAotSpec(
            op_name="paged_gqa_fwd",
            static_key=canonicalize_key(dtype="bf16", head_dim=128),
            source_path=src,
            extra_nvcc_flags=("-DLAOYAO_PAGED_GQA_HEAD_DIM=128",),
            description=(
                "Blackwell SM100/SM103 Paged GQA & Sliding-Window Attention Forward "
                "(BF16, head_dim=128: warp-specialized tcgen05.mma M=128 1-CTA/SM 512-col TMEM, "
                "5-stage SW128 async KV pipeline, double-buffered S/P, window-aware Split-KV + PDL)"
            ),
        ),
    ]
