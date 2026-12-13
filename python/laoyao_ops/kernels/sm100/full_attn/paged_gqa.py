"""Blackwell SM100/SM103 offline-compiled CUDA AOT specs & launch planner for `paged_gqa_fwd`.

Provides:
- `paged_gqa_workspace_bytes(...)`: exact workspace byte requirement matching `paged_gqa.cu`.
- `paged_gqa_launch_config(...)`: deterministic CUDA-Graph-safe `(bm, num_splits, workspace_bytes)`
  planner (window-aware Split-KV, zero host `.item()`).
- `get_paged_gqa_aot_specs()`: returns the 4 `CudaAotSpec` build units
  (`dtype in {"bf16", "fp8_e4m3"}` x `head_dim in {64, 128}`) compiled via `nvcc`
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
_BM64 = 64
_BM128 = 128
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
    bm: int = _BM128,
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
        return _BM64, 1, 0

    gqa = num_q_heads // num_kv_heads
    if not is_varlen:
        m_req = q_len * gqa
        bm = _BM64 if m_req <= _BM64 else _BM128
        est_q = q_len
        base_ctas = batch_size * num_kv_heads * ((m_req + bm - 1) // bm)
    else:
        has_max_q = max_q_len is not None and max_q_len > 0
        est_q = max_q_len if has_max_q else max(1, (total_tokens + batch_size - 1) // batch_size)
        bm = _BM64 if (has_max_q and max_q_len * gqa <= _BM64) else _BM128
        base_ctas = max(batch_size, (total_tokens * gqa + bm - 1) // bm) * num_kv_heads
    q_per_cta = min(est_q, (bm + gqa - 1) // gqa + 1)

    max_possible_kv = max_blocks * page_size
    if sliding_window is not None and sliding_window > 0:
        win_span = (sliding_window if causal else 2 * sliding_window - 1) + max(0, q_per_cta - 1)
        eff_kv = min(max_possible_kv, win_span)
    else:
        eff_kv = max_possible_kv

    k_tiles = (eff_kv + _BN - 1) // _BN
    num_splits = 1

    # Split-KV occupancy targets & minimum work per split:
    #   D=64,  BM=64  -> 4 CTAs/SM (128 TMEM cols, 50/53 KiB SMEM)
    #   D=64,  BM=128 -> 2 CTAs/SM (256 TMEM cols, 99/65 KiB SMEM)
    #   D=128         -> split up to 1 CTA/SM (splitting above sm_count costs more in
    #                    FP32 D=128 partial_o + combine traffic than it gains in wave fill)
    split_target = sm_count * (4 if bm == _BM64 else 2) if head_dim == 64 else sm_count
    if base_ctas < split_target and k_tiles >= 2:
        max_wave_splits = max(1, split_target // max(1, base_ctas))
        min_tiles_per_split = 2 if base_ctas <= 8 else 4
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
    """Return offline CUDA AOT specs for `paged_gqa_fwd` (BF16 & FP8 E4M3, head_dim in {64, 128})."""
    src = str(_CU_PATH)
    specs: list[CudaAotSpec] = []
    for kv_dtype, fp8_flag, label in (
        ("bf16", 0, "BF16"),
        ("fp8_e4m3", 1, "FP8 E4M3 KV"),
    ):
        for head_dim in (64, 128):
            layout_desc = (
                "M=64 4-CTA/SM 128-col TMEM + M=128 2-CTA/SM 256-col TMEM"
                if head_dim == 64
                else (
                    "M=64 2-CTA/SM 256-col TMEM + M=128 2-CTA/SM 256-col TMEM"
                    if fp8_flag
                    else "M=64 2-CTA/SM 256-col TMEM + M=128 1-CTA/SM 512-col TMEM"
                )
            )
            specs.append(
                CudaAotSpec(
                    op_name="paged_gqa_fwd",
                    static_key=canonicalize_key(dtype=kv_dtype, head_dim=head_dim),
                    source_path=src,
                    extra_nvcc_flags=(
                        f"-DLAOYAO_PAGED_GQA_HEAD_DIM={head_dim}",
                        f"-DLAOYAO_PAGED_GQA_KV_FP8={fp8_flag}",
                    ),
                    description=(
                        f"Blackwell SM100/SM103 Paged GQA & Sliding-Window Attention Forward "
                        f"({label}, head_dim={head_dim}: dual tcgen05.mma zero-bubble persistent "
                        f"{layout_desc}, 4D TMA with L2::evict_first, window-aware Split-KV + PDL)"
                    ),
                )
            )
    return specs
