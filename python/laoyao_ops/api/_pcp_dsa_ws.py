"""Public Blackwell SM100/SM103 Fused PCP DSA Workspace Scatter + Owned-Page Persist API.

Replaces the 6 separate PyTorch `index_put_`/`index_select`/`index_copy_` calls in PCP MLA+DSA
prefill with a single AOT TVM-FFI call launching PDL-chained scatter + L2-hot persist kernels.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor

__all__ = ["pcp_dsa_ws_scatter_persist"]

_INT32_MAX = (1 << 31) - 1
_PCP_DSA_WS_KEY: StaticKey = canonicalize_key()
_AOT_FN_CACHE: dict[Optional[int], Any] = register_kernel_cache({})


def _get_aot_fn(device_index: Optional[int]) -> Any:
    fn = _AOT_FN_CACHE.get(device_index)
    if fn is None:
        fn = require_aot_kernel(
            "pcp_dsa_ws_scatter_persist", _PCP_DSA_WS_KEY, device_index=device_index
        )
        _AOT_FN_CACHE[device_index] = fn
    return fn


def _validate_u8_2d(
    op_name: str,
    name: str,
    t: torch.Tensor,
    dev: torch.device,
    min_cols: int,
) -> None:
    if t.dtype is not torch.uint8 or t.device != dev:
        raise ValueError(f"{op_name}: {name} must be a CUDA uint8 tensor on {dev}")
    if t.ndim != 2:
        raise ValueError(f"{op_name}: {name} must be 2D row-major, got ndim={t.ndim}")
    s0, s1 = t.stride()
    r, c = t.shape
    if s1 != 1 or s0 < 0 or c < min_cols or (r > 1 and s0 < min_cols):
        raise ValueError(
            f"{op_name}: {name} invalid 2D layout shape={(r, c)} stride={(s0, s1)} for min_cols={min_cols}"
        )


def _validate_idx_1d(
    op_name: str,
    name: str,
    t: torch.Tensor,
    dev: torch.device,
    expected_len: Optional[int] = None,
) -> int:
    dt = t.dtype
    if (dt is not torch.int32 and dt is not torch.int64) or t.device != dev:
        raise ValueError(f"{op_name}: {name} must be a CUDA int32/int64 tensor on {dev}")
    if t.ndim != 1 or not t.is_contiguous():
        raise ValueError(f"{op_name}: {name} must be contiguous 1D, got shape={tuple(t.shape)}")
    n = t.shape[0]
    if n > _INT32_MAX:
        raise ValueError(f"{op_name}: {name} length ({n}) exceeds {_INT32_MAX}")
    if expected_len is not None and n != expected_len:
        raise ValueError(f"{op_name}: {name} length ({n}) != expected ({expected_len})")
    return n


def pcp_dsa_ws_scatter_persist(
    global_packed: torch.Tensor,
    ws_raw: torch.Tensor,
    new_ws_pages: torch.Tensor,
    new_tok_offsets: torch.Tensor,
    *,
    page_size: int,
    mla_row_bytes: int,
    idx_data_bytes: int = 0,
    idx_scale_bytes: int = 0,
    mla_raw_pool: Optional[torch.Tensor] = None,
    idx_raw_pool: Optional[torch.Tensor] = None,
    persist_src_ws: Optional[torch.Tensor] = None,
    persist_dst_phys: Optional[torch.Tensor] = None,
    persist_dst_idx_phys: Optional[torch.Tensor] = None,
) -> None:
    """Fused PCP DSA workspace scatter + PDL-chained owned-page persist into local KV pools.

    Phase 1 scatters `global_packed[t]` into `ws_raw[new_ws_pages[t]]` at intra-page offset
    `new_tok_offsets[t]` (splitting MLA row, optional DSA indexer data, and optional DSA
    indexer scales; `new_ws_pages[t] < 0` skips).
    Phase 2 immediately persists owned workspace pages (`persist_src_ws`) from L2-hot
    `ws_raw` into `mla_raw_pool` (`persist_dst_phys`) and optionally `idx_raw_pool`
    (`persist_dst_idx_phys`).

    Args:
        global_packed: CUDA `uint8` 2D tensor `[T_global, packed_row_b]` (`stride(1) == 1`).
        ws_raw: CUDA `uint8` 2D workspace `[w_slots, page_stride]` (`stride(1) == 1`, modified in-place).
        new_ws_pages: Contiguous 1D CUDA `int32`/`int64` `[T_global]` workspace page slots (`< 0` skips).
        new_tok_offsets: Contiguous 1D CUDA `int32`/`int64` `[T_global]` intra-page offsets `[0, page_size)`.
        page_size: Tokens per logical page (`> 0`).
        mla_row_bytes: MLA per-token byte width (e.g. `576` FP8_E4M3, `656` FP8_DS_MLA, `1152` BF16).
        idx_data_bytes: DSA indexer per-token data bytes (`64` MXFP4, `128` FP8, or `0` for non-DSA).
        idx_scale_bytes: DSA indexer per-token scale bytes (`4` MXFP4/FP8, or `0` for non-DSA).
        mla_raw_pool: Optional CUDA `uint8` 2D physical MLA pool `[num_mla_pages, mla_page_bytes]`.
        idx_raw_pool: Optional CUDA `uint8` 2D physical INDEXER_K pool `[num_idx_pages, idx_page_bytes]`.
        persist_src_ws: Optional contiguous 1D CUDA `int32`/`int64` `[n_persist]` workspace slots.
        persist_dst_phys: Optional contiguous 1D CUDA `int32`/`int64` `[n_persist]` MLA pool slots.
        persist_dst_idx_phys: Optional contiguous 1D CUDA `int32`/`int64` `[n_persist]` IDX pool slots.
    """
    op_name = "pcp_dsa_ws_scatter_persist"
    if (
        type(page_size) is not int or not (1 <= page_size <= _INT32_MAX)
        or type(mla_row_bytes) is not int or not (1 <= mla_row_bytes <= _INT32_MAX)
        or type(idx_data_bytes) is not int or not (0 <= idx_data_bytes <= _INT32_MAX)
        or type(idx_scale_bytes) is not int or not (0 <= idx_scale_bytes <= _INT32_MAX)
    ):
        raise ValueError(
            f"{op_name}: invalid int dims page_size={page_size!r}, mla_row_bytes={mla_row_bytes!r}, "
            f"idx_data_bytes={idx_data_bytes!r}, idx_scale_bytes={idx_scale_bytes!r}"
        )

    if not ws_raw.is_cuda:
        raise ValueError(f"{op_name}: ws_raw must be a CUDA tensor")
    dev = ws_raw.device

    mla_page_bytes = page_size * mla_row_bytes
    idx_row_bytes = idx_data_bytes + idx_scale_bytes
    idx_page_bytes = page_size * idx_row_bytes

    _validate_u8_2d(op_name, "ws_raw", ws_raw, dev, mla_page_bytes + idx_page_bytes)
    _validate_u8_2d(op_name, "global_packed", global_packed, dev, mla_row_bytes + idx_row_bytes)
    t_global = global_packed.shape[0]
    if t_global > _INT32_MAX:
        raise ValueError(f"{op_name}: T_global ({t_global}) exceeds {_INT32_MAX}")

    _validate_idx_1d(op_name, "new_ws_pages", new_ws_pages, dev, t_global)
    _validate_idx_1d(op_name, "new_tok_offsets", new_tok_offsets, dev, t_global)

    if (persist_src_ws is None) != (persist_dst_phys is None):
        raise ValueError(
            f"{op_name}: persist_src_ws and persist_dst_phys must both be provided or both be None"
        )

    n_persist = 0
    if persist_src_ws is not None:
        assert persist_dst_phys is not None
        n_persist = _validate_idx_1d(op_name, "persist_src_ws", persist_src_ws, dev)
        _validate_idx_1d(op_name, "persist_dst_phys", persist_dst_phys, dev, n_persist)

    if persist_dst_idx_phys is not None:
        _validate_idx_1d(
            op_name,
            "persist_dst_idx_phys",
            persist_dst_idx_phys,
            dev,
            n_persist if persist_src_ws is not None else None,
        )

    if mla_raw_pool is not None:
        _validate_u8_2d(op_name, "mla_raw_pool", mla_raw_pool, dev, mla_page_bytes)
    if idx_raw_pool is not None:
        _validate_u8_2d(op_name, "idx_raw_pool", idx_raw_pool, dev, idx_page_bytes)

    has_mla_persist = n_persist > 0
    if has_mla_persist and mla_raw_pool is None:
        raise ValueError(
            f"{op_name}: mla_raw_pool must be provided when n_persist ({n_persist}) > 0"
        )

    has_idx_persist = (
        has_mla_persist
        and idx_raw_pool is not None
        and persist_dst_idx_phys is not None
        and idx_page_bytes > 0
    )

    fn = _get_aot_fn(dev.index)
    if t_global == 0 and not has_mla_persist:
        return

    fn(
        global_packed,
        ws_raw,
        new_ws_pages,
        new_tok_offsets,
        mla_raw_pool if has_mla_persist else get_dummy_tensor(dev, torch.uint8, (0, 0)),
        idx_raw_pool if has_idx_persist else get_dummy_tensor(dev, torch.uint8, (0, 0)),
        persist_src_ws if has_mla_persist else get_dummy_tensor(dev, torch.int32, (0,)),
        persist_dst_phys if has_mla_persist else get_dummy_tensor(dev, torch.int32, (0,)),
        persist_dst_idx_phys if has_idx_persist else get_dummy_tensor(dev, torch.int32, (0,)),
        page_size,
        mla_row_bytes,
        idx_data_bytes,
        idx_scale_bytes,
        1 if has_mla_persist else 0,
        1 if has_idx_persist else 0,
    )
