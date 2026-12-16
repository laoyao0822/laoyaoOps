"""Public Sparse MLA (`fp8_ds_mla` 656B), Dense MLA Forward, and `merge_attn_states` APIs.

All 3 operators dispatch deterministically to precompiled Blackwell SM100/SM103
offline CUDA AOT `.so` symbols via TVM-FFI with strict Fail-Fast contract checks,
zero silent fallback, zero `cutlass` runtime import, zero `.item()` calls, and
100% CUDA Graph compatibility:

1. `sparse_mla_fwd_fp8_ds`: Native `H=96` (zero padding to 128!) Sparse MLA Forward over
   656B/token `fp8_ds_mla` paged KV caches with explicit `block_stride_bytes` and Split-KV.
2. `dense_mla_fwd`: Dense MLA Forward for short-context (`<= 2048` and general) causal
   attention and DSpark-5 `non_causal_multi_token_decode` over Plain FP8 (`576B`) and
   BF16 (`1152B`) paged KV caches with explicit `block_stride_bytes` and Split-KV.
3. `merge_attn_states`: Vectorized 128-bit numerically stable LSE online-softmax combine
   supporting BF16/FP32, `-inf`/non-finite LSE edge cases, and race-free in-place merge.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.mla_dsa.dense_mla import dense_mla_split_config
from laoyao_ops.kernels.sm100.mla_dsa.sparse_mla_fp8_ds import sparse_mla_fp8_ds_split_config

__all__ = [
    "sparse_mla_fwd_fp8_ds",
    "dense_mla_fwd",
    "merge_attn_states",
]

_MLA_DIM_TOTAL: int = 576
_MLA_DIM_V: int = 512
_DS_ROW_BYTES: int = 656
_FLT32_MAX: float = 3.4028234e38

_SPARSE_DS_KEY: StaticKey = canonicalize_key(kv_format="fp8_ds_mla")
_DENSE_MLA_KEYS: dict[KVCacheFormat, StaticKey] = {
    KVCacheFormat.FP8_E4M3: canonicalize_key(kv_format="fp8_e4m3"),
    KVCacheFormat.BF16: canonicalize_key(kv_format="bf16"),
}
_MERGE_KEYS: dict[torch.dtype, StaticKey] = {
    torch.bfloat16: canonicalize_key(dtype="bf16"),
    torch.float32: canonicalize_key(dtype="fp32"),
}

_SM_COUNT_CACHE: dict[int, int] = {}
_FN_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(op: str, key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (op, key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(op, key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _get_sm_count(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _check_same_cuda(op: str, dev: torch.device, *tensors: torch.Tensor) -> None:
    if dev.type != "cuda":
        raise ValueError(f"{op}: expected CUDA tensors, got device={dev}")
    for t in tensors:
        if t.device != dev:
            raise ValueError(f"{op}: all tensors must be on {dev}, got {t.device}")


def _check_f32_scalar(op: str, name: str, val: object) -> float:
    if type(val) is float:
        f = val
    elif isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{op}: {name} must be a finite float, got {val!r}")
    else:
        f = float(val)
    if not (-_FLT32_MAX <= f <= _FLT32_MAX):
        raise ValueError(f"{op}: {name} must be a finite FP32 value, got {val!r}")
    return f


def _check_align16(op: str, name: str, t: torch.Tensor) -> None:
    if t.numel() > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"{op}: {name} must be 16-byte aligned")


def _check_scale_tensor(op: str, name: str, t: torch.Tensor, dev: torch.device) -> None:
    if t.device != dev:
        raise ValueError(f"{op}: {name} must be on {dev}, got {t.device}")
    if t.dtype != torch.float32 or t.numel() != 1 or t.ndim > 1 or not t.is_contiguous():
        raise ValueError(
            f"{op}: {name} must be contiguous float32 scalar/1-elem tensor, "
            f"got shape={tuple(t.shape)}, dtype={t.dtype}"
        )


# ---------------------------------------------------------------------------
# 1. sparse_mla_fwd_fp8_ds
# ---------------------------------------------------------------------------


def sparse_mla_fwd_fp8_ds(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    *,
    valid_counts: Optional[torch.Tensor] = None,
    sm_scale: float = 192.0**-0.5,
    block_stride_bytes: Optional[int] = None,
    block_stride_rows: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Sparse MLA Forward over 656B/token `fp8_ds_mla` paged KV caches.

    Args:
        q: `[T, H, 576]` BF16 (`[q_nope (512) | q_pe (64)]`), arbitrary `H > 0`
            (native `H=96` with zero padding to 128).
        kv_cache: `[num_blocks, block_size, 656]` `uint8` or `float8_e4m3fn` with
            exact `fp8_ds_mla` row layout (`512B FP8 | 16B 4xFP32 scales | 128B BF16 k_pe`)
            and arbitrary 16B-aligned `block_stride_bytes`.
        physical_topk: `[T, K_topk]` int32 physical token indices (`< 0` masked out).
        valid_counts: Optional `[T]` contiguous int32 valid key count per token (`0` -> `out=0, lse=-inf`).
        sm_scale: Softmax scaling factor (default `192 ** -0.5`).
        block_stride_bytes: Optional explicit block stride in bytes (defaults to `kv_cache.stride(0)`).
        block_stride_rows: Optional physical row divisor per block (`block_idx = idx // block_stride_rows`,
            `tok_off = idx % block_stride_rows`; defaults to `kv_cache.size(1)`).
        return_lse: If True, also returns natural-log `lse [T, H]` FP32.
        out: Optional preallocated `[T, H, 512]` BF16 output buffer.
        out_lse: Optional preallocated `[T, H]` FP32 LSE buffer (only when `return_lse=True`).

    Returns:
        `out` if `return_lse=False`, else `(out, out_lse)`.
    """
    op = "sparse_mla_fwd_fp8_ds"
    if q.ndim != 3 or q.dtype != torch.bfloat16 or q.size(2) != _MLA_DIM_TOTAL or q.stride(2) != 1:
        raise ValueError(
            f"{op}: q must be 3D bfloat16 [T, H, 576] with stride(2)==1, "
            f"got shape={tuple(q.shape)}, dtype={q.dtype}, stride={q.stride()}"
        )
    t_total, num_heads, _ = q.shape
    if num_heads < 1:
        raise ValueError(f"{op}: num_heads must be >= 1, got {num_heads}")
    if t_total > 1 and ((q.stride(0) * 2) & 15) != 0:
        raise ValueError(f"{op}: q.stride(0) ({q.stride(0)}) must be 16-byte aligned")
    if num_heads > 1 and ((q.stride(1) * 2) & 15) != 0:
        raise ValueError(f"{op}: q.stride(1) ({q.stride(1)}) must be 16-byte aligned")

    if kv_cache.ndim != 3 or kv_cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(
            f"{op}: kv_cache must be 3D uint8/float8_e4m3fn [num_blocks, block_size, 656], "
            f"got shape={tuple(kv_cache.shape)}, dtype={kv_cache.dtype}"
        )
    if kv_cache.size(1) < 1 or kv_cache.size(2) != _DS_ROW_BYTES:
        raise ValueError(
            f"{op}: kv_cache must have block_size >= 1 and row_bytes == 656, got {tuple(kv_cache.shape)}"
        )
    if kv_cache.stride(2) != 1 or kv_cache.stride(1) != _DS_ROW_BYTES:
        raise ValueError(
            f"{op}: kv_cache inner strides must be (..., 656, 1), got {kv_cache.stride()}"
        )
    kv_u8 = kv_cache.view(torch.uint8)
    b_stride_bytes = int(kv_u8.stride(0)) if block_stride_bytes is None else int(block_stride_bytes)
    min_bsb = kv_u8.size(1) * _DS_ROW_BYTES
    if b_stride_bytes < min_bsb or (b_stride_bytes & 15) != 0:
        raise ValueError(
            f"{op}: block_stride_bytes ({b_stride_bytes}) must be >= {min_bsb} and 16-byte aligned"
        )
    b_stride_rows = int(kv_u8.size(1)) if block_stride_rows is None else int(block_stride_rows)
    if b_stride_rows < 1:
        raise ValueError(f"{op}: block_stride_rows must be >= 1, got {b_stride_rows}")

    if (
        physical_topk.ndim != 2
        or physical_topk.dtype != torch.int32
        or physical_topk.size(0) != t_total
        or (physical_topk.size(1) > 1 and physical_topk.stride(1) != 1)
    ):
        raise ValueError(
            f"{op}: physical_topk must be 2D int32 [{t_total}, K_topk] with stride(1)==1, "
            f"got shape={tuple(physical_topk.shape)}, dtype={physical_topk.dtype}, stride={physical_topk.stride()}"
        )
    k_topk = physical_topk.size(1)

    dev = q.device
    _check_same_cuda(op, dev, kv_u8, physical_topk)
    scale_f = _check_f32_scalar(op, "sm_scale", sm_scale)

    if valid_counts is not None:
        if (
            valid_counts.ndim != 1
            or valid_counts.dtype != torch.int32
            or not valid_counts.is_contiguous()
            or valid_counts.size(0) != t_total
        ):
            raise ValueError(
                f"{op}: valid_counts must be contiguous int32 [{t_total}], "
                f"got shape={tuple(valid_counts.shape)}, dtype={valid_counts.dtype}"
            )
        if valid_counts.device != dev:
            raise ValueError(f"{op}: valid_counts must be on {dev}, got {valid_counts.device}")
        has_vc = 1
    else:
        has_vc = 0

    if out is None:
        out_t = torch.empty((t_total, num_heads, _MLA_DIM_V), dtype=torch.bfloat16, device=dev)
    else:
        if (
            out.ndim != 3
            or out.shape != (t_total, num_heads, _MLA_DIM_V)
            or out.dtype != torch.bfloat16
            or out.stride(2) != 1
        ):
            raise ValueError(
                f"{op}: out must be bfloat16 ({t_total}, {num_heads}, 512) with stride(2)==1, "
                f"got shape={tuple(out.shape)}, dtype={out.dtype}, stride={out.stride()}"
            )
        if out.device != dev:
            raise ValueError(f"{op}: out must be on {dev}, got {out.device}")
        if t_total > 1 and ((out.stride(0) * 2) & 15) != 0:
            raise ValueError(f"{op}: out.stride(0) ({out.stride(0)}) must be 16-byte aligned")
        if num_heads > 1 and ((out.stride(1) * 2) & 15) != 0:
            raise ValueError(f"{op}: out.stride(1) ({out.stride(1)}) must be 16-byte aligned")
        out_t = out

    if not return_lse and out_lse is not None:
        raise ValueError(f"{op}: out_lse must be None when return_lse=False")
    if return_lse:
        if out_lse is None:
            lse_t = torch.empty((t_total, num_heads), dtype=torch.float32, device=dev)
        else:
            if out_lse.ndim != 2 or out_lse.shape != (t_total, num_heads) or out_lse.dtype != torch.float32:
                raise ValueError(
                    f"{op}: out_lse must be float32 ({t_total}, {num_heads}), "
                    f"got shape={tuple(out_lse.shape)}, dtype={out_lse.dtype}"
                )
            if out_lse.device != dev:
                raise ValueError(f"{op}: out_lse must be on {dev}, got {out_lse.device}")
            lse_t = out_lse
        has_lse = 1
    else:
        lse_t = None
        has_lse = 0

    fn = _get_fn(op, _SPARSE_DS_KEY, dev.index)
    if t_total == 0:
        return (out_t, lse_t) if return_lse else out_t

    if ((q.data_ptr() | kv_u8.data_ptr() | out_t.data_ptr()) & 15) != 0:
        raise ValueError(f"{op}: q, kv_cache, and out must be 16-byte aligned")

    vc_arg = valid_counts if has_vc else get_dummy_tensor(dev, torch.int32, (1,))
    lse_arg = lse_t if has_lse else get_dummy_tensor(dev, torch.float32, (1, 1))
    num_splits, ws_bytes = sparse_mla_fp8_ds_split_config(t_total, num_heads, k_topk, _get_sm_count(dev))
    ws = (
        get_workspace("sparse_mla_fp8_ds", ws_bytes, dev)
        if ws_bytes > 0
        else get_dummy_tensor(dev, torch.uint8, (1,))
    )

    fn(
        q,
        kv_u8,
        physical_topk,
        vc_arg,
        out_t,
        lse_arg,
        ws,
        scale_f,
        b_stride_bytes,
        b_stride_rows,
        has_vc,
        has_lse,
        num_splits,
    )
    return (out_t, lse_t) if return_lse else out_t


# ---------------------------------------------------------------------------
# 2. dense_mla_fwd
# ---------------------------------------------------------------------------


def dense_mla_fwd(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
    sm_scale: float = 192.0**-0.5,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    causal: bool = True,
    block_stride_bytes: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Dense MLA Forward for short-context attention & DSpark-5 `non_causal_multi_token_decode`.

    Args:
        q: `[B, Q, H, 576]` or `[B*Q, H, 576]` BF16 or `float8_e4m3fn`.
        kv_cache: `[num_blocks, block_size, 576]` (`FP8_E4M3` / `BF16`) or `[num_blocks, block_size, 1152]`
            (`uint8` raw view for `BF16`), supporting arbitrary 16B-aligned `block_stride_bytes`.
        block_table: `[B, max_blocks_per_req]` int32 physical block IDs.
        seq_lens: `[B]` contiguous int32 KV sequence lengths.
        kv_format: `KVCacheFormat.FP8_E4M3` (576B/tok) or `KVCacheFormat.BF16` (1152B/tok).
        sm_scale: Softmax scaling factor (default `192 ** -0.5`).
        q_scale: Optional 1-element FP32 CUDA scale for `float8_e4m3fn` `q`.
        k_scale: Optional 1-element FP32 CUDA scale for `FP8_E4M3` `kv_cache`.
        causal: If True, token `(b, q_idx)` attends to `0 <= k < max(seq_lens[b] - Q + 1 + q_idx, 0)`.
            If False (`non_causal_multi_token_decode`), all `Q` tokens attend to `0 <= k < seq_lens[b]`.
        block_stride_bytes: Optional explicit block stride in bytes (defaults to `kv_cache.stride(0) * elem_size`).
        return_lse: If True, also returns natural-log `lse` (`[B, Q, H]` or `[B*Q, H]` FP32).
        out: Optional preallocated BF16 output (`[B, Q, H, 512]` or `[B*Q, H, 512]`).
        out_lse: Optional preallocated FP32 LSE output (only when `return_lse=True`).

    Returns:
        `out` if `return_lse=False`, else `(out, out_lse)`.
    """
    op = "dense_mla_fwd"
    fmt = KVCacheFormat(kv_format)
    static_key = _DENSE_MLA_KEYS.get(fmt)
    if static_key is None:
        raise ValueError(
            f"{op}: kv_format must be KVCacheFormat.FP8_E4M3 or KVCacheFormat.BF16, got {fmt!r}"
        )

    if q.dtype == torch.bfloat16:
        q_is_fp8 = 0
        q_arg = q
        q_elem_bytes = 2
    elif q.dtype == torch.float8_e4m3fn:
        q_is_fp8 = 1
        q_arg = q.view(torch.uint8)
        q_elem_bytes = 1
    else:
        raise ValueError(f"{op}: q must be bfloat16 or float8_e4m3fn, got {q.dtype}")

    if seq_lens.ndim != 1 or seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous():
        raise ValueError(
            f"{op}: seq_lens must be contiguous 1D int32, "
            f"got shape={tuple(seq_lens.shape)}, dtype={seq_lens.dtype}"
        )
    b_size = seq_lens.size(0)

    if (
        block_table.ndim != 2
        or block_table.dtype != torch.int32
        or block_table.size(0) != b_size
        or (block_table.size(1) > 1 and block_table.stride(1) != 1)
    ):
        raise ValueError(
            f"{op}: block_table must be 2D int32 [{b_size}, max_blocks] with stride(1)==1, "
            f"got shape={tuple(block_table.shape)}, dtype={block_table.dtype}, stride={block_table.stride()}"
        )
    max_blocks = block_table.size(1)

    is_4d = q.ndim == 4
    if is_4d:
        if q.size(0) != b_size or q.size(3) != _MLA_DIM_TOTAL or q.stride(3) != 1:
            raise ValueError(
                f"{op}: 4D q must have shape ({b_size}, Q, H, 576) with stride(3)==1, "
                f"got shape={tuple(q.shape)}, stride={q.stride()}"
            )
        q_len = q.size(1)
        num_heads = q.size(2)
        if b_size > 1 and ((q.stride(0) * q_elem_bytes) & 15) != 0:
            raise ValueError(f"{op}: q.stride(0) must be 16-byte aligned")
        if q_len > 1 and ((q.stride(1) * q_elem_bytes) & 15) != 0:
            raise ValueError(f"{op}: q.stride(1) must be 16-byte aligned")
        if num_heads > 1 and ((q.stride(2) * q_elem_bytes) & 15) != 0:
            raise ValueError(f"{op}: q.stride(2) must be 16-byte aligned")
        out_shape: tuple[int, ...] = (b_size, q_len, num_heads, _MLA_DIM_V)
        lse_shape: tuple[int, ...] = (b_size, q_len, num_heads)
    elif q.ndim == 3:
        if q.size(2) != _MLA_DIM_TOTAL or q.stride(2) != 1:
            raise ValueError(
                f"{op}: 3D q must have shape (B*Q, H, 576) with stride(2)==1, "
                f"got shape={tuple(q.shape)}, stride={q.stride()}"
            )
        t_total = q.size(0)
        num_heads = q.size(1)
        if b_size == 0:
            if t_total != 0:
                raise ValueError(f"{op}: q.size(0)={t_total} must be 0 when B=0")
            q_len = 0
        else:
            if (t_total % b_size) != 0:
                raise ValueError(f"{op}: q.size(0)={t_total} must be divisible by B={b_size}")
            q_len = t_total // b_size
        if t_total > 1 and ((q.stride(0) * q_elem_bytes) & 15) != 0:
            raise ValueError(f"{op}: q.stride(0) must be 16-byte aligned")
        if num_heads > 1 and ((q.stride(1) * q_elem_bytes) & 15) != 0:
            raise ValueError(f"{op}: q.stride(1) must be 16-byte aligned")
        out_shape = (t_total, num_heads, _MLA_DIM_V)
        lse_shape = (t_total, num_heads)
    else:
        raise ValueError(f"{op}: q must be 3D [B*Q, H, 576] or 4D [B, Q, H, 576], got ndim={q.ndim}")

    if num_heads < 1:
        raise ValueError(f"{op}: num_heads must be >= 1, got {num_heads}")

    if kv_cache.ndim != 3 or kv_cache.size(1) < 1 or kv_cache.stride(2) != 1:
        raise ValueError(
            f"{op}: kv_cache must be 3D [num_blocks, block_size>=1, row_dim] with stride(2)==1, "
            f"got shape={tuple(kv_cache.shape)}, stride={kv_cache.stride()}"
        )
    block_size = kv_cache.size(1)
    if fmt == KVCacheFormat.FP8_E4M3:
        if kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError(
                f"{op}: FP8_E4M3 kv_cache must be float8_e4m3fn or uint8, got {kv_cache.dtype}"
            )
        if kv_cache.size(2) != _MLA_DIM_TOTAL or kv_cache.stride(1) != _MLA_DIM_TOTAL:
            raise ValueError(
                f"{op}: FP8_E4M3 kv_cache must have size(2)==576 and stride(1)==576, "
                f"got shape={tuple(kv_cache.shape)}, stride={kv_cache.stride()}"
            )
        kv_arg = kv_cache.view(torch.uint8)
        default_bsb = int(kv_arg.stride(0))
        min_bsb = block_size * _MLA_DIM_TOTAL
    else:
        if kv_cache.dtype == torch.bfloat16:
            if kv_cache.size(2) != _MLA_DIM_TOTAL or kv_cache.stride(1) != _MLA_DIM_TOTAL:
                raise ValueError(
                    f"{op}: BF16 kv_cache must have size(2)==576 and stride(1)==576, "
                    f"got shape={tuple(kv_cache.shape)}, stride={kv_cache.stride()}"
                )
            kv_arg = kv_cache
            default_bsb = int(kv_cache.stride(0)) * 2
        elif kv_cache.dtype == torch.uint8:
            if kv_cache.size(2) != _MLA_DIM_TOTAL * 2 or kv_cache.stride(1) != _MLA_DIM_TOTAL * 2:
                raise ValueError(
                    f"{op}: uint8 BF16 kv_cache must have size(2)==1152 and stride(1)==1152, "
                    f"got shape={tuple(kv_cache.shape)}, stride={kv_cache.stride()}"
                )
            kv_arg = kv_cache
            default_bsb = int(kv_cache.stride(0))
        else:
            raise ValueError(
                f"{op}: BF16 kv_cache must be bfloat16 [..., 576] or uint8 [..., 1152], got {kv_cache.dtype}"
            )
        min_bsb = block_size * _MLA_DIM_TOTAL * 2

    b_stride_bytes = default_bsb if block_stride_bytes is None else int(block_stride_bytes)
    if b_stride_bytes < min_bsb or (b_stride_bytes & 15) != 0:
        raise ValueError(
            f"{op}: block_stride_bytes ({b_stride_bytes}) must be >= {min_bsb} and 16-byte aligned"
        )

    dev = q.device
    _check_same_cuda(op, dev, kv_arg, block_table, seq_lens)
    scale_f = _check_f32_scalar(op, "sm_scale", sm_scale)

    if q_scale is not None:
        _check_scale_tensor(op, "q_scale", q_scale, dev)
        has_qs = 1 if q_is_fp8 else 0
    else:
        has_qs = 0

    if k_scale is not None:
        _check_scale_tensor(op, "k_scale", k_scale, dev)
        has_ks = 1 if fmt == KVCacheFormat.FP8_E4M3 else 0
    else:
        has_ks = 0

    if out is None:
        out_t = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
    else:
        if out.shape != out_shape or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
            raise ValueError(
                f"{op}: out must be bfloat16 {out_shape} with stride(-1)==1, "
                f"got shape={tuple(out.shape)}, dtype={out.dtype}, stride={out.stride()}"
            )
        if out.device != dev:
            raise ValueError(f"{op}: out must be on {dev}, got {out.device}")
        for dim_idx in range(out.ndim - 1):
            if out.size(dim_idx) > 1 and ((out.stride(dim_idx) * 2) & 15) != 0:
                raise ValueError(f"{op}: out.stride({dim_idx}) must be 16-byte aligned")
        out_t = out

    if not return_lse and out_lse is not None:
        raise ValueError(f"{op}: out_lse must be None when return_lse=False")
    if return_lse:
        if out_lse is None:
            lse_t = torch.empty(lse_shape, dtype=torch.float32, device=dev)
        else:
            if out_lse.shape != lse_shape or out_lse.dtype != torch.float32:
                raise ValueError(
                    f"{op}: out_lse must be float32 {lse_shape}, "
                    f"got shape={tuple(out_lse.shape)}, dtype={out_lse.dtype}"
                )
            if out_lse.device != dev:
                raise ValueError(f"{op}: out_lse must be on {dev}, got {out_lse.device}")
            lse_t = out_lse
        has_lse = 1
    else:
        lse_t = None
        has_lse = 0

    fn = _get_fn(op, static_key, dev.index)
    if b_size == 0 or q_len == 0:
        return (out_t, lse_t) if return_lse else out_t

    if ((q_arg.data_ptr() | kv_arg.data_ptr() | out_t.data_ptr()) & 15) != 0:
        raise ValueError(f"{op}: q, kv_cache, and out must be 16-byte aligned")

    qs_arg = q_scale if has_qs else get_dummy_tensor(dev, torch.float32, (1,))
    ks_arg = k_scale if has_ks else get_dummy_tensor(dev, torch.float32, (1,))
    lse_arg = lse_t if has_lse else get_dummy_tensor(dev, torch.float32, (1, 1))

    num_splits, ws_bytes = dense_mla_split_config(
        b_size, q_len, num_heads, max_blocks, block_size, _get_sm_count(dev)
    )
    ws = (
        get_workspace("dense_mla_fwd", ws_bytes, dev)
        if ws_bytes > 0
        else get_dummy_tensor(dev, torch.uint8, (1,))
    )

    fn(
        q_arg,
        kv_arg,
        block_table,
        seq_lens,
        qs_arg,
        ks_arg,
        out_t,
        lse_arg,
        ws,
        scale_f,
        b_stride_bytes,
        q_is_fp8,
        has_qs,
        has_ks,
        1 if causal else 0,
        has_lse,
        num_splits,
    )
    return (out_t, lse_t) if return_lse else out_t


# ---------------------------------------------------------------------------
# 3. merge_attn_states
# ---------------------------------------------------------------------------


def merge_attn_states(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
    return_lse: bool = True,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Numerically stable LSE online-softmax merge of prefix and suffix attention states.

    Args:
        prefix_output: `[T, H, D]` BF16 (`D % 8 == 0`) or FP32 (`D % 4 == 0`).
        prefix_lse: `[T, H]` FP32 natural-log LSE (supports arbitrary 2D strides, e.g. `[H, T].T`).
        suffix_output: `[T, H, D]` matching `prefix_output` shape and dtype.
        suffix_lse: `[T, H]` FP32 natural-log LSE.
        out: Optional preallocated `[T, H, D]` output buffer (in-place `out is prefix_output`
            or `out is suffix_output` is supported and race-free).
        out_lse: Optional preallocated `[T, H]` FP32 LSE buffer (only when `return_lse=True`;
            in-place `out_lse is prefix_lse` or `suffix_lse` is supported and race-free).
        return_lse: If True (default), returns `(out, out_lse)`; else returns `out`.

    Returns:
        `(out, out_lse)` if `return_lse=True`, else `out`.
    """
    op = "merge_attn_states"
    if prefix_output.ndim != 3:
        raise ValueError(f"{op}: prefix_output must be 3D [T, H, D], got shape={tuple(prefix_output.shape)}")
    static_key = _MERGE_KEYS.get(prefix_output.dtype)
    if static_key is None:
        raise ValueError(
            f"{op}: prefix_output must be bfloat16 or float32, got {prefix_output.dtype}"
        )

    t_total, num_heads, head_dim = prefix_output.shape
    pack_size = 8 if prefix_output.dtype == torch.bfloat16 else 4
    elem_bytes = prefix_output.element_size()
    if num_heads < 1 or head_dim < 1 or (head_dim % pack_size) != 0:
        raise ValueError(
            f"{op}: requires H >= 1 and D > 0 divisible by {pack_size} for {prefix_output.dtype}, "
            f"got shape={tuple(prefix_output.shape)}"
        )
    if prefix_output.stride(2) != 1:
        raise ValueError(f"{op}: prefix_output.stride(2) must be 1, got {prefix_output.stride()}")

    if (
        suffix_output.shape != prefix_output.shape
        or suffix_output.dtype != prefix_output.dtype
        or suffix_output.stride(2) != 1
    ):
        raise ValueError(
            f"{op}: suffix_output must match prefix_output shape/dtype with stride(2)==1, "
            f"got shape={tuple(suffix_output.shape)}, dtype={suffix_output.dtype}, stride={suffix_output.stride()}"
        )

    for name, lse in (("prefix_lse", prefix_lse), ("suffix_lse", suffix_lse)):
        if lse.ndim != 2 or lse.shape != (t_total, num_heads) or lse.dtype != torch.float32:
            raise ValueError(
                f"{op}: {name} must be float32 ({t_total}, {num_heads}), "
                f"got shape={tuple(lse.shape)}, dtype={lse.dtype}"
            )

    dev = prefix_output.device
    _check_same_cuda(op, dev, prefix_lse, suffix_output, suffix_lse)

    if out is None:
        out_t = torch.empty((t_total, num_heads, head_dim), dtype=prefix_output.dtype, device=dev)
    else:
        if out.shape != prefix_output.shape or out.dtype != prefix_output.dtype or out.stride(2) != 1:
            raise ValueError(
                f"{op}: out must match prefix_output shape/dtype with stride(2)==1, "
                f"got shape={tuple(out.shape)}, dtype={out.dtype}, stride={out.stride()}"
            )
        if out.device != dev:
            raise ValueError(f"{op}: out must be on {dev}, got {out.device}")
        out_t = out

    if not return_lse and out_lse is not None:
        raise ValueError(f"{op}: out_lse must be None when return_lse=False")
    if return_lse:
        if out_lse is None:
            lse_t = torch.empty((t_total, num_heads), dtype=torch.float32, device=dev)
        else:
            if out_lse.ndim != 2 or out_lse.shape != (t_total, num_heads) or out_lse.dtype != torch.float32:
                raise ValueError(
                    f"{op}: out_lse must be float32 ({t_total}, {num_heads}), "
                    f"got shape={tuple(out_lse.shape)}, dtype={out_lse.dtype}"
                )
            if out_lse.device != dev:
                raise ValueError(f"{op}: out_lse must be on {dev}, got {out_lse.device}")
            lse_t = out_lse
        has_lse = 1
    else:
        lse_t = None
        has_lse = 0

    fn = _get_fn(op, static_key, dev.index)
    if t_total == 0:
        return (out_t, lse_t) if return_lse else out_t

    lse_arg = lse_t if has_lse else get_dummy_tensor(dev, torch.float32, (1, 1))

    if ((prefix_output.data_ptr() | suffix_output.data_ptr() | out_t.data_ptr()) & 15) != 0:
        raise ValueError(f"{op}: prefix_output, suffix_output, and out must be 16-byte aligned")
    if t_total > 1 and (
        ((prefix_output.stride(0) | suffix_output.stride(0) | out_t.stride(0)) * elem_bytes) & 15
    ) != 0:
        raise ValueError(f"{op}: stride(0) must be 16-byte aligned")
    if num_heads > 1 and (
        ((prefix_output.stride(1) | suffix_output.stride(1) | out_t.stride(1)) * elem_bytes) & 15
    ) != 0:
        raise ValueError(f"{op}: stride(1) must be 16-byte aligned")

    fn(prefix_output, prefix_lse, suffix_output, suffix_lse, out_t, lse_arg, has_lse)
    return (out_t, lse_t) if return_lse else out_t
