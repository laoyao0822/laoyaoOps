"""Public `paged_gqa_fwd` API (Standard Paged GQA & Sliding-Window Attention).

Dispatches deterministically to precompiled Blackwell SM100/SM103 offline CUDA AOT
`.so` symbols via TVM-FFI (`head_dim in {64, 128}`, BF16 Q/Out, BF16 or FP8 E4M3 KV cache,
FP32 accumulation & LSE), with strict Fail-Fast contract checks, zero silent fallback,
zero `cutlass` runtime import, zero `.item()` calls, and 100% CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_workspace
from laoyao_ops.kernels.sm100.full_attn.paged_gqa import paged_gqa_launch_config

__all__ = ["paged_gqa_fwd"]

_FLT32_MAX: float = 3.4028234e38
_SUPPORTED_KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn, torch.uint8)
_PAGED_GQA_KEYS: dict[tuple[str, int], StaticKey] = {
    ("bf16", 64): canonicalize_key(dtype="bf16", head_dim=64),
    ("bf16", 128): canonicalize_key(dtype="bf16", head_dim=128),
    ("fp8_e4m3", 64): canonicalize_key(dtype="fp8_e4m3", head_dim=64),
    ("fp8_e4m3", 128): canonicalize_key(dtype="fp8_e4m3", head_dim=128),
}
_SM_COUNT_CACHE: dict[int, int] = {}
_DUMMY_TENSORS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_FN_CACHE: dict[tuple[StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(static_key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (static_key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel("paged_gqa_fwd", static_key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _get_dummies(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    entry = _DUMMY_TENSORS.get(idx)
    if entry is None:
        d_i32 = torch.empty((1,), dtype=torch.int32, device=dev)
        d_f32 = torch.empty((1,), dtype=torch.float32, device=dev)
        d_f32_2d = d_f32.view(1, 1)
        d_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
        entry = (d_i32, d_f32, d_f32_2d, d_u8)
        if not torch.cuda.is_current_stream_capturing():
            _DUMMY_TENSORS[idx] = entry
    return entry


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


def _check_int_arg(op: str, name: str, val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{op}: {name} must be an int, got {val!r}")
    return val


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


def _check_strides_align16(op: str, name: str, t: torch.Tensor, elem_bytes: int) -> None:
    for dim_idx in range(t.ndim - 1):
        if t.size(dim_idx) > 1 and ((t.stride(dim_idx) * elem_bytes) & 15) != 0:
            raise ValueError(
                f"{op}: {name}.stride({dim_idx}) ({t.stride(dim_idx)}) must be 16-byte aligned"
            )


def _check_scale_arg(
    op: str,
    name: str,
    scale: Optional[Union[torch.Tensor, float]],
    dev: torch.device,
    dummy_f32: torch.Tensor,
) -> tuple[torch.Tensor, float, int]:
    """Validate optional static FP8 dequantization scale (0D/1-element CUDA FP32 tensor, float, or None)."""
    if scale is None:
        return dummy_f32, 1.0, 0
    if isinstance(scale, torch.Tensor):
        if (
            not scale.is_cuda
            or scale.device != dev
            or scale.dtype != torch.float32
            or scale.numel() != 1
            or not scale.is_contiguous()
        ):
            raise ValueError(
                f"{op}: {name} tensor must be a contiguous 0D or 1-element CUDA float32 tensor on {dev}, "
                f"got shape={tuple(scale.shape)}, dtype={scale.dtype}, device={scale.device}"
            )
        if (scale.data_ptr() & 3) != 0:
            raise ValueError(f"{op}: {name} must be 4-byte aligned")
        return scale.reshape(1), 1.0, 1
    return dummy_f32, _check_f32_scalar(op, name, scale), 0


def paged_gqa_fwd(
    q: torch.Tensor,
    kv_cache: Optional[torch.Tensor] = None,
    *,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    sm_scale: Optional[float] = None,
    k_scale: Optional[Union[torch.Tensor, float]] = None,
    v_scale: Optional[Union[torch.Tensor, float]] = None,
    sliding_window: Optional[int] = None,
    causal: bool = True,
    page_size: Optional[int] = None,
    block_stride: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Standard Paged GQA & Sliding-Window Attention Forward (BF16 Q/Out, BF16 or FP8 E4M3 KV, `head_dim in {64, 128}`).

    Args:
        q: `[B, Q, H_q, D]` (uniform multi-token decode/draft) or `[T, H_q, D]` (uniform `T = B*Q`
            when `cu_seqlens_q is None`, or varlen prefill/mixed when `cu_seqlens_q` is provided),
            BF16 with `stride(-1) == 1` and 16B-aligned inner strides.
        kv_cache: Unified paged KV pool `[num_blocks, 2, page_size, H_kv, D]` in `bfloat16`,
            `float8_e4m3fn`, or `uint8` (FP8 E4M3 view); mutually exclusive with `k_cache`/`v_cache`.
        k_cache: Separated K pool `[num_blocks, page_size, H_kv, D]` in `bfloat16`, `float8_e4m3fn`, or `uint8`.
        v_cache: Separated V pool `[num_blocks, page_size, H_kv, D]` in matching dtype with `k_cache`.
        block_table: `[B, max_blocks]` int32 physical block IDs (`stride(1) == 1`).
        seq_lens: `[B]` contiguous int32 KV sequence lengths.
        cu_seqlens_q: Optional `[B + 1]` contiguous int32 cumulative query lengths (only with 3D `q`).
        max_q_len: Optional host hint for varlen launch heuristic (never causes GPU-CPU sync).
        sm_scale: Softmax scale (defaults to `head_dim ** -0.5`).
        k_scale: Optional static per-tensor FP8 K dequantization scale (`float` or 0D/1-element
            CUDA FP32 tensor; default 1.0 for FP8 KV; must be None for BF16 KV).
        v_scale: Optional static per-tensor FP8 V dequantization scale (`float` or 0D/1-element
            CUDA FP32 tensor; default 1.0 for FP8 KV; must be None for BF16 KV).
        sliding_window: `None` or `<= 0` for Full Attention; `W > 0` for sliding window of size `W`
            (`causal=True`: `[q_pos - W + 1, q_pos]`; `causal=False`: symmetric `[q_pos - W + 1, q_pos + W - 1]`).
        causal: Causal masking flag (default True).
        page_size: Optional explicit page size (defaults to `kv_cache.size(2)` / `k_cache.size(1)`).
        block_stride: Optional explicit block stride in elements (defaults to `kv_cache.stride(0)` / `k_cache.stride(0)`).
        return_lse: If True, also returns natural-log FP32 LSE (`[B, Q, H_q]` or `[T, H_q]`).
        out: Optional preallocated BF16 output buffer matching `q.shape`.
        out_lse: Optional preallocated FP32 LSE buffer (only when `return_lse=True`).

    Returns:
        `out` if `return_lse=False`, else `(out, out_lse)`.
    """
    op = "paged_gqa_fwd"

    if q.dtype != torch.bfloat16:
        raise ValueError(f"{op}: q must be bfloat16, got {q.dtype}")
    if q.ndim not in (3, 4) or q.stride(-1) != 1:
        raise ValueError(
            f"{op}: q must be 3D [T, H_q, D] or 4D [B, Q, H_q, D] with stride(-1)==1, "
            f"got shape={tuple(q.shape)}, stride={q.stride()}"
        )
    head_dim = q.size(-1)
    if head_dim not in (64, 128):
        raise ValueError(f"{op}: head_dim must be 64 or 128, got {head_dim}")
    _check_strides_align16(op, "q", q, 2)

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
    is_varlen = cu_seqlens_q is not None
    if is_4d:
        if is_varlen:
            raise ValueError(f"{op}: cu_seqlens_q must be None when q is 4D [B, Q, H_q, D]")
        if q.size(0) != b_size:
            raise ValueError(f"{op}: 4D q.size(0)={q.size(0)} must equal B={b_size}")
        q_len = q.size(1)
        num_q_heads = q.size(2)
        t_total = b_size * q_len
        out_shape: tuple[int, ...] = (b_size, q_len, num_q_heads, head_dim)
        lse_shape: tuple[int, ...] = (b_size, q_len, num_q_heads)
    else:
        t_total = q.size(0)
        num_q_heads = q.size(1)
        if is_varlen:
            assert cu_seqlens_q is not None
            if (
                cu_seqlens_q.ndim != 1
                or cu_seqlens_q.dtype != torch.int32
                or not cu_seqlens_q.is_contiguous()
                or cu_seqlens_q.size(0) != b_size + 1
            ):
                raise ValueError(
                    f"{op}: cu_seqlens_q must be contiguous 1D int32 [{b_size + 1}], "
                    f"got shape={tuple(cu_seqlens_q.shape)}, dtype={cu_seqlens_q.dtype}"
                )
            q_len = 0
        else:
            if b_size == 0:
                if t_total != 0:
                    raise ValueError(f"{op}: q.size(0)={t_total} must be 0 when B=0")
                q_len = 0
            else:
                if (t_total % b_size) != 0:
                    raise ValueError(
                        f"{op}: 3D uniform q.size(0)={t_total} must be divisible by B={b_size}"
                    )
                q_len = t_total // b_size
        out_shape = (t_total, num_q_heads, head_dim)
        lse_shape = (t_total, num_q_heads)

    if max_q_len is not None:
        max_q_len = _check_int_arg(op, "max_q_len", max_q_len)
        if max_q_len < 0:
            raise ValueError(f"{op}: max_q_len must be >= 0, got {max_q_len}")

    if num_q_heads < 1:
        raise ValueError(f"{op}: num_q_heads must be >= 1, got {num_q_heads}")

    # Validate KV cache (either unified kv_cache OR split k_cache + v_cache)
    if kv_cache is not None:
        if k_cache is not None or v_cache is not None:
            raise ValueError(f"{op}: pass either kv_cache or (k_cache, v_cache), not both")
        if (
            kv_cache.ndim != 5
            or kv_cache.dtype not in _SUPPORTED_KV_DTYPES
            or kv_cache.size(1) != 2
            or kv_cache.size(4) != head_dim
            or kv_cache.stride(4) != 1
        ):
            raise ValueError(
                f"{op}: kv_cache must be 5D [num_blocks, 2, page_size, H_kv, {head_dim}] in "
                f"{_SUPPORTED_KV_DTYPES} with stride(4)==1, got shape={tuple(kv_cache.shape)}, "
                f"dtype={kv_cache.dtype}, stride={kv_cache.stride()}"
            )
        kv_dtype = kv_cache.dtype
        is_fp8 = kv_dtype != torch.bfloat16
        kv_elem_bytes = 1 if is_fp8 else 2
        _check_strides_align16(op, "kv_cache", kv_cache, kv_elem_bytes)
        k_raw = kv_cache.select(1, 0)
        v_raw = kv_cache.select(1, 1)
        cache_page_size = kv_cache.size(2)
        num_kv_heads = kv_cache.size(3)
        min_block_elems = 2 * cache_page_size * num_kv_heads * head_dim
        default_k_bs = int(kv_cache.stride(0))
        default_v_bs = int(kv_cache.stride(0))
    else:
        if k_cache is None or v_cache is None:
            raise ValueError(f"{op}: must provide either kv_cache or both k_cache and v_cache")
        if (
            k_cache.ndim != 4
            or v_cache.ndim != 4
            or k_cache.dtype not in _SUPPORTED_KV_DTYPES
            or v_cache.dtype != k_cache.dtype
            or k_cache.shape != v_cache.shape
            or k_cache.size(3) != head_dim
            or k_cache.stride(3) != 1
            or v_cache.stride(3) != 1
        ):
            raise ValueError(
                f"{op}: k_cache and v_cache must be matching 4D [num_blocks, page_size, H_kv, {head_dim}] "
                f"in {_SUPPORTED_KV_DTYPES} with stride(3)==1, got "
                f"k={tuple(k_cache.shape)}/{k_cache.dtype}/{k_cache.stride()}, "
                f"v={tuple(v_cache.shape)}/{v_cache.dtype}/{v_cache.stride()}"
            )
        kv_dtype = k_cache.dtype
        is_fp8 = kv_dtype != torch.bfloat16
        kv_elem_bytes = 1 if is_fp8 else 2
        _check_strides_align16(op, "k_cache", k_cache, kv_elem_bytes)
        _check_strides_align16(op, "v_cache", v_cache, kv_elem_bytes)
        k_raw = k_cache
        v_raw = v_cache
        cache_page_size = k_cache.size(1)
        num_kv_heads = k_cache.size(2)
        min_block_elems = cache_page_size * num_kv_heads * head_dim
        default_k_bs = int(k_cache.stride(0))
        default_v_bs = int(v_cache.stride(0))

    if not is_fp8 and (k_scale is not None or v_scale is not None):
        raise ValueError(
            f"{op}: k_scale and v_scale are only valid for FP8 KV caches, got {kv_dtype}"
        )

    k_view = k_raw.view(torch.uint8) if kv_dtype == torch.float8_e4m3fn else k_raw
    v_view = v_raw.view(torch.uint8) if kv_dtype == torch.float8_e4m3fn else v_raw
    static_key = _PAGED_GQA_KEYS[("fp8_e4m3" if is_fp8 else "bf16", head_dim)]
    kv_align_elems = 16 // kv_elem_bytes
    kv_align_mask = kv_align_elems - 1

    if cache_page_size < 1:
        raise ValueError(f"{op}: cache page_size must be >= 1, got {cache_page_size}")
    if num_kv_heads < 1 or (num_q_heads % num_kv_heads) != 0:
        raise ValueError(
            f"{op}: requires H_kv >= 1 and H_q % H_kv == 0, got H_q={num_q_heads}, H_kv={num_kv_heads}"
        )

    if page_size is None:
        eff_page_size = cache_page_size
    else:
        eff_page_size = _check_int_arg(op, "page_size", page_size)
        if eff_page_size < 1 or eff_page_size > cache_page_size:
            raise ValueError(
                f"{op}: page_size ({eff_page_size}) must be in [1, {cache_page_size}]"
            )

    if block_stride is None:
        k_bs = default_k_bs
        v_bs = default_v_bs
    else:
        bs_val = _check_int_arg(op, "block_stride", block_stride)
        # Recompute minimum block stride using eff_page_size
        eff_min_elems = (
            2 * eff_page_size * num_kv_heads * head_dim
            if kv_cache is not None
            else eff_page_size * num_kv_heads * head_dim
        )
        if bs_val < eff_min_elems or (bs_val & kv_align_mask) != 0:
            raise ValueError(
                f"{op}: block_stride ({bs_val}) must be >= {eff_min_elems} and "
                f"{kv_align_elems}-element (16B) aligned"
            )
        k_bs = bs_val
        v_bs = bs_val

    if (k_bs & kv_align_mask) != 0 or (v_bs & kv_align_mask) != 0:
        raise ValueError(
            f"{op}: effective block strides ({k_bs}, {v_bs}) must be {kv_align_elems}-element (16B) aligned"
        )
    if k_view.size(0) > 1 and (k_bs < min_block_elems and block_stride is None):
        raise ValueError(
            f"{op}: KV cache block stride ({k_bs}) is smaller than minimum block size ({min_block_elems})"
        )

    if sliding_window is None:
        sw_val = 0
    else:
        sw_raw = _check_int_arg(op, "sliding_window", sliding_window)
        sw_val = sw_raw if sw_raw > 0 else 0

    scale_f = (
        head_dim**-0.5 if sm_scale is None else _check_f32_scalar(op, "sm_scale", sm_scale)
    )

    dev = q.device
    if is_varlen:
        assert cu_seqlens_q is not None
        _check_same_cuda(op, dev, k_view, v_view, block_table, seq_lens, cu_seqlens_q)
    else:
        _check_same_cuda(op, dev, k_view, v_view, block_table, seq_lens)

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
        _check_strides_align16(op, "out", out, 2)
        out_t = out

    if not return_lse and out_lse is not None:
        raise ValueError(f"{op}: out_lse must be None when return_lse=False")
    if return_lse:
        if out_lse is None:
            lse_t: Optional[torch.Tensor] = torch.empty(lse_shape, dtype=torch.float32, device=dev)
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

    d_i32, d_f32, d_f32_2d, d_u8 = _get_dummies(dev)
    scale_args = (
        (
            *_check_scale_arg(op, "k_scale", k_scale, dev, d_f32),
            *_check_scale_arg(op, "v_scale", v_scale, dev, d_f32),
        )
        if is_fp8
        else ()
    )

    fn = _get_fn(static_key, dev.index)
    if b_size == 0 or t_total == 0:
        return (out_t, lse_t) if return_lse else out_t

    if ((q.data_ptr() | k_view.data_ptr() | v_view.data_ptr() | out_t.data_ptr()) & 15) != 0:
        raise ValueError(f"{op}: q, k_cache, v_cache, and out must be 16-byte aligned")

    cu_arg = cu_seqlens_q if is_varlen else d_i32
    lse_arg = lse_t if has_lse else d_f32_2d

    bm, num_splits, ws_bytes = paged_gqa_launch_config(
        batch_size=b_size,
        total_tokens=t_total,
        q_len=q_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_blocks=max_blocks,
        page_size=eff_page_size,
        sliding_window=sw_val if sw_val > 0 else None,
        causal=bool(causal),
        is_varlen=is_varlen,
        max_q_len=max_q_len,
        sm_count=_get_sm_count(dev),
    )
    ws = get_workspace("paged_gqa_fwd", ws_bytes, dev) if ws_bytes > 0 else d_u8

    fn(
        q,
        k_view,
        v_view,
        block_table,
        seq_lens,
        cu_arg,
        out_t,
        lse_arg,
        ws,
        scale_f,
        k_bs,
        v_bs,
        eff_page_size,
        sw_val,
        1 if causal else 0,
        1 if is_varlen else 0,
        has_lse,
        bm,
        num_splits,
        *scale_args,
    )
    return (out_t, lse_t) if return_lse else out_t
