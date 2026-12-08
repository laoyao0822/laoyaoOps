"""Public RoPE operator APIs (`rotary_embedding`, `index_rope`).

All APIs dispatch deterministically to precompiled Blackwell SM100/SM103 CuTe DSL
AOT `.so` kernels via TVM-FFI with strict Fail-Fast validation, zero silent fallback,
zero runtime `cutlass` imports, and full CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace

_INT32_MAX = (1 << 31) - 1

_POS_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.int32: "int32",
    torch.int64: "int64",
}

_CACHE_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}

_ROPE_KEYS: dict[tuple[str, str, bool], StaticKey] = {
    (c_dt, p_dt, neox): canonicalize_key(cache_dtype=c_dt, pos_dtype=p_dt, neox=neox)
    for c_dt in ("bf16", "fp32")
    for p_dt in ("int32", "int64")
    for neox in (True, False)
}

def _dummy_key(device: torch.device) -> torch.Tensor:
    return get_typed_workspace("rope_dummy_key", 2, torch.bfloat16, device).view(1, 1, 2)


def _view_positions_2d(op_name: str, positions: torch.Tensor) -> tuple[torch.Tensor, str, int]:
    if not isinstance(positions, torch.Tensor) or not positions.is_cuda:
        raise ValueError(f"{op_name}: positions must be a CUDA tensor")
    if positions.ndim != 1:
        raise ValueError(f"{op_name}: positions must be 1D [T], got shape {tuple(positions.shape)}")
    pos_name = _POS_DTYPE_NAMES.get(positions.dtype)
    if pos_name is None:
        raise ValueError(
            f"{op_name}: positions must have dtype int32 or int64, got {positions.dtype}"
        )
    t = positions.shape[0]
    if t > _INT32_MAX:
        raise ValueError(f"{op_name}: supports at most {_INT32_MAX} tokens, got T={t}")
    pos_2d = torch.as_strided(
        positions,
        (t, 1),
        (positions.stride(0), 1),
        storage_offset=positions.storage_offset(),
    )
    return pos_2d, pos_name, t


def _validate_cache(
    op_name: str, cos_sin_cache: torch.Tensor, device: torch.device
) -> tuple[str, int]:
    if not isinstance(cos_sin_cache, torch.Tensor) or not cos_sin_cache.is_cuda:
        raise ValueError(f"{op_name}: cos_sin_cache must be a CUDA tensor")
    if cos_sin_cache.device != device:
        raise ValueError(
            f"{op_name}: cos_sin_cache must be on {device}, got {cos_sin_cache.device}"
        )
    if cos_sin_cache.ndim != 2:
        raise ValueError(
            f"{op_name}: cos_sin_cache must be 2D [max_pos, rotary_dim], got {tuple(cos_sin_cache.shape)}"
        )
    cache_name = _CACHE_DTYPE_NAMES.get(cos_sin_cache.dtype)
    if cache_name is None:
        raise ValueError(
            f"{op_name}: cos_sin_cache must have dtype bfloat16 or float32, got {cos_sin_cache.dtype}"
        )
    if cos_sin_cache.stride(1) != 1:
        raise ValueError(
            f"{op_name}: cos_sin_cache.stride(1) must be 1, got {cos_sin_cache.stride()}"
        )
    cache_dim = cos_sin_cache.shape[1]
    if cache_dim <= 0 or (cache_dim % 2) != 0 or cache_dim > _INT32_MAX:
        raise ValueError(
            f"{op_name}: cos_sin_cache.shape[1] must be positive even <= {_INT32_MAX}, got {cache_dim}"
        )
    return cache_name, cache_dim


def _as_3d_bf16(
    op_name: str,
    name: str,
    tensor: torch.Tensor,
    num_tokens: int,
    head_size: Optional[int],
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        raise ValueError(f"{op_name}: {name} must be a CUDA tensor")
    if tensor.device != device:
        raise ValueError(f"{op_name}: {name} must be on {device}, got {tensor.device}")
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{op_name}: {name} must have dtype bfloat16, got {tensor.dtype}")
    if tensor.ndim == 3:
        t, h, d = tensor.shape
        if t != num_tokens:
            raise ValueError(
                f"{op_name}: {name}.shape[0] ({t}) must match positions length ({num_tokens})"
            )
        if h <= 0 or d <= 0:
            raise ValueError(f"{op_name}: {name} must have positive H and D, got {(t, h, d)}")
        if head_size is not None and d != head_size:
            raise ValueError(
                f"{op_name}: {name}.shape[2] ({d}) must match head_size ({head_size})"
            )
        if tensor.stride(2) != 1:
            raise ValueError(
                f"{op_name}: 3D {name} must have stride(2)==1, got {tensor.stride()}"
            )
        return tensor, d
    if tensor.ndim == 2:
        if head_size is None or head_size <= 0:
            raise ValueError(
                f"{op_name}: head_size (> 0) is required when {name} is 2D [T, H*D]"
            )
        t, hidden = tensor.shape
        if t != num_tokens:
            raise ValueError(
                f"{op_name}: {name}.shape[0] ({t}) must match positions length ({num_tokens})"
            )
        if hidden <= 0 or (hidden % head_size) != 0:
            raise ValueError(
                f"{op_name}: 2D {name}.shape[1] ({hidden}) must be a positive multiple of head_size ({head_size})"
            )
        if tensor.stride(1) != 1:
            raise ValueError(
                f"{op_name}: 2D {name} must have stride(1)==1, got {tensor.stride()}"
            )
        h = hidden // head_size
        view_3d = torch.as_strided(
            tensor,
            (t, h, head_size),
            (tensor.stride(0), head_size, 1),
            storage_offset=tensor.storage_offset(),
        )
        return view_3d, head_size
    raise ValueError(
        f"{op_name}: {name} must be 2D [T, H*D] or 3D [T, H, D], got ndim={tensor.ndim}"
    )


def rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    head_size: Optional[int] = None,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """In-place rotary positional embedding on BF16 `query` (and optional `key`).

    Args:
        positions: `[T]` int32 or int64 token positions (rows with `pos < 0` are skipped).
        query: `[T, H_q, D]` (strided views allowed, `stride(-1)==1`) or `[T, H_q * D]`
            (requires `head_size`) BF16 CUDA tensor; modified in-place.
        key: Optional `[T, H_k, D]` or `[T, H_k * D]` BF16 CUDA tensor; modified in-place.
        cos_sin_cache: `[max_pos, rotary_dim]` BF16 or FP32 CUDA tensor (`rotary_dim <= D`,
            even); layout `[cos_0..cos_{half-1}, sin_0..sin_{half-1}]`.
        head_size: Optional head dimension `D` (required when `query` is 2D).
        is_neox_style: `True` for NeoX half-split `(i, i + half)`, `False` for GPT-J
            interleaved `(2*i, 2*i + 1)`.

    Returns:
        `(query, key)` modified in-place (`key` is `None` when passed as `None`).
    """
    op = "rotary_embedding"
    if not isinstance(is_neox_style, bool):
        raise ValueError(f"{op}: is_neox_style must be a bool, got {type(is_neox_style).__name__}")
    if head_size is not None and (isinstance(head_size, bool) or not isinstance(head_size, int)):
        raise ValueError(f"{op}: head_size must be an int or None, got {head_size!r}")

    pos_2d, pos_name, num_tokens = _view_positions_2d(op, positions)
    dev = positions.device
    q_3d, d = _as_3d_bf16(op, "query", query, num_tokens, head_size, dev)

    if key is not None:
        k_3d, _ = _as_3d_bf16(op, "key", key, num_tokens, d, dev)
        if num_tokens > 0 and k_3d.data_ptr() == q_3d.data_ptr():
            raise ValueError(f"{op}: query and key must not alias the same tensor")
        has_key = 1
    else:
        k_3d = _dummy_key(dev)
        has_key = 0

    cache_name, rotary_dim = _validate_cache(op, cos_sin_cache, dev)
    if rotary_dim > d:
        raise ValueError(
            f"{op}: rotary_dim ({rotary_dim}) must not exceed head_size ({d})"
        )

    aot_fn = require_aot_kernel(
        "rotary_embedding",
        _ROPE_KEYS[(cache_name, pos_name, is_neox_style)],
        device_index=dev.index,
    )
    if num_tokens == 0:
        return query, key

    aot_fn(pos_2d, q_3d, k_3d, cos_sin_cache, rotary_dim // 2, has_key)
    return query, key


def index_rope(
    index_q: torch.Tensor,
    index_k: Optional[torch.Tensor],
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_dim: int,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Single-launch in-place RoPE on leading `rope_dim` dims of DSA indexer `index_q` (& `index_k`).

    Slices the leading `rope_dim // 2` frequencies from `cos_sin_cache`
    (`cos = cache[pos, :half]`, `sin = cache[pos, cache_half : cache_half + half]`)
    and leaves dims `>= rope_dim` untouched.

    Args:
        index_q: `[T, H, D]` BF16 CUDA tensor (strided views allowed, `stride(2)==1`).
        index_k: Optional `[T, D]` BF16 CUDA tensor (strided views allowed, `stride(1)==1`).
        positions: `[T]` int32 or int64 token positions (`pos < 0` rows skipped safely).
        cos_sin_cache: `[max_pos, cache_rotary_dim]` BF16 or FP32 CUDA tensor.
        rope_dim: Even integer in `[0, min(D, cache_rotary_dim)]`.
        is_neox_style: `True` for NeoX half-split, `False` for GPT-J interleaved.

    Returns:
        `(index_q, index_k)` modified in-place.
    """
    op = "index_rope"
    if not isinstance(is_neox_style, bool):
        raise ValueError(f"{op}: is_neox_style must be a bool, got {type(is_neox_style).__name__}")
    if isinstance(rope_dim, bool) or not isinstance(rope_dim, int):
        raise ValueError(f"{op}: rope_dim must be an int, got {rope_dim!r}")

    pos_2d, pos_name, num_tokens = _view_positions_2d(op, positions)
    dev = positions.device

    if not isinstance(index_q, torch.Tensor) or not index_q.is_cuda or index_q.device != dev:
        raise ValueError(f"{op}: index_q must be a CUDA tensor on {dev}")
    if index_q.ndim != 3 or index_q.dtype != torch.bfloat16 or index_q.stride(2) != 1:
        raise ValueError(
            f"{op}: index_q must be 3D bfloat16 [T, H, D] with stride(2)==1, "
            f"got shape={tuple(index_q.shape)}, dtype={index_q.dtype}, stride={index_q.stride()}"
        )
    t_q, h_q, d = index_q.shape
    if t_q != num_tokens or h_q <= 0 or d <= 0:
        raise ValueError(
            f"{op}: index_q shape {(t_q, h_q, d)} incompatible with positions length {num_tokens}"
        )

    if index_k is not None:
        if not isinstance(index_k, torch.Tensor) or not index_k.is_cuda or index_k.device != dev:
            raise ValueError(f"{op}: index_k must be a CUDA tensor on {dev}")
        if index_k.ndim != 2 or index_k.dtype != torch.bfloat16 or index_k.stride(1) != 1:
            raise ValueError(
                f"{op}: index_k must be 2D bfloat16 [T, D] with stride(1)==1, "
                f"got shape={tuple(index_k.shape)}, dtype={index_k.dtype}, stride={index_k.stride()}"
            )
        if index_k.shape != (num_tokens, d):
            raise ValueError(
                f"{op}: index_k shape {tuple(index_k.shape)} must be ({num_tokens}, {d})"
            )
        if num_tokens > 0 and index_k.data_ptr() == index_q.data_ptr():
            raise ValueError(f"{op}: index_q and index_k must not alias the same tensor")
        k_3d = torch.as_strided(
            index_k,
            (num_tokens, 1, d),
            (index_k.stride(0), d, 1),
            storage_offset=index_k.storage_offset(),
        )
        has_key = 1
    else:
        k_3d = _dummy_key(dev)
        has_key = 0

    cache_name, cache_rotary_dim = _validate_cache(op, cos_sin_cache, dev)
    if rope_dim < 0 or (rope_dim % 2) != 0 or rope_dim > d or rope_dim > cache_rotary_dim:
        raise ValueError(
            f"{op}: rope_dim ({rope_dim}) must be even and in [0, min(D={d}, cache_rotary_dim={cache_rotary_dim})]"
        )

    aot_fn = require_aot_kernel(
        "rotary_embedding",
        _ROPE_KEYS[(cache_name, pos_name, is_neox_style)],
        device_index=dev.index,
    )
    if num_tokens == 0 or rope_dim == 0:
        return index_q, index_k

    aot_fn(pos_2d, index_q, k_3d, cos_sin_cache, rope_dim // 2, has_key)
    return index_q, index_k


__all__ = ["rotary_embedding", "index_rope"]
