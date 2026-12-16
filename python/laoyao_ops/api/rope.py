"""Public RoPE operator APIs (`rotary_embedding`, `index_rope`).

All APIs dispatch deterministically to precompiled Blackwell SM100/SM103 CuTe DSL
AOT `.so` kernels via TVM-FFI with strict Fail-Fast validation, zero silent fallback,
zero runtime `cutlass` imports, and full CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor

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
_FN_CACHE: dict[tuple[str, str, bool, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(cache_name: str, pos_name: str, is_neox: bool, dev_idx: Optional[int]) -> Any:
    ck = (cache_name, pos_name, is_neox, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel("rotary_embedding", _ROPE_KEYS[(cache_name, pos_name, is_neox)], device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _view_positions_2d(op_name: str, positions: torch.Tensor) -> tuple[torch.Tensor, str, int]:
    if not positions.is_cuda or positions.ndim != 1:
        raise ValueError(f"{op_name}: positions must be a 1D CUDA tensor")
    pos_name = _POS_DTYPE_NAMES.get(positions.dtype)
    if pos_name is None:
        raise ValueError(f"{op_name}: positions must have dtype int32 or int64, got {positions.dtype}")
    t = positions.shape[0]
    if t > _INT32_MAX:
        raise ValueError(f"{op_name}: supports at most {_INT32_MAX} tokens, got T={t}")
    pos_2d = positions.unsqueeze(1)
    return pos_2d, pos_name, t


def _validate_cache(
    op_name: str, cos_sin_cache: torch.Tensor, device: torch.device
) -> tuple[str, int]:
    if cos_sin_cache.device != device or cos_sin_cache.ndim != 2:
        raise ValueError(f"{op_name}: cos_sin_cache must be 2D CUDA [max_pos, rotary_dim] on {device}")
    cache_name = _CACHE_DTYPE_NAMES.get(cos_sin_cache.dtype)
    if cache_name is None:
        raise ValueError(f"{op_name}: cos_sin_cache must have dtype bfloat16 or float32, got {cos_sin_cache.dtype}")
    if cos_sin_cache.stride(1) != 1:
        raise ValueError(f"{op_name}: cos_sin_cache.stride(1) must be 1, got {cos_sin_cache.stride()}")
    cache_dim = cos_sin_cache.shape[1]
    if cache_dim <= 0 or (cache_dim & 1) != 0 or cache_dim > _INT32_MAX:
        raise ValueError(f"{op_name}: cos_sin_cache.shape[1] must be positive even <= {_INT32_MAX}, got {cache_dim}")
    return cache_name, cache_dim


def _as_3d_bf16(
    op_name: str,
    name: str,
    tensor: torch.Tensor,
    num_tokens: int,
    head_size: Optional[int],
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if tensor.device != device or tensor.dtype is not torch.bfloat16:
        raise ValueError(f"{op_name}: {name} must be CUDA bfloat16 on {device}")
    nd = tensor.ndim
    if nd == 3:
        t, h, d = tensor.shape
        if t != num_tokens or h <= 0 or d <= 0:
            raise ValueError(f"{op_name}: invalid 3D {name} shape {(t, h, d)} for T={num_tokens}")
        if head_size is not None and d != head_size:
            raise ValueError(f"{op_name}: {name}.shape[2] ({d}) must match head_size ({head_size})")
        if tensor.stride(2) != 1:
            raise ValueError(f"{op_name}: 3D {name} must have stride(2)==1, got {tensor.stride()}")
        return tensor, d
    if nd == 2:
        if head_size is None or head_size <= 0:
            raise ValueError(f"{op_name}: head_size (> 0) is required when {name} is 2D [T, H*D]")
        t, hidden = tensor.shape
        if t != num_tokens or hidden <= 0 or (hidden % head_size) != 0:
            raise ValueError(f"{op_name}: invalid 2D {name} shape {(t, hidden)} for T={num_tokens}, head_size={head_size}")
        s0, s1 = tensor.stride()
        if s1 != 1:
            raise ValueError(f"{op_name}: 2D {name} must have stride(1)==1, got {(s0, s1)}")
        h = hidden // head_size
        view_3d = tensor.view(t, h, head_size) if s0 == hidden else torch.as_strided(
            tensor, (t, h, head_size), (s0, head_size, 1), storage_offset=tensor.storage_offset()
        )
        return view_3d, head_size
    raise ValueError(f"{op_name}: {name} must be 2D [T, H*D] or 3D [T, H, D], got ndim={nd}")


def rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    cos_sin_cache: torch.Tensor,
    head_size: Optional[int] = None,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """In-place rotary positional embedding on BF16 `query` (and optional `key`)."""
    op = "rotary_embedding"
    if type(is_neox_style) is not bool:
        raise ValueError(f"{op}: is_neox_style must be a bool, got {type(is_neox_style).__name__}")
    if head_size is not None and type(head_size) is not int:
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
        k_3d = get_dummy_tensor(dev, torch.bfloat16, (1, 1, 2))
        has_key = 0

    cache_name, rotary_dim = _validate_cache(op, cos_sin_cache, dev)
    if rotary_dim > d:
        raise ValueError(f"{op}: rotary_dim ({rotary_dim}) must not exceed head_size ({d})")

    aot_fn = _get_fn(cache_name, pos_name, is_neox_style, dev.index)
    if num_tokens == 0:
        return query, key

    aot_fn(pos_2d, q_3d, k_3d, cos_sin_cache, rotary_dim >> 1, has_key)
    return query, key


def index_rope(
    index_q: torch.Tensor,
    index_k: Optional[torch.Tensor],
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_dim: int,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Single-launch in-place RoPE on leading `rope_dim` dims of DSA indexer `index_q` (& `index_k`)."""
    op = "index_rope"
    if type(is_neox_style) is not bool:
        raise ValueError(f"{op}: is_neox_style must be a bool, got {type(is_neox_style).__name__}")
    if type(rope_dim) is not int:
        raise ValueError(f"{op}: rope_dim must be an int, got {rope_dim!r}")

    pos_2d, pos_name, num_tokens = _view_positions_2d(op, positions)
    dev = positions.device

    if index_q.device != dev or index_q.ndim != 3 or index_q.dtype is not torch.bfloat16 or index_q.stride(2) != 1:
        raise ValueError(f"{op}: index_q must be 3D CUDA bfloat16 [T, H, D] with stride(2)==1 on {dev}")
    t_q, h_q, d = index_q.shape
    if t_q != num_tokens or h_q <= 0 or d <= 0:
        raise ValueError(f"{op}: index_q shape {(t_q, h_q, d)} incompatible with positions length {num_tokens}")

    if index_k is not None:
        if (
            index_k.device != dev
            or index_k.ndim != 2
            or index_k.dtype is not torch.bfloat16
            or index_k.shape[0] != num_tokens
            or index_k.shape[1] != d
            or index_k.stride(1) != 1
        ):
            raise ValueError(f"{op}: index_k must be 2D CUDA bfloat16 ({num_tokens}, {d}) with stride(1)==1 on {dev}")
        if num_tokens > 0 and index_k.data_ptr() == index_q.data_ptr():
            raise ValueError(f"{op}: index_q and index_k must not alias the same tensor")
        k_3d = index_k.unsqueeze(1)
        has_key = 1
    else:
        k_3d = get_dummy_tensor(dev, torch.bfloat16, (1, 1, 2))
        has_key = 0

    cache_name, cache_rotary_dim = _validate_cache(op, cos_sin_cache, dev)
    if rope_dim < 0 or (rope_dim & 1) != 0 or rope_dim > d or rope_dim > cache_rotary_dim:
        raise ValueError(
            f"{op}: rope_dim ({rope_dim}) must be even and in [0, min(D={d}, cache_rotary_dim={cache_rotary_dim})]"
        )

    aot_fn = _get_fn(cache_name, pos_name, is_neox_style, dev.index)
    if num_tokens == 0 or rope_dim == 0:
        return index_q, index_k

    aot_fn(pos_2d, index_q, k_3d, cos_sin_cache, rope_dim >> 1, has_key)
    return index_q, index_k


__all__ = ["rotary_embedding", "index_rope"]
