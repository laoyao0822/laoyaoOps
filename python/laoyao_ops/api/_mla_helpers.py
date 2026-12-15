"""Public MLA cache, query concat/quant, and fused value+gate helper APIs.

Dispatches deterministically to precompiled Blackwell SM100/SM103 offline CUDA AOT
`.so` kernels via TVM-FFI with strict Fail-Fast contract checks, zero silent fallback,
zero `cutlass` runtime imports, and full CUDA Graph compatibility:

1. `mla_kv_cache_insert`: Single-layer (`[T, ...]`) & grouped multi-layer (`[L, T, ...]`)
   paged MLA KV cache insert (`BF16`, `FP8_E4M3`, `FP8_DS_MLA`), supporting `int32`/`int64`
   `slot_mapping` (`slot < 0` skips), row-strided inputs, and arbitrary `block_stride_bytes`.
2. `mla_kv_gather_upconvert`: Paged MLA KV gather & upconversion to contiguous BF16
   (`BF16`, `FP8_E4M3`, `FP8_DS_MLA`) via O(1) `token_to_seq` lookup.
3. `mla_q_concat_quant`: Single-pass 256b/128b vectorized `q_nope` + `q_pe` concatenation
   with optional static per-tensor FP8 E4M3FN quantization and zero-copy transposed inputs.
4. `mla_value_gate`: Fused `latent @ W_UV` + optional `sigmoid(gate)` via unified Tensor Core
   MMA + optional Split-K (both K-contiguous and V-contiguous `W_UV`), emitting either BF16
   `[T, H, V]` (`out_mxfp8=False`) or direct OCP MXFP8 `(out_q, out_sf)` (`out_mxfp8=True`)
   with in-kernel `SWIZZLE_32_4_4` or linear scales.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape
from laoyao_ops.kernels.sm100.mla_dsa.cache.mla_q_value import mla_value_gate_workspace_elems

__all__ = [
    "mla_kv_cache_insert",
    "mla_kv_gather_upconvert",
    "mla_q_concat_quant",
    "mla_value_gate",
]

_INT32_MAX: int = (1 << 31) - 1
_GRID_MAX_YZ: int = 65535

_SUPPORTED_MLA_KV_FORMATS: frozenset[KVCacheFormat] = frozenset(
    {
        KVCacheFormat.BF16,
        KVCacheFormat.FP8_E4M3,
        KVCacheFormat.FP8_DS_MLA,
    }
)

_MLA_KV_FMT_KEYS: dict[KVCacheFormat, StaticKey] = {
    fmt: canonicalize_key(kv_format=fmt.value) for fmt in _SUPPORTED_MLA_KV_FORMATS
}

_MLA_Q_CONCAT_KEYS: dict[bool, StaticKey] = {
    False: canonicalize_key(out_dtype="bf16"),
    True: canonicalize_key(out_dtype="fp8_e4m3"),
}

_MLA_VALUE_GATE_KEYS: dict[bool, StaticKey] = {
    False: canonicalize_key(dtype="bf16"),
    True: canonicalize_key(dtype="bf16", out_dtype="mxfp8"),
}
_MXFP8_SF_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt for dt in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)) if dt is not None
)
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _dummy(dtype: torch.dtype, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    return get_typed_workspace(f"mla_helper_dummy_{dtype}", numel, dtype, device).view(shape)


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    max_off = sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    return start, start + (max_off + 1) * t.element_size()


def _buffers_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _tensor_byte_span(a)
    b_start, b_end = _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


def _check_non_overlapping(
    op_name: str, out: torch.Tensor, inputs: Sequence[torch.Tensor]
) -> None:
    for inp in inputs:
        if _buffers_overlap(out, inp):
            raise ValueError(f"{op_name}: out must not alias or overlap input tensors")


def _check_same_cuda(op_name: str, dev: torch.device, *tensors: torch.Tensor) -> None:
    if dev.type != "cuda":
        raise ValueError(f"{op_name}: expected CUDA tensors, got device={dev}")
    for t in tensors:
        if not isinstance(t, torch.Tensor) or t.device != dev:
            raise ValueError(f"{op_name}: all tensors must be CUDA tensors on {dev}")


def _resolve_mla_kv_format(op_name: str, kv_format: Union[KVCacheFormat, str]) -> KVCacheFormat:
    try:
        fmt = KVCacheFormat(kv_format)
    except ValueError as exc:
        raise ValueError(f"{op_name}: unsupported kv_format={kv_format!r}") from exc
    if fmt not in _SUPPORTED_MLA_KV_FORMATS:
        raise ValueError(
            f"{op_name}: unsupported MLA kv_format={fmt.value!r}; "
            f"expected one of ('bf16', 'fp8_e4m3', 'fp8_ds_mla')"
        )
    return fmt


def _mla_entry_bytes(op_name: str, fmt: KVCacheFormat, kv_dim: int, rope_dim: int) -> int:
    if kv_dim <= 0 or kv_dim > _INT32_MAX:
        raise ValueError(f"{op_name}: kv_dim must be in (0, {_INT32_MAX}], got {kv_dim}")
    if rope_dim < 0 or rope_dim > _INT32_MAX:
        raise ValueError(f"{op_name}: rope_dim must be in [0, {_INT32_MAX}], got {rope_dim}")
    if fmt == KVCacheFormat.BF16:
        return (kv_dim + rope_dim) * 2
    if fmt == KVCacheFormat.FP8_E4M3:
        return kv_dim + rope_dim
    if (kv_dim % 128) != 0:
        raise ValueError(f"{op_name}: FP8_DS_MLA requires kv_dim divisible by 128, got {kv_dim}")
    return kv_dim + (kv_dim // 128) * 4 + rope_dim * 2


def _check_mla_kv_cache_dtype(
    op_name: str, kv_cache: torch.Tensor, fmt: KVCacheFormat
) -> torch.Tensor:
    if fmt == KVCacheFormat.BF16:
        if kv_cache.dtype not in (torch.bfloat16, torch.uint8):
            raise ValueError(
                f"{op_name}: BF16 kv_cache must be bfloat16 or uint8, got {kv_cache.dtype}"
            )
        return kv_cache
    if kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(
            f"{op_name}: {fmt.value} kv_cache must be uint8 or float8_e4m3fn, got {kv_cache.dtype}"
        )
    return kv_cache.view(torch.uint8) if kv_cache.dtype == torch.float8_e4m3fn else kv_cache


# ---------------------------------------------------------------------------
# 1. mla_kv_cache_insert (P2-09a)
# ---------------------------------------------------------------------------


def mla_kv_cache_insert(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
    k_scale: Optional[torch.Tensor] = None,
) -> None:
    """Insert MLA compressed KV (`kv_c`, `k_pe`) into a paged KV cache in-place.

    Supports single-layer 2D (`[T, D]`) and grouped multi-layer 3D (`[L, T, D]`) inputs,
    `int32`/`int64` `slot_mapping` (`slot < 0` skips), arbitrary dynamic dimensions,
    row-strided inputs, and explicit byte-level `block_stride_bytes` (e.g. packed
    `[MLA | Indexer]` pools).
    """
    op = "mla_kv_cache_insert"
    fmt = _resolve_mla_kv_format(op, kv_format)

    if not isinstance(kv_c, torch.Tensor) or not kv_c.is_cuda:
        raise ValueError(f"{op}: kv_c must be a CUDA tensor")
    dev = kv_c.device
    _check_same_cuda(op, dev, k_pe, kv_cache, slot_mapping)

    if kv_c.dtype != torch.bfloat16 or k_pe.dtype != torch.bfloat16:
        raise ValueError(
            f"{op}: kv_c and k_pe must be bfloat16, got kv_c={kv_c.dtype}, k_pe={k_pe.dtype}"
        )
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{op}: slot_mapping must be int32 or int64, got {slot_mapping.dtype}")

    if kv_c.ndim == 2:
        grouped = False
        num_layers = 1
        num_tokens, kv_dim = kv_c.shape
        if kv_c.stride(1) != 1 or kv_c.stride(0) < 0:
            raise ValueError(f"{op}: kv_c must have stride(1)==1 and stride(0)>=0, got {kv_c.stride()}")
        if k_pe.ndim != 2 or k_pe.size(0) != num_tokens:
            raise ValueError(
                f"{op}: k_pe must be 2D [{num_tokens}, rope_dim], got {tuple(k_pe.shape)}"
            )
        rope_dim = k_pe.size(1)
        if (rope_dim > 0 and k_pe.stride(1) != 1) or k_pe.stride(0) < 0:
            raise ValueError(f"{op}: k_pe must have stride(1)==1 and stride(0)>=0, got {k_pe.stride()}")
        if kv_cache.ndim != 3:
            raise ValueError(
                f"{op}: single-layer kv_cache must be 3D [num_blocks, block_size, entry], "
                f"got ndim={kv_cache.ndim}"
            )
        num_blocks, block_size, row_elems = kv_cache.shape
        if kv_cache.stride(2) != 1 or kv_cache.stride(0) < 0 or kv_cache.stride(1) < 0:
            raise ValueError(
                f"{op}: kv_cache must have stride(2)==1 and non-negative strides, got {kv_cache.stride()}"
            )
        if slot_mapping.ndim != 1 or slot_mapping.size(0) != num_tokens or (
            num_tokens > 1 and slot_mapping.stride(0) != 1
        ):
            raise ValueError(
                f"{op}: single-layer slot_mapping must be contiguous 1D [{num_tokens}], "
                f"got shape={tuple(slot_mapping.shape)}, stride={slot_mapping.stride()}"
            )
    elif kv_c.ndim == 3:
        grouped = True
        num_layers, num_tokens, kv_dim = kv_c.shape
        if kv_c.stride(2) != 1 or kv_c.stride(0) < 0 or kv_c.stride(1) < 0:
            raise ValueError(
                f"{op}: grouped kv_c must have stride(2)==1 and non-negative strides, got {kv_c.stride()}"
            )
        if k_pe.ndim != 3 or k_pe.shape[:2] != (num_layers, num_tokens):
            raise ValueError(
                f"{op}: grouped k_pe must be 3D [{num_layers}, {num_tokens}, rope_dim], "
                f"got {tuple(k_pe.shape)}"
            )
        rope_dim = k_pe.size(2)
        if (rope_dim > 0 and k_pe.stride(2) != 1) or k_pe.stride(0) < 0 or k_pe.stride(1) < 0:
            raise ValueError(
                f"{op}: grouped k_pe must have stride(2)==1 and non-negative strides, got {k_pe.stride()}"
            )
        if kv_cache.ndim != 4 or kv_cache.size(0) != num_layers:
            raise ValueError(
                f"{op}: grouped kv_cache must be 4D [{num_layers}, num_blocks, block_size, entry], "
                f"got {tuple(kv_cache.shape)}"
            )
        _, num_blocks, block_size, row_elems = kv_cache.shape
        if (
            kv_cache.stride(3) != 1
            or kv_cache.stride(0) < 0
            or kv_cache.stride(1) < 0
            or kv_cache.stride(2) < 0
        ):
            raise ValueError(
                f"{op}: grouped kv_cache must have stride(3)==1 and non-negative strides, "
                f"got {kv_cache.stride()}"
            )
        if slot_mapping.ndim == 1:
            if slot_mapping.size(0) != num_tokens or (num_tokens > 1 and slot_mapping.stride(0) != 1):
                raise ValueError(
                    f"{op}: 1D slot_mapping for grouped insert must be contiguous [{num_tokens}], "
                    f"got shape={tuple(slot_mapping.shape)}, stride={slot_mapping.stride()}"
                )
        elif slot_mapping.ndim == 2:
            if (
                slot_mapping.shape != (num_layers, num_tokens)
                or slot_mapping.stride(0) < 0
                or (num_tokens > 1 and slot_mapping.stride(1) != 1)
            ):
                raise ValueError(
                    f"{op}: 2D slot_mapping for grouped insert must be [{num_layers}, {num_tokens}] "
                    f"with stride(1)==1, got shape={tuple(slot_mapping.shape)}, stride={slot_mapping.stride()}"
                )
        else:
            raise ValueError(
                f"{op}: grouped slot_mapping must be 1D [T] or 2D [L, T], got ndim={slot_mapping.ndim}"
            )
    else:
        raise ValueError(f"{op}: kv_c must be 2D [T, kv_dim] or 3D [L, T, kv_dim], got ndim={kv_c.ndim}")

    if num_layers > _GRID_MAX_YZ:
        raise ValueError(f"{op}: num_layers={num_layers} exceeds limit {_GRID_MAX_YZ}")
    if num_tokens > _INT32_MAX:
        raise ValueError(f"{op}: T={num_tokens} exceeds limit {_INT32_MAX}")
    if num_blocks < 1 or block_size < 1:
        raise ValueError(
            f"{op}: kv_cache requires num_blocks >= 1 and block_size >= 1, "
            f"got num_blocks={num_blocks}, block_size={block_size}"
        )

    required_bytes = _mla_entry_bytes(op, fmt, kv_dim, rope_dim)
    cache_arg = _check_mla_kv_cache_dtype(op, kv_cache, fmt)
    elem_bytes = kv_cache.element_size()
    row_bytes = row_elems * elem_bytes
    if row_bytes < required_bytes:
        raise ValueError(
            f"{op}: kv_cache row size ({row_bytes} B) < required {required_bytes} B for {fmt.value}"
        )
    entry_stride_bytes = kv_cache.stride(-2) * elem_bytes
    block_stride_bytes = kv_cache.stride(-3) * elem_bytes
    if block_size > 1 and entry_stride_bytes < required_bytes:
        raise ValueError(
            f"{op}: kv_cache entry stride ({entry_stride_bytes} B) < required {required_bytes} B"
        )
    if num_blocks > 1 and block_stride_bytes < (block_size - 1) * entry_stride_bytes + required_bytes:
        raise ValueError(
            f"{op}: kv_cache block stride ({block_stride_bytes} B) overlaps adjacent blocks"
        )

    if fmt == KVCacheFormat.FP8_E4M3 and k_scale is not None:
        _check_same_cuda(op, dev, k_scale)
        if k_scale.dtype != torch.float32 or not k_scale.is_contiguous():
            raise ValueError(
                f"{op}: k_scale must be contiguous float32, "
                f"got dtype={k_scale.dtype}, contiguous={k_scale.is_contiguous()}"
            )
        valid_scalar = k_scale.ndim == 0 or (k_scale.ndim == 1 and k_scale.size(0) == 1)
        valid_grouped = grouped and k_scale.ndim == 1 and k_scale.size(0) == num_layers
        if not (valid_scalar or valid_grouped):
            expected = f"(), (1,), or ({num_layers},)" if grouped else "() or (1,)"
            raise ValueError(f"{op}: k_scale must have shape {expected}, got {tuple(k_scale.shape)}")
        scale_arg, has_scale = k_scale, 1
    else:
        scale_arg, has_scale = _dummy(torch.float32, (1,), dev), 0

    fn = require_aot_kernel(op, _MLA_KV_FMT_KEYS[fmt], device_index=dev.index)
    if num_tokens == 0 or num_layers == 0:
        return

    fn(kv_c, k_pe, cache_arg, slot_mapping, scale_arg, has_scale)


# ---------------------------------------------------------------------------
# 2. mla_kv_gather_upconvert (P2-09b)
# ---------------------------------------------------------------------------


def mla_kv_gather_upconvert(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_DS_MLA,
    k_scale: Optional[torch.Tensor] = None,
    kv_dim: int = 512,
    rope_dim: int = 64,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather paged MLA KV rows across `block_table` and upconvert to `[N_out, kv_dim + rope_dim]` BF16."""
    op = "mla_kv_gather_upconvert"
    fmt = _resolve_mla_kv_format(op, kv_format)

    if isinstance(kv_dim, bool) or not isinstance(kv_dim, int):
        raise ValueError(f"{op}: kv_dim must be an int, got {kv_dim!r}")
    if isinstance(rope_dim, bool) or not isinstance(rope_dim, int):
        raise ValueError(f"{op}: rope_dim must be an int, got {rope_dim!r}")
    required_bytes = _mla_entry_bytes(op, fmt, kv_dim, rope_dim)

    if not isinstance(kv_cache, torch.Tensor) or not kv_cache.is_cuda:
        raise ValueError(f"{op}: kv_cache must be a CUDA tensor")
    dev = kv_cache.device
    _check_same_cuda(op, dev, block_table, cu_seq_lens, token_to_seq)

    if kv_cache.ndim != 3:
        raise ValueError(
            f"{op}: kv_cache must be 3D [num_blocks, block_size, entry], got ndim={kv_cache.ndim}"
        )
    num_blocks, block_size, row_elems = kv_cache.shape
    if num_blocks < 1 or block_size < 1 or block_size > _INT32_MAX:
        raise ValueError(
            f"{op}: invalid kv_cache dims num_blocks={num_blocks}, block_size={block_size}"
        )
    if kv_cache.stride(2) != 1 or kv_cache.stride(0) < 0 or kv_cache.stride(1) < 0:
        raise ValueError(
            f"{op}: kv_cache must have stride(2)==1 and non-negative strides, got {kv_cache.stride()}"
        )

    cache_arg = _check_mla_kv_cache_dtype(op, kv_cache, fmt)
    row_bytes = row_elems * kv_cache.element_size()
    if row_bytes < required_bytes:
        raise ValueError(
            f"{op}: kv_cache row size ({row_bytes} B) < required {required_bytes} B for {fmt.value}"
        )

    if block_table.ndim != 2 or block_table.dtype != torch.int32 or (
        block_table.size(1) > 1 and block_table.stride(1) != 1
    ):
        raise ValueError(
            f"{op}: block_table must be 2D int32 [num_reqs, max_blocks] with stride(1)==1, "
            f"got shape={tuple(block_table.shape)}, dtype={block_table.dtype}"
        )
    num_reqs = block_table.size(0)
    if num_reqs > _INT32_MAX or block_table.size(1) > _INT32_MAX:
        raise ValueError(f"{op}: block_table shape {tuple(block_table.shape)} exceeds int32 limit")

    if (
        cu_seq_lens.ndim != 1
        or cu_seq_lens.dtype != torch.int32
        or not cu_seq_lens.is_contiguous()
        or cu_seq_lens.size(0) != num_reqs + 1
    ):
        raise ValueError(
            f"{op}: cu_seq_lens must be contiguous 1D int32 [{num_reqs + 1}], "
            f"got shape={tuple(cu_seq_lens.shape)}, dtype={cu_seq_lens.dtype}"
        )

    if token_to_seq.ndim != 1 or token_to_seq.dtype != torch.int32 or not token_to_seq.is_contiguous():
        raise ValueError(
            f"{op}: token_to_seq must be contiguous 1D int32, "
            f"got shape={tuple(token_to_seq.shape)}, dtype={token_to_seq.dtype}"
        )
    n_out = token_to_seq.size(0)
    if n_out > _INT32_MAX:
        raise ValueError(f"{op}: N_out={n_out} exceeds int32 limit")

    if fmt == KVCacheFormat.FP8_E4M3 and k_scale is not None:
        _check_same_cuda(op, dev, k_scale)
        if (
            k_scale.dtype != torch.float32
            or not k_scale.is_contiguous()
            or k_scale.numel() != 1
            or k_scale.ndim > 1
        ):
            raise ValueError(
                f"{op}: k_scale must be a 0D/1-element contiguous CUDA float32 tensor, "
                f"got shape={tuple(k_scale.shape)}, dtype={k_scale.dtype}"
            )
        scale_arg, has_scale = k_scale, 1
    else:
        scale_arg, has_scale = _dummy(torch.float32, (1,), dev), 0

    total_dim = kv_dim + rope_dim
    if out is None:
        out_buf = torch.empty((n_out, total_dim), dtype=torch.bfloat16, device=dev)
    else:
        _check_same_cuda(op, dev, out)
        if (
            out.ndim != 2
            or out.shape != (n_out, total_dim)
            or out.dtype != torch.bfloat16
            or out.stride(1) != 1
            or out.stride(0) < 0
        ):
            raise ValueError(
                f"{op}: out must be bfloat16 ({n_out}, {total_dim}) with stride(1)==1, "
                f"got shape={tuple(out.shape)}, dtype={out.dtype}, stride={out.stride()}"
            )
        _check_non_overlapping(op, out, [kv_cache, block_table, cu_seq_lens, token_to_seq])
        out_buf = out

    fn = require_aot_kernel(op, _MLA_KV_FMT_KEYS[fmt], device_index=dev.index)
    if n_out == 0 or num_reqs == 0:
        return out_buf

    fn(
        cache_arg,
        block_table,
        cu_seq_lens,
        token_to_seq,
        scale_arg,
        out_buf,
        kv_dim,
        rope_dim,
        has_scale,
    )
    return out_buf


# ---------------------------------------------------------------------------
# 3. mla_q_concat_quant (P2-10a)
# ---------------------------------------------------------------------------


def mla_q_concat_quant(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    *,
    q_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Concatenate `q_nope` `[T, H, kv_dim]` + `q_pe` `[T, H, rope_dim]`, optionally quantizing to FP8.

    Supports non-contiguous `(H, T, kv_dim).transpose(0, 1)` strides on `q_nope` (e.g., direct
    output of `torch.bmm(q_nope.T, W_UK_T)`) with zero intermediate copy.
    """
    op = "mla_q_concat_quant"
    if not isinstance(q_nope, torch.Tensor) or not q_nope.is_cuda:
        raise ValueError(f"{op}: q_nope must be a CUDA tensor")
    dev = q_nope.device
    _check_same_cuda(op, dev, q_pe)

    if q_nope.dtype != torch.bfloat16 or q_pe.dtype != torch.bfloat16:
        raise ValueError(
            f"{op}: q_nope and q_pe must be bfloat16, got q_nope={q_nope.dtype}, q_pe={q_pe.dtype}"
        )
    if q_nope.ndim != 3 or q_pe.ndim != 3:
        raise ValueError(
            f"{op}: q_nope and q_pe must be 3D [T, H, D], "
            f"got q_nope={tuple(q_nope.shape)}, q_pe={tuple(q_pe.shape)}"
        )

    num_tokens, num_heads, kv_dim = q_nope.shape
    rope_dim = q_pe.size(2)
    if q_pe.shape[:2] != (num_tokens, num_heads):
        raise ValueError(
            f"{op}: q_pe shape {tuple(q_pe.shape)} must match q_nope leading dims ({num_tokens}, {num_heads})"
        )
    if num_tokens > _INT32_MAX or num_heads < 1 or num_heads > _INT32_MAX:
        raise ValueError(f"{op}: invalid (T={num_tokens}, H={num_heads})")
    if kv_dim <= 0 or (kv_dim % 8) != 0 or kv_dim > _INT32_MAX:
        raise ValueError(f"{op}: kv_dim must be > 0 and divisible by 8, got {kv_dim}")
    if rope_dim < 0 or (rope_dim % 8) != 0 or rope_dim > _INT32_MAX:
        raise ValueError(f"{op}: rope_dim must be >= 0 and divisible by 8, got {rope_dim}")
    if q_nope.stride(2) != 1 or q_nope.stride(0) < 0 or q_nope.stride(1) < 0:
        raise ValueError(
            f"{op}: q_nope must have stride(2)==1 and non-negative strides, got {q_nope.stride()}"
        )
    if (rope_dim > 0 and q_pe.stride(2) != 1) or q_pe.stride(0) < 0 or q_pe.stride(1) < 0:
        raise ValueError(
            f"{op}: q_pe must have stride(2)==1 and non-negative strides, got {q_pe.stride()}"
        )

    quantize = q_scale is not None
    if quantize:
        assert q_scale is not None
        _check_same_cuda(op, dev, q_scale)
        if (
            q_scale.dtype != torch.float32
            or not q_scale.is_contiguous()
            or q_scale.numel() != 1
            or q_scale.ndim > 1
        ):
            raise ValueError(
                f"{op}: q_scale must be a 0D/1-element contiguous CUDA float32 tensor, "
                f"got shape={tuple(q_scale.shape)}, dtype={q_scale.dtype}"
            )
        scale_arg = q_scale
        out_dtype = torch.float8_e4m3fn
    else:
        scale_arg = _dummy(torch.float32, (1,), dev)
        out_dtype = torch.bfloat16

    out_shape = (num_tokens, num_heads, kv_dim + rope_dim)
    if out is None:
        out_buf = torch.empty(out_shape, dtype=out_dtype, device=dev)
    else:
        _check_same_cuda(op, dev, out)
        if (
            out.ndim != 3
            or out.shape != out_shape
            or out.dtype != out_dtype
            or out.stride(2) != 1
            or out.stride(0) < 0
            or out.stride(1) < 0
        ):
            raise ValueError(
                f"{op}: out must be {out_dtype} {out_shape} with stride(2)==1, "
                f"got shape={tuple(out.shape)}, dtype={out.dtype}, stride={out.stride()}"
            )
        inps = [q_nope, q_pe] if not quantize else [q_nope, q_pe, scale_arg]
        _check_non_overlapping(op, out, inps)
        out_buf = out

    fn = require_aot_kernel(op, _MLA_Q_CONCAT_KEYS[quantize], device_index=dev.index)
    if num_tokens == 0:
        return out_buf

    out_arg = out_buf.view(torch.uint8) if quantize else out_buf
    fn(q_nope, q_pe, scale_arg, out_arg)
    return out_buf


# ---------------------------------------------------------------------------
# 4. mla_value_gate (P2-10b)
# ---------------------------------------------------------------------------


def mla_value_gate(
    latent_out: torch.Tensor,
    w_uv: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
    *,
    w_uv_transposed: bool = False,
    out: Optional[torch.Tensor] = None,
    out_mxfp8: bool = False,
    swizzled: bool = True,
    out_q: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Fused MLA value projection (`W_UV`), optional sigmoid output gate, and optional MXFP8 output.

    Computes via unified Blackwell SM103 Tensor Core MMA (with optional PDL Split-K when
    the base tile grid under-fills the GPU):
      - `out_mxfp8=False`: returns BF16 `[T, H, V]` computing
        `bf16(bf16(latent_out[t, h, :] @ W_UV[h]) * bf16(sigmoid(gate[t, h, :])))`
        (or `bf16(latent_out[t, h, :] @ W_UV[h])` when `gate is None`).
      - `out_mxfp8=True`: directly quantizes the FP32 MMA + optional sigmoid gate output into
        OCP MXFP8 (`group_size=32`, E4M3FN + UE8M0 RCEIL) returning `(out_q, out_sf)` with
        `out_q: [T, H*V]` (`float8_e4m3fn`) and `out_sf` in `SWIZZLE_32_4_4` (all padding bytes
        zeroed in-kernel) or linear `[T, (H*V)//32]` layout.
    """
    op = "mla_value_gate"
    if not isinstance(w_uv_transposed, bool):
        raise ValueError(f"{op}: w_uv_transposed must be a bool, got {type(w_uv_transposed).__name__}")
    if not isinstance(out_mxfp8, bool):
        raise ValueError(f"{op}: out_mxfp8 must be a bool, got {type(out_mxfp8).__name__}")
    if not out_mxfp8:
        if out_q is not None or out_sf is not None:
            raise ValueError(f"{op}: out_q and out_sf require out_mxfp8=True")
    else:
        if out is not None:
            raise ValueError(f"{op}: out cannot be specified when out_mxfp8=True; use out_q and out_sf")
        if not isinstance(swizzled, bool):
            raise ValueError(f"{op}: swizzled must be a bool, got {type(swizzled).__name__}")

    if not isinstance(latent_out, torch.Tensor) or not latent_out.is_cuda:
        raise ValueError(f"{op}: latent_out must be a CUDA tensor")
    dev = latent_out.device
    _check_same_cuda(op, dev, w_uv)

    if latent_out.dtype != torch.bfloat16 or w_uv.dtype != torch.bfloat16:
        raise ValueError(
            f"{op}: latent_out and w_uv must be bfloat16, "
            f"got latent_out={latent_out.dtype}, w_uv={w_uv.dtype}"
        )
    if latent_out.ndim != 3 or w_uv.ndim != 3:
        raise ValueError(
            f"{op}: latent_out and w_uv must be 3D, "
            f"got latent_out={tuple(latent_out.shape)}, w_uv={tuple(w_uv.shape)}"
        )

    num_tokens, num_heads, kv_dim = latent_out.shape
    if num_tokens > _INT32_MAX or num_heads < 1 or num_heads > _GRID_MAX_YZ or kv_dim < 1 or kv_dim > _INT32_MAX:
        raise ValueError(f"{op}: invalid latent_out shape {tuple(latent_out.shape)}")
    if latent_out.stride(2) != 1 or latent_out.stride(0) < 0 or latent_out.stride(1) < 0:
        raise ValueError(
            f"{op}: latent_out must have stride(2)==1 and non-negative strides, got {latent_out.stride()}"
        )

    if w_uv.size(0) != num_heads:
        raise ValueError(
            f"{op}: w_uv.size(0) ({w_uv.size(0)}) must match num_heads ({num_heads})"
        )
    if not w_uv_transposed:
        if w_uv.size(1) != kv_dim:
            raise ValueError(
                f"{op}: w_uv (w_uv_transposed=False) must be [{num_heads}, {kv_dim}, v_dim], "
                f"got {tuple(w_uv.shape)}"
            )
        v_dim = w_uv.size(2)
        w_k_stride, w_v_stride = w_uv.stride(1), w_uv.stride(2)
    else:
        if w_uv.size(2) != kv_dim:
            raise ValueError(
                f"{op}: w_uv (w_uv_transposed=True) must be [{num_heads}, v_dim, {kv_dim}], "
                f"got {tuple(w_uv.shape)}"
            )
        v_dim = w_uv.size(1)
        w_v_stride, w_k_stride = w_uv.stride(1), w_uv.stride(2)

    if v_dim < 1 or v_dim > _INT32_MAX:
        raise ValueError(f"{op}: invalid v_dim={v_dim}")
    if w_uv.stride(0) < 0 or w_k_stride < 0 or w_v_stride < 0 or (w_k_stride != 1 and w_v_stride != 1):
        raise ValueError(
            f"{op}: w_uv must be contiguous along either kv_dim or v_dim with non-negative strides, "
            f"got shape={tuple(w_uv.shape)}, stride={w_uv.stride()}"
        )

    if gate is not None:
        _check_same_cuda(op, dev, gate)
        if gate.dtype != torch.bfloat16:
            raise ValueError(f"{op}: gate must be bfloat16, got {gate.dtype}")
        if gate.ndim == 3:
            if (
                gate.shape != (num_tokens, num_heads, v_dim)
                or gate.stride(2) != 1
                or gate.stride(0) < 0
                or gate.stride(1) < 0
            ):
                raise ValueError(
                    f"{op}: 3D gate must be ({num_tokens}, {num_heads}, {v_dim}) with stride(2)==1, "
                    f"got shape={tuple(gate.shape)}, stride={gate.stride()}"
                )
        elif gate.ndim == 2:
            if (
                gate.shape != (num_tokens, num_heads * v_dim)
                or gate.stride(1) != 1
                or gate.stride(0) < 0
            ):
                raise ValueError(
                    f"{op}: 2D gate must be ({num_tokens}, {num_heads * v_dim}) with stride(1)==1, "
                    f"got shape={tuple(gate.shape)}, stride={gate.stride()}"
                )
        else:
            raise ValueError(f"{op}: gate must be 2D or 3D, got ndim={gate.ndim}")
        gate_arg, has_gate = gate, 1
    else:
        gate_arg, has_gate = _dummy(torch.bfloat16, (1, 1, 1), dev), 0

    inps = [latent_out, w_uv] if gate is None else [latent_out, w_uv, gate]

    if not out_mxfp8:
        out_shape = (num_tokens, num_heads, v_dim)
        if out is None:
            out_buf = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
        else:
            _check_same_cuda(op, dev, out)
            if (
                out.ndim != 3
                or out.shape != out_shape
                or out.dtype != torch.bfloat16
                or out.stride(2) != 1
                or out.stride(0) < 0
                or out.stride(1) < 0
            ):
                raise ValueError(
                    f"{op}: out must be bfloat16 {out_shape} with stride(2)==1, "
                    f"got shape={tuple(out.shape)}, dtype={out.dtype}, stride={out.stride()}"
                )
            _check_non_overlapping(op, out, inps)
            out_buf = out

        fn = require_aot_kernel(op, _MLA_VALUE_GATE_KEYS[False], device_index=dev.index)
        if num_tokens == 0:
            return out_buf

        ws_elems = mla_value_gate_workspace_elems(
            num_tokens, num_heads, kv_dim, v_dim, _get_sm_count(dev)
        )
        workspace = get_typed_workspace("mla_value_gate_splitk", max(1, ws_elems), torch.float32, dev)
        fn(latent_out, w_uv, gate_arg, out_buf, workspace, 1 if w_uv_transposed else 0, has_gate)
        return out_buf

    if (v_dim % 32) != 0:
        raise ValueError(f"{op} (out_mxfp8=True): v_dim must be divisible by 32, got v_dim={v_dim}")
    out_k = num_heads * v_dim
    if out_k > _INT32_MAX:
        raise ValueError(f"{op} (out_mxfp8=True): H * V = {out_k} exceeds {_INT32_MAX}")

    q_shape = (num_tokens, out_k)
    if out_q is None:
        out_q_buf = torch.empty(q_shape, dtype=torch.float8_e4m3fn, device=dev)
    else:
        _check_same_cuda(op, dev, out_q)
        if (
            out_q.ndim != 2
            or out_q.shape != q_shape
            or out_q.dtype != torch.float8_e4m3fn
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op} (out_mxfp8=True): out_q must be contiguous CUDA float8_e4m3fn of shape "
                f"{q_shape} on {dev}, got shape={tuple(out_q.shape)}, dtype={out_q.dtype}"
            )
        out_q_buf = out_q

    if swizzled:
        padded_t, padded_g = mxfp8_swizzled_scale_shape(num_tokens, out_k)
        expected_sf_numel = padded_t * padded_g
        if out_sf is None:
            out_sf_buf = torch.empty((padded_t, padded_g), dtype=torch.uint8, device=dev)
        else:
            _check_same_cuda(op, dev, out_sf)
            if (
                out_sf.dtype not in _MXFP8_SF_DTYPES
                or not out_sf.is_contiguous()
                or tuple(out_sf.shape) not in ((padded_t, padded_g), (expected_sf_numel,))
            ):
                raise ValueError(
                    f"{op} (out_mxfp8=True, swizzled=True): out_sf must be contiguous CUDA uint8 "
                    f"or float8_e8m0fnu of shape ({padded_t}, {padded_g}) or ({expected_sf_numel},) "
                    f"on {dev}, got shape={tuple(out_sf.shape)}, dtype={out_sf.dtype}"
                )
            out_sf_buf = out_sf
        out_sf_arg = out_sf_buf.view(torch.uint8).view(-1)
    else:
        sf_shape = (num_tokens, out_k // 32)
        if out_sf is None:
            out_sf_buf = torch.empty(sf_shape, dtype=torch.uint8, device=dev)
        else:
            _check_same_cuda(op, dev, out_sf)
            if (
                out_sf.dtype not in _MXFP8_SF_DTYPES
                or not out_sf.is_contiguous()
                or tuple(out_sf.shape) != sf_shape
            ):
                raise ValueError(
                    f"{op} (out_mxfp8=True, swizzled=False): out_sf must be contiguous CUDA uint8 "
                    f"or float8_e8m0fnu of shape {sf_shape} on {dev}, "
                    f"got shape={tuple(out_sf.shape)}, dtype={out_sf.dtype}"
                )
            out_sf_buf = out_sf
        out_sf_arg = out_sf_buf.view(torch.uint8).view(sf_shape)

    if _buffers_overlap(out_q_buf, out_sf_buf):
        raise ValueError(f"{op} (out_mxfp8=True): out_q and out_sf must not alias or overlap")
    _check_non_overlapping(op, out_q_buf, inps)
    _check_non_overlapping(op, out_sf_buf, inps)

    if num_tokens > 0:
        if (out_q_buf.data_ptr() & 15) != 0:
            raise ValueError(f"{op} (out_mxfp8=True): out_q must be 16-byte aligned")
        if swizzled and (out_sf_buf.data_ptr() & 15) != 0:
            raise ValueError(f"{op} (out_mxfp8=True, swizzled=True): out_sf must be 16-byte aligned")

    fn = require_aot_kernel(op, _MLA_VALUE_GATE_KEYS[True], device_index=dev.index)
    if num_tokens == 0:
        return out_q_buf, out_sf_buf

    ws_elems = mla_value_gate_workspace_elems(
        num_tokens, num_heads, kv_dim, v_dim, _get_sm_count(dev)
    )
    workspace = get_typed_workspace("mla_value_gate_splitk", max(1, ws_elems), torch.float32, dev)
    out_q_arg = out_q_buf.view(torch.uint8).view(num_tokens, out_k)
    fn(
        latent_out,
        w_uv,
        gate_arg,
        out_q_arg,
        out_sf_arg,
        workspace,
        1 if w_uv_transposed else 0,
        has_gate,
        1 if swizzled else 0,
    )
    return out_q_buf, out_sf_buf
