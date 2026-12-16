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

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_typed_workspace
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
_FN_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(op_name: str, key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (op_name, key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _get_sm_count(dev_idx: Optional[int]) -> int:
    idx = dev_idx if dev_idx is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _resolve_mla_kv_format(op_name: str, kv_format: Union[KVCacheFormat, str]) -> KVCacheFormat:
    if kv_format in _SUPPORTED_MLA_KV_FORMATS:
        return kv_format  # type: ignore[return-value]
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
    if fmt is KVCacheFormat.BF16:
        return (kv_dim + rope_dim) * 2
    if fmt is KVCacheFormat.FP8_E4M3:
        return kv_dim + rope_dim
    if (kv_dim & 127) != 0:
        raise ValueError(f"{op_name}: FP8_DS_MLA requires kv_dim divisible by 128, got {kv_dim}")
    return kv_dim + (kv_dim >> 7) * 4 + rope_dim * 2


def _check_mla_kv_cache_dtype(
    op_name: str, kv_cache: torch.Tensor, fmt: KVCacheFormat
) -> torch.Tensor:
    dt = kv_cache.dtype
    if fmt is KVCacheFormat.BF16:
        if dt is not torch.bfloat16 and dt is not torch.uint8:
            raise ValueError(f"{op_name}: BF16 kv_cache must be bfloat16 or uint8, got {dt}")
        return kv_cache
    if dt is torch.uint8:
        return kv_cache
    if dt is torch.float8_e4m3fn:
        return kv_cache.view(torch.uint8)
    raise ValueError(f"{op_name}: {fmt.value} kv_cache must be uint8 or float8_e4m3fn, got {dt}")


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

    if not kv_c.is_cuda:
        raise ValueError(f"{op}: kv_c must be a CUDA tensor")
    dev = kv_c.device
    if k_pe.device != dev or kv_cache.device != dev or slot_mapping.device != dev:
        raise ValueError(f"{op}: all tensors must be CUDA tensors on {dev}")

    if kv_c.dtype is not torch.bfloat16 or k_pe.dtype is not torch.bfloat16:
        raise ValueError(
            f"{op}: kv_c and k_pe must be bfloat16, got kv_c={kv_c.dtype}, k_pe={k_pe.dtype}"
        )
    if slot_mapping.dtype is not torch.int32 and slot_mapping.dtype is not torch.int64:
        raise ValueError(f"{op}: slot_mapping must be int32 or int64, got {slot_mapping.dtype}")

    nd = kv_c.ndim
    if nd == 2:
        grouped = False
        num_layers = 1
        num_tokens, kv_dim = kv_c.shape
        cs0, cs1 = kv_c.stride()
        if cs1 != 1 or cs0 < 0:
            raise ValueError(f"{op}: kv_c must have stride(1)==1 and stride(0)>=0, got {(cs0, cs1)}")
        if k_pe.ndim != 2 or k_pe.shape[0] != num_tokens:
            raise ValueError(f"{op}: k_pe must be 2D [{num_tokens}, rope_dim], got {tuple(k_pe.shape)}")
        rope_dim = k_pe.shape[1]
        ps0, ps1 = k_pe.stride()
        if (rope_dim > 0 and ps1 != 1) or ps0 < 0:
            raise ValueError(f"{op}: k_pe must have stride(1)==1 and stride(0)>=0, got {(ps0, ps1)}")
        if kv_cache.ndim != 3:
            raise ValueError(
                f"{op}: single-layer kv_cache must be 3D [num_blocks, block_size, entry], got ndim={kv_cache.ndim}"
            )
        num_blocks, block_size, row_elems = kv_cache.shape
        ks0, ks1, ks2 = kv_cache.stride()
        if ks2 != 1 or ks0 < 0 or ks1 < 0:
            raise ValueError(f"{op}: kv_cache must have stride(2)==1 and non-negative strides, got {(ks0, ks1, ks2)}")
        block_stride_elems, entry_stride_elems = ks0, ks1
        if slot_mapping.ndim != 1 or slot_mapping.shape[0] != num_tokens or (
            num_tokens > 1 and slot_mapping.stride(0) != 1
        ):
            raise ValueError(f"{op}: single-layer slot_mapping must be contiguous 1D [{num_tokens}]")
    elif nd == 3:
        grouped = True
        num_layers, num_tokens, kv_dim = kv_c.shape
        cs0, cs1, cs2 = kv_c.stride()
        if cs2 != 1 or cs0 < 0 or cs1 < 0:
            raise ValueError(f"{op}: grouped kv_c must have stride(2)==1 and non-negative strides")
        if k_pe.ndim != 3 or k_pe.shape[0] != num_layers or k_pe.shape[1] != num_tokens:
            raise ValueError(f"{op}: grouped k_pe must be 3D [{num_layers}, {num_tokens}, rope_dim]")
        rope_dim = k_pe.shape[2]
        ps0, ps1, ps2 = k_pe.stride()
        if (rope_dim > 0 and ps2 != 1) or ps0 < 0 or ps1 < 0:
            raise ValueError(f"{op}: grouped k_pe must have stride(2)==1 and non-negative strides")
        if kv_cache.ndim != 4 or kv_cache.shape[0] != num_layers:
            raise ValueError(f"{op}: grouped kv_cache must be 4D [{num_layers}, num_blocks, block_size, entry]")
        _, num_blocks, block_size, row_elems = kv_cache.shape
        ks0, ks1, ks2, ks3 = kv_cache.stride()
        if ks3 != 1 or ks0 < 0 or ks1 < 0 or ks2 < 0:
            raise ValueError(f"{op}: grouped kv_cache must have stride(3)==1 and non-negative strides")
        block_stride_elems, entry_stride_elems = ks1, ks2
        sm_nd = slot_mapping.ndim
        if sm_nd == 1:
            if slot_mapping.shape[0] != num_tokens or (num_tokens > 1 and slot_mapping.stride(0) != 1):
                raise ValueError(f"{op}: 1D slot_mapping for grouped insert must be contiguous [{num_tokens}]")
        elif sm_nd == 2:
            if (
                slot_mapping.shape[0] != num_layers
                or slot_mapping.shape[1] != num_tokens
                or slot_mapping.stride(0) < 0
                or (num_tokens > 1 and slot_mapping.stride(1) != 1)
            ):
                raise ValueError(
                    f"{op}: 2D slot_mapping for grouped insert must be [{num_layers}, {num_tokens}] with stride(1)==1"
                )
        else:
            raise ValueError(f"{op}: grouped slot_mapping must be 1D [T] or 2D [L, T], got ndim={sm_nd}")
    else:
        raise ValueError(f"{op}: kv_c must be 2D [T, kv_dim] or 3D [L, T, kv_dim], got ndim={nd}")

    if num_layers > _GRID_MAX_YZ or num_tokens > _INT32_MAX or num_blocks < 1 or block_size < 1:
        raise ValueError(
            f"{op}: invalid dims L={num_layers}, T={num_tokens}, num_blocks={num_blocks}, block_size={block_size}"
        )

    required_bytes = _mla_entry_bytes(op, fmt, kv_dim, rope_dim)
    cache_arg = _check_mla_kv_cache_dtype(op, kv_cache, fmt)
    elem_bytes = kv_cache.element_size()
    if row_elems * elem_bytes < required_bytes:
        raise ValueError(
            f"{op}: kv_cache row size ({row_elems * elem_bytes} B) < required {required_bytes} B for {fmt.value}"
        )
    entry_stride_bytes = entry_stride_elems * elem_bytes
    block_stride_bytes = block_stride_elems * elem_bytes
    if block_size > 1 and entry_stride_bytes < required_bytes:
        raise ValueError(f"{op}: kv_cache entry stride ({entry_stride_bytes} B) < required {required_bytes} B")
    if num_blocks > 1 and block_stride_bytes < (block_size - 1) * entry_stride_bytes + required_bytes:
        raise ValueError(f"{op}: kv_cache block stride ({block_stride_bytes} B) overlaps adjacent blocks")

    if fmt is KVCacheFormat.FP8_E4M3 and k_scale is not None:
        if k_scale.device != dev or k_scale.dtype is not torch.float32 or not k_scale.is_contiguous():
            raise ValueError(f"{op}: k_scale must be contiguous CUDA float32 on {dev}")
        valid_scalar = k_scale.ndim == 0 or (k_scale.ndim == 1 and k_scale.shape[0] == 1)
        valid_grouped = grouped and k_scale.ndim == 1 and k_scale.shape[0] == num_layers
        if not (valid_scalar or valid_grouped):
            expected = f"(), (1,), or ({num_layers},)" if grouped else "() or (1,)"
            raise ValueError(f"{op}: k_scale must have shape {expected}, got {tuple(k_scale.shape)}")
        scale_arg, has_scale = k_scale, 1
    else:
        scale_arg, has_scale = get_dummy_tensor(dev, torch.float32, (1,)), 0

    fn = _get_fn(op, _MLA_KV_FMT_KEYS[fmt], dev.index)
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

    if type(kv_dim) is not int or type(rope_dim) is not int:
        raise ValueError(f"{op}: kv_dim and rope_dim must be ints, got {kv_dim!r}, {rope_dim!r}")
    required_bytes = _mla_entry_bytes(op, fmt, kv_dim, rope_dim)

    if not kv_cache.is_cuda:
        raise ValueError(f"{op}: kv_cache must be a CUDA tensor")
    dev = kv_cache.device
    if block_table.device != dev or cu_seq_lens.device != dev or token_to_seq.device != dev:
        raise ValueError(f"{op}: all tensors must be CUDA tensors on {dev}")

    if kv_cache.ndim != 3:
        raise ValueError(f"{op}: kv_cache must be 3D [num_blocks, block_size, entry], got ndim={kv_cache.ndim}")
    num_blocks, block_size, row_elems = kv_cache.shape
    if num_blocks < 1 or block_size < 1 or block_size > _INT32_MAX:
        raise ValueError(f"{op}: invalid kv_cache dims num_blocks={num_blocks}, block_size={block_size}")
    ks0, ks1, ks2 = kv_cache.stride()
    if ks2 != 1 or ks0 < 0 or ks1 < 0:
        raise ValueError(f"{op}: kv_cache must have stride(2)==1 and non-negative strides, got {(ks0, ks1, ks2)}")

    cache_arg = _check_mla_kv_cache_dtype(op, kv_cache, fmt)
    if row_elems * kv_cache.element_size() < required_bytes:
        raise ValueError(f"{op}: kv_cache row size < required {required_bytes} B for {fmt.value}")

    if block_table.ndim != 2 or block_table.dtype is not torch.int32 or (
        block_table.shape[1] > 1 and block_table.stride(1) != 1
    ):
        raise ValueError(f"{op}: block_table must be 2D int32 [num_reqs, max_blocks] with stride(1)==1")
    num_reqs = block_table.shape[0]
    if num_reqs > _INT32_MAX or block_table.shape[1] > _INT32_MAX:
        raise ValueError(f"{op}: block_table shape {tuple(block_table.shape)} exceeds int32 limit")

    if (
        cu_seq_lens.ndim != 1
        or cu_seq_lens.dtype is not torch.int32
        or not cu_seq_lens.is_contiguous()
        or cu_seq_lens.shape[0] != num_reqs + 1
    ):
        raise ValueError(f"{op}: cu_seq_lens must be contiguous 1D int32 [{num_reqs + 1}]")

    if token_to_seq.ndim != 1 or token_to_seq.dtype is not torch.int32 or not token_to_seq.is_contiguous():
        raise ValueError(f"{op}: token_to_seq must be contiguous 1D int32")
    n_out = token_to_seq.shape[0]
    if n_out > _INT32_MAX:
        raise ValueError(f"{op}: N_out={n_out} exceeds int32 limit")

    if fmt is KVCacheFormat.FP8_E4M3 and k_scale is not None:
        if (
            k_scale.device != dev
            or k_scale.dtype is not torch.float32
            or not k_scale.is_contiguous()
            or k_scale.numel() != 1
            or k_scale.ndim > 1
        ):
            raise ValueError(f"{op}: k_scale must be a 0D/1-element contiguous CUDA float32 tensor on {dev}")
        scale_arg, has_scale = k_scale, 1
    else:
        scale_arg, has_scale = get_dummy_tensor(dev, torch.float32, (1,)), 0

    total_dim = kv_dim + rope_dim
    if out is None:
        out_buf = torch.empty((n_out, total_dim), dtype=torch.bfloat16, device=dev)
    else:
        if (
            out.device != dev
            or out.ndim != 2
            or out.shape[0] != n_out
            or out.shape[1] != total_dim
            or out.dtype is not torch.bfloat16
            or out.stride(1) != 1
            or out.stride(0) < 0
        ):
            raise ValueError(f"{op}: out must be CUDA bfloat16 ({n_out}, {total_dim}) with stride(1)==1 on {dev}")
        out_buf = out

    fn = _get_fn(op, _MLA_KV_FMT_KEYS[fmt], dev.index)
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
    if not q_nope.is_cuda:
        raise ValueError(f"{op}: q_nope must be a CUDA tensor")
    dev = q_nope.device
    if q_pe.device != dev or q_nope.dtype is not torch.bfloat16 or q_pe.dtype is not torch.bfloat16:
        raise ValueError(f"{op}: q_nope and q_pe must be CUDA bfloat16 tensors on {dev}")
    if q_nope.ndim != 3 or q_pe.ndim != 3:
        raise ValueError(f"{op}: q_nope and q_pe must be 3D [T, H, D]")

    num_tokens, num_heads, kv_dim = q_nope.shape
    rope_dim = q_pe.shape[2]
    if q_pe.shape[0] != num_tokens or q_pe.shape[1] != num_heads:
        raise ValueError(f"{op}: q_pe leading dims must match ({num_tokens}, {num_heads})")
    if num_tokens > _INT32_MAX or num_heads < 1 or num_heads > _INT32_MAX:
        raise ValueError(f"{op}: invalid (T={num_tokens}, H={num_heads})")
    if kv_dim <= 0 or (kv_dim & 7) != 0 or kv_dim > _INT32_MAX:
        raise ValueError(f"{op}: kv_dim must be > 0 and divisible by 8, got {kv_dim}")
    if rope_dim < 0 or (rope_dim & 7) != 0 or rope_dim > _INT32_MAX:
        raise ValueError(f"{op}: rope_dim must be >= 0 and divisible by 8, got {rope_dim}")
    ns0, ns1, ns2 = q_nope.stride()
    ps0, ps1, ps2 = q_pe.stride()
    if ns2 != 1 or ns0 < 0 or ns1 < 0:
        raise ValueError(f"{op}: q_nope must have stride(2)==1 and non-negative strides, got {(ns0, ns1, ns2)}")
    if (rope_dim > 0 and ps2 != 1) or ps0 < 0 or ps1 < 0:
        raise ValueError(f"{op}: q_pe must have stride(2)==1 and non-negative strides, got {(ps0, ps1, ps2)}")

    quantize = q_scale is not None
    if quantize:
        assert q_scale is not None
        if (
            q_scale.device != dev
            or q_scale.dtype is not torch.float32
            or not q_scale.is_contiguous()
            or q_scale.numel() != 1
            or q_scale.ndim > 1
        ):
            raise ValueError(f"{op}: q_scale must be a 0D/1-element contiguous CUDA float32 tensor on {dev}")
        scale_arg = q_scale
        out_dtype = torch.float8_e4m3fn
    else:
        scale_arg = get_dummy_tensor(dev, torch.float32, (1,))
        out_dtype = torch.bfloat16

    out_d = kv_dim + rope_dim
    if out is None:
        out_buf = torch.empty((num_tokens, num_heads, out_d), dtype=out_dtype, device=dev)
    else:
        if (
            out.device != dev
            or out.ndim != 3
            or out.dtype is not out_dtype
            or out.shape[0] != num_tokens
            or out.shape[1] != num_heads
            or out.shape[2] != out_d
            or out.stride(2) != 1
            or out.stride(0) < 0
            or out.stride(1) < 0
        ):
            raise ValueError(
                f"{op}: out must be CUDA {out_dtype} ({num_tokens}, {num_heads}, {out_d}) with stride(2)==1 on {dev}"
            )
        out_buf = out

    fn = _get_fn(op, _MLA_Q_CONCAT_KEYS[quantize], dev.index)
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
    if type(w_uv_transposed) is not bool:
        raise ValueError(f"{op}: w_uv_transposed must be a bool, got {type(w_uv_transposed).__name__}")
    if type(out_mxfp8) is not bool:
        raise ValueError(f"{op}: out_mxfp8 must be a bool, got {type(out_mxfp8).__name__}")
    if not out_mxfp8:
        if out_q is not None or out_sf is not None:
            raise ValueError(f"{op}: out_q and out_sf require out_mxfp8=True")
    else:
        if out is not None:
            raise ValueError(f"{op}: out cannot be specified when out_mxfp8=True; use out_q and out_sf")
        if type(swizzled) is not bool:
            raise ValueError(f"{op}: swizzled must be a bool, got {type(swizzled).__name__}")

    if not latent_out.is_cuda:
        raise ValueError(f"{op}: latent_out must be a CUDA tensor")
    dev = latent_out.device
    if w_uv.device != dev or latent_out.dtype is not torch.bfloat16 or w_uv.dtype is not torch.bfloat16:
        raise ValueError(f"{op}: latent_out and w_uv must be CUDA bfloat16 tensors on {dev}")
    if latent_out.ndim != 3 or w_uv.ndim != 3:
        raise ValueError(f"{op}: latent_out and w_uv must be 3D")

    num_tokens, num_heads, kv_dim = latent_out.shape
    if num_tokens > _INT32_MAX or num_heads < 1 or num_heads > _GRID_MAX_YZ or kv_dim < 1 or kv_dim > _INT32_MAX:
        raise ValueError(f"{op}: invalid latent_out shape {tuple(latent_out.shape)}")
    ls0, ls1, ls2 = latent_out.stride()
    if ls2 != 1 or ls0 < 0 or ls1 < 0:
        raise ValueError(f"{op}: latent_out must have stride(2)==1 and non-negative strides, got {(ls0, ls1, ls2)}")

    w0, w1, w2 = w_uv.shape
    if w0 != num_heads:
        raise ValueError(f"{op}: w_uv.size(0) ({w0}) must match num_heads ({num_heads})")
    ws0, ws1, ws2 = w_uv.stride()
    if not w_uv_transposed:
        if w1 != kv_dim:
            raise ValueError(
                f"{op}: w_uv (w_uv_transposed=False) must be [{num_heads}, {kv_dim}, v_dim], got {(w0, w1, w2)}"
            )
        v_dim = w2
    else:
        if w2 != kv_dim:
            raise ValueError(
                f"{op}: w_uv (w_uv_transposed=True) must be [{num_heads}, v_dim, {kv_dim}], got {(w0, w1, w2)}"
            )
        v_dim = w1

    if v_dim < 1 or v_dim > _INT32_MAX:
        raise ValueError(f"{op}: invalid v_dim={v_dim}")
    if ws0 < 0 or ws1 < 0 or ws2 < 0 or (ws1 != 1 and ws2 != 1):
        raise ValueError(
            f"{op}: w_uv must be contiguous along either kv_dim or v_dim with non-negative strides"
        )

    if gate is not None:
        if gate.device != dev or gate.dtype is not torch.bfloat16:
            raise ValueError(f"{op}: gate must be CUDA bfloat16 on {dev}")
        gnd = gate.ndim
        if gnd == 3:
            gs0, gs1, gs2 = gate.stride()
            if (
                gate.shape[0] != num_tokens
                or gate.shape[1] != num_heads
                or gate.shape[2] != v_dim
                or gs2 != 1
                or gs0 < 0
                or gs1 < 0
            ):
                raise ValueError(f"{op}: 3D gate must be ({num_tokens}, {num_heads}, {v_dim}) with stride(2)==1")
        elif gnd == 2:
            gs0, gs1 = gate.stride()
            if gate.shape[0] != num_tokens or gate.shape[1] != num_heads * v_dim or gs1 != 1 or gs0 < 0:
                raise ValueError(f"{op}: 2D gate must be ({num_tokens}, {num_heads * v_dim}) with stride(1)==1")
        else:
            raise ValueError(f"{op}: gate must be 2D or 3D, got ndim={gnd}")
        gate_arg, has_gate = gate, 1
    else:
        gate_arg, has_gate = get_dummy_tensor(dev, torch.bfloat16, (1, 1, 1)), 0

    if not out_mxfp8:
        if out is None:
            out_buf = torch.empty((num_tokens, num_heads, v_dim), dtype=torch.bfloat16, device=dev)
        else:
            if (
                out.device != dev
                or out.ndim != 3
                or out.dtype is not torch.bfloat16
                or out.shape[0] != num_tokens
                or out.shape[1] != num_heads
                or out.shape[2] != v_dim
                or out.stride(2) != 1
                or out.stride(0) < 0
                or out.stride(1) < 0
            ):
                raise ValueError(
                    f"{op}: out must be CUDA bfloat16 ({num_tokens}, {num_heads}, {v_dim}) with stride(2)==1 on {dev}"
                )
            out_buf = out

        fn = _get_fn(op, _MLA_VALUE_GATE_KEYS[False], dev.index)
        if num_tokens == 0:
            return out_buf

        ws_elems = mla_value_gate_workspace_elems(
            num_tokens, num_heads, kv_dim, v_dim, _get_sm_count(dev.index)
        )
        workspace = (
            get_dummy_tensor(dev, torch.float32, (1,))
            if ws_elems == 0
            else get_typed_workspace("mla_value_gate_splitk", ws_elems, torch.float32, dev)
        )
        fn(latent_out, w_uv, gate_arg, out_buf, workspace, 1 if w_uv_transposed else 0, has_gate)
        return out_buf

    if (v_dim & 31) != 0:
        raise ValueError(f"{op} (out_mxfp8=True): v_dim must be divisible by 32, got v_dim={v_dim}")
    out_k = num_heads * v_dim
    if out_k > _INT32_MAX:
        raise ValueError(f"{op} (out_mxfp8=True): H * V = {out_k} exceeds {_INT32_MAX}")

    if out_q is None:
        out_q_buf = torch.empty((num_tokens, out_k), dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            out_q.device != dev
            or out_q.ndim != 2
            or out_q.dtype is not torch.float8_e4m3fn
            or out_q.shape[0] != num_tokens
            or out_q.shape[1] != out_k
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op} (out_mxfp8=True): out_q must be contiguous CUDA float8_e4m3fn ({num_tokens}, {out_k}) on {dev}"
            )
        out_q_buf = out_q

    if swizzled:
        padded_t, padded_g = mxfp8_swizzled_scale_shape(num_tokens, out_k)
        expected_sf_numel = padded_t * padded_g
        if out_sf is None:
            out_sf_buf = torch.empty((padded_t, padded_g), dtype=torch.uint8, device=dev)
            out_sf_arg = out_sf_buf.view(-1)
        else:
            sf_dt = out_sf.dtype
            sf_nd = out_sf.ndim
            sf_ok = (
                (sf_nd == 2 and out_sf.shape[0] == padded_t and out_sf.shape[1] == padded_g)
                or (sf_nd == 1 and out_sf.shape[0] == expected_sf_numel)
            )
            if (
                out_sf.device != dev
                or (sf_dt is not torch.uint8 and sf_dt not in _MXFP8_SF_DTYPES)
                or not sf_ok
                or not out_sf.is_contiguous()
            ):
                raise ValueError(
                    f"{op} (out_mxfp8=True, swizzled=True): out_sf must be contiguous CUDA uint8 "
                    f"or float8_e8m0fnu of shape ({padded_t}, {padded_g}) or ({expected_sf_numel},) on {dev}"
                )
            out_sf_buf = out_sf
            sf_u8 = out_sf_buf if sf_dt is torch.uint8 else out_sf_buf.view(torch.uint8)
            out_sf_arg = sf_u8 if sf_nd == 1 else sf_u8.view(-1)
    else:
        sf_g = out_k >> 5
        if out_sf is None:
            out_sf_buf = torch.empty((num_tokens, sf_g), dtype=torch.uint8, device=dev)
            out_sf_arg = out_sf_buf
        else:
            sf_dt = out_sf.dtype
            if (
                out_sf.device != dev
                or (sf_dt is not torch.uint8 and sf_dt not in _MXFP8_SF_DTYPES)
                or out_sf.ndim != 2
                or out_sf.shape[0] != num_tokens
                or out_sf.shape[1] != sf_g
                or not out_sf.is_contiguous()
            ):
                raise ValueError(
                    f"{op} (out_mxfp8=True, swizzled=False): out_sf must be contiguous CUDA uint8 "
                    f"or float8_e8m0fnu of shape ({num_tokens}, {sf_g}) on {dev}"
                )
            out_sf_buf = out_sf
            out_sf_arg = out_sf_buf if sf_dt is torch.uint8 else out_sf_buf.view(torch.uint8)

    if num_tokens > 0:
        ptr_or = out_q_buf.data_ptr()
        if swizzled:
            ptr_or |= out_sf_buf.data_ptr()
        if (ptr_or & 15) != 0:
            raise ValueError(f"{op} (out_mxfp8=True): out_q (and swizzled out_sf) must be 16-byte aligned")

    fn = _get_fn(op, _MLA_VALUE_GATE_KEYS[True], dev.index)
    if num_tokens == 0:
        return out_q_buf, out_sf_buf

    ws_elems = mla_value_gate_workspace_elems(
        num_tokens, num_heads, kv_dim, v_dim, _get_sm_count(dev.index)
    )
    workspace = (
        get_dummy_tensor(dev, torch.float32, (1,))
        if ws_elems == 0
        else get_typed_workspace("mla_value_gate_splitk", ws_elems, torch.float32, dev)
    )
    fn(
        latent_out,
        w_uv,
        gate_arg,
        out_q_buf.view(torch.uint8),
        out_sf_arg,
        workspace,
        1 if w_uv_transposed else 0,
        has_gate,
        1 if swizzled else 0,
    )
    return out_q_buf, out_sf_buf
