"""Public DSA Prologue & Indexer KV/Q operator APIs (Phase 2: P2-01..P2-04).

All 4 operators dispatch deterministically to offline-compiled Blackwell SM100/SM103
CUDA AOT `.so` symbols via TVM-FFI with strict Fail-Fast contract checks, zero silent
fallback, zero `cutlass` runtime imports, zero Host-Device syncs (no `.item()`), and
full CUDA Graph compatibility:

1. `dsa_fused_prologue`          (P2-01): 4-CTA/token PDL fused prologue (`q_c`/`kv_c`
   RMSNorm + MLA KV insert [FP8_E4M3 / FP8_DS_MLA / BF16] + Indexer K LayerNorm &
   FP8/MXFP4 block-planar insert + vectorized topk `-1` fill).
2. `dsa_indexer_k_quant_insert`  (P2-02): Standalone Indexer K LayerNorm + FP8/MXFP4
   quantization + block-planar paged insert + optional topk `-1` fill.
3. `dsa_indexer_k_gather`        (P2-03): Vectorized `uint4` gather from paged
   block-planar FP8/MXFP4 Indexer K cache into contiguous `(out_k, out_scale)`.
4. `dsa_indexer_q_quant_fold`    (P2-04): Indexer Q per-head FP8 (with UE8M0 scale
   folded into weights) or MXFP4 group-32 quant with in-kernel `[H, P)` zero-padding.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor

__all__ = [
    "dsa_fused_prologue",
    "dsa_indexer_k_quant_insert",
    "dsa_indexer_k_gather",
    "dsa_indexer_q_quant_fold",
]

_FLT32_MAX: float = 3.4028234e38
_FLT32_MIN_POS: float = 1e-37
_INT32_MAX: int = (1 << 31) - 1

_PROLOGUE_KEY: StaticKey = canonicalize_key(dtype="bf16")
_K_INSERT_KEY: StaticKey = canonicalize_key(dtype="bf16")
_K_GATHER_KEY: StaticKey = canonicalize_key(mode="paged")
_Q_QUANT_KEY: StaticKey = canonicalize_key(dtype="bf16")

_AOT_FN_CACHE: dict[tuple[str, StaticKey, int], object] = register_kernel_cache({})

_MLA_FMT_LOOKUP: dict[object, tuple[KVCacheFormat, int]] = {
    KVCacheFormat.FP8_E4M3: (KVCacheFormat.FP8_E4M3, 0),
    "fp8_e4m3": (KVCacheFormat.FP8_E4M3, 0),
    KVCacheFormat.FP8_DS_MLA: (KVCacheFormat.FP8_DS_MLA, 1),
    "fp8_ds_mla": (KVCacheFormat.FP8_DS_MLA, 1),
    KVCacheFormat.BF16: (KVCacheFormat.BF16, 2),
    "bf16": (KVCacheFormat.BF16, 2),
}

_IDX_FMT_LOOKUP: dict[object, tuple[KVCacheFormat, int]] = {
    KVCacheFormat.FP8_E4M3: (KVCacheFormat.FP8_E4M3, 0),
    "fp8_e4m3": (KVCacheFormat.FP8_E4M3, 0),
    KVCacheFormat.MXFP4: (KVCacheFormat.MXFP4, 1),
    "mxfp4": (KVCacheFormat.MXFP4, 1),
}

# ---------------------------------------------------------------------------
# Internal Dispatch & Contract Validation Helpers
# ---------------------------------------------------------------------------


def _get_aot_fn(op_name: str, key: StaticKey, dev_idx: int):
    ck = (op_name, key, dev_idx)
    fn = _AOT_FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=dev_idx)
        _AOT_FN_CACHE[ck] = fn
    return fn


def _dummy(dtype: torch.dtype, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Return a cached 1-element static dummy tensor (O(1) lookup, CUDA Graph safe)."""
    return get_dummy_tensor(device, dtype, shape)


def _check_same_cuda(op_name: str, dev: torch.device, *tensors: torch.Tensor) -> None:
    if dev.type != "cuda":
        raise ValueError(f"{op_name}: expected CUDA tensors, got device={dev}")
    for t in tensors:
        if t.device != dev:
            raise ValueError(f"{op_name}: all tensors must be on {dev}, got {t.device}")


def _check_f32_scalar(
    op_name: str, name: str, val: object, *, positive: bool = False
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{op_name}: {name} must be a finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or abs(f) > _FLT32_MAX:
        raise ValueError(f"{op_name}: {name} must be a finite FP32 value, got {val!r}")
    if positive and f < _FLT32_MIN_POS:
        raise ValueError(f"{op_name}: {name} must be >= {_FLT32_MIN_POS}, got {val!r}")
    return f


def _parse_kv_format(
    op_name: str,
    name: str,
    fmt: Union[KVCacheFormat, str],
    lookup: dict[object, tuple[KVCacheFormat, int]],
) -> tuple[KVCacheFormat, int]:
    res = lookup.get(fmt)
    if res is not None:
        return res
    raise ValueError(f"{op_name}: invalid or unsupported {name}={fmt!r}")


def _check_norm_vec(op_name: str, name: str, t: torch.Tensor, dim: int, dev: torch.device) -> None:
    if (
        t.ndim != 1
        or t.size(0) != dim
        or t.dtype not in (torch.bfloat16, torch.float32)
        or not t.is_contiguous()
    ):
        raise ValueError(
            f"{op_name}: {name} must be contiguous bf16/fp32 [{dim}], "
            f"got shape={tuple(t.shape)}, dtype={t.dtype}, contiguous={t.is_contiguous()}"
        )
    if t.device != dev:
        raise ValueError(f"{op_name}: {name} must be on {dev}, got {t.device}")


def _check_slot_mapping(op_name: str, name: str, t: torch.Tensor, dev_idx: int) -> None:
    if t.ndim != 1 or (t.dtype is not torch.int32 and t.dtype is not torch.int64) or not t.is_contiguous():
        raise ValueError(
            f"{op_name}: {name} must be contiguous 1D int32 or int64, "
            f"got shape={tuple(t.shape)}, dtype={t.dtype}, contiguous={t.is_contiguous()}"
        )
    if t.get_device() != dev_idx:
        raise ValueError(f"{op_name}: {name} must be on cuda:{dev_idx}, got {t.device}")


def _validate_mla_cache(
    op_name: str,
    mla_cache: torch.Tensor,
    mla_fmt: KVCacheFormat,
    kv_dim: int,
    rope_dim: int,
    dev_idx: int,
) -> torch.Tensor:
    if mla_cache.get_device() != dev_idx:
        raise ValueError(f"{op_name}: mla_cache must be on cuda:{dev_idx}, got {mla_cache.device}")
    if mla_cache.ndim != 3 or mla_cache.size(0) < 1 or mla_cache.size(1) < 1 or mla_cache.stride(2) != 1:
        raise ValueError(
            f"{op_name}: mla_cache must be 3D [num_blocks>=1, block_size>=1, entry] with stride(2)==1, "
            f"got shape={tuple(mla_cache.shape)}, stride={mla_cache.stride()}"
        )
    dt = mla_cache.dtype
    if mla_fmt is KVCacheFormat.FP8_E4M3:
        if dt is torch.uint8:
            u8 = mla_cache
        elif dt is torch.float8_e4m3fn:
            u8 = mla_cache.view(torch.uint8)
        else:
            raise ValueError(
                f"{op_name}: FP8_E4M3 mla_cache must be uint8 or float8_e4m3fn, got {dt}"
            )
        expected_bytes = kv_dim + rope_dim
    elif mla_fmt is KVCacheFormat.FP8_DS_MLA:
        if dt is not torch.uint8:
            raise ValueError(f"{op_name}: FP8_DS_MLA mla_cache must be uint8, got {dt}")
        u8 = mla_cache
        expected_bytes = kv_dim + (kv_dim >> 7) * 4 + (rope_dim << 1)
    else:  # BF16
        if dt is torch.bfloat16:
            if mla_cache.size(2) != kv_dim + rope_dim:
                raise ValueError(
                    f"{op_name}: BF16 mla_cache last dim must be {kv_dim + rope_dim}, got {mla_cache.size(2)}"
                )
            u8 = mla_cache.view(torch.uint8)
            expected_bytes = (kv_dim + rope_dim) << 1
        elif dt is torch.uint8:
            u8 = mla_cache
            expected_bytes = (kv_dim + rope_dim) << 1
        else:
            raise ValueError(f"{op_name}: BF16 mla_cache must be bfloat16 or uint8, got {dt}")

    if u8.size(2) != expected_bytes:
        raise ValueError(
            f"{op_name}: mla_cache ({mla_fmt.value}) must have {expected_bytes} bytes/token, "
            f"got {u8.size(2)}"
        )
    s1 = u8.stride(1)
    if u8.size(1) > 1 and s1 < expected_bytes:
        raise ValueError(f"{op_name}: mla_cache entry stride ({s1}B) < {expected_bytes}B")
    if u8.size(0) > 1 and u8.stride(0) < u8.size(1) * s1:
        raise ValueError(
            f"{op_name}: mla_cache block stride ({u8.stride(0)}B) overlaps adjacent blocks"
        )
    return u8


def _validate_index_cache(
    op_name: str,
    index_cache: torch.Tensor,
    index_fmt: KVCacheFormat,
    index_dim: int,
    dev_idx: int,
) -> torch.Tensor:
    if index_cache.get_device() != dev_idx:
        raise ValueError(f"{op_name}: index_cache must be on cuda:{dev_idx}, got {index_cache.device}")
    if (
        index_cache.ndim != 3
        or index_cache.size(0) < 1
        or index_cache.size(1) < 1
        or index_cache.stride(2) != 1
    ):
        raise ValueError(
            f"{op_name}: index_cache must be 3D [num_blocks>=1, block_size>=1, entry_bytes] "
            f"with stride(2)==1, got shape={tuple(index_cache.shape)}, stride={index_cache.stride()}"
        )
    dt = index_cache.dtype
    if index_fmt is KVCacheFormat.MXFP4:
        if dt is not torch.uint8:
            raise ValueError(f"{op_name}: MXFP4 index_cache must be uint8, got {dt}")
        u8 = index_cache
        expected_bytes = (index_dim >> 1) + (index_dim >> 5)
    else:
        if dt is torch.uint8:
            u8 = index_cache
        elif dt is torch.float8_e4m3fn:
            u8 = index_cache.view(torch.uint8)
        else:
            raise ValueError(
                f"{op_name}: FP8_E4M3 index_cache must be uint8 or float8_e4m3fn, got {dt}"
            )
        expected_bytes = index_dim + 4

    if u8.size(2) != expected_bytes:
        raise ValueError(
            f"{op_name}: index_cache ({index_fmt.value}) must have {expected_bytes} bytes/token, "
            f"got {u8.size(2)}"
        )
    if u8.size(1) > 1 and u8.stride(1) != expected_bytes:
        raise ValueError(
            f"{op_name}: block-planar index_cache requires stride(1)=={expected_bytes}, "
            f"got {u8.stride(1)}"
        )
    min_block_bytes = u8.size(1) * expected_bytes
    if u8.size(0) > 1 and u8.stride(0) < min_block_bytes:
        raise ValueError(
            f"{op_name}: index_cache block_stride_bytes ({u8.stride(0)}) < "
            f"block_size * entry_bytes ({min_block_bytes})"
        )
    return u8


def _validate_topk_buffer(
    op_name: str,
    topk_indices_buffer: Optional[torch.Tensor],
    min_rows: int,
    dev: torch.device,
) -> tuple[torch.Tensor, int]:
    if topk_indices_buffer is None:
        return _dummy(torch.int32, (1, 1), dev), 0
    if (
        topk_indices_buffer.ndim != 2
        or topk_indices_buffer.dtype != torch.int32
        or topk_indices_buffer.size(0) < min_rows
        or (topk_indices_buffer.size(1) > 0 and topk_indices_buffer.stride(1) != 1)
    ):
        raise ValueError(
            f"{op_name}: topk_indices_buffer must be 2D int32 [>={min_rows}, topk] with stride(1)==1, "
            f"got shape={tuple(topk_indices_buffer.shape)}, dtype={topk_indices_buffer.dtype}, "
            f"stride={topk_indices_buffer.stride()}"
        )
    if topk_indices_buffer.device != dev:
        raise ValueError(
            f"{op_name}: topk_indices_buffer must be on {dev}, got {topk_indices_buffer.device}"
        )
    return topk_indices_buffer, 1


# ---------------------------------------------------------------------------
# 1. dsa_fused_prologue (P2-01)
# ---------------------------------------------------------------------------


def dsa_fused_prologue(
    q_c: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    index_k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float,
    topk_indices_buffer: Optional[torch.Tensor] = None,
    mla_cache: Optional[torch.Tensor] = None,
    mla_slot_mapping: Optional[torch.Tensor] = None,
    index_cache: Optional[torch.Tensor] = None,
    index_slot_mapping: Optional[torch.Tensor] = None,
    *,
    mla_kv_format: Union[KVCacheFormat, str] = KVCacheFormat.FP8_E4M3,
    index_kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    mla_k_scale: Optional[torch.Tensor] = None,
    index_mx_scale: bool = True,
    k_norm_eps: Optional[float] = None,
    out_q: Optional[torch.Tensor] = None,
    out_kv: Optional[torch.Tensor] = None,
    write_kv_out: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused 4-CTA/token Blackwell SM100/SM103 DSA prologue with PDL.

    In one launch (`grid=(T, num_active_roles)`):
    - `q_c` RMSNorm -> `out_q` (`[T, q_dim]` BF16)
    - `kv_c` RMSNorm -> optional `out_kv` (`[T, kv_dim]` BF16 when `write_kv_out=True`)
      + paged MLA KV cache insert (`FP8_E4M3` plain 576B, `FP8_DS_MLA` 656B, or `BF16` 1152B)
    - `index_k` LayerNorm (BF16-rounded) + `FP8_E4M3` (132B) or `MXFP4` (68B)
      block-planar paged insert
    - Vectorized `int4` `-1` fill of `topk_indices_buffer[:T, :]`

    When `write_kv_out=False`, skips allocating and writing `out_kv` (returns `(out_q, None)`)
    and early-exits padding tokens (`mla_slot_mapping < 0`) before reading `kv_c`.
    When `mla_kv_format == KVCacheFormat.FP8_E4M3` and `mla_k_scale is None`, uses unit scale `1.0`.
    """
    op = "dsa_fused_prologue"
    if not isinstance(index_mx_scale, bool):
        raise ValueError(f"{op}: index_mx_scale must be a bool, got {type(index_mx_scale).__name__}")
    if not isinstance(write_kv_out, bool):
        raise ValueError(f"{op}: write_kv_out must be a bool, got {type(write_kv_out).__name__}")
    if not write_kv_out and out_kv is not None:
        raise ValueError(f"{op}: out_kv must be None when write_kv_out=False")

    mla_fmt, mla_fmt_code = _parse_kv_format(op, "mla_kv_format", mla_kv_format, _MLA_FMT_LOOKUP)
    idx_fmt, idx_fmt_code = _parse_kv_format(op, "index_kv_format", index_kv_format, _IDX_FMT_LOOKUP)

    if (
        q_c.ndim != 2
        or kv_c.ndim != 2
        or k_pe.ndim != 2
        or index_k.ndim != 2
        or q_c.dtype is not torch.bfloat16
        or kv_c.dtype is not torch.bfloat16
        or k_pe.dtype is not torch.bfloat16
        or index_k.dtype is not torch.bfloat16
        or q_c.stride(1) != 1
        or kv_c.stride(1) != 1
        or (k_pe.size(1) > 0 and k_pe.stride(1) != 1)
        or index_k.stride(1) != 1
    ):
        raise ValueError(f"{op}: q_c/kv_c/k_pe/index_k must be 2D bfloat16 with stride(1)==1")

    t_tokens, q_dim = q_c.shape
    kv_dim = kv_c.size(1)
    rope_dim = k_pe.size(1)
    index_dim = index_k.size(1)
    if t_tokens > _INT32_MAX:
        raise ValueError(f"{op}: T={t_tokens} exceeds INT32_MAX")
    if kv_c.size(0) != t_tokens or k_pe.size(0) != t_tokens or index_k.size(0) != t_tokens:
        raise ValueError(
            f"{op}: mismatched token counts: q_c={t_tokens}, kv_c={kv_c.size(0)}, "
            f"k_pe={k_pe.size(0)}, index_k={index_k.size(0)}"
        )
    if q_dim <= 0 or kv_dim <= 0 or rope_dim < 0 or index_dim <= 0:
        raise ValueError(
            f"{op}: invalid dims q_dim={q_dim}, kv_dim={kv_dim}, rope_dim={rope_dim}, index_dim={index_dim}"
        )
    if mla_fmt is KVCacheFormat.FP8_DS_MLA:
        if (kv_dim & 127) != 0:
            raise ValueError(f"{op}: FP8_DS_MLA requires kv_dim % 128 == 0, got kv_dim={kv_dim}")
    elif (kv_dim & 7) != 0:
        raise ValueError(f"{op}: requires kv_dim % 8 == 0, got kv_dim={kv_dim}")
    if idx_fmt is KVCacheFormat.MXFP4 and (index_dim & 31) != 0:
        raise ValueError(f"{op}: MXFP4 requires index_dim % 32 == 0, got index_dim={index_dim}")

    dev_idx = q_c.get_device()
    if dev_idx < 0:
        raise ValueError(f"{op}: expected CUDA tensors, got device={q_c.device}")
    dev = q_c.device
    if (
        q_norm_weight.size(0) != q_dim
        or kv_norm_weight.size(0) != kv_dim
        or k_norm_weight.size(0) != index_dim
        or k_norm_bias.size(0) != index_dim
    ):
        raise ValueError(f"{op}: norm weight/bias shape mismatch")

    eps_f = _check_f32_scalar(op, "eps", eps, positive=True)
    k_eps_f = eps_f if k_norm_eps is None else _check_f32_scalar(op, "k_norm_eps", k_norm_eps, positive=True)

    topk_arg, has_topk = _validate_topk_buffer(op, topk_indices_buffer, t_tokens, dev)

    if mla_k_scale is not None:
        if mla_fmt is not KVCacheFormat.FP8_E4M3:
            raise ValueError(
                f"{op}: mla_k_scale is only valid for mla_kv_format='fp8_e4m3', got {mla_fmt.value!r}"
            )
        if mla_k_scale.dtype is not torch.float32 or mla_k_scale.numel() != 1:
            raise ValueError(
                f"{op}: mla_k_scale must be a 1-element float32 tensor, "
                f"got shape={tuple(mla_k_scale.shape)}, dtype={mla_k_scale.dtype}"
            )
        mla_scale_arg, has_mla_scale = mla_k_scale, 1
    else:
        mla_scale_arg, has_mla_scale = _dummy(torch.float32, (1,), dev), 0

    if mla_cache is not None and mla_slot_mapping is not None:
        mla_u8 = _validate_mla_cache(op, mla_cache, mla_fmt, kv_dim, rope_dim, dev_idx)
        _check_slot_mapping(op, "mla_slot_mapping", mla_slot_mapping, dev_idx)
        mla_slot_arg, has_mla = mla_slot_mapping, 1
    else:
        mla_u8 = _dummy(torch.uint8, (1, 1, 1), dev)
        mla_slot_arg = _dummy(torch.int64, (1,), dev)
        has_mla = 0

    if index_cache is not None and index_slot_mapping is not None:
        idx_u8 = _validate_index_cache(op, index_cache, idx_fmt, index_dim, dev_idx)
        _check_slot_mapping(op, "index_slot_mapping", index_slot_mapping, dev_idx)
        idx_slot_arg, has_idx = index_slot_mapping, 1
    else:
        idx_u8 = _dummy(torch.uint8, (1, 1, 1), dev)
        idx_slot_arg = _dummy(torch.int64, (1,), dev)
        has_idx = 0

    if out_q is None:
        oq = torch.empty((t_tokens, q_dim), dtype=torch.bfloat16, device=dev)
    else:
        if out_q.size(0) != t_tokens or out_q.size(1) != q_dim or out_q.dtype is not torch.bfloat16 or out_q.stride(1) != 1:
            raise ValueError(
                f"{op}: out_q must be bfloat16 ({t_tokens}, {q_dim}) with stride(1)==1, "
                f"got shape={tuple(out_q.shape)}, dtype={out_q.dtype}, stride={out_q.stride()}"
            )
        oq = out_q

    if not write_kv_out:
        okv_arg = oq
        okv_ret: Optional[torch.Tensor] = None
    elif out_kv is None:
        okv_arg = torch.empty((t_tokens, kv_dim), dtype=torch.bfloat16, device=dev)
        okv_ret = okv_arg
    else:
        if out_kv.size(0) != t_tokens or out_kv.size(1) != kv_dim or out_kv.dtype is not torch.bfloat16 or out_kv.stride(1) != 1:
            raise ValueError(
                f"{op}: out_kv must be bfloat16 ({t_tokens}, {kv_dim}) with stride(1)==1, "
                f"got shape={tuple(out_kv.shape)}, dtype={out_kv.dtype}, stride={out_kv.stride()}"
            )
        okv_arg = out_kv
        okv_ret = out_kv

    fn = _get_aot_fn(op, _PROLOGUE_KEY, dev_idx)
    if t_tokens == 0:
        return oq, okv_ret

    fn(
        q_c,
        kv_c,
        k_pe,
        index_k,
        q_norm_weight,
        kv_norm_weight,
        k_norm_weight,
        k_norm_bias,
        oq,
        okv_arg,
        topk_arg,
        mla_u8,
        mla_slot_arg,
        mla_scale_arg,
        idx_u8,
        idx_slot_arg,
        eps_f,
        k_eps_f,
        mla_fmt_code,
        idx_fmt_code,
        has_topk,
        has_mla,
        has_mla_scale,
        has_idx,
        1 if index_mx_scale else 0,
        1 if write_kv_out else 0,
    )
    return oq, okv_ret


# ---------------------------------------------------------------------------
# 2. dsa_indexer_k_quant_insert (P2-02)
# ---------------------------------------------------------------------------


def dsa_indexer_k_quant_insert(
    index_k: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    eps: float,
    index_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    mx_scale: bool = True,
    topk_indices_buffer: Optional[torch.Tensor] = None,
    num_tokens: Optional[int] = None,
) -> None:
    """Standalone Indexer K LayerNorm + FP8/MXFP4 quant + block-planar insert + optional topk `-1` fill."""
    op = "dsa_indexer_k_quant_insert"
    if not isinstance(mx_scale, bool):
        raise ValueError(f"{op}: mx_scale must be a bool, got {type(mx_scale).__name__}")

    idx_fmt, idx_fmt_code = _parse_kv_format(op, "kv_format", kv_format, _IDX_FMT_LOOKUP)
    if index_k.ndim != 2 or index_k.dtype != torch.bfloat16 or index_k.stride(1) != 1:
        raise ValueError(
            f"{op}: index_k must be 2D bfloat16 with stride(1)==1, "
            f"got shape={tuple(index_k.shape)}, dtype={index_k.dtype}, stride={index_k.stride()}"
        )

    total_rows, head_dim = index_k.shape
    if head_dim <= 0:
        raise ValueError(f"{op}: index_k head_dim must be > 0, got {head_dim}")
    if idx_fmt == KVCacheFormat.MXFP4 and (head_dim % 32) != 0:
        raise ValueError(f"{op}: MXFP4 requires head_dim % 32 == 0, got {head_dim}")

    if num_tokens is None:
        t_tokens = total_rows
    else:
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int):
            raise ValueError(f"{op}: num_tokens must be an int or None, got {num_tokens!r}")
        if num_tokens < 0 or num_tokens > total_rows:
            raise ValueError(
                f"{op}: num_tokens ({num_tokens}) must be in [0, index_k.size(0)={total_rows}]"
            )
        t_tokens = num_tokens
    if t_tokens > _INT32_MAX:
        raise ValueError(f"{op}: num_tokens={t_tokens} exceeds INT32_MAX")

    dev = index_k.device
    _check_same_cuda(op, dev)
    _check_norm_vec(op, "k_norm_weight", k_norm_weight, head_dim, dev)
    _check_norm_vec(op, "k_norm_bias", k_norm_bias, head_dim, dev)
    eps_f = _check_f32_scalar(op, "eps", eps, positive=True)
    idx_u8 = _validate_index_cache(op, index_cache, idx_fmt, head_dim, dev.index)
    _check_slot_mapping(op, "slot_mapping", slot_mapping, dev.index)
    topk_arg, has_topk = _validate_topk_buffer(op, topk_indices_buffer, t_tokens, dev)

    fn = _get_aot_fn(op, _K_INSERT_KEY, dev.index)
    if t_tokens == 0:
        return

    fn(
        index_k,
        k_norm_weight,
        k_norm_bias,
        idx_u8,
        slot_mapping,
        topk_arg,
        eps_f,
        t_tokens,
        idx_fmt_code,
        1 if mx_scale else 0,
        has_topk,
    )


# ---------------------------------------------------------------------------
# 3. dsa_indexer_k_gather (P2-03)
# ---------------------------------------------------------------------------


def dsa_indexer_k_gather(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    *,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    out_k: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather paged block-planar Indexer K cache into contiguous `(out_k, out_scale)`."""
    op = "dsa_indexer_k_gather"
    idx_fmt, _ = _parse_kv_format(op, "kv_format", kv_format, _IDX_FMT_LOOKUP)

    if kv_cache.ndim != 3 or kv_cache.size(0) < 1 or kv_cache.size(1) < 1 or kv_cache.stride(2) != 1:
        raise ValueError(
            f"{op}: kv_cache must be 3D [num_blocks>=1, block_size>=1, entry_bytes] with stride(2)==1, "
            f"got shape={tuple(kv_cache.shape)}, stride={kv_cache.stride()}"
        )
    if idx_fmt == KVCacheFormat.MXFP4:
        if kv_cache.dtype != torch.uint8:
            raise ValueError(f"{op}: MXFP4 kv_cache must be uint8, got {kv_cache.dtype}")
        kv_u8 = kv_cache
        entry_bytes = kv_u8.size(2)
        if entry_bytes <= 0 or (entry_bytes % 17) != 0:
            raise ValueError(
                f"{op}: MXFP4 kv_cache entry_bytes must be a positive multiple of 17 (D/2 + D/32), "
                f"got {entry_bytes}"
            )
        scale_bytes = entry_bytes // 17
        data_bytes = scale_bytes * 16
    else:
        if kv_cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise ValueError(
                f"{op}: FP8_E4M3 kv_cache must be uint8 or float8_e4m3fn, got {kv_cache.dtype}"
            )
        kv_u8 = kv_cache.view(torch.uint8)
        entry_bytes = kv_u8.size(2)
        data_bytes = entry_bytes - 4
        scale_bytes = 4
        if data_bytes <= 0:
            raise ValueError(f"{op}: FP8_E4M3 kv_cache entry_bytes must be > 4, got {entry_bytes}")

    if kv_u8.size(1) > 1 and kv_u8.stride(1) != entry_bytes:
        raise ValueError(
            f"{op}: block-planar kv_cache requires stride(1)=={entry_bytes}, got {kv_u8.stride(1)}"
        )
    min_block_bytes = kv_u8.size(1) * entry_bytes
    if kv_u8.size(0) > 1 and kv_u8.stride(0) < min_block_bytes:
        raise ValueError(
            f"{op}: kv_cache block_stride_bytes ({kv_u8.stride(0)}) < {min_block_bytes}"
        )

    if block_table.ndim != 2 or block_table.dtype != torch.int32 or (
        block_table.size(1) > 0 and block_table.stride(1) != 1
    ):
        raise ValueError(
            f"{op}: block_table must be 2D int32 with stride(1)==1, "
            f"got shape={tuple(block_table.shape)}, dtype={block_table.dtype}, stride={block_table.stride()}"
        )
    num_reqs = block_table.size(0)

    if (
        cu_seq_lens.ndim != 1
        or cu_seq_lens.dtype != torch.int32
        or not cu_seq_lens.is_contiguous()
        or cu_seq_lens.size(0) != num_reqs + 1
    ):
        raise ValueError(
            f"{op}: cu_seq_lens must be contiguous int32 [{num_reqs + 1}], "
            f"got shape={tuple(cu_seq_lens.shape)}, dtype={cu_seq_lens.dtype}"
        )
    if token_to_seq.ndim != 1 or token_to_seq.dtype != torch.int32 or not token_to_seq.is_contiguous():
        raise ValueError(
            f"{op}: token_to_seq must be contiguous 1D int32, "
            f"got shape={tuple(token_to_seq.shape)}, dtype={token_to_seq.dtype}"
        )
    num_tokens = token_to_seq.size(0)

    dev = kv_cache.device
    _check_same_cuda(op, dev, block_table, cu_seq_lens, token_to_seq)

    if seq_lens is not None:
        if (
            seq_lens.ndim != 1
            or seq_lens.dtype != torch.int32
            or not seq_lens.is_contiguous()
            or seq_lens.size(0) != num_reqs
        ):
            raise ValueError(
                f"{op}: seq_lens must be contiguous int32 [{num_reqs}], "
                f"got shape={tuple(seq_lens.shape)}, dtype={seq_lens.dtype}"
            )
        if seq_lens.device != dev:
            raise ValueError(f"{op}: seq_lens must be on {dev}, got {seq_lens.device}")
        seq_lens_arg, has_seq_lens = seq_lens, 1
    else:
        seq_lens_arg, has_seq_lens = _dummy(torch.int32, (1,), dev), 0

    if out_k is None:
        k_dtype = torch.uint8 if idx_fmt == KVCacheFormat.MXFP4 else torch.float8_e4m3fn
        ok = torch.empty((num_tokens, data_bytes), dtype=k_dtype, device=dev)
    else:
        valid_k_dtypes = (torch.uint8,) if idx_fmt == KVCacheFormat.MXFP4 else (torch.float8_e4m3fn, torch.uint8)
        if (
            out_k.ndim != 2
            or out_k.shape != (num_tokens, data_bytes)
            or out_k.dtype not in valid_k_dtypes
            or out_k.stride(1) != 1
        ):
            raise ValueError(
                f"{op}: out_k must have shape ({num_tokens}, {data_bytes}), dtype in {valid_k_dtypes}, "
                f"and stride(1)==1, got shape={tuple(out_k.shape)}, dtype={out_k.dtype}, stride={out_k.stride()}"
            )
        if out_k.device != dev:
            raise ValueError(f"{op}: out_k must be on {dev}, got {out_k.device}")
        ok = out_k
    ok_u8 = ok.view(torch.uint8)

    if out_scale is None:
        if scale_bytes == 4:
            os = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
        else:
            os = torch.empty((num_tokens, scale_bytes), dtype=torch.uint8, device=dev)
    else:
        if out_scale.device != dev:
            raise ValueError(f"{op}: out_scale must be on {dev}, got {out_scale.device}")
        if not out_scale.is_contiguous():
            raise ValueError(f"{op}: out_scale must be contiguous")
        valid_scale = False
        if out_scale.dtype == torch.uint8 and out_scale.shape == (num_tokens, scale_bytes):
            valid_scale = True
        elif scale_bytes == 4 and out_scale.dtype in (torch.int32, torch.float32) and out_scale.shape in (
            (num_tokens,),
            (num_tokens, 1),
        ):
            valid_scale = True
        elif (
            (scale_bytes % 4) == 0
            and out_scale.dtype == torch.int32
            and out_scale.shape == (num_tokens, scale_bytes // 4)
        ):
            valid_scale = True
        if not valid_scale:
            raise ValueError(
                f"{op}: out_scale incompatible with ({num_tokens}, {scale_bytes}B): "
                f"got shape={tuple(out_scale.shape)}, dtype={out_scale.dtype}"
            )
        os = out_scale
    os_u8 = os.view(-1).view(torch.uint8).view(num_tokens, scale_bytes)

    fn = _get_aot_fn(op, _K_GATHER_KEY, dev.index)
    if num_tokens == 0 or num_reqs == 0:
        return ok, os

    fn(
        kv_u8,
        block_table,
        cu_seq_lens,
        token_to_seq,
        seq_lens_arg,
        ok_u8,
        os_u8,
        data_bytes,
        scale_bytes,
        has_seq_lens,
    )
    return ok, os


# ---------------------------------------------------------------------------
# 4. dsa_indexer_q_quant_fold (P2-04)
# ---------------------------------------------------------------------------


def dsa_indexer_q_quant_fold(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    weight_scale: float = 0.015625,
    *,
    quant_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    padded_num_heads: Optional[int] = None,
    out_q: Optional[torch.Tensor] = None,
    out_weights: Optional[torch.Tensor] = None,
    out_q_scale: Optional[torch.Tensor] = None,
) -> Union[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Quantize Indexer Q `[T, H, D]` (FP8_E4M3 or MXFP4) and fold/scale `index_weights` `[T, H]`.

    - `FP8_E4M3`: returns `(q_fp8 [T, P, D] float8_e4m3fn, weights [T, P] float32)` where
      `weights = index_weights * ue8m0_scale * weight_scale`.
    - `MXFP4`: returns `(q_packed [T, P, D//2] uint8, q_scale, weights [T, P] float32)` where
      `q_scale` is `[T, P]` `int32` for `D == 128` (or `[T, P, D//32]` `uint8` for `D != 128`)
      and `weights = index_weights * weight_scale`.
    Heads `[H, P)` are zeroed in-kernel.
    """
    op = "dsa_indexer_q_quant_fold"
    q_fmt, q_fmt_code = _parse_kv_format(op, "quant_format", quant_format, _IDX_FMT_LOOKUP)

    if index_q.ndim != 3 or index_q.dtype != torch.bfloat16 or index_q.stride(2) != 1:
        raise ValueError(
            f"{op}: index_q must be 3D bfloat16 [T, H, D] with stride(2)==1, "
            f"got shape={tuple(index_q.shape)}, dtype={index_q.dtype}, stride={index_q.stride()}"
        )
    t_tokens, num_heads, head_dim = index_q.shape
    if num_heads < 1 or head_dim <= 0:
        raise ValueError(f"{op}: invalid index_q shape={tuple(index_q.shape)}")
    if q_fmt == KVCacheFormat.MXFP4 and (head_dim % 32) != 0:
        raise ValueError(f"{op}: MXFP4 requires head_dim % 32 == 0, got head_dim={head_dim}")

    if index_weights.ndim != 2 or index_weights.shape != (t_tokens, num_heads) or index_weights.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"{op}: index_weights must be bf16/fp32 ({t_tokens}, {num_heads}), "
            f"got shape={tuple(index_weights.shape)}, dtype={index_weights.dtype}"
        )

    if padded_num_heads is None:
        pad_heads = num_heads
    else:
        if isinstance(padded_num_heads, bool) or not isinstance(padded_num_heads, int):
            raise ValueError(f"{op}: padded_num_heads must be an int or None, got {padded_num_heads!r}")
        if padded_num_heads < num_heads:
            raise ValueError(
                f"{op}: padded_num_heads ({padded_num_heads}) must be >= num_heads ({num_heads})"
            )
        pad_heads = padded_num_heads

    ws_f = _check_f32_scalar(op, "weight_scale", weight_scale)
    dev = index_q.device
    _check_same_cuda(op, dev, index_weights)

    if out_weights is None:
        ow = torch.empty((t_tokens, pad_heads), dtype=torch.float32, device=dev)
    else:
        if (
            out_weights.shape != (t_tokens, pad_heads)
            or out_weights.dtype != torch.float32
            or not out_weights.is_contiguous()
        ):
            raise ValueError(
                f"{op}: out_weights must be contiguous float32 ({t_tokens}, {pad_heads}), "
                f"got shape={tuple(out_weights.shape)}, dtype={out_weights.dtype}"
            )
        if out_weights.device != dev:
            raise ValueError(f"{op}: out_weights must be on {dev}, got {out_weights.device}")
        ow = out_weights

    if q_fmt == KVCacheFormat.FP8_E4M3:
        if out_q_scale is not None:
            raise ValueError(f"{op}: out_q_scale is only valid for quant_format='mxfp4'")
        if out_q is None:
            oq = torch.empty((t_tokens, pad_heads, head_dim), dtype=torch.float8_e4m3fn, device=dev)
        else:
            if (
                out_q.shape != (t_tokens, pad_heads, head_dim)
                or out_q.dtype != torch.float8_e4m3fn
                or not out_q.is_contiguous()
            ):
                raise ValueError(
                    f"{op}: out_q must be contiguous float8_e4m3fn ({t_tokens}, {pad_heads}, {head_dim}), "
                    f"got shape={tuple(out_q.shape)}, dtype={out_q.dtype}"
                )
            if out_q.device != dev:
                raise ValueError(f"{op}: out_q must be on {dev}, got {out_q.device}")
            oq = out_q
        oq_u8 = oq.view(torch.uint8)
        os_u8 = _dummy(torch.uint8, (1, 1, 1), dev)

        fn = _get_aot_fn(op, _Q_QUANT_KEY, dev.index)
        if t_tokens == 0:
            return oq, ow
        fn(index_q, index_weights, oq_u8, os_u8, ow, ws_f, q_fmt_code)
        return oq, ow

    # MXFP4 path
    packed_dim = head_dim // 2
    num_groups = head_dim // 32
    if out_q is None:
        oq = torch.empty((t_tokens, pad_heads, packed_dim), dtype=torch.uint8, device=dev)
    else:
        if (
            out_q.shape != (t_tokens, pad_heads, packed_dim)
            or out_q.dtype != torch.uint8
            or not out_q.is_contiguous()
        ):
            raise ValueError(
                f"{op}: out_q must be contiguous uint8 ({t_tokens}, {pad_heads}, {packed_dim}), "
                f"got shape={tuple(out_q.shape)}, dtype={out_q.dtype}"
            )
        if out_q.device != dev:
            raise ValueError(f"{op}: out_q must be on {dev}, got {out_q.device}")
        oq = out_q

    if out_q_scale is None:
        if num_groups == 4:
            oqs = torch.empty((t_tokens, pad_heads), dtype=torch.int32, device=dev)
        else:
            oqs = torch.empty((t_tokens, pad_heads, num_groups), dtype=torch.uint8, device=dev)
    else:
        if out_q_scale.device != dev:
            raise ValueError(f"{op}: out_q_scale must be on {dev}, got {out_q_scale.device}")
        if not out_q_scale.is_contiguous():
            raise ValueError(f"{op}: out_q_scale must be contiguous")
        valid_qs = (
            (out_q_scale.dtype == torch.uint8 and out_q_scale.shape == (t_tokens, pad_heads, num_groups))
            or (
                num_groups == 4
                and out_q_scale.dtype == torch.int32
                and out_q_scale.shape == (t_tokens, pad_heads)
            )
        )
        if not valid_qs:
            raise ValueError(
                f"{op}: out_q_scale must be contiguous uint8 ({t_tokens}, {pad_heads}, {num_groups})"
                + (f" or int32 ({t_tokens}, {pad_heads})" if num_groups == 4 else "")
                + f", got shape={tuple(out_q_scale.shape)}, dtype={out_q_scale.dtype}"
            )
        oqs = out_q_scale
    os_u8 = oqs.view(-1).view(torch.uint8).view(t_tokens, pad_heads, num_groups)

    fn = _get_aot_fn(op, _Q_QUANT_KEY, dev.index)
    if t_tokens == 0:
        return oq, oqs, ow
    fn(index_q, index_weights, oq, os_u8, ow, ws_f, q_fmt_code)
    return oq, oqs, ow
