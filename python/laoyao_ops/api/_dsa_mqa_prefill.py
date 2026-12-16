"""Public API for DSA Indexer Prefill Ragged MQA Logits (`dsa_indexer_mqa_logits_prefill`).

Dispatches deterministically to precompiled SM103 offline CUDA AOT `.so` symbols via TVM-FFI
with strict Fail-Fast contract checks, zero silent fallback, zero runtime compiler dependency,
and full CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

__all__ = ["dsa_indexer_mqa_logits_prefill"]

_INT32_MAX = (1 << 31) - 1
_OP_NAME = "dsa_indexer_mqa_logits_prefill"

_SUPPORTED_FORMATS = (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3)
_OUT_DTYPE_KEYS: dict[torch.dtype, str] = {
    torch.float32: "fp32",
    torch.bfloat16: "bf16",
}
_AOT_KEYS: dict[tuple[KVCacheFormat, torch.dtype], StaticKey] = {
    (fmt, out_dt): canonicalize_key(kv_format=fmt.value, out_dtype=out_key)
    for fmt in _SUPPORTED_FORMATS
    for out_dt, out_key in _OUT_DTYPE_KEYS.items()
}
_FN_CACHE: dict[tuple[KVCacheFormat, torch.dtype, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(fmt: KVCacheFormat, out_dtype: torch.dtype, dev_idx: Optional[int]) -> Any:
    ck = (fmt, out_dtype, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(_OP_NAME, _AOT_KEYS[(fmt, out_dtype)], device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _check_int(name: str, val: object, *, lo: int = 0, hi: int = _INT32_MAX) -> int:
    if type(val) is not int or val < lo or val > hi:
        raise ValueError(f"{_OP_NAME}: {name} must be an int in [{lo}, {hi}], got {val!r}")
    return val


def dsa_indexer_mqa_logits_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    kv_format: Union[KVCacheFormat, str] = KVCacheFormat.MXFP4,
    max_seqlen_k: Optional[int] = None,
    clean_logits: bool = True,
    out_dtype: torch.dtype = torch.float32,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ragged compressed DSA Indexer Prefill MQA logits on SM103 `tcgen05`."""
    if kv_format is KVCacheFormat.MXFP4 or kv_format is KVCacheFormat.FP8_E4M3:
        fmt = kv_format
    else:
        try:
            fmt = KVCacheFormat(kv_format)
        except ValueError as exc:
            raise ValueError(
                f"{_OP_NAME}: unsupported kv_format={kv_format!r}; expected 'mxfp4' or 'fp8_e4m3'"
            ) from exc
        if fmt not in _SUPPORTED_FORMATS:
            raise ValueError(
                f"{_OP_NAME}: unsupported kv_format={fmt.value!r}; expected 'mxfp4' or 'fp8_e4m3'"
            )
    if type(clean_logits) is not bool:
        raise ValueError(f"{_OP_NAME}: clean_logits must be a bool, got {clean_logits!r}")
    if out_dtype is not torch.float32 and out_dtype is not torch.bfloat16:
        raise ValueError(f"{_OP_NAME}: out_dtype must be torch.float32 or torch.bfloat16, got {out_dtype}")

    is_fp4 = fmt is KVCacheFormat.MXFP4
    expected_qk_dtype = torch.uint8 if is_fp4 else torch.float8_e4m3fn
    row_bytes_unit = 64 if is_fp4 else 128

    if not q.is_cuda or q.dtype is not expected_qk_dtype or q.ndim != 3 or not q.is_contiguous():
        raise ValueError(
            f"{_OP_NAME} ({fmt.value}): q must be contiguous 3D CUDA {expected_qk_dtype} [M, H, D_bytes]"
        )
    dev = q.device
    m, h, d_bytes = q.shape
    if m < 0 or m > _INT32_MAX or h < 1 or h > _INT32_MAX or (m * h) > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: invalid q shape {(m, h, d_bytes)}")
    if d_bytes < row_bytes_unit or (d_bytes % row_bytes_unit) != 0:
        raise ValueError(
            f"{_OP_NAME} ({fmt.value}): q.shape[2]={d_bytes} must be a positive multiple of {row_bytes_unit}"
        )
    num_d_chunks = d_bytes // row_bytes_unit

    if (
        k.device != dev
        or k.dtype is not expected_qk_dtype
        or k.ndim != 2
        or k.shape[1] != d_bytes
        or not k.is_contiguous()
    ):
        raise ValueError(
            f"{_OP_NAME} ({fmt.value}): k must be contiguous 2D CUDA {expected_qk_dtype} [N, {d_bytes}] on {dev}"
        )
    n = k.shape[0]
    if n < 0 or n > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: invalid k rows N={n}")

    if k_scales.device != dev or not k_scales.is_contiguous():
        raise ValueError(f"{_OP_NAME}: k_scales must be a contiguous CUDA tensor on {dev}")
    ks_dt = k_scales.dtype
    if is_fp4:
        if ks_dt is not torch.int32:
            raise ValueError(f"{_OP_NAME} (mxfp4): k_scales must be torch.int32 UE8M0x4, got {ks_dt}")
    elif ks_dt is not torch.int32 and ks_dt is not torch.float32:
        raise ValueError(f"{_OP_NAME} (fp8_e4m3): k_scales must be torch.int32 or torch.float32, got {ks_dt}")

    ks_nd = k_scales.ndim
    if ks_dt is torch.int32 and num_d_chunks > 1:
        ks_ok = ks_nd == 2 and k_scales.shape[0] == n and k_scales.shape[1] == num_d_chunks
    else:
        ks_ok = (ks_nd == 1 and k_scales.shape[0] == n) or (ks_nd == 2 and k_scales.shape[0] == n and k_scales.shape[1] == 1)
    if not ks_ok:
        raise ValueError(f"{_OP_NAME}: k_scales shape {tuple(k_scales.shape)} invalid for N={n}, chunks={num_d_chunks}")

    if is_fp4 and q_scales is None:
        raise ValueError(f"{_OP_NAME} (mxfp4): q_scales is required for MXFP4")
    if not is_fp4 and ks_dt is torch.float32 and q_scales is not None:
        raise ValueError(f"{_OP_NAME} (fp8_e4m3): q_scales must be None when k_scales is float32")
    if q_scales is not None:
        qs_nd = q_scales.ndim
        if num_d_chunks == 1:
            qs_ok = (qs_nd == 2 and q_scales.shape[0] == m and q_scales.shape[1] == h) or (
                qs_nd == 3 and q_scales.shape[0] == m and q_scales.shape[1] == h and q_scales.shape[2] == 1
            )
        else:
            qs_ok = qs_nd == 3 and q_scales.shape[0] == m and q_scales.shape[1] == h and q_scales.shape[2] == num_d_chunks
        if q_scales.device != dev or q_scales.dtype is not torch.int32 or not qs_ok or not q_scales.is_contiguous():
            raise ValueError(f"{_OP_NAME}: q_scales must be contiguous CUDA int32 matching (M, H[, chunks]) on {dev}")

    if (
        weights.device != dev
        or weights.dtype is not torch.float32
        or weights.ndim != 2
        or weights.shape[0] != m
        or weights.shape[1] != h
        or not weights.is_contiguous()
    ):
        raise ValueError(f"{_OP_NAME}: weights must be contiguous CUDA float32 {(m, h)} on {dev}")

    if (
        cu_seqlen_ks.device != dev
        or cu_seqlen_ks.dtype is not torch.int32
        or cu_seqlen_ks.ndim != 1
        or cu_seqlen_ks.shape[0] != m
        or not cu_seqlen_ks.is_contiguous()
    ):
        raise ValueError(f"{_OP_NAME}: cu_seqlen_ks must be contiguous CUDA int32 ({m},) on {dev}")
    if (
        cu_seqlen_ke.device != dev
        or cu_seqlen_ke.dtype is not torch.int32
        or cu_seqlen_ke.ndim != 1
        or cu_seqlen_ke.shape[0] != m
        or not cu_seqlen_ke.is_contiguous()
    ):
        raise ValueError(f"{_OP_NAME}: cu_seqlen_ke must be contiguous CUDA int32 ({m},) on {dev}")

    if out is None:
        if max_seqlen_k is None:
            raise ValueError(f"{_OP_NAME}: max_seqlen_k is required when out is None")
        width = _check_int("max_seqlen_k", max_seqlen_k, lo=0, hi=_INT32_MAX)
        out_buf = torch.empty((m, width), dtype=out_dtype, device=dev)
    else:
        if (
            out.device != dev
            or out.dtype is not out_dtype
            or out.ndim != 2
            or out.shape[0] != m
            or out.stride(1) != 1
            or out.stride(0) < 0
            or (m > 1 and out.stride(0) < out.shape[1])
        ):
            raise ValueError(
                f"{_OP_NAME}: out must be row-major CUDA {out_dtype} [{m}, max_seqlen_k] "
                f"with stride(1)==1 and non-overlapping rows on {dev}"
            )
        width = _check_int("out.shape[1]", out.shape[1], lo=0, hi=_INT32_MAX)
        if max_seqlen_k is not None:
            req_width = _check_int("max_seqlen_k", max_seqlen_k, lo=0, hi=_INT32_MAX)
            if width != req_width:
                raise ValueError(f"{_OP_NAME}: out.shape[1]={width} does not match max_seqlen_k={req_width}")
        out_buf = out

    if m > 0 and n > 0 and width > 0 and ((q.data_ptr() | k.data_ptr()) & 15) != 0:
        raise ValueError(f"{_OP_NAME}: q and k must be 16-byte aligned")

    aot_fn = _get_fn(fmt, out_dtype, dev.index)
    if m == 0 or width == 0:
        return out_buf

    q_u8 = q if is_fp4 else q.view(torch.uint8)
    k_u8 = k if is_fp4 else k.view(torch.uint8)
    aot_fn(
        q_u8,
        q_scales if q_scales is not None else cu_seqlen_ks,
        k_u8,
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out_buf,
        1 if q_scales is not None else 0,
        1 if clean_logits else 0,
    )
    return out_buf
