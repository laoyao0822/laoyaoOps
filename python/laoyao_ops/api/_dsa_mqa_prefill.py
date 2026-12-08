"""Public API for DSA Indexer Prefill Ragged MQA Logits (`dsa_indexer_mqa_logits_prefill`).

Dispatches deterministically to precompiled SM103 offline CUDA AOT `.so` symbols via TVM-FFI
with strict Fail-Fast contract checks, zero silent fallback, zero runtime compiler dependency,
and full CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import require_aot_kernel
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


def _check_int(name: str, val: object, *, lo: int = 0, hi: int = _INT32_MAX) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{_OP_NAME}: {name} must be an int, got {val!r}")
    if val < lo or val > hi:
        raise ValueError(f"{_OP_NAME}: {name} must be in [{lo}, {hi}], got {val}")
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
    """Compute ragged compressed DSA Indexer Prefill MQA logits on SM103 `tcgen05`.

    For each query row `t in [0, M)` and output column `j in [0, max_seqlen_k)`:
      - `k_idx = cu_seqlen_ks[t] + j`
      - If `0 <= k_idx < min(cu_seqlen_ke[t], N)`:
          `out[t, j] = sum_{h=0}^{H-1} weights[t, h] * relu(dot(dequant(q[t, h, :]), dequant(k[k_idx, :])))`
      - Else if `clean_logits=True`:
          `out[t, j] = -inf`

    Args:
        q: Query tensor `[M, H, D]` (`float8_e4m3fn` for `FP8_E4M3`) or `[M, H, D // 2]`
            (`uint8` packed E2M1FN for `MXFP4`), with `H >= 1`, `D >= 128`, `D % 128 == 0`.
        k: Contiguous gathered keys `[N, D]` (`float8_e4m3fn`) or `[N, D // 2]` (`uint8`).
        k_scales: Key scales `[N]` (or `[N, D // 128]` for `D > 128`):
            - `MXFP4`: `int32` packed UE8M0x4 (1 byte per 32 dims).
            - `FP8_E4M3`: `int32` packed UE8M0x4 or `float32` per-key scale (`[N]`).
        weights: Per-head FP32 weights `[M, H]`.
        cu_seqlen_ks: Per-query inclusive start indices `[M]` `int32` into `k`.
        cu_seqlen_ke: Per-query exclusive end indices `[M]` `int32` into `k`.
        q_scales: Query scales `[M, H]` (or `[M, H, D // 128]` for `D > 128`) `int32` UE8M0x4.
            Required for `MXFP4`; optional for `FP8_E4M3` with `int32` `k_scales` (`None` = unit scales);
            must be `None` for `FP8_E4M3` with `float32` `k_scales`.
        kv_format: `KVCacheFormat.MXFP4` or `KVCacheFormat.FP8_E4M3` (or string alias).
        max_seqlen_k: Compressed output width (`required` when `out is None`).
        clean_logits: If `True`, fill out-of-range positions (`k_idx >= ke` or OOB) with `-inf`.
        out_dtype: `torch.float32` (default) or `torch.bfloat16`.
        out: Optional preallocated row-major `[M, max_seqlen_k]` output tensor (`stride(1) == 1`).

    Returns:
        Compressed ragged logits tensor of shape `[M, max_seqlen_k]` and dtype `out_dtype`.
    """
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
    if not isinstance(clean_logits, bool):
        raise ValueError(f"{_OP_NAME}: clean_logits must be a bool, got {clean_logits!r}")
    if out_dtype not in _OUT_DTYPE_KEYS:
        raise ValueError(f"{_OP_NAME}: out_dtype must be torch.float32 or torch.bfloat16, got {out_dtype}")

    is_fp4 = fmt is KVCacheFormat.MXFP4
    expected_qk_dtype = torch.uint8 if is_fp4 else torch.float8_e4m3fn
    row_bytes_unit = 64 if is_fp4 else 128

    if (
        not isinstance(q, torch.Tensor)
        or not q.is_cuda
        or q.dtype != expected_qk_dtype
        or q.ndim != 3
        or not q.is_contiguous()
    ):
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
        not isinstance(k, torch.Tensor)
        or not k.is_cuda
        or k.device != dev
        or k.dtype != expected_qk_dtype
        or k.ndim != 2
        or not k.is_contiguous()
        or k.shape[1] != d_bytes
    ):
        raise ValueError(
            f"{_OP_NAME} ({fmt.value}): k must be contiguous 2D CUDA {expected_qk_dtype} [N, {d_bytes}] on {dev}"
        )
    n = k.shape[0]
    if n < 0 or n > _INT32_MAX:
        raise ValueError(f"{_OP_NAME}: invalid k rows N={n}")

    if not isinstance(k_scales, torch.Tensor) or not k_scales.is_cuda or k_scales.device != dev or not k_scales.is_contiguous():
        raise ValueError(f"{_OP_NAME}: k_scales must be a contiguous CUDA tensor on {dev}")
    if is_fp4:
        if k_scales.dtype != torch.int32:
            raise ValueError(f"{_OP_NAME} (mxfp4): k_scales must be torch.int32 UE8M0x4, got {k_scales.dtype}")
    else:
        if k_scales.dtype not in (torch.int32, torch.float32):
            raise ValueError(
                f"{_OP_NAME} (fp8_e4m3): k_scales must be torch.int32 or torch.float32, got {k_scales.dtype}"
            )

    if k_scales.dtype == torch.int32:
        valid_ks_shapes = ((n,), (n, 1)) if num_d_chunks == 1 else ((n, num_d_chunks),)
    else:
        valid_ks_shapes = ((n,), (n, 1))
    if tuple(k_scales.shape) not in valid_ks_shapes:
        raise ValueError(
            f"{_OP_NAME}: k_scales shape {tuple(k_scales.shape)} invalid; expected one of {valid_ks_shapes}"
        )

    if is_fp4 and q_scales is None:
        raise ValueError(f"{_OP_NAME} (mxfp4): q_scales is required for MXFP4")
    if not is_fp4 and k_scales.dtype == torch.float32 and q_scales is not None:
        raise ValueError(f"{_OP_NAME} (fp8_e4m3): q_scales must be None when k_scales is float32")
    if q_scales is not None:
        valid_qs_shapes = ((m, h), (m, h, 1)) if num_d_chunks == 1 else ((m, h, num_d_chunks),)
        if (
            not isinstance(q_scales, torch.Tensor)
            or not q_scales.is_cuda
            or q_scales.device != dev
            or q_scales.dtype != torch.int32
            or not q_scales.is_contiguous()
            or tuple(q_scales.shape) not in valid_qs_shapes
        ):
            raise ValueError(
                f"{_OP_NAME}: q_scales must be contiguous CUDA int32 with shape in {valid_qs_shapes}"
            )

    if (
        not isinstance(weights, torch.Tensor)
        or not weights.is_cuda
        or weights.device != dev
        or weights.dtype != torch.float32
        or not weights.is_contiguous()
        or tuple(weights.shape) != (m, h)
    ):
        raise ValueError(f"{_OP_NAME}: weights must be contiguous CUDA float32 {(m, h)} on {dev}")

    for name, idx_t in (("cu_seqlen_ks", cu_seqlen_ks), ("cu_seqlen_ke", cu_seqlen_ke)):
        if (
            not isinstance(idx_t, torch.Tensor)
            or not idx_t.is_cuda
            or idx_t.device != dev
            or idx_t.dtype != torch.int32
            or not idx_t.is_contiguous()
            or tuple(idx_t.shape) != (m,)
        ):
            raise ValueError(f"{_OP_NAME}: {name} must be contiguous CUDA int32 ({m},) on {dev}")

    if out is None:
        if max_seqlen_k is None:
            raise ValueError(f"{_OP_NAME}: max_seqlen_k is required when out is None")
        width = _check_int("max_seqlen_k", max_seqlen_k, lo=0, hi=_INT32_MAX)
        out_buf = torch.empty((m, width), dtype=out_dtype, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != out_dtype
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
        width = _check_int("out.shape[1]", int(out.shape[1]), lo=0, hi=_INT32_MAX)
        if max_seqlen_k is not None:
            req_width = _check_int("max_seqlen_k", max_seqlen_k, lo=0, hi=_INT32_MAX)
            if width != req_width:
                raise ValueError(f"{_OP_NAME}: out.shape[1]={width} does not match max_seqlen_k={req_width}")
        inputs = [q, k, k_scales, weights, cu_seqlen_ks, cu_seqlen_ke]
        if q_scales is not None:
            inputs.append(q_scales)
        for inp in inputs:
            if _buffers_overlap(out, inp):
                raise ValueError(f"{_OP_NAME}: out must not alias or overlap any input tensor")
        out_buf = out

    if m > 0 and n > 0 and width > 0:
        if (q.data_ptr() & 15) != 0:
            raise ValueError(f"{_OP_NAME}: q must be 16-byte aligned")
        if (k.data_ptr() & 15) != 0:
            raise ValueError(f"{_OP_NAME}: k must be 16-byte aligned")

    aot_fn = require_aot_kernel(_OP_NAME, _AOT_KEYS[(fmt, out_dtype)], device_index=dev.index)
    if m == 0 or width == 0:
        return out_buf

    q_u8 = q if is_fp4 else q.view(torch.uint8)
    k_u8 = k if is_fp4 else k.view(torch.uint8)
    q_scales_arg = q_scales if q_scales is not None else cu_seqlen_ks
    has_q_scales_i32 = 1 if q_scales is not None else 0
    clean_logits_i32 = 1 if clean_logits else 0

    aot_fn(
        q_u8,
        q_scales_arg,
        k_u8,
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out_buf,
        has_q_scales_i32,
        clean_logits_i32,
    )
    return out_buf
