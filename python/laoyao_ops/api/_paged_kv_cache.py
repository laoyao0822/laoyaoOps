"""Public standard GQA Paged KV Cache Insert API (`paged_kv_cache_insert`).

Dispatches deterministically to precompiled Blackwell SM100/SM103 offline CUDA AOT
`.so` kernels via TVM-FFI with strict Fail-Fast contract checks, zero silent fallback,
zero `cutlass` runtime imports, zero view allocations, zero host-device sync, and
full CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key

__all__ = ["paged_kv_cache_insert"]

_INT32_MAX: int = (1 << 31) - 1
_MIN_POS_F32: float = 1.17549435e-38
_MAX_F32: float = 3.4028234e38

_SUPPORTED_CACHE_DTYPES = (torch.bfloat16, torch.float8_e4m3fn, torch.uint8)

_COPY_KEY: StaticKey = canonicalize_key(mode="copy")
_FUSED_KEY: StaticKey = canonicalize_key(mode="fused")
_COPY_FP8_KEY: StaticKey = canonicalize_key(mode="copy_fp8")
_FUSED_FP8_KEY: StaticKey = canonicalize_key(mode="fused_fp8")
_FN_CACHE: dict[tuple[StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel("paged_kv_cache_insert", key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _check_nonneg_last_contig(op: str, name: str, t: torch.Tensor) -> None:
    st = t.stride()
    if not st or st[-1] != 1 or min(st) < 0:
        raise ValueError(
            f"{op}: {name} must have stride(-1)==1 and non-negative strides, got {st}"
        )


def _check_cuda_tensor(
    op: str, name: str, t: object, dev: torch.device, dtypes: tuple[torch.dtype, ...]
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or t.device != dev or t.dtype not in dtypes:
        raise ValueError(f"{op}: {name} must be a CUDA tensor on {dev} with dtype in {dtypes}")
    return t


def _check_finite_float(
    op: str, name: str, val: object, lo: Optional[float] = None, hi: Optional[float] = None
) -> float:
    if type(val) is float:
        f = val
    elif isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{op}: {name} must be a finite float, got {val!r}")
    else:
        f = float(val)
    if not (-_MAX_F32 <= f <= _MAX_F32) or (lo is not None and f < lo) or (hi is not None and f > hi):
        raise ValueError(f"{op}: {name} out of valid finite range [{lo}, {hi}], got {val!r}")
    return f


def _validate_inputs(
    op: str,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    kv: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, int, torch.device, bool, int, int, int, int]:
    if kv is not None:
        if k is not None or v is not None:
            raise ValueError(f"{op}: provide either (k, v) or kv, not both")
        if not isinstance(kv, torch.Tensor) or not kv.is_cuda or kv.dtype != torch.bfloat16:
            raise ValueError(f"{op}: kv must be a CUDA bfloat16 tensor")
        _check_nonneg_last_contig(op, "kv", kv)
        if kv.ndim == 4:
            num_tokens, kv_dim, num_kv_heads, head_dim = kv.shape
            grouped, num_layers = False, 1
        elif kv.ndim == 5:
            num_tokens, num_layers, kv_dim, num_kv_heads, head_dim = kv.shape
            grouped = True
        else:
            raise ValueError(f"{op}: kv must be 4D [T, 2, H_kv, D] or 5D [T, L, 2, H_kv, D], got ndim={kv.ndim}")
        if kv_dim != 2:
            raise ValueError(f"{op}: kv K/V dim must be 2, got {tuple(kv.shape)}")
        return kv, kv, 1, kv.device, grouped, num_layers, num_tokens, num_kv_heads, head_dim

    if k is None or v is None:
        raise ValueError(f"{op}: provide either both (k, v) or kv")
    if not isinstance(k, torch.Tensor) or not k.is_cuda or k.dtype != torch.bfloat16:
        raise ValueError(f"{op}: k must be a CUDA bfloat16 tensor")
    dev = k.device
    v = _check_cuda_tensor(op, "v", v, dev, (torch.bfloat16,))
    if k.shape != v.shape:
        raise ValueError(f"{op}: k shape {tuple(k.shape)} must match v shape {tuple(v.shape)}")
    _check_nonneg_last_contig(op, "k", k)
    _check_nonneg_last_contig(op, "v", v)
    if k.ndim == 3:
        num_tokens, num_kv_heads, head_dim = k.shape
        grouped, num_layers = False, 1
    elif k.ndim == 4:
        num_layers, num_tokens, num_kv_heads, head_dim = k.shape
        grouped = True
    else:
        raise ValueError(f"{op}: k and v must be 3D [T, H_kv, D] or 4D [L, T, H_kv, D], got ndim={k.ndim}")
    return k, v, 0, dev, grouped, num_layers, num_tokens, num_kv_heads, head_dim


def _validate_cache(
    op: str,
    kv_cache: Optional[torch.Tensor],
    k_cache: Optional[torch.Tensor],
    v_cache: Optional[torch.Tensor],
    dev: torch.device,
    grouped: bool,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.dtype, int, int]:
    is_unified = kv_cache is not None
    if is_unified:
        if k_cache is not None or v_cache is not None:
            raise ValueError(f"{op}: provide either kv_cache or (k_cache, v_cache), not both")
        ref = _check_cuda_tensor(op, "kv_cache", kv_cache, dev, _SUPPORTED_CACHE_DTYPES)
        _check_nonneg_last_contig(op, "kv_cache", ref)
        kc_raw = vc_raw = ref
    else:
        if k_cache is None or v_cache is None:
            raise ValueError(f"{op}: provide either kv_cache or both (k_cache, v_cache)")
        kc_raw = _check_cuda_tensor(op, "k_cache", k_cache, dev, _SUPPORTED_CACHE_DTYPES)
        vc_raw = _check_cuda_tensor(op, "v_cache", v_cache, dev, _SUPPORTED_CACHE_DTYPES)
        if kc_raw.dtype != vc_raw.dtype:
            raise ValueError(f"{op}: k_cache.dtype ({kc_raw.dtype}) must equal v_cache.dtype ({vc_raw.dtype})")
        if kc_raw.shape != vc_raw.shape:
            raise ValueError(
                f"{op}: k_cache shape {tuple(kc_raw.shape)} must match v_cache shape {tuple(vc_raw.shape)}"
            )
        _check_nonneg_last_contig(op, "k_cache", kc_raw)
        _check_nonneg_last_contig(op, "v_cache", vc_raw)
        ref = kc_raw

    exp_ndim = 4 + int(grouped) + int(is_unified)
    if ref.ndim != exp_ndim:
        raise ValueError(f"{op}: cache must be {exp_ndim}D, got ndim={ref.ndim}")

    shape = ref.shape
    off = 0
    if grouped:
        if shape[0] != num_layers:
            raise ValueError(f"{op}: grouped cache layer dim must be {num_layers}, got {tuple(shape)}")
        off = 1
    num_blocks = shape[off]
    if is_unified:
        if shape[off + 1] != 2:
            raise ValueError(f"{op}: unified kv_cache K/V dim must be 2, got {tuple(shape)}")
        cache_page_size, c_h, c_d = shape[off + 2], shape[off + 3], shape[off + 4]
    else:
        cache_page_size, c_h, c_d = shape[off + 1], shape[off + 2], shape[off + 3]
    if c_h != num_kv_heads or c_d != head_dim:
        raise ValueError(
            f"{op}: cache trailing (H_kv, D) must be ({num_kv_heads}, {head_dim}), got {tuple(shape)}"
        )

    is_fp8_e4m3 = ref.dtype == torch.float8_e4m3fn
    kc_in = kc_raw.view(torch.uint8) if is_fp8_e4m3 else kc_raw
    vc_in = kc_in if is_unified else (vc_raw.view(torch.uint8) if is_fp8_e4m3 else vc_raw)
    return kc_in, vc_in, int(is_unified), ref.dtype, num_blocks, cache_page_size


def _parse_cache_scales(
    op: str,
    cache_dtype: torch.dtype,
    k_scale: Optional[Union[torch.Tensor, float]],
    v_scale: Optional[Union[torch.Tensor, float]],
    dev: torch.device,
    grouped: bool,
    num_layers: int,
    dummy: torch.Tensor,
) -> tuple[object, ...]:
    if cache_dtype == torch.bfloat16:
        if k_scale is not None or v_scale is not None:
            raise ValueError(
                f"{op}: k_cache_scale and v_cache_scale are only valid for FP8 KV caches, got {cache_dtype}"
            )
        return ()

    args: list[object] = []
    for name, scale in (("k_cache_scale", k_scale), ("v_cache_scale", v_scale)):
        if scale is None:
            args.extend((dummy, 0, 1.0))
        elif isinstance(scale, torch.Tensor):
            if scale.device != dev or scale.dtype != torch.float32 or not scale.is_contiguous():
                raise ValueError(
                    f"{op}: {name} tensor must be contiguous CUDA float32 on {dev}, "
                    f"got device={scale.device}, dtype={scale.dtype}, contiguous={scale.is_contiguous()}"
                )
            valid = scale.ndim == 0 or (
                scale.ndim == 1 and (scale.size(0) == 1 or (grouped and scale.size(0) == num_layers))
            )
            if not valid:
                expected = f"(), (1,), or ({num_layers},)" if grouped else "() or (1,)"
                raise ValueError(f"{op}: {name} must have shape {expected}, got {tuple(scale.shape)}")
            args.extend((scale, 2, 1.0))
        else:
            val = _check_finite_float(op, name, scale, _MIN_POS_F32, _MAX_F32)
            args.extend((dummy, 0, 1.0) if val == 1.0 else (dummy, 1, val))
    return tuple(args)


def paged_kv_cache_insert(
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    *,
    kv: Optional[torch.Tensor] = None,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    block_stride: Optional[int] = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    rms_norm_eps: float = 1e-6,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    is_neox: bool = True,
    v_scale: Optional[float] = None,
    k_cache_scale: Optional[Union[torch.Tensor, float]] = None,
    v_cache_scale: Optional[Union[torch.Tensor, float]] = None,
) -> None:
    """Insert GQA BF16 K/V into a BF16 or FP8 E4M3 paged KV cache in-place, with optional fused K-RMSNorm + RoPE + v_scale.

    Supports single-layer (`[T, H_kv, D]` or `[T, 2, H_kv, D]`) and multi-layer grouped
    (`[L, T, H_kv, D]` or token-major `[T, L, 2, H_kv, D]`) zero-copy strided inputs,
    unified `kv_cache` or separated `(k_cache, v_cache)` in `bfloat16`, `float8_e4m3fn`,
    or `uint8` (FP8 E4M3 view), optional per-tensor / per-layer FP8 quantization divisor
    scales (`k_cache_scale`, `v_cache_scale`), `int32`/`int64` `slot_mapping`
    (`slot < 0` skips; `slot == 0` padding sink), and full CUDA Graph compatibility.
    """
    op = "paged_kv_cache_insert"

    # 1. Validate inputs and cache directly without creating temporary PyTorch views.
    k_in, v_in, is_merged_in, dev, grouped, num_layers, num_tokens, num_kv_heads, head_dim = (
        _validate_inputs(op, k, v, kv)
    )
    if num_layers > _INT32_MAX or num_tokens > _INT32_MAX:
        raise ValueError(f"{op}: (L={num_layers}, T={num_tokens}) exceeds int32 limit")
    if num_kv_heads < 1 or num_kv_heads > _INT32_MAX:
        raise ValueError(f"{op}: H_kv must be in [1, {_INT32_MAX}], got {num_kv_heads}")
    if head_dim <= 0 or (head_dim & 7) != 0 or head_dim > _INT32_MAX:
        raise ValueError(f"{op}: head_dim D must be > 0 and divisible by 8, got {head_dim}")

    kc_in, vc_in, is_unified_cache, cache_dtype, num_blocks, cache_page_size = _validate_cache(
        op, kv_cache, k_cache, v_cache, dev, grouped, num_layers, num_kv_heads, head_dim
    )
    is_fp8_cache = cache_dtype != torch.bfloat16

    if num_blocks < 1 or cache_page_size < 1 or cache_page_size > _INT32_MAX:
        raise ValueError(
            f"{op}: cache requires num_blocks >= 1 and 1 <= page_size <= {_INT32_MAX}, "
            f"got num_blocks={num_blocks}, page_size={cache_page_size}"
        )
    if page_size is not None:
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size != cache_page_size:
            raise ValueError(
                f"{op}: page_size ({page_size!r}) must be an int matching cache page dim ({cache_page_size})"
            )
    if block_stride is not None:
        if isinstance(block_stride, bool) or not isinstance(block_stride, int) or block_stride < 0:
            raise ValueError(f"{op}: block_stride must be a non-negative int, got {block_stride!r}")
        blk_stride_override = block_stride
    else:
        blk_stride_override = -1

    # 2. Validate slot_mapping & FP8 cache scales.
    slot_t = _check_cuda_tensor(op, "slot_mapping", slot_mapping, dev, (torch.int32, torch.int64))
    expected_slot_shapes = ((num_tokens,), (num_layers, num_tokens)) if grouped else ((num_tokens,),)
    if slot_t.shape not in expected_slot_shapes:
        raise ValueError(
            f"{op}: slot_mapping must have shape in {expected_slot_shapes}, got {tuple(slot_t.shape)}"
        )
    if min(slot_t.stride()) < 0:
        raise ValueError(f"{op}: slot_mapping strides must be non-negative, got {slot_t.stride()}")

    if (positions is None) != (cos_sin_cache is None):
        raise ValueError(f"{op}: positions and cos_sin_cache must both be provided or both be None")
    if not isinstance(is_neox, bool):
        raise ValueError(f"{op}: is_neox must be a bool, got {type(is_neox).__name__}")

    scale_args = _parse_cache_scales(
        op, cache_dtype, k_cache_scale, v_cache_scale, dev, grouped, num_layers, k_in
    )
    base_args = (k_in, v_in, kc_in, vc_in, slot_t, blk_stride_override, is_merged_in, is_unified_cache)

    has_k_norm = k_norm_weight is not None
    has_rope = positions is not None
    has_v_scale = v_scale is not None

    if not (has_k_norm or has_rope or has_v_scale):
        fn = _get_fn(_COPY_FP8_KEY if is_fp8_cache else _COPY_KEY, dev.index)
        if num_tokens == 0 or num_layers == 0:
            return
        fn(*base_args, *scale_args)
        return

    # 3. Validate fused parameters strictly before dispatch.
    if has_k_norm:
        w_arg = _check_cuda_tensor(op, "k_norm_weight", k_norm_weight, dev, (torch.bfloat16,))
        expected_w_shape = (num_layers, head_dim) if grouped else (head_dim,)
        if not w_arg.is_contiguous() or w_arg.shape != expected_w_shape:
            raise ValueError(
                f"{op}: k_norm_weight must be contiguous with shape {expected_w_shape}, got {tuple(w_arg.shape)}"
            )
        eps_val = _check_finite_float(op, "rms_norm_eps", rms_norm_eps, 0.0, _MAX_F32)
    else:
        w_arg, eps_val = k_in, 0.0

    if has_rope:
        pos_arg = _check_cuda_tensor(op, "positions", positions, dev, (torch.int32, torch.int64))
        if pos_arg.shape != (num_tokens,) or pos_arg.stride(0) < 0:
            raise ValueError(f"{op}: positions must be 1D [{num_tokens}] with non-negative stride")
        cache_arg = _check_cuda_tensor(
            op, "cos_sin_cache", cos_sin_cache, dev, (torch.bfloat16, torch.float32)
        )
        if cache_arg.ndim != 2:
            raise ValueError(f"{op}: cos_sin_cache must be 2D [max_pos, rotary_dim], got ndim={cache_arg.ndim}")
        _check_nonneg_last_contig(op, "cos_sin_cache", cache_arg)
        rotary_dim = cache_arg.size(1)
        if rotary_dim <= 0 or (rotary_dim & 1) != 0 or rotary_dim > head_dim:
            raise ValueError(
                f"{op}: cos_sin_cache.size(1) ({rotary_dim}) must be positive even <= head_dim ({head_dim})"
            )
        if num_tokens > 0 and num_layers > 0 and cache_arg.size(0) < 1:
            raise ValueError(f"{op}: cos_sin_cache.size(0) must be >= 1 when T > 0")
    else:
        pos_arg, cache_arg = slot_t, k_in

    v_scale_val = _check_finite_float(op, "v_scale", v_scale) if has_v_scale else 1.0

    fn = _get_fn(_FUSED_FP8_KEY if is_fp8_cache else _FUSED_KEY, dev.index)
    if num_tokens == 0 or num_layers == 0:
        return
    fn(
        *base_args,
        w_arg,
        int(has_k_norm),
        eps_val,
        pos_arg,
        cache_arg,
        int(has_rope),
        int(is_neox),
        int(has_v_scale),
        v_scale_val,
        *scale_args,
    )
