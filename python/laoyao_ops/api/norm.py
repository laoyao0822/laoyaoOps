"""Public normalization operator APIs (`rmsnorm`, `fused_add_rmsnorm`, `layernorm_fp32`,
`fused_rmsnorm_gated`, `fused_q_kv_rmsnorm`, `fused_mtp_input`).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation and zero silent fallback.
Supports arbitrary dynamic hidden sizes and token counts (hot-path static
specializations are selected transparently internally).
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor

_INT32_MAX = (1 << 31) - 1
_MAX_F32 = 3.4028234e38
_STATIC_FAST_HIDDEN_SIZES: tuple[int, ...] = (64, 128, 512, 1024, 1536, 3584, 7168)
_STATIC_BF16_KEYS: dict[int, StaticKey] = {
    h: canonicalize_key(dtype="bf16", hidden_size=h) for h in _STATIC_FAST_HIDDEN_SIZES
}
_DYNAMIC_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16", hidden_size="dynamic")
_STATIC_3D_FAST_HIDDEN_SIZES: tuple[int, ...] = (64, 128)
_STATIC_3D_BF16_KEYS: dict[int, StaticKey] = {
    h: canonicalize_key(dtype="bf16", hidden_size=h) for h in _STATIC_3D_FAST_HIDDEN_SIZES
}
_FUSED_Q_KV_BF16_KEY: StaticKey = canonicalize_key(dtype="bf16")
_FUSED_MTP_INPUT_KEYS: dict[torch.dtype, StaticKey] = {
    torch.int32: canonicalize_key(dtype="bf16", pos_dtype="int32"),
    torch.int64: canonicalize_key(dtype="bf16", pos_dtype="int64"),
}

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}
_LAYERNORM_KEYS: dict[tuple[torch.dtype, torch.dtype, int | str], StaticKey] = {
    (in_dt, out_dt, h): canonicalize_key(
        in_dtype=_DTYPE_NAMES[in_dt],
        out_dtype=_DTYPE_NAMES[out_dt],
        hidden_size=h,
    )
    for in_dt in (torch.bfloat16, torch.float32)
    for out_dt in (torch.bfloat16, torch.float32)
    for h in (128, "dynamic")
}
_RMSNORM_GATED_KEYS: dict[tuple[torch.dtype, str, int | str], StaticKey] = {
    (w_dt, act, h): canonicalize_key(
        dtype="bf16",
        weight_dtype=_DTYPE_NAMES[w_dt],
        activation=act,
        hidden_size=h,
    )
    for w_dt in (torch.bfloat16, torch.float32)
    for act in ("sigmoid", "silu")
    for h in (128, "dynamic")
}

_FN_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(op_name: str, key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (op_name, key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def _select_norm_key(hidden_size: int, aligned_32b: bool) -> StaticKey:
    if aligned_32b:
        k = _STATIC_BF16_KEYS.get(hidden_size)
        if k is not None:
            return k
    return _DYNAMIC_BF16_KEY


def _select_3d_norm_key(hidden_size: int, aligned_32b: bool) -> StaticKey:
    if aligned_32b:
        k = _STATIC_3D_BF16_KEYS.get(hidden_size)
        if k is not None:
            return k
    return _DYNAMIC_BF16_KEY


def _validate_eps(op_name: str, eps: float) -> float:
    if type(eps) is float and 0.0 <= eps <= _MAX_F32:
        return eps
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"{op_name} requires a real float eps, got {type(eps).__name__}")
    val = float(eps)
    if not (0.0 <= val <= _MAX_F32):
        raise ValueError(f"{op_name} requires finite FP32 eps in [0, {_MAX_F32}], got {eps}")
    return val


def _validate_3d_rmsnorm_tensors(
    op_label: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    out_buf: torch.Tensor,
) -> tuple[int, bool]:
    """Validate 3D `[D0, D1, H]` strided x/out layout and alignment."""
    d0, d1, h = x.shape
    num_rows = d0 * d1
    if num_rows > _INT32_MAX:
        raise ValueError(f"{op_label} supports at most {_INT32_MAX} rows, got {num_rows}")
    xs0, xs1, xs2 = x.stride()
    os0, os1, os2 = out_buf.stride()
    if xs2 != 1 or xs0 < 0 or xs1 < 0:
        raise ValueError(f"{op_label} requires unit inner stride and non-negative strides for 3D x")
    if os2 != 1 or os0 < 0 or os1 < 0:
        raise ValueError(f"{op_label} requires unit inner stride and non-negative strides for 3D out")
    if d0 > 1 and d1 > 1:
        outer_major_ok = os1 >= h and os0 >= (d1 - 1) * os1 + h
        inner_major_ok = os0 >= h and os1 >= (d0 - 1) * os0 + h
        if not (outer_major_ok or inner_major_ok):
            raise ValueError(f"{op_label} out rows must not overlap, got stride={(os0, os1, os2)}")
    elif d0 > 1 and os0 < h:
        raise ValueError(f"{op_label} out rows must not overlap, got stride={(os0, os1, os2)}")
    elif d1 > 1 and os1 < h:
        raise ValueError(f"{op_label} out rows must not overlap, got stride={(os0, os1, os2)}")

    if num_rows == 0:
        return 0, True

    ptr_or = x.data_ptr() | weight.data_ptr() | out_buf.data_ptr()
    if (ptr_or & 15) != 0:
        raise ValueError("rmsnorm requires at least 16-byte aligned x, weight, and out tensors")
    if d0 > 1 and ((xs0 | os0) & 7) != 0:
        raise ValueError(f"{op_label} requires stride(0) divisible by 8, got x={xs0}, out={os0}")
    if d1 > 1 and ((xs1 | os1) & 7) != 0:
        raise ValueError(f"{op_label} requires stride(1) divisible by 8, got x={xs1}, out={os1}")
    aligned_32b = (
        (ptr_or & 31) == 0
        and (d0 <= 1 or ((xs0 | os0) & 15) == 0)
        and (d1 <= 1 or ((xs1 | os1) & 15) == 0)
    )
    return num_rows, aligned_32b


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RMSNorm over the last dimension of a BF16 CUDA tensor (`H > 0, H % 8 == 0`).

    Supports:
      - Standard 1D weight `[H]` with contiguous `[..., H]`, row-strided 2D `[T, H]`
        (`stride(1) == 1, stride(0) >= 0, stride(0) % 8 == 0`, 16B aligned), or
        strided 3D `[D0, D1, H]` (`stride(2) == 1`, non-negative `stride(0)/stride(1)`
        divisible by 8, 16B aligned; e.g. `qkv.split(...).view(T, H_q, D)`).
      - Grouped 2D weight `[L, H]` (contiguous) with 3D `[L, T, H]` input/output
        (contiguous or `stride(2) == 1`, non-negative `stride(0)/stride(1)` divisible by 8),
        normalizing each layer slice `l` with `weight[l, :]` in a single AOT launch.

    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("rmsnorm", eps)
    if not x.is_cuda:
        raise ValueError("rmsnorm requires CUDA tensors")
    dev = x.device
    if weight.device != dev:
        raise ValueError(f"x and weight must be on the same device, got {dev} vs {weight.device}")
    x_nd = x.ndim
    if x_nd < 2:
        raise ValueError(f"rmsnorm requires at least 2D input [..., H], got shape {tuple(x.shape)}")
    h = x.shape[-1]
    if h == 0 or (h & 7) != 0 or h > _INT32_MAX:
        raise ValueError(f"rmsnorm requires 0 < H <= {_INT32_MAX} and H divisible by 8, got H={h}")
    if x.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise ValueError(f"rmsnorm only supports torch.bfloat16, got x={x.dtype}, weight={weight.dtype}")
    if not weight.is_contiguous():
        raise ValueError("rmsnorm requires a contiguous weight tensor")

    if weight.ndim == 2:
        if x_nd != 3:
            raise ValueError(f"grouped rmsnorm with 2D weight requires 3D input [L, T, H], got ndim={x_nd}")
        if weight.shape[0] != x.shape[0] or weight.shape[1] != h:
            raise ValueError(f"2D weight must have shape ({x.shape[0]}, {h}), got {tuple(weight.shape)}")
        if out is None:
            out_buf = torch.empty(x.shape, dtype=torch.bfloat16, device=dev)
        else:
            if out.shape != x.shape or out.dtype is not torch.bfloat16 or out.device != dev:
                raise ValueError("out must match x in shape, dtype, and device")
            out_buf = out

        num_rows, aligned_32b = _validate_3d_rmsnorm_tensors("rmsnorm grouped", x, weight, out_buf)
        aot_fn = _get_fn("rmsnorm_grouped", _select_3d_norm_key(h, aligned_32b), dev.index)
        if num_rows == 0:
            return out_buf
        aot_fn(x, weight, out_buf, eps)
        return out_buf

    if weight.ndim != 1 or weight.shape[0] != h:
        raise ValueError(f"weight must have shape ({h},) or (L, {h}), got {tuple(weight.shape)}")

    if out is None:
        out_buf = torch.empty(x.shape, dtype=torch.bfloat16, device=dev)
    else:
        if out.shape != x.shape or out.dtype is not torch.bfloat16 or out.device != dev:
            raise ValueError("out must match x in shape, dtype, and device")
        out_buf = out

    if x_nd == 2:
        xs0, xs1 = x.stride()
        os0, os1 = out_buf.stride()
        if xs1 != 1 or xs0 < 0 or os1 != 1 or os0 < 0:
            raise ValueError(f"rmsnorm requires row-major 2D x and out, got x={(xs0, xs1)}, out={(os0, os1)}")
        num_rows = x.shape[0]
        if num_rows > 1 and os0 < h:
            raise ValueError(f"rmsnorm out rows must not overlap (out.stride(0)={os0} < H={h})")
        x_2d = x
        out_2d = out_buf
    elif x_nd == 3 and not (x.is_contiguous() and out_buf.is_contiguous()):
        num_rows, aligned_32b = _validate_3d_rmsnorm_tensors("rmsnorm 3D", x, weight, out_buf)
        aot_fn = _get_fn("rmsnorm_3d", _select_3d_norm_key(h, aligned_32b), dev.index)
        if num_rows == 0:
            return out_buf
        aot_fn(x, weight, out_buf, eps)
        return out_buf
    else:
        if not x.is_contiguous() or not out_buf.is_contiguous():
            raise ValueError("rmsnorm requires contiguous x and out for ndim > 3 with 1D weight")
        x_2d = x.view(-1, h)
        out_2d = out_buf.view(-1, h)
        num_rows = x_2d.shape[0]
        xs0 = os0 = h

    if num_rows > _INT32_MAX:
        raise ValueError(f"rmsnorm supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        ptr_or = x_2d.data_ptr() | weight.data_ptr() | out_2d.data_ptr()
        if (ptr_or & 15) != 0:
            raise ValueError("rmsnorm requires at least 16-byte aligned x, weight, and out tensors")
        if num_rows > 1 and ((xs0 | os0) & 7) != 0:
            raise ValueError(f"rmsnorm requires row strides divisible by 8, got x={xs0}, out={os0}")
        aligned_32b = (ptr_or & 31) == 0 and (num_rows <= 1 or ((xs0 | os0) & 15) == 0)
    else:
        aligned_32b = True

    aot_fn = _get_fn("rmsnorm", _select_norm_key(h, aligned_32b), dev.index)
    if num_rows == 0:
        return out_buf

    aot_fn(x_2d, weight, out_2d, eps)
    return out_buf


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place residual addition `residual += x` fused with RMSNorm, returning `(normed, residual)`.

    Supports any dynamic `H > 0, H % 8 == 0` and any `T >= 0`.
    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("fused_add_rmsnorm", eps)
    if not x.is_cuda:
        raise ValueError("fused_add_rmsnorm requires CUDA tensors")
    dev = x.device
    if residual.device != dev or weight.device != dev:
        raise ValueError("x, residual, and weight must be on the same CUDA device")
    x_nd = x.ndim
    if x_nd < 2 or residual.shape != x.shape:
        raise ValueError("fused_add_rmsnorm requires matching >=2D x and residual")
    h = x.shape[-1]
    if h == 0 or (h & 7) != 0 or h > _INT32_MAX:
        raise ValueError(f"fused_add_rmsnorm requires 0 < H <= {_INT32_MAX} and H divisible by 8, got H={h}")
    if weight.ndim != 1 or weight.shape[0] != h:
        raise ValueError(f"weight must have shape ({h},), got {tuple(weight.shape)}")
    if x.dtype is not torch.bfloat16 or residual.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise ValueError("fused_add_rmsnorm only supports torch.bfloat16")
    if not (x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()):
        raise ValueError("fused_add_rmsnorm requires contiguous x, residual, and weight tensors")

    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype is not torch.bfloat16 or out.device != dev or not out.is_contiguous():
            raise ValueError("out must be contiguous BF16 matching x in shape and device")

    if x_nd == 2:
        x_2d, res_2d, out_2d = x, residual, out
    else:
        x_2d, res_2d, out_2d = x.view(-1, h), residual.view(-1, h), out.view(-1, h)
    num_rows = x_2d.shape[0]
    if num_rows > _INT32_MAX:
        raise ValueError(f"fused_add_rmsnorm supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        ptr_or = x_2d.data_ptr() | res_2d.data_ptr() | weight.data_ptr() | out_2d.data_ptr()
        if (ptr_or & 15) != 0:
            raise ValueError("fused_add_rmsnorm requires at least 16-byte aligned tensors")
        aligned_32b = (ptr_or & 31) == 0
    else:
        aligned_32b = True

    aot_fn = _get_fn("fused_add_rmsnorm", _select_norm_key(h, aligned_32b), dev.index)
    if num_rows == 0:
        return out, residual

    aot_fn(x_2d, res_2d, weight, out_2d, eps)
    return out, residual


def layernorm_fp32(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """FP32-computed LayerNorm over the last dim of `[..., D]` (`D > 0, D % 4 == 0`).

    Supports BF16/FP32 inputs and BF16/FP32 outputs with optional FP32 `weight` and `bias`
    (matching Kimi K3.1 Pro DSA Indexer `KimiK3DSAIndexerKNorm` as well as general LayerNorm).
    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("layernorm_fp32", eps)
    if not x.is_cuda:
        raise ValueError("layernorm_fp32 requires a CUDA input tensor")
    x_dt = x.dtype
    if x_dt is not torch.bfloat16 and x_dt is not torch.float32:
        raise ValueError(f"layernorm_fp32 only supports torch.bfloat16 or torch.float32 input, got {x_dt}")
    x_nd = x.ndim
    if x_nd < 2 or not x.is_contiguous():
        raise ValueError("layernorm_fp32 requires contiguous >=2D input [..., D]")

    d = x.shape[-1]
    if d == 0 or (d & 3) != 0 or d > _INT32_MAX:
        raise ValueError(f"layernorm_fp32 requires 0 < D <= {_INT32_MAX} and D divisible by 4, got D={d}")

    dev = x.device
    if out is None:
        target_dtype = x_dt if out_dtype is None else out_dtype
        if target_dtype is not torch.bfloat16 and target_dtype is not torch.float32:
            raise ValueError(f"layernorm_fp32 out_dtype must be torch.bfloat16 or torch.float32, got {target_dtype}")
        out_buf = torch.empty(x.shape, dtype=target_dtype, device=dev)
    else:
        if out.device != dev or out.shape != x.shape or not out.is_contiguous():
            raise ValueError(f"layernorm_fp32 out must be contiguous with shape {tuple(x.shape)} on {dev}")
        if out.dtype is not torch.bfloat16 and out.dtype is not torch.float32:
            raise ValueError(f"layernorm_fp32 out dtype must be torch.bfloat16 or torch.float32, got {out.dtype}")
        if out_dtype is not None and out.dtype is not out_dtype:
            raise ValueError(f"layernorm_fp32 out.dtype={out.dtype} does not match requested out_dtype={out_dtype}")
        out_buf = out

    has_weight = 1 if weight is not None else 0
    has_bias = 1 if bias is not None else 0

    if weight is not None:
        if (
            weight.device != dev
            or weight.dtype is not torch.float32
            or weight.ndim != 1
            or weight.shape[0] != d
            or not weight.is_contiguous()
        ):
            raise ValueError(f"layernorm_fp32 weight must be contiguous CUDA float32 ({d},) on {dev}")
        w_arg = weight
    else:
        w_arg = get_dummy_tensor(dev, torch.float32, (4,))

    if bias is not None:
        if (
            bias.device != dev
            or bias.dtype is not torch.float32
            or bias.ndim != 1
            or bias.shape[0] != d
            or not bias.is_contiguous()
        ):
            raise ValueError(f"layernorm_fp32 bias must be contiguous CUDA float32 ({d},) on {dev}")
        b_arg = bias
    else:
        b_arg = get_dummy_tensor(dev, torch.float32, (4,))

    x_2d = x if x_nd == 2 else x.view(-1, d)
    out_2d = out_buf if x_nd == 2 else out_buf.view(-1, d)
    num_rows = x_2d.shape[0]
    if num_rows > _INT32_MAX:
        raise ValueError(f"layernorm_fp32 supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        ptr_or = x_2d.data_ptr() | out_2d.data_ptr()
        if has_weight:
            ptr_or |= w_arg.data_ptr()
        if has_bias:
            ptr_or |= b_arg.data_ptr()
        if (ptr_or & 15) != 0:
            raise ValueError("layernorm_fp32 requires 16-byte aligned x, out, weight, and bias tensors")

    h_key: int | str = 128 if d == 128 else "dynamic"
    aot_fn = _get_fn("layernorm_fp32", _LAYERNORM_KEYS[(x_dt, out_buf.dtype, h_key)], dev.index)
    if num_rows == 0:
        return out_buf

    aot_fn(x_2d, w_arg, b_arg, out_2d, eps, has_weight, has_bias)
    return out_buf


def fused_rmsnorm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    activation: str = "sigmoid",
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused gated RMSNorm: `bf16((x / rms(x)) * weight * act(gate))` (`norm_before_gate=True`).

    Matches Kimi K3.1 Pro KDA `FusedRMSNormGated` (`activation="sigmoid"`, `D=128`) as well as
    general `silu`/`swish` gated RMSNorm for any `D > 0, D % 8 == 0` and any `T >= 0`.
    Natively supports strided 3D `[T, H, D]` `gate` slices (zero copy) and row-strided 2D tensors.
    Always executes precompiled CuTe DSL AOT `.so` kernels (fail-fast, zero silent fallback).
    """
    eps = _validate_eps("fused_rmsnorm_gated", eps)
    if activation == "sigmoid":
        act_key = "sigmoid"
    elif activation == "silu" or activation == "swish":
        act_key = "silu"
    else:
        raise ValueError(
            f"fused_rmsnorm_gated activation must be 'sigmoid', 'silu', or 'swish', got {activation!r}"
        )

    if not x.is_cuda:
        raise ValueError("fused_rmsnorm_gated requires CUDA tensors")
    dev = x.device
    if gate.device != dev or weight.device != dev:
        raise ValueError("x, gate, and weight must be on the same CUDA device")
    if x.dtype is not torch.bfloat16 or gate.dtype is not torch.bfloat16:
        raise ValueError(f"fused_rmsnorm_gated requires BF16 x and gate, got x={x.dtype}, gate={gate.dtype}")
    if weight.dtype is not torch.bfloat16 and weight.dtype is not torch.float32:
        raise ValueError(f"fused_rmsnorm_gated weight must be BF16 or FP32, got {weight.dtype}")
    x_nd = x.ndim
    if x_nd < 2 or gate.shape != x.shape:
        raise ValueError("fused_rmsnorm_gated requires matching >=2D x and gate")

    d = x.shape[-1]
    if d == 0 or (d & 7) != 0 or d > _INT32_MAX:
        raise ValueError(f"fused_rmsnorm_gated requires 0 < D <= {_INT32_MAX} and D divisible by 8, got D={d}")
    if weight.ndim != 1 or weight.shape[0] != d or not weight.is_contiguous():
        raise ValueError(f"fused_rmsnorm_gated weight must be contiguous 1D ({d},)")

    if out is None:
        out_buf = torch.empty(x.shape, dtype=torch.bfloat16, device=dev)
    else:
        if out.device != dev or out.dtype is not torch.bfloat16 or out.shape != x.shape:
            raise ValueError(f"fused_rmsnorm_gated out must be BF16 CUDA tensor of shape {tuple(x.shape)} on {dev}")
        out_buf = out

    if x_nd == 2:
        xs0, xs1 = x.stride()
        gs0, gs1 = gate.stride()
        os0, os1 = out_buf.stride()
        if xs1 != 1 or xs0 < 0 or gs1 != 1 or gs0 < 0 or os1 != 1 or os0 < 0:
            raise ValueError("fused_rmsnorm_gated requires row-major 2D x, gate, and out")
        x_2d = x
        out_2d = out_buf
        gate_3d = gate.unsqueeze(1)
        num_rows = x.shape[0]
        if num_rows > 1 and os0 < d:
            raise ValueError(f"fused_rmsnorm_gated out rows must not overlap (out.stride(0)={os0} < D={d})")
        g_s0, g_s1, g_d0, g_d1 = gs0, 0, num_rows, 1
    elif x_nd == 3:
        if not x.is_contiguous() or not out_buf.is_contiguous():
            raise ValueError("fused_rmsnorm_gated requires contiguous 3D x and out")
        gs0, gs1, gs2 = gate.stride()
        if gs2 != 1 or gs0 < 0 or gs1 < 0:
            raise ValueError("fused_rmsnorm_gated requires unit inner stride and non-negative strides for 3D gate")
        t_tok, h_dim, _ = x.shape
        num_rows = t_tok * h_dim
        x_2d = x.view(num_rows, d)
        out_2d = out_buf.view(num_rows, d)
        gate_3d = gate
        xs0 = os0 = d
        g_s0, g_s1, g_d0, g_d1 = gs0, gs1, t_tok, h_dim
    else:
        if not (x.is_contiguous() and gate.is_contiguous() and out_buf.is_contiguous()):
            raise ValueError(f"fused_rmsnorm_gated requires contiguous tensors for ndim > 3 (got ndim={x_nd})")
        num_rows = x.numel() // d
        x_2d = x.view(num_rows, d)
        out_2d = out_buf.view(num_rows, d)
        gate_3d = gate.view(num_rows, 1, d)
        xs0 = os0 = g_s0 = d
        g_s1, g_d0, g_d1 = 0, num_rows, 1

    if num_rows > _INT32_MAX:
        raise ValueError(f"fused_rmsnorm_gated supports at most {_INT32_MAX} rows, got {num_rows}")

    if num_rows > 0:
        if ((x_2d.data_ptr() | gate_3d.data_ptr() | weight.data_ptr() | out_2d.data_ptr()) & 15) != 0:
            raise ValueError("fused_rmsnorm_gated requires 16-byte aligned x, gate, weight, and out tensors")
        if num_rows > 1 and ((xs0 | os0) & 7) != 0:
            raise ValueError(f"fused_rmsnorm_gated requires row strides divisible by 8, got x={xs0}, out={os0}")
        if g_d0 > 1 and (g_s0 & 7) != 0:
            raise ValueError(f"fused_rmsnorm_gated requires gate.stride(0) divisible by 8, got {g_s0}")
        if g_d1 > 1 and (g_s1 & 7) != 0:
            raise ValueError(f"fused_rmsnorm_gated requires gate.stride(1) divisible by 8, got {g_s1}")

    h_key: int | str = 128 if d == 128 else "dynamic"
    aot_fn = _get_fn("fused_rmsnorm_gated", _RMSNORM_GATED_KEYS[(weight.dtype, act_key, h_key)], dev.index)
    if num_rows == 0:
        return out_buf

    aot_fn(x_2d, gate_3d, weight, out_2d, eps)
    return out_buf


def fused_q_kv_rmsnorm(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float = 1e-5,
    out_q: Optional[torch.Tensor] = None,
    out_kv: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q+KV RMSNorm over row-strided 2D BF16 `q [T, Hq]` and `kv [T, Hkv]` in one launch.

    Matches Kimi K3.1 Pro MLA `FusedQKVRMSNormKernel` FP32 numerics (`bf16(x * rrms * w)`)
    with `grid=(T, 2)`, PDL weight preloading, vectorized 256b/128b loads, and support for
    in-place or out-of-place strided views (e.g. `qkv_lora.split(...)`).
    """
    eps = _validate_eps("fused_q_kv_rmsnorm", eps)
    if not q.is_cuda:
        raise ValueError("fused_q_kv_rmsnorm requires CUDA tensors")
    dev = q.device
    if kv.device != dev or q_weight.device != dev or kv_weight.device != dev:
        raise ValueError("q, kv, q_weight, and kv_weight must be on the same CUDA device")
    if (
        q.dtype is not torch.bfloat16
        or kv.dtype is not torch.bfloat16
        or q_weight.dtype is not torch.bfloat16
        or kv_weight.dtype is not torch.bfloat16
    ):
        raise ValueError("fused_q_kv_rmsnorm only supports torch.bfloat16")
    if q.ndim != 2 or kv.ndim != 2:
        raise ValueError("fused_q_kv_rmsnorm requires 2D q and kv")
    t, hq = q.shape
    t_kv, hkv = kv.shape
    if t != t_kv or t > _INT32_MAX:
        raise ValueError(f"invalid token dims: q={tuple(q.shape)}, kv={tuple(kv.shape)}")
    if hq == 0 or (hq & 7) != 0 or hq > _INT32_MAX or hkv == 0 or (hkv & 7) != 0 or hkv > _INT32_MAX:
        raise ValueError(f"fused_q_kv_rmsnorm requires positive Hq/Hkv divisible by 8, got Hq={hq}, Hkv={hkv}")
    qs0, qs1 = q.stride()
    kvs0, kvs1 = kv.stride()
    if qs1 != 1 or qs0 < 0 or kvs1 != 1 or kvs0 < 0:
        raise ValueError("fused_q_kv_rmsnorm requires row-major 2D q and kv")
    if q_weight.ndim != 1 or q_weight.shape[0] != hq or not q_weight.is_contiguous():
        raise ValueError(f"q_weight must be contiguous 1D ({hq},)")
    if kv_weight.ndim != 1 or kv_weight.shape[0] != hkv or not kv_weight.is_contiguous():
        raise ValueError(f"kv_weight must be contiguous 1D ({hkv},)")

    if out_q is None:
        out_q_buf = torch.empty((t, hq), dtype=torch.bfloat16, device=dev)
        oqs0 = hq
    else:
        if out_q.ndim != 2 or out_q.shape[0] != t or out_q.shape[1] != hq or out_q.dtype is not torch.bfloat16 or out_q.device != dev:
            raise ValueError("out_q must match q in shape, dtype, and device")
        oqs0, oqs1 = out_q.stride()
        if oqs1 != 1 or oqs0 < 0 or (t > 1 and oqs0 < hq):
            raise ValueError(f"fused_q_kv_rmsnorm requires non-overlapping row-major 2D out_q, got {(oqs0, oqs1)}")
        out_q_buf = out_q

    if out_kv is None:
        out_kv_buf = torch.empty((t, hkv), dtype=torch.bfloat16, device=dev)
        okvs0 = hkv
    else:
        if out_kv.ndim != 2 or out_kv.shape[0] != t or out_kv.shape[1] != hkv or out_kv.dtype is not torch.bfloat16 or out_kv.device != dev:
            raise ValueError("out_kv must match kv in shape, dtype, and device")
        okvs0, okvs1 = out_kv.stride()
        if okvs1 != 1 or okvs0 < 0 or (t > 1 and okvs0 < hkv):
            raise ValueError(f"fused_q_kv_rmsnorm requires non-overlapping row-major 2D out_kv, got {(okvs0, okvs1)}")
        out_kv_buf = out_kv

    if t > 0:
        if (
            (
                q.data_ptr()
                | kv.data_ptr()
                | q_weight.data_ptr()
                | kv_weight.data_ptr()
                | out_q_buf.data_ptr()
                | out_kv_buf.data_ptr()
            )
            & 15
        ) != 0:
            raise ValueError("fused_q_kv_rmsnorm requires 16-byte aligned tensors")
        if t > 1 and ((qs0 | kvs0 | oqs0 | okvs0) & 7) != 0:
            raise ValueError("fused_q_kv_rmsnorm requires row strides divisible by 8")

    aot_fn = _get_fn("fused_q_kv_rmsnorm", _FUSED_Q_KV_BF16_KEY, dev.index)
    if t == 0:
        return out_q_buf, out_kv_buf

    aot_fn(q, kv, q_weight, kv_weight, out_q_buf, out_kv_buf, eps)
    return out_q_buf, out_kv_buf


def fused_mtp_input(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden_states: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Kimi-K3 MTP input preparation: mask pos==0 embeds + dual RMSNorm + concat `[T, 2*H]`.

    Executes in a single AOT kernel launch (`grid=(T, 2)`):
      - `out[t, :H]`   = 0 if `positions[t] == 0` else RMSNorm(`inputs_embeds[t]`, `enorm_weight`, `eps`)
      - `out[t, H:2H]` = RMSNorm(`previous_hidden_states[t]`, `hnorm_weight`, `eps`)
    Supports `positions` in `int32` or `int64`, row-strided 2D inputs/output, and any `H > 0, H % 8 == 0`.
    """
    eps = _validate_eps("fused_mtp_input", eps)
    if not inputs_embeds.is_cuda:
        raise ValueError("fused_mtp_input requires CUDA tensors")
    dev = inputs_embeds.device
    if (
        positions.device != dev
        or previous_hidden_states.device != dev
        or enorm_weight.device != dev
        or hnorm_weight.device != dev
    ):
        raise ValueError("all fused_mtp_input tensors must be on the same CUDA device")
    pos_key = _FUSED_MTP_INPUT_KEYS.get(positions.dtype)
    if pos_key is None:
        raise ValueError(f"fused_mtp_input positions must be int32 or int64, got {positions.dtype}")
    if (
        inputs_embeds.dtype is not torch.bfloat16
        or previous_hidden_states.dtype is not torch.bfloat16
        or enorm_weight.dtype is not torch.bfloat16
        or hnorm_weight.dtype is not torch.bfloat16
    ):
        raise ValueError("fused_mtp_input requires BF16 activations and weights")
    if positions.ndim != 1 or positions.stride(0) < 0:
        raise ValueError("positions must be 1D with non-negative stride")
    if inputs_embeds.ndim != 2 or previous_hidden_states.ndim != 2:
        raise ValueError("inputs_embeds and previous_hidden_states must be 2D [T, H]")
    t, h = inputs_embeds.shape
    if previous_hidden_states.shape[0] != t or previous_hidden_states.shape[1] != h or positions.shape[0] != t:
        raise ValueError(f"shape mismatch for T={t}, H={h}")
    if t > _INT32_MAX or h == 0 or (h & 7) != 0 or 2 * h > _INT32_MAX:
        raise ValueError(f"fused_mtp_input invalid dims T={t}, H={h}")
    es0, es1 = inputs_embeds.stride()
    ps0, ps1 = previous_hidden_states.stride()
    if es1 != 1 or es0 < 0 or ps1 != 1 or ps0 < 0:
        raise ValueError("fused_mtp_input requires row-major 2D inputs_embeds and previous_hidden_states")
    if enorm_weight.ndim != 1 or enorm_weight.shape[0] != h or not enorm_weight.is_contiguous():
        raise ValueError(f"enorm_weight must be contiguous 1D ({h},)")
    if hnorm_weight.ndim != 1 or hnorm_weight.shape[0] != h or not hnorm_weight.is_contiguous():
        raise ValueError(f"hnorm_weight must be contiguous 1D ({h},)")

    if out is None:
        out_buf = torch.empty((t, 2 * h), dtype=torch.bfloat16, device=dev)
        os0 = 2 * h
    else:
        if out.ndim != 2 or out.shape[0] != t or out.shape[1] != 2 * h or out.dtype is not torch.bfloat16 or out.device != dev:
            raise ValueError(f"out must be BF16 CUDA tensor of shape ({t}, {2 * h}) on {dev}")
        os0, os1 = out.stride()
        if os1 != 1 or os0 < 0 or (t > 1 and os0 < 2 * h):
            raise ValueError(f"fused_mtp_input requires non-overlapping row-major 2D out, got {(os0, os1)}")
        out_buf = out

    if t > 0:
        if (positions.data_ptr() % positions.element_size()) != 0:
            raise ValueError("fused_mtp_input positions tensor must be naturally aligned")
        if (
            (
                inputs_embeds.data_ptr()
                | previous_hidden_states.data_ptr()
                | enorm_weight.data_ptr()
                | hnorm_weight.data_ptr()
                | out_buf.data_ptr()
            )
            & 15
        ) != 0:
            raise ValueError("fused_mtp_input requires 16-byte aligned BF16 tensors")
        if t > 1 and ((es0 | ps0 | os0) & 7) != 0:
            raise ValueError("fused_mtp_input requires row strides divisible by 8")

    aot_fn = _get_fn("fused_mtp_input", pos_key, dev.index)
    if t == 0:
        return out_buf

    aot_fn(
        positions,
        inputs_embeds,
        previous_hidden_states,
        enorm_weight,
        hnorm_weight,
        out_buf,
        eps,
    )
    return out_buf
