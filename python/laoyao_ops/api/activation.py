"""Public activation operator APIs (SiTU-GLU, SwiGLU, and fused MXFP8 quantization variants).

All APIs dispatch deterministically to precompiled CuTe DSL AOT `.so` kernels
with strict Fail-Fast validation and zero silent fallback.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api._gelu import gelu
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape

_INT32_MAX = (1 << 31) - 1
_MIN_SAFE_BETA = 1e-37
_MAX_F32 = 3.4028234e38
_SITU_LB_KEY = canonicalize_key(dtype="bf16", has_linear_beta=True)
_SITU_NOLB_KEY = canonicalize_key(dtype="bf16", has_linear_beta=False)
_SILU_KEY = canonicalize_key(dtype="bf16")

_SITU_MXFP8_KEYS: dict[tuple[bool, bool], StaticKey] = {
    (lb, sw): canonicalize_key(dtype="bf16", has_linear_beta=lb, swizzled=sw)
    for lb in (True, False)
    for sw in (False, True)
}
_SITU_MXFP8_VALID_ROWS_KEYS: dict[bool, StaticKey] = {
    lb: canonicalize_key(dtype="bf16", has_linear_beta=lb, has_valid_rows=True, swizzled=True)
    for lb in (True, False)
}
_SILU_MXFP8_KEYS: dict[bool, StaticKey] = {
    sw: canonicalize_key(dtype="bf16", swizzled=sw) for sw in (False, True)
}
_SILU_MXFP8_VALID_ROWS_KEY: StaticKey = canonicalize_key(
    dtype="bf16", has_valid_rows=True, swizzled=True
)
_SITU_DG_KEYS: dict[tuple[bool, bool], StaticKey] = {
    (lb, hm): canonicalize_key(
        dtype="bf16", has_linear_beta=lb, scale_layout="deepgemm_packed", has_m_indices=hm
    )
    for lb in (True, False)
    for hm in (False, True)
}
_SITU_LIN_EXT_KEYS: dict[tuple[bool, bool], StaticKey] = {
    (lb, hm): canonicalize_key(
        dtype="bf16", has_linear_beta=lb, scale_layout="linear_ext", has_m_indices=hm
    )
    for lb in (True, False)
    for hm in (False, True)
}
_SITU_SWZ_MIDX_KEYS: dict[bool, StaticKey] = {
    lb: canonicalize_key(dtype="bf16", has_linear_beta=lb, has_m_indices=True, swizzled=True)
    for lb in (True, False)
}
_SITU_DG_BY_LB: dict[bool, dict[bool, StaticKey]] = {
    lb: {hm: _SITU_DG_KEYS[(lb, hm)] for hm in (False, True)} for lb in (True, False)
}
_SITU_BASE_BY_LB: dict[bool, dict[bool, StaticKey]] = {
    lb: {sw: _SITU_MXFP8_KEYS[(lb, sw)] for sw in (False, True)} for lb in (True, False)
}
_SITU_LIN_EXT_BY_LB: dict[bool, dict[bool, StaticKey]] = {
    lb: {hm: _SITU_LIN_EXT_KEYS[(lb, hm)] for hm in (False, True)} for lb in (True, False)
}
_SILU_DG_KEYS: dict[bool, StaticKey] = {
    hm: canonicalize_key(dtype="bf16", scale_layout="deepgemm_packed", has_m_indices=hm)
    for hm in (False, True)
}
_SILU_LIN_EXT_KEYS: dict[bool, StaticKey] = {
    hm: canonicalize_key(dtype="bf16", scale_layout="linear_ext", has_m_indices=hm)
    for hm in (False, True)
}
_SILU_SWZ_MIDX_KEY: StaticKey = canonicalize_key(dtype="bf16", has_m_indices=True, swizzled=True)

_FN_CACHE: dict[tuple[str, StaticKey, Optional[int]], Any] = register_kernel_cache({})


def _get_fn(op_name: str, key: StaticKey, dev_idx: Optional[int]) -> Any:
    ck = (op_name, key, dev_idx)
    fn = _FN_CACHE.get(ck)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=dev_idx)
        _FN_CACHE[ck] = fn
    return fn


def deepgemm_packed_scale_shape(rows: int, d: int, group_size: int = 32) -> tuple[int, int]:
    """Return `(aligned_m, packs_per_row)` for DeepGEMM packed col-major UE8M0x4 scales.

    Matches vLLM `fp8_utils.py:situ_mul_quant_fp8_packed_triton` and
    `deep_gemm.py:get_tma_aligned_size(rows, 4)`:
      - `aligned_m = ((rows + 3) // 4) * 4` (16-byte TMA-aligned int32 column stride)
      - `packs_per_row = ((d // group_size) + 3) // 4` (packed int32 UE8M0x4 words per row)

    Allocate a compatible `out_scale` tensor via:
      `torch.empty((packs_per_row, aligned_m), dtype=torch.int32, device=dev).T[:rows, :]`
    which has logical shape `(rows, packs_per_row)` and col-major stride `(1, aligned_m)`.
    """
    if type(rows) is not int or rows < 0:
        raise ValueError(f"rows must be an int >= 0, got {rows!r}")
    if type(group_size) is not int or (group_size != 32 and group_size != 128):
        raise ValueError(f"group_size must be 32 or 128, got {group_size!r}")
    if type(d) is not int or d <= 0 or (d % group_size) != 0:
        raise ValueError(f"d must be an int > 0 and divisible by group_size={group_size}, got {d!r}")
    aligned_m = ((rows + 3) // 4) * 4
    packs_per_row = ((d // group_size) + 3) // 4
    return aligned_m, packs_per_row


def _validate_positive_f32(name: str, val: float) -> float:
    if type(val) is float and _MIN_SAFE_BETA <= val <= _MAX_F32:
        return val
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real float, got {type(val).__name__}")
    f = float(val)
    if not (_MIN_SAFE_BETA <= f <= _MAX_F32):
        raise ValueError(f"{name} must be finite FP32 in [{_MIN_SAFE_BETA}, {_MAX_F32}], got {val}")
    return f


def _prepare_activation_2d(
    op_name: str,
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate and flatten/view `(gate_up, out)` into 2D row-strided BF16 tensors."""
    if not gate_up.is_cuda or gate_up.dtype is not torch.bfloat16:
        raise ValueError(f"{op_name} requires a CUDA bfloat16 tensor")
    nd = gate_up.ndim
    if nd < 2:
        raise ValueError(f"{op_name} requires at least 2D input [..., 2*D], got ndim={nd}")

    dev = gate_up.device
    last_dim = gate_up.shape[-1]
    if last_dim == 0 or (last_dim & 15) != 0 or last_dim > _INT32_MAX:
        raise ValueError(f"{op_name} requires 0 < 2*D <= {_INT32_MAX} and divisible by 16, got {last_dim}")
    d = last_dim >> 1

    if nd == 2:
        t = gate_up.shape[0]
        gs0, gs1 = gate_up.stride()
        if gs1 != 1 or gs0 < 0:
            raise ValueError(f"{op_name} requires row-major 2D gate_up, got stride={(gs0, gs1)}")
        if out is None:
            out_buf = torch.empty((t, d), dtype=torch.bfloat16, device=dev)
            os0 = d
        else:
            if out.ndim != 2 or out.shape[0] != t or out.shape[1] != d or out.dtype is not torch.bfloat16 or out.device != dev:
                raise ValueError(f"{op_name} out must be CUDA bfloat16 ({t}, {d}) on {dev}")
            os0, os1 = out.stride()
            if os1 != 1 or os0 < 0:
                raise ValueError(f"{op_name} requires row-major 2D out, got stride={(os0, os1)}")
            if t > 1 and os0 < d:
                raise ValueError(f"{op_name} out rows must not overlap (out.stride(0)={os0} < D={d})")
            out_buf = out
        gu_2d, out_2d = gate_up, out_buf
    else:
        if not gate_up.is_contiguous():
            raise ValueError(f"{op_name} requires contiguous tensors for ndim > 2 (got ndim={nd})")
        out_shape = (*gate_up.shape[:-1], d)
        if out is None:
            out_buf = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
        else:
            if out.shape != out_shape or out.dtype is not torch.bfloat16 or out.device != dev or not out.is_contiguous():
                raise ValueError(f"{op_name} out must be contiguous CUDA bfloat16 {out_shape} on {dev}")
            out_buf = out
        gu_2d = gate_up.view(-1, last_dim)
        out_2d = out_buf.view(-1, d)
        t = gu_2d.shape[0]
        gs0, os0 = last_dim, d

    if t > _INT32_MAX or ((t * d) >> 3) > _INT32_MAX:
        raise ValueError(f"{op_name} exceeds 32-bit grid limit for T={t}, D={d}")

    if t > 0:
        if ((gs0 | os0) & 7) != 0:
            raise ValueError(f"{op_name} requires 2D row strides divisible by 8, got gate_up={gs0}, out={os0}")
        if ((gu_2d.data_ptr() | out_2d.data_ptr()) & 15) != 0:
            raise ValueError(f"{op_name} requires 16-byte aligned gate_up and out tensors")

    return gu_2d, out_2d, out_buf


def situ_and_mul(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kimi-K3 SiTU-GLU (SoftCap-GLU) activation.

    Computes:
        gate_out = beta * tanh(gate / beta) * sigmoid(gate)
        up_out   = linear_beta * tanh(up / linear_beta)  if linear_beta is not None else up
        out      = gate_out * up_out

    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    beta = _validate_positive_f32("beta", beta)
    has_lb = linear_beta is not None
    if has_lb:
        linear_beta = _validate_positive_f32("linear_beta", linear_beta)

    gu_2d, out_2d, out_buf = _prepare_activation_2d("situ_and_mul", gate_up, out)
    aot_fn = _get_fn("situ_and_mul", _SITU_LB_KEY if has_lb else _SITU_NOLB_KEY, gate_up.device.index)

    if gu_2d.shape[0] == 0:
        return out_buf

    aot_fn(gu_2d, out_2d, beta, linear_beta if has_lb else 0.0)
    return out_buf


def silu_and_mul(
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Standard SwiGLU activation: silu(gate) * up.

    Always executes the precompiled CuTe DSL AOT `.so` kernel (fail-fast, zero silent fallback).
    """
    gu_2d, out_2d, out_buf = _prepare_activation_2d("silu_and_mul", gate_up, out)
    aot_fn = _get_fn("silu_and_mul", _SILU_KEY, gate_up.device.index)

    if gu_2d.shape[0] == 0:
        return out_buf

    aot_fn(gu_2d, out_2d)
    return out_buf


def _prepare_activation_mxfp8(
    op_name: str,
    gate_up: torch.Tensor,
    swizzled: bool,
    out_q: Optional[torch.Tensor],
    out_scale: Optional[torch.Tensor],
    group_size: int = 32,
    scale_layout: Optional[str] = None,
    num_valid_rows: Optional[torch.Tensor] = None,
    m_indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    if type(swizzled) is not bool:
        raise ValueError(f"{op_name}: swizzled must be a bool, got {type(swizzled).__name__}")
    if type(group_size) is not int or (group_size != 32 and group_size != 128):
        raise ValueError(f"{op_name}: group_size must be 32 or 128, got {group_size!r}")
    if scale_layout is None:
        resolved_layout = "swizzle_32_4_4" if swizzled else "linear"
    else:
        if scale_layout not in ("linear", "swizzle_32_4_4", "deepgemm_packed"):
            raise ValueError(
                f"{op_name}: scale_layout must be 'linear', 'swizzle_32_4_4', or 'deepgemm_packed', "
                f"got {scale_layout!r}"
            )
        if swizzled and scale_layout != "swizzle_32_4_4":
            raise ValueError(f"{op_name}: swizzled=True conflicts with scale_layout={scale_layout!r}")
        resolved_layout = scale_layout
    if resolved_layout == "swizzle_32_4_4" and group_size != 32:
        raise ValueError(f"{op_name}: scale_layout='swizzle_32_4_4' only supports group_size=32")
    if num_valid_rows is not None and m_indices is not None:
        raise ValueError(f"{op_name}: num_valid_rows and m_indices are mutually exclusive")

    if not gate_up.is_cuda or gate_up.dtype is not torch.bfloat16:
        raise ValueError(f"{op_name} requires a CUDA bfloat16 tensor")
    nd = gate_up.ndim
    if nd < 2:
        raise ValueError(f"{op_name} requires at least 2D input [..., 2*D], got ndim={nd}")

    last_dim = gate_up.shape[-1]
    min_last_div = group_size << 1
    if last_dim == 0 or (last_dim % min_last_div) != 0 or last_dim > _INT32_MAX:
        raise ValueError(
            f"{op_name} requires 0 < 2*D <= {_INT32_MAX} and divisible by {min_last_div}, got {last_dim}"
        )
    d = last_dim >> 1
    num_groups = d // group_size
    dev = gate_up.device

    if nd == 2:
        gs0, gs1 = gate_up.stride()
        if gs1 != 1 or gs0 < 0:
            raise ValueError(f"{op_name} requires row-major 2D gate_up, got stride={(gs0, gs1)}")
        gu_2d = gate_up
        m = gate_up.shape[0]
        out_shape: tuple[int, ...] = (m, d)
    else:
        if not gate_up.is_contiguous():
            raise ValueError(f"{op_name} requires contiguous tensors for ndim > 2 (got ndim={nd})")
        gu_2d = gate_up.view(-1, last_dim)
        m = gu_2d.shape[0]
        gs0 = last_dim
        out_shape = (*gate_up.shape[:-1], d)

    if m > _INT32_MAX or m * num_groups > _INT32_MAX:
        raise ValueError(f"{op_name} exceeds 32-bit grid limit for M={m}, groups={num_groups}")

    if out_q is None:
        out_q_buf = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=dev)
    else:
        if (
            out_q.device != dev
            or out_q.dtype is not torch.float8_e4m3fn
            or out_q.shape != out_shape
            or not out_q.is_contiguous()
        ):
            raise ValueError(f"{op_name}: out_q must be contiguous CUDA float8_e4m3fn of shape {out_shape} on {dev}")
        out_q_buf = out_q

    if resolved_layout == "swizzle_32_4_4":
        padded_m, padded_g = mxfp8_swizzled_scale_shape(m, d)
        expected_numel = padded_m * padded_g
        if out_scale is None:
            out_scale_buf = torch.empty((padded_m, padded_g), dtype=torch.uint8, device=dev)
            out_scale_arg = out_scale_buf.view(-1)
        else:
            snd = out_scale.ndim
            s_ok = (
                (snd == 2 and out_scale.shape[0] == padded_m and out_scale.shape[1] == padded_g)
                or (snd == 1 and out_scale.shape[0] == expected_numel)
            )
            if out_scale.device != dev or out_scale.dtype is not torch.uint8 or not s_ok or not out_scale.is_contiguous():
                raise ValueError(
                    f"{op_name} (scale_layout='swizzle_32_4_4'): out_scale must be contiguous CUDA uint8 "
                    f"of shape ({padded_m}, {padded_g}) or ({expected_numel},) on {dev}"
                )
            out_scale_buf = out_scale
            out_scale_arg = out_scale_buf if snd == 1 else out_scale_buf.view(-1)
    elif resolved_layout == "deepgemm_packed":
        aligned_m, packs_per_row = deepgemm_packed_scale_shape(m, d, group_size=group_size)
        if out_scale is None:
            out_scale_buf = torch.empty((packs_per_row, aligned_m), dtype=torch.int32, device=dev).T[:m, :]
        else:
            if (
                out_scale.device != dev
                or out_scale.dtype is not torch.int32
                or out_scale.ndim != 2
                or out_scale.shape[0] != m
                or out_scale.shape[1] != packs_per_row
                or out_scale.stride(0) != 1
                or (m > 0 and (out_scale.stride(1) < aligned_m or (out_scale.stride(1) & 3) != 0))
            ):
                raise ValueError(
                    f"{op_name} (scale_layout='deepgemm_packed'): out_scale must be col-major CUDA int32 "
                    f"of shape ({m}, {packs_per_row}) with stride (1, stride_k >= {aligned_m}, div by 4) on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf.t()
    else:
        scale_shape = (m, num_groups) if nd == 2 else (*gate_up.shape[:-1], num_groups)
        if out_scale is None:
            out_scale_buf = torch.empty(scale_shape, dtype=torch.uint8, device=dev)
        else:
            if (
                out_scale.device != dev
                or out_scale.dtype is not torch.uint8
                or out_scale.shape != scale_shape
                or not out_scale.is_contiguous()
            ):
                raise ValueError(
                    f"{op_name} (scale_layout='linear'): out_scale must be contiguous CUDA uint8 of shape {scale_shape} on {dev}"
                )
            out_scale_buf = out_scale
        out_scale_arg = out_scale_buf if nd == 2 else out_scale_buf.view(m, num_groups)

    if m > 0:
        if m > 1 and (gs0 & 7) != 0:
            raise ValueError(f"{op_name} requires 2D gate_up.stride(0) divisible by 8, got {gs0}")
        if ((gu_2d.data_ptr() | out_q_buf.data_ptr()) & 15) != 0:
            raise ValueError(f"{op_name} requires 16-byte aligned gate_up and out_q")
        if resolved_layout == "swizzle_32_4_4" and (out_scale_buf.data_ptr() & 15) != 0:
            raise ValueError(f"{op_name} (scale_layout='swizzle_32_4_4') requires 16-byte aligned out_scale")
        if resolved_layout == "deepgemm_packed" and (out_scale_buf.data_ptr() & 3) != 0:
            raise ValueError(f"{op_name} (scale_layout='deepgemm_packed') requires 4-byte aligned out_scale")

    if num_valid_rows is not None:
        if resolved_layout != "swizzle_32_4_4":
            raise ValueError(f"{op_name}: num_valid_rows is only supported when scale_layout='swizzle_32_4_4'")
        if (
            num_valid_rows.device != dev
            or num_valid_rows.dtype is not torch.int32
            or num_valid_rows.ndim != 1
            or num_valid_rows.shape[0] != 1
            or not num_valid_rows.is_contiguous()
        ):
            raise ValueError(f"{op_name}: num_valid_rows must be contiguous CUDA int32 tensor of shape (1,)")
    if m_indices is not None:
        if (
            m_indices.device != dev
            or m_indices.dtype is not torch.int32
            or m_indices.ndim != 1
            or m_indices.shape[0] != m
            or not m_indices.is_contiguous()
        ):
            raise ValueError(f"{op_name}: m_indices must be contiguous CUDA int32 tensor of shape ({m},)")
        if m > 0 and (m_indices.data_ptr() & 3) != 0:
            raise ValueError(f"{op_name}: m_indices must be 4-byte aligned")

    out_q_u8 = out_q_buf.view(torch.uint8)
    if nd != 2:
        out_q_u8 = out_q_u8.view(m, d)
    return gu_2d, out_q_u8, out_scale_arg, out_q_buf, out_scale_buf, resolved_layout


def _dispatch_activation_mxfp8(
    op_name: str,
    gu_2d: torch.Tensor,
    out_q_u8: torch.Tensor,
    out_scale_arg: torch.Tensor,
    resolved_layout: str,
    group_size: int,
    num_valid_rows: Optional[torch.Tensor],
    m_indices: Optional[torch.Tensor],
    extra_args: tuple[float, ...],
    *,
    valid_rows_key: StaticKey,
    dg_keys: dict[bool, StaticKey],
    swz_midx_key: StaticKey,
    base_keys: dict[bool, StaticKey],
    lin_ext_keys: dict[bool, StaticKey],
) -> None:
    dev_idx = gu_2d.device.index
    has_rows = gu_2d.shape[0] > 0

    if num_valid_rows is not None:
        aot_fn = _get_fn(op_name, valid_rows_key, dev_idx)
        if has_rows:
            aot_fn(gu_2d, out_q_u8, out_scale_arg, *extra_args, num_valid_rows)
        return

    has_midx = m_indices is not None
    if resolved_layout == "deepgemm_packed":
        key = dg_keys[has_midx]
        use_ext = True
    elif resolved_layout == "swizzle_32_4_4":
        key = swz_midx_key if has_midx else base_keys[True]
        use_ext = has_midx
    elif not has_midx and group_size == 32:
        key = base_keys[False]
        use_ext = False
    else:
        key = lin_ext_keys[has_midx]
        use_ext = True

    aot_fn = _get_fn(op_name, key, dev_idx)
    if not has_rows:
        return
    if use_ext:
        if has_midx:
            aot_fn(gu_2d, out_q_u8, out_scale_arg, m_indices, group_size, *extra_args)
        else:
            aot_fn(gu_2d, out_q_u8, out_scale_arg, group_size, *extra_args)
    else:
        aot_fn(gu_2d, out_q_u8, out_scale_arg, *extra_args)


def situ_and_mul_mxfp8_quant(
    gate_up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    swizzled: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    num_valid_rows: Optional[torch.Tensor] = None,
    group_size: int = 32,
    scale_layout: Optional[str] = None,
    m_indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Kimi-K3 SiTU-GLU activation + UE8M0 FP8 quantization (`group_size` 32 or 128).

    Supports `scale_layout` in:
      - `None`: `"swizzle_32_4_4"` if `swizzled=True` else `"linear"` (100% backward compatible)
      - `"linear"`: `[..., D // group_size]` uint8 UE8M0
      - `"swizzle_32_4_4"`: Blackwell 128x4 swizzled uint8 (`group_size=32` only)
      - `"deepgemm_packed"`: DeepGEMM packed col-major TMA-aligned `int32` UE8M0x4
        (logical shape `[M, ceil((D // group_size) / 4)]`, stride `(1, ceil(M / 4) * 4)`)
    When `m_indices` (`[M]` int32, mutually exclusive with `num_valid_rows`) is provided, rows with
    `m_indices[row] < 0` are skipped in O(1) in-kernel (CUDA Graph safe).
    """
    beta = _validate_positive_f32("beta", beta)
    has_lb = linear_beta is not None
    if has_lb:
        linear_beta = _validate_positive_f32("linear_beta", linear_beta)

    gu_2d, out_q_u8, out_scale_arg, out_q_buf, out_scale_buf, resolved_layout = _prepare_activation_mxfp8(
        "situ_and_mul_mxfp8_quant",
        gate_up,
        swizzled,
        out_q,
        out_scale,
        group_size=group_size,
        scale_layout=scale_layout,
        num_valid_rows=num_valid_rows,
        m_indices=m_indices,
    )
    _dispatch_activation_mxfp8(
        "situ_and_mul_mxfp8_quant",
        gu_2d,
        out_q_u8,
        out_scale_arg,
        resolved_layout,
        group_size,
        num_valid_rows,
        m_indices,
        (beta, linear_beta if has_lb else 0.0),
        valid_rows_key=_SITU_MXFP8_VALID_ROWS_KEYS[has_lb],
        dg_keys=_SITU_DG_BY_LB[has_lb],
        swz_midx_key=_SITU_SWZ_MIDX_KEYS[has_lb],
        base_keys=_SITU_BASE_BY_LB[has_lb],
        lin_ext_keys=_SITU_LIN_EXT_BY_LB[has_lb],
    )
    return out_q_buf, out_scale_buf


def silu_and_mul_mxfp8_quant(
    gate_up: torch.Tensor,
    swizzled: bool = False,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    num_valid_rows: Optional[torch.Tensor] = None,
    group_size: int = 32,
    scale_layout: Optional[str] = None,
    m_indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU (`silu_and_mul`) activation + UE8M0 FP8 quantization (`group_size` 32 or 128).

    Supports `"linear"`, `"swizzle_32_4_4"` (`group_size=32`), and `"deepgemm_packed"` scale layouts,
    plus optional `num_valid_rows` or `m_indices` O(1) padding-row skip (CUDA Graph safe).
    """
    gu_2d, out_q_u8, out_scale_arg, out_q_buf, out_scale_buf, resolved_layout = _prepare_activation_mxfp8(
        "silu_and_mul_mxfp8_quant",
        gate_up,
        swizzled,
        out_q,
        out_scale,
        group_size=group_size,
        scale_layout=scale_layout,
        num_valid_rows=num_valid_rows,
        m_indices=m_indices,
    )
    _dispatch_activation_mxfp8(
        "silu_and_mul_mxfp8_quant",
        gu_2d,
        out_q_u8,
        out_scale_arg,
        resolved_layout,
        group_size,
        num_valid_rows,
        m_indices,
        (),
        valid_rows_key=_SILU_MXFP8_VALID_ROWS_KEY,
        dg_keys=_SILU_DG_KEYS,
        swz_midx_key=_SILU_SWZ_MIDX_KEY,
        base_keys=_SILU_MXFP8_KEYS,
        lin_ext_keys=_SILU_LIN_EXT_KEYS,
    )
    return out_q_buf, out_scale_buf
