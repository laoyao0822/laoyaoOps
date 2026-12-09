"""Public MoE operator APIs (Router GEMM, Top-K Routing, Align-Permute-MXFP8, Unpermute-Combine, MXFP4 Prefill/Decode MoE).

All custom kernels dispatch deterministically to precompiled SM103 CuTe DSL + offline CUDA AOT
`.so` symbols via TVM-FFI with strict Fail-Fast contract checks, zero silent fallback, and full
CUDA Graph compatibility.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace, get_workspace
from laoyao_ops.api.activation import silu_and_mul_mxfp8_quant, situ_and_mul_mxfp8_quant
from laoyao_ops.api.quant import mxfp8_quant
from laoyao_ops.kernels.ref.moe import pack_mxfp4_moe_weights_ref
from laoyao_ops.kernels.sm100.moe.decode.mxfp4_moe_decode import mxfp4_moe_decode_workspace_bytes

_INT32_MAX = (1 << 31) - 1
_FLT32_MAX = 3.4028234e38
_FLT32_MIN_POS = 1e-37
_SCORING_MODES: dict[str, int] = {"sigmoid": 0, "softmax": 1}
_K3_NUM_EXPERTS = 896
_K3_TOP_K = 16

_ROUTER_GEMM_KEYS: dict[torch.dtype, StaticKey] = {
    torch.bfloat16: canonicalize_key(dtype="bf16", weight_dtype="bf16"),
    torch.float32: canonicalize_key(dtype="bf16", weight_dtype="fp32"),
}
_ROUTER_GEMM_TCGEN05_KEY: StaticKey = canonicalize_key(dtype="bf16", variant="tcgen05")
_ROUTER_GEMM_SM_COUNTS: dict[int, int] = {}

_DTYPE_TAGS: dict[Optional[torch.dtype], str] = {
    None: "none",
    torch.float32: "fp32",
    torch.bfloat16: "bf16",
}

_ROUTING_K3_KEYS: dict[tuple[torch.dtype, bool], StaticKey] = {
    (dt, pad): canonicalize_key(
        variant="k3_e896_k16",
        logits_dtype=_DTYPE_TAGS[dt],
        bias_dtype="fp32",
        **({"has_padding": True} if pad else {}),
    )
    for dt in (torch.float32, torch.bfloat16)
    for pad in (False, True)
}

_ROUTING_GENERAL_KEYS: dict[tuple[torch.dtype, Optional[torch.dtype], bool], StaticKey] = {
    (ldt, bdt, pad): canonicalize_key(
        variant="general",
        logits_dtype=_DTYPE_TAGS[ldt],
        bias_dtype=_DTYPE_TAGS[bdt],
        **({"has_padding": True} if pad else {}),
    )
    for ldt in (torch.float32, torch.bfloat16)
    for bdt in (None, torch.float32, torch.bfloat16)
    for pad in (False, True)
}

_PERMUTE_KEYS: dict[bool, StaticKey] = {
    False: canonicalize_key(swizzled=False),
    True: canonicalize_key(swizzled=True),
}

_COMBINE_KEYS: dict[tuple[bool, bool, torch.dtype], StaticKey] = {
    (has_map, has_res, w_dt): canonicalize_key(
        dtype="bf16",
        has_residual=has_res,
        has_token_map=has_map,
        weights_dtype="fp32" if w_dt == torch.float32 else "bf16",
    )
    for has_map in (False, True)
    for has_res in (False, True)
    for w_dt in (torch.float32, torch.bfloat16)
}

_PREFILL_GEMM_KEYS: dict[int, StaticKey] = {
    128: canonicalize_key(bn=128),
    256: canonicalize_key(bn=256),
}

_MOE_ACTIVATIONS: dict[str, StaticKey] = {
    "situ": canonicalize_key(activation="situ"),
    "silu": canonicalize_key(activation="silu"),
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


def _check_non_overlapping(
    op_name: str, outputs: list[torch.Tensor], inputs: list[torch.Tensor]
) -> None:
    for i, out_i in enumerate(outputs):
        for j in range(i + 1, len(outputs)):
            if _buffers_overlap(out_i, outputs[j]):
                raise ValueError(f"{op_name}: output tensors must not overlap each other")
        for inp in inputs:
            if _buffers_overlap(out_i, inp):
                raise ValueError(f"{op_name}: output tensor must not alias input tensor")


def _check_int(name: str, val: object, *, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int, got {val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"{name} must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"{name} must be <= {hi}, got {val}")
    return val


def _check_f32_scalar(name: str, val: object, *, positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or abs(f) > _FLT32_MAX:
        raise ValueError(f"{name} must be a finite FP32 value, got {val!r}")
    if positive and f < _FLT32_MIN_POS:
        raise ValueError(f"{name} must be >= {_FLT32_MIN_POS} for FP32 stability, got {val!r}")
    return f


def _check_row_major_2d(
    op_name: str,
    name: str,
    t: torch.Tensor,
    align_bytes: int,
    *,
    stride_div: int = 1,
    is_output: bool = False,
) -> None:
    if t.ndim != 2 or t.stride(1) != 1 or t.stride(0) < 0:
        raise ValueError(
            f"{op_name}: {name} must be row-major 2D with unit inner stride and non-negative "
            f"row stride, got shape={tuple(t.shape)}, stride={t.stride()}"
        )
    rows, cols = t.shape
    if rows > 1:
        if is_output and t.stride(0) < cols:
            raise ValueError(
                f"{op_name}: output {name} has overlapping rows (stride(0)={t.stride(0)} < {cols})"
            )
        if cols > 0 and stride_div > 1 and (t.stride(0) % stride_div) != 0:
            raise ValueError(
                f"{op_name}: multi-row {name}.stride(0)={t.stride(0)} must be divisible by {stride_div}"
            )
    if t.numel() > 0 and align_bytes > 1 and (t.data_ptr() & (align_bytes - 1)) != 0:
        raise ValueError(f"{op_name}: {name} must be {align_bytes}-byte aligned")


# ---------------------------------------------------------------------------
# Weight packing helpers
# ---------------------------------------------------------------------------


def pack_fp32_router_weight_bf16x2(weight: torch.Tensor) -> torch.Tensor:
    """Pack FP32 router weight `[N, K]` into `[2*N, K]` BF16 `[w_hi; w_lo]` for `cat2N` prefill GEMM."""
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.float32:
        raise ValueError("pack_fp32_router_weight_bf16x2 requires a 2D float32 tensor [N, K]")
    w_hi = weight.to(torch.bfloat16)
    w_lo = (weight - w_hi.float()).to(torch.bfloat16)
    return torch.cat([w_hi, w_lo], dim=0).contiguous()


def pack_mxfp4_moe_weights(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    *,
    swizzled: bool = True,
    layout: str = "swizzle_32_4_4",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack per-expert `(w1, w3, w2)` into MXFP4 weights.

    - `layout="swizzle_32_4_4"` (default): non-interleaved `[gate; up]` + `SWIZZLE_32_4_4` uint8 SF
      for `mxfp4_grouped_gemm_prefill`, `mxfp4_moe_prefill`, and `mxfp4_moe_decode`.
    - `layout="mega_moe"`: 8-row interleaved `[gate:8, up:8]` + UTCCP MN-major `int32` SF
      (bit-exact with DeepGEMM `transform_weights_for_mega_moe_inference`) for `mxfp4_mega_moe`.
    """
    if not all(isinstance(w, torch.Tensor) and w.ndim == 3 for w in (w1, w3, w2)):
        raise ValueError("pack_mxfp4_moe_weights requires 3D tensors w1[E,I,H], w3[E,I,H], w2[E,H,I]")
    if not isinstance(swizzled, bool):
        raise ValueError(f"pack_mxfp4_moe_weights: swizzled must be bool, got {swizzled!r}")
    if layout not in ("swizzle_32_4_4", "mega_moe"):
        raise ValueError(f"pack_mxfp4_moe_weights: layout must be 'swizzle_32_4_4' or 'mega_moe', got {layout!r}")
    e, inter, h = w1.shape
    if e < 1:
        raise ValueError(f"pack_mxfp4_moe_weights requires E >= 1, got E={e}")
    if w3.shape != (e, inter, h) or w2.shape != (e, h, inter):
        raise ValueError(
            f"Mismatched expert shapes: w1={tuple(w1.shape)}, w3={tuple(w3.shape)}, w2={tuple(w2.shape)}"
        )
    align_req = 128 if layout == "mega_moe" else 32
    if h == 0 or (h % align_req) != 0 or inter == 0 or (inter % align_req) != 0:
        raise ValueError(f"H ({h}) and I ({inter}) must be positive multiples of {align_req} for layout={layout!r}")
    if w3.device != w1.device or w2.device != w1.device:
        raise ValueError("w1, w3, w2 must reside on the same device")
    return pack_mxfp4_moe_weights_ref(w1, w3, w2, swizzled=swizzled, layout=layout)


def moe_max_padded_tokens(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    align: int = 128,
) -> int:
    """Return exact static upper bound on `align`-row-padded permuted tokens (CUDA Graph safe)."""
    num_tokens = _check_int("num_tokens", num_tokens, lo=0)
    top_k = _check_int("top_k", top_k, lo=1)
    num_local_experts = _check_int("num_local_experts", num_local_experts, lo=1)
    align = _check_int("align", align, lo=1)
    total_slots = num_tokens * top_k
    if total_slots == 0:
        return 0
    max_nonempty = min(total_slots, num_local_experts)
    return ((total_slots + max_nonempty * (align - 1)) // align) * align


# ---------------------------------------------------------------------------
# 1. moe_router_gemm
# ---------------------------------------------------------------------------


def moe_router_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_bf16x2: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MoE Router GEMM: `x [M, K] (bf16) @ weight [N, K]^T (bf16 or fp32) -> [M, N] (fp32)`.

    SM103 dispatch (empirically calibrated on B300):
    - BF16 weight: CuTe DSL AOT decode kernel for `M <= 32` (up to 1.85x vs cuBLASLt);
      cuBLASLt `torch.mm(..., out_dtype=float32)` for `M > 32`.
    - FP32 weight: CuTe DSL AOT exact 24-bit IEEE FP32 kernel for `M <= 16`; when `weight_bf16x2`
      (`[2*N, K]` bf16 from `pack_fp32_router_weight_bf16x2`) is provided and `M > 16`, uses
      single-GEMM `bf16x2_cat2N` TensorCore (`100%` Top-16 match); otherwise stays on exact AOT.
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("moe_router_gemm requires CUDA bfloat16 input x")
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda or weight.dtype not in _ROUTER_GEMM_KEYS:
        raise ValueError("moe_router_gemm requires CUDA bfloat16 or float32 weight")
    if weight.device != x.device:
        raise ValueError("moe_router_gemm: x and weight must be on the same CUDA device")

    w_stride_div = 8 if weight.dtype == torch.bfloat16 else 4
    _check_row_major_2d("moe_router_gemm", "x", x, align_bytes=16, stride_div=8)
    _check_row_major_2d("moe_router_gemm", "weight", weight, align_bytes=16, stride_div=w_stride_div)

    m, k = x.shape
    n, kw = weight.shape
    if k != kw:
        raise ValueError(f"moe_router_gemm: K mismatch x={tuple(x.shape)} vs weight={tuple(weight.shape)}")
    if (k % 8) != 0 or k > (_INT32_MAX - 5376) or m > _INT32_MAX or n > _INT32_MAX:
        raise ValueError(f"moe_router_gemm: invalid dims M={m}, N={n}, K={k} (requires K % 8 == 0)")

    if weight_bf16x2 is not None:
        if weight.dtype != torch.float32:
            raise ValueError("moe_router_gemm: weight_bf16x2 is only valid with float32 weight")
        if (
            not isinstance(weight_bf16x2, torch.Tensor)
            or not weight_bf16x2.is_cuda
            or weight_bf16x2.device != x.device
            or weight_bf16x2.dtype != torch.bfloat16
            or weight_bf16x2.shape != (2 * n, k)
            or not weight_bf16x2.is_contiguous()
        ):
            raise ValueError(
                f"moe_router_gemm: weight_bf16x2 must be contiguous CUDA bf16 [{2 * n}, {k}]"
            )

    if out is None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != x.device
            or out.dtype != torch.float32
            or out.shape != (m, n)
        ):
            raise ValueError(
                f"moe_router_gemm: out must be CUDA float32 {(m, n)}, got {getattr(out, 'shape', type(out))}"
            )
        _check_row_major_2d("moe_router_gemm", "out", out, align_bytes=4, is_output=True)
        inputs = [x, weight] if weight_bf16x2 is None else [x, weight, weight_bf16x2]
        _check_non_overlapping("moe_router_gemm", [out], inputs)

    x_tma_ok = m <= 1 or x.stride(0) >= k
    w_tma_ok = n <= 1 or weight.stride(0) >= k

    if m == 0 or n == 0:
        require_aot_kernel("moe_router_gemm", _ROUTER_GEMM_KEYS[weight.dtype], device_index=x.device.index)
        return out
    if k == 0:
        require_aot_kernel("moe_router_gemm", _ROUTER_GEMM_KEYS[weight.dtype], device_index=x.device.index)
        out.zero_()
        return out

    def _run_tcgen05(w_arg: torch.Tensor, mode: int) -> torch.Tensor:
        dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
        sm_count = _ROUTER_GEMM_SM_COUNTS.get(dev_idx)
        if sm_count is None:
            sm_count = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
            _ROUTER_GEMM_SM_COUNTS[dev_idx] = sm_count
        k_tiles = (k + 63) // 64

        # Tight upper bound on [split_k, M, N] FP32 partials (0 when split_k == 1).
        max_sk = min(56, k_tiles // 2) if k_tiles >= 4 else 1
        if mode == 2:
            min_base = ((n + 127) // 128) * (1 if m <= 128 else (m + 159) // 160)
        elif m <= 64:
            min_base = (n + 63) // 64
        elif m <= 128:
            min_base = ((n + 127) // 128) * 2
        else:
            min_base = min(
                ((n + 127) // 128) * 2 * ((m + 159) // 160),
                ((m + 255) // 256) * 2 * ((n + 255) // 256),
            )

        fn_tc = require_aot_kernel("moe_router_gemm", _ROUTER_GEMM_TCGEN05_KEY, device_index=dev_idx)
        sk_upper = min(max_sk, sm_count // min_base) if (max_sk >= 2 and min_base * 2 <= sm_count) else 1
        if sk_upper >= 2:
            partials = get_typed_workspace(
                "moe_router_gemm_partials", sk_upper * m * n, torch.float32, x.device
            )
            fn_tc(x, w_arg, out, partials, mode)
        else:
            fn_tc(x, w_arg, out, out, mode)
        return out

    if x_tma_ok:
        if weight.dtype == torch.bfloat16 and w_tma_ok:
            if m > 32:
                require_aot_kernel("moe_router_gemm", _ROUTER_GEMM_TCGEN05_KEY, device_index=x.device.index)
                torch.mm(x, weight.t(), out_dtype=torch.float32, out=out)
                return out
            if m > 16:
                return _run_tcgen05(weight, 0)
        if weight.dtype == torch.float32 and m > 16:
            if weight_bf16x2 is not None:
                return _run_tcgen05(weight_bf16x2, 1)
            if w_tma_ok:
                return _run_tcgen05(weight, 2)

    fn = require_aot_kernel("moe_router_gemm", _ROUTER_GEMM_KEYS[weight.dtype], device_index=x.device.index)
    fn(x, weight, out)
    return out


# ---------------------------------------------------------------------------
# 2. moe_topk_routing
# ---------------------------------------------------------------------------


def moe_topk_routing(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    scoring_func: str = "sigmoid",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    is_padding: Optional[torch.Tensor] = None,
    out_weights: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kimi-K3 / DeepSeek-V3 MoE Top-K routing (`sigmoid`/`softmax` + bias + optional groups + is_padding)."""
    if (
        not isinstance(router_logits, torch.Tensor)
        or not router_logits.is_cuda
        or router_logits.ndim != 2
        or not router_logits.is_contiguous()
        or router_logits.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "moe_topk_routing requires contiguous 2D CUDA float32/bfloat16 router_logits [T, E]"
        )
    t, e = router_logits.shape
    if e < 1 or e > _INT32_MAX or t > _INT32_MAX:
        raise ValueError(f"moe_topk_routing: invalid shape {(t, e)}")
    top_k = _check_int("top_k", top_k, lo=1, hi=e)
    if scoring_func not in _SCORING_MODES:
        raise ValueError(f"moe_topk_routing: scoring_func must be 'sigmoid' or 'softmax', got {scoring_func!r}")
    if not isinstance(renormalize, bool):
        raise ValueError(f"moe_topk_routing: renormalize must be a bool, got {renormalize!r}")
    scale_f = _check_f32_scalar("routed_scaling_factor", routed_scaling_factor)
    num_expert_group = _check_int("num_expert_group", num_expert_group, lo=1, hi=e)
    if (e % num_expert_group) != 0:
        raise ValueError(f"moe_topk_routing: num_expert_group ({num_expert_group}) must divide E ({e})")
    topk_group = _check_int("topk_group", topk_group, lo=1, hi=num_expert_group)
    if num_expert_group > 1 and topk_group < num_expert_group and top_k > topk_group * (e // num_expert_group):
        raise ValueError(
            f"moe_topk_routing: top_k={top_k} exceeds selected group capacity "
            f"{topk_group * (e // num_expert_group)}"
        )

    dev = router_logits.device
    bias = e_score_correction_bias
    if bias is not None:
        if (
            not isinstance(bias, torch.Tensor)
            or not bias.is_cuda
            or bias.device != dev
            or bias.ndim != 1
            or bias.shape[0] != e
            or not bias.is_contiguous()
            or bias.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError(
                f"moe_topk_routing: e_score_correction_bias must be contiguous CUDA 1D [{e}] fp32/bf16"
            )

    if is_padding is not None:
        if (
            not isinstance(is_padding, torch.Tensor)
            or not is_padding.is_cuda
            or is_padding.device != dev
            or is_padding.ndim != 1
            or is_padding.shape[0] != t
            or not is_padding.is_contiguous()
            or is_padding.dtype not in (torch.bool, torch.uint8, torch.int32)
        ):
            raise ValueError(
                f"moe_topk_routing: is_padding must be contiguous CUDA 1D [{t}] bool/uint8/int32"
            )
        if is_padding.dtype == torch.int32 and t > 0 and (is_padding.data_ptr() & 3) != 0:
            raise ValueError("moe_topk_routing: int32 is_padding must be 4-byte aligned")

    if out_weights is None:
        out_weights = torch.empty((t, top_k), dtype=torch.float32, device=dev)
    elif (
        not isinstance(out_weights, torch.Tensor)
        or not out_weights.is_cuda
        or out_weights.device != dev
        or out_weights.dtype != torch.float32
        or out_weights.shape != (t, top_k)
        or not out_weights.is_contiguous()
    ):
        raise ValueError(f"moe_topk_routing: out_weights must be contiguous CUDA fp32 {(t, top_k)}")

    if out_ids is None:
        out_ids = torch.empty((t, top_k), dtype=torch.int32, device=dev)
    elif (
        not isinstance(out_ids, torch.Tensor)
        or not out_ids.is_cuda
        or out_ids.device != dev
        or out_ids.dtype != torch.int32
        or out_ids.shape != (t, top_k)
        or not out_ids.is_contiguous()
    ):
        raise ValueError(f"moe_topk_routing: out_ids must be contiguous CUDA int32 {(t, top_k)}")

    inputs = [router_logits]
    if bias is not None:
        inputs.append(bias)
    if is_padding is not None:
        inputs.append(is_padding)
    _check_non_overlapping("moe_topk_routing", [out_weights, out_ids], inputs)

    logits_align = 16 if router_logits.dtype == torch.float32 else 8
    use_k3_fast = (
        e == _K3_NUM_EXPERTS
        and top_k == _K3_TOP_K
        and scoring_func == "sigmoid"
        and (num_expert_group == 1 or topk_group == num_expert_group)
        and bias is not None
        and bias.dtype == torch.float32
        and (bias.data_ptr() & 15) == 0
        and (router_logits.data_ptr() & (logits_align - 1)) == 0
    )

    has_pad = is_padding is not None
    key = (
        _ROUTING_K3_KEYS[(router_logits.dtype, has_pad)]
        if use_k3_fast
        else _ROUTING_GENERAL_KEYS[(router_logits.dtype, None if bias is None else bias.dtype, has_pad)]
    )
    fn = require_aot_kernel("moe_topk_routing", key, device_index=dev.index)

    if t == 0:
        return out_weights, out_ids

    scoring_mode = _SCORING_MODES[scoring_func]
    renorm_i32 = 1 if renormalize else 0
    call_args: list[object] = [router_logits]
    if bias is not None:
        call_args.append(bias)
    if has_pad:
        assert is_padding is not None
        pad_u8 = is_padding if is_padding.dtype == torch.uint8 else is_padding.view(torch.uint8)
        call_args.append(pad_u8)
    call_args.extend(
        (
            out_weights,
            out_ids,
            top_k,
            scoring_mode,
            renorm_i32,
            scale_f,
            num_expert_group,
            topk_group,
        )
    )
    if has_pad:
        assert is_padding is not None
        call_args.append(is_padding.element_size())
    fn(*call_args)
    return out_weights, out_ids


# ---------------------------------------------------------------------------
# 3. moe_align_permute_mxfp8
# ---------------------------------------------------------------------------


def moe_align_permute_mxfp8(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    num_local_experts: int,
    *,
    expert_offset: int = 0,
    swizzled: bool = True,
    out_x_fp8: Optional[torch.Tensor] = None,
    out_x_sf: Optional[torch.Tensor] = None,
    out_m_indices: Optional[torch.Tensor] = None,
    out_expert_offsets: Optional[torch.Tensor] = None,
    out_token_map: Optional[torch.Tensor] = None,
    out_num_padded: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contiguous 128-row-aligned MoE permute + bit-exact OCP MXFP8 quantization (TP & EP)."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("moe_align_permute_mxfp8 requires CUDA bfloat16 input x [T, H]")
    _check_row_major_2d("moe_align_permute_mxfp8", "x", x, align_bytes=16, stride_div=8)
    t, h = x.shape
    if h == 0 or (h % 32) != 0 or h > _INT32_MAX or t > _INT32_MAX:
        raise ValueError(f"moe_align_permute_mxfp8: requires 0 < H % 32 == 0, got x.shape={(t, h)}")

    dev = x.device
    if (
        not isinstance(topk_ids, torch.Tensor)
        or not topk_ids.is_cuda
        or topk_ids.device != dev
        or topk_ids.dtype != torch.int32
        or topk_ids.ndim != 2
        or not topk_ids.is_contiguous()
        or topk_ids.shape[0] != t
        or topk_ids.shape[1] < 1
    ):
        raise ValueError(f"moe_align_permute_mxfp8: topk_ids must be contiguous CUDA int32 [{t}, K>=1]")
    top_k = topk_ids.shape[1]

    num_local_experts = _check_int("num_local_experts", num_local_experts, lo=1, hi=_INT32_MAX - 1)
    expert_offset = _check_int("expert_offset", expert_offset, lo=0, hi=_INT32_MAX)
    if not isinstance(swizzled, bool):
        raise ValueError(f"moe_align_permute_mxfp8: swizzled must be bool, got {swizzled!r}")

    m_max = moe_max_padded_tokens(t, top_k, num_local_experts, align=128)
    g = h // 32
    padded_g = ((g + 3) // 4) * 4
    max_tiles_per_row = (padded_g // 4 + 1) // 2  # worst-case v128 tiles_per_row
    if m_max > _INT32_MAX or t * top_k > _INT32_MAX or m_max * max_tiles_per_row > _INT32_MAX:
        raise ValueError(
            f"moe_align_permute_mxfp8: exceeds 32-bit slot/tile limit (T*K={t * top_k}, M_max={m_max})"
        )
    sf_shape = (m_max, padded_g) if swizzled else (m_max, g)

    if out_x_fp8 is None:
        out_x_fp8 = torch.empty((m_max, h), dtype=torch.float8_e4m3fn, device=dev)
    elif (
        not isinstance(out_x_fp8, torch.Tensor)
        or not out_x_fp8.is_cuda
        or out_x_fp8.device != dev
        or out_x_fp8.dtype != torch.float8_e4m3fn
        or out_x_fp8.shape != (m_max, h)
        or not out_x_fp8.is_contiguous()
        or (m_max > 0 and (out_x_fp8.data_ptr() & 15) != 0)
    ):
        raise ValueError(f"moe_align_permute_mxfp8: out_x_fp8 must be 16B-aligned contiguous float8_e4m3fn {(m_max, h)}")

    if out_x_sf is None:
        out_x_sf = torch.empty(sf_shape, dtype=torch.uint8, device=dev)
    elif (
        not isinstance(out_x_sf, torch.Tensor)
        or not out_x_sf.is_cuda
        or out_x_sf.device != dev
        or out_x_sf.dtype != torch.uint8
        or out_x_sf.shape != sf_shape
        or not out_x_sf.is_contiguous()
        or (swizzled and m_max > 0 and (out_x_sf.data_ptr() & 15) != 0)
    ):
        raise ValueError(f"moe_align_permute_mxfp8: out_x_sf must be contiguous uint8 {sf_shape}")

    if out_m_indices is None:
        out_m_indices = torch.empty((m_max,), dtype=torch.int32, device=dev)
    elif (
        not isinstance(out_m_indices, torch.Tensor)
        or not out_m_indices.is_cuda
        or out_m_indices.device != dev
        or out_m_indices.dtype != torch.int32
        or out_m_indices.shape != (m_max,)
        or not out_m_indices.is_contiguous()
    ):
        raise ValueError(f"moe_align_permute_mxfp8: out_m_indices must be contiguous int32 ({m_max},)")

    if out_expert_offsets is None:
        out_expert_offsets = torch.empty((num_local_experts + 1,), dtype=torch.int32, device=dev)
    elif (
        not isinstance(out_expert_offsets, torch.Tensor)
        or not out_expert_offsets.is_cuda
        or out_expert_offsets.device != dev
        or out_expert_offsets.dtype != torch.int32
        or out_expert_offsets.shape != (num_local_experts + 1,)
        or not out_expert_offsets.is_contiguous()
    ):
        raise ValueError(
            f"moe_align_permute_mxfp8: out_expert_offsets must be contiguous int32 ({num_local_experts + 1},)"
        )

    if out_token_map is None:
        out_token_map = torch.empty((t, top_k), dtype=torch.int32, device=dev)
    elif (
        not isinstance(out_token_map, torch.Tensor)
        or not out_token_map.is_cuda
        or out_token_map.device != dev
        or out_token_map.dtype != torch.int32
        or out_token_map.shape != (t, top_k)
        or not out_token_map.is_contiguous()
    ):
        raise ValueError(f"moe_align_permute_mxfp8: out_token_map must be contiguous int32 {(t, top_k)}")

    if out_num_padded is None:
        out_num_padded = torch.empty((1,), dtype=torch.int32, device=dev)
    elif (
        not isinstance(out_num_padded, torch.Tensor)
        or not out_num_padded.is_cuda
        or out_num_padded.device != dev
        or out_num_padded.dtype != torch.int32
        or out_num_padded.shape != (1,)
        or not out_num_padded.is_contiguous()
    ):
        raise ValueError("moe_align_permute_mxfp8: out_num_padded must be contiguous int32 (1,)")

    _check_non_overlapping(
        "moe_align_permute_mxfp8",
        [out_x_fp8, out_x_sf, out_m_indices, out_expert_offsets, out_token_map, out_num_padded],
        [x, topk_ids],
    )

    ws = get_typed_workspace("moe_permute_ws", m_max + 2 * num_local_experts, torch.int32, dev)
    ws_src = ws[:m_max]
    ws_counts = ws[m_max : m_max + num_local_experts]
    ws_cursors = ws[m_max + num_local_experts : m_max + 2 * num_local_experts]

    fn = require_aot_kernel("moe_align_permute_mxfp8", _PERMUTE_KEYS[swizzled], device_index=dev.index)
    fn(
        x,
        topk_ids,
        out_x_fp8.view(torch.uint8),
        out_x_sf.view(-1) if swizzled else out_x_sf,
        out_m_indices,
        out_expert_offsets,
        out_token_map,
        out_num_padded,
        ws_src,
        ws_counts,
        ws_cursors,
        num_local_experts,
        expert_offset,
    )
    return out_x_fp8, out_x_sf, out_m_indices, out_expert_offsets, out_token_map, out_num_padded


# ---------------------------------------------------------------------------
# 4. moe_unpermute_combine
# ---------------------------------------------------------------------------


def _validate_combine_tail(
    op_name: str,
    dev: torch.device,
    t: int,
    k: int,
    h: int,
    topk_weights: torch.Tensor,
    residual: Optional[torch.Tensor],
    routed_scaling_factor: float,
    out: Optional[torch.Tensor],
    extra_inputs: list[torch.Tensor],
) -> tuple[float, torch.Tensor]:
    if (
        not isinstance(topk_weights, torch.Tensor)
        or not topk_weights.is_cuda
        or topk_weights.device != dev
        or topk_weights.shape != (t, k)
        or not topk_weights.is_contiguous()
        or topk_weights.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(f"{op_name}: topk_weights must be contiguous CUDA fp32/bf16 {(t, k)}")

    scale_f = _check_f32_scalar("routed_scaling_factor", routed_scaling_factor)

    if residual is not None:
        if (
            not isinstance(residual, torch.Tensor)
            or not residual.is_cuda
            or residual.device != dev
            or residual.dtype != torch.bfloat16
            or residual.shape != (t, h)
        ):
            raise ValueError(f"{op_name}: residual must be CUDA bfloat16 {(t, h)}")
        _check_row_major_2d(op_name, "residual", residual, align_bytes=16, stride_div=8)

    if out is None:
        out_t = torch.empty((t, h), dtype=torch.bfloat16, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != torch.bfloat16
            or out.shape != (t, h)
        ):
            raise ValueError(f"{op_name}: out must be CUDA bfloat16 {(t, h)}")
        _check_row_major_2d(op_name, "out", out, align_bytes=16, stride_div=8, is_output=True)
        for inp in [topk_weights, *extra_inputs]:
            if _buffers_overlap(out, inp):
                raise ValueError(f"{op_name}: out must not alias input tensors")
        if residual is not None and _buffers_overlap(out, residual):
            exact_inplace = out.data_ptr() == residual.data_ptr() and out.stride() == residual.stride()
            if not exact_inplace:
                raise ValueError(f"{op_name}: partial overlap between out and residual is forbidden")
        out_t = out
    return scale_f, out_t


def moe_unpermute_combine(
    expert_out: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    token_map: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weighted FP32 reduction from per-slot expert outputs back to `[T, H]` BF16."""
    if not isinstance(expert_out, torch.Tensor) or not expert_out.is_cuda or expert_out.dtype != torch.bfloat16:
        raise ValueError("moe_unpermute_combine requires CUDA bfloat16 expert_out")
    dev = expert_out.device

    if (
        not isinstance(topk_weights, torch.Tensor)
        or not topk_weights.is_cuda
        or topk_weights.device != dev
        or topk_weights.ndim != 2
        or not topk_weights.is_contiguous()
        or topk_weights.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("moe_unpermute_combine requires contiguous CUDA 2D fp32/bf16 topk_weights [T, K]")
    t, k = topk_weights.shape
    if k < 1 or t > _INT32_MAX or k > _INT32_MAX:
        raise ValueError(f"moe_unpermute_combine: invalid topk_weights shape {(t, k)}")

    if expert_out.ndim == 3:
        if token_map is not None:
            raise ValueError("moe_unpermute_combine: 3D expert_out [T, K, H] requires token_map=None")
        if expert_out.shape[0] != t or expert_out.shape[1] != k or not expert_out.is_contiguous():
            raise ValueError(
                f"moe_unpermute_combine: 3D expert_out must be contiguous [{t}, {k}, H], got {tuple(expert_out.shape)}"
            )
        expert_2d = expert_out.view(t * k, expert_out.shape[2])
    elif expert_out.ndim == 2:
        expert_2d = expert_out
    else:
        raise ValueError(f"moe_unpermute_combine: expert_out must be 2D or 3D, got ndim={expert_out.ndim}")

    _check_row_major_2d("moe_unpermute_combine", "expert_out", expert_2d, align_bytes=16, stride_div=8)
    m_slots, h = expert_2d.shape
    if h == 0 or (h % 8) != 0 or h > _INT32_MAX or m_slots > _INT32_MAX:
        raise ValueError(f"moe_unpermute_combine: requires 0 < H % 8 == 0, got expert_out shape {(m_slots, h)}")
    if token_map is None and m_slots < t * k:
        raise ValueError(
            f"moe_unpermute_combine: direct mode requires expert_out rows ({m_slots}) >= T*K ({t * k})"
        )

    extra_inputs: list[torch.Tensor] = [expert_2d]
    if token_map is not None:
        if (
            not isinstance(token_map, torch.Tensor)
            or not token_map.is_cuda
            or token_map.device != dev
            or token_map.dtype != torch.int32
            or token_map.shape != (t, k)
            or not token_map.is_contiguous()
        ):
            raise ValueError(f"moe_unpermute_combine: token_map must be contiguous CUDA int32 {(t, k)}")
        extra_inputs.append(token_map)

    scale_f, out_t = _validate_combine_tail(
        "moe_unpermute_combine",
        dev,
        t,
        k,
        h,
        topk_weights,
        residual,
        routed_scaling_factor,
        out,
        extra_inputs,
    )

    has_map = token_map is not None
    has_res = residual is not None
    fn = require_aot_kernel(
        "moe_unpermute_combine",
        _COMBINE_KEYS[(has_map, has_res, topk_weights.dtype)],
        device_index=dev.index,
    )
    if t == 0:
        return out_t

    if has_map and has_res:
        fn(expert_2d, topk_weights, token_map, residual, out_t, scale_f)
    elif has_map:
        fn(expert_2d, topk_weights, token_map, out_t, scale_f)
    elif has_res:
        fn(expert_2d, topk_weights, residual, out_t, scale_f)
    else:
        fn(expert_2d, topk_weights, out_t, scale_f)
    return out_t


# ---------------------------------------------------------------------------
# 5. mxfp4_grouped_gemm_prefill
# ---------------------------------------------------------------------------


def mxfp4_grouped_gemm_prefill(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    m_indices: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Contiguous varlen `MXFP8 x MXFP4 -> BF16` Grouped GEMM for Prefill MoE (SM103 `tcgen05`)."""
    if (
        not isinstance(x_fp8, torch.Tensor)
        or not x_fp8.is_cuda
        or x_fp8.dtype != torch.float8_e4m3fn
        or x_fp8.ndim != 2
        or not x_fp8.is_contiguous()
    ):
        raise ValueError("mxfp4_grouped_gemm_prefill requires contiguous 2D CUDA float8_e4m3fn x_fp8 [M, K]")
    dev = x_fp8.device
    m_total, k = x_fp8.shape
    if (m_total % 128) != 0 or m_total > _INT32_MAX:
        raise ValueError(f"mxfp4_grouped_gemm_prefill: M_total={m_total} must be a multiple of 128")
    if k < 128 or (k % 128) != 0 or k > _INT32_MAX:
        raise ValueError(f"mxfp4_grouped_gemm_prefill: K={k} must be a positive multiple of 128")
    if m_total > 0 and (x_fp8.data_ptr() & 15) != 0:
        raise ValueError("mxfp4_grouped_gemm_prefill: x_fp8 must be 16-byte aligned")

    g = k // 32
    expected_xsf_bytes = m_total * g
    if (
        not isinstance(x_sf, torch.Tensor)
        or not x_sf.is_cuda
        or x_sf.device != dev
        or x_sf.dtype != torch.uint8
        or not x_sf.is_contiguous()
        or x_sf.numel() != expected_xsf_bytes
        or (m_total > 0 and (x_sf.data_ptr() & 15) != 0)
    ):
        raise ValueError(
            f"mxfp4_grouped_gemm_prefill: x_sf must be 16B-aligned contiguous uint8 with {expected_xsf_bytes} bytes"
        )

    if (
        not isinstance(w_fp4, torch.Tensor)
        or not w_fp4.is_cuda
        or w_fp4.device != dev
        or w_fp4.dtype != torch.uint8
        or w_fp4.ndim != 3
        or not w_fp4.is_contiguous()
        or (w_fp4.data_ptr() & 15) != 0
    ):
        raise ValueError("mxfp4_grouped_gemm_prefill requires 16B-aligned contiguous 3D CUDA uint8 w_fp4 [E, N, K//2]")
    num_experts, n, k_half = w_fp4.shape
    if num_experts < 1 or num_experts > _INT32_MAX:
        raise ValueError(f"mxfp4_grouped_gemm_prefill: invalid E={num_experts}")
    if n < 128 or (n % 128) != 0 or n > _INT32_MAX:
        raise ValueError(f"mxfp4_grouped_gemm_prefill: N={n} must be a positive multiple of 128")
    if k_half != k // 2:
        raise ValueError(f"mxfp4_grouped_gemm_prefill: w_fp4 K//2={k_half} does not match x_fp8 K//2={k // 2}")

    expected_wsf_bytes = num_experts * n * g
    if (
        not isinstance(w_sf, torch.Tensor)
        or not w_sf.is_cuda
        or w_sf.device != dev
        or w_sf.dtype != torch.uint8
        or not w_sf.is_contiguous()
        or w_sf.numel() != expected_wsf_bytes
        or (w_sf.data_ptr() & 15) != 0
    ):
        raise ValueError(
            f"mxfp4_grouped_gemm_prefill: w_sf must be 16B-aligned contiguous uint8 with {expected_wsf_bytes} bytes"
        )

    if (
        not isinstance(m_indices, torch.Tensor)
        or not m_indices.is_cuda
        or m_indices.device != dev
        or m_indices.dtype != torch.int32
        or m_indices.shape != (m_total,)
        or not m_indices.is_contiguous()
    ):
        raise ValueError(f"mxfp4_grouped_gemm_prefill: m_indices must be contiguous CUDA int32 ({m_total},)")

    if out is None:
        out = torch.empty((m_total, n), dtype=torch.bfloat16, device=dev)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_cuda
            or out.device != dev
            or out.dtype != torch.bfloat16
            or out.shape != (m_total, n)
            or not out.is_contiguous()
            or (m_total > 0 and (out.data_ptr() & 15) != 0)
        ):
            raise ValueError(f"mxfp4_grouped_gemm_prefill: out must be 16B-aligned contiguous bf16 {(m_total, n)}")
        _check_non_overlapping("mxfp4_grouped_gemm_prefill", [out], [x_fp8, x_sf, w_fp4, w_sf, m_indices])

    bn = 256 if (n % 256) == 0 else 128
    fn = require_aot_kernel("mxfp4_grouped_gemm_prefill", _PREFILL_GEMM_KEYS[bn], device_index=dev.index)
    if m_total == 0:
        return out
    fn(x_fp8.view(torch.uint8), x_sf.view(-1), w_fp4, w_sf.view(-1), m_indices, out)
    return out


# ---------------------------------------------------------------------------
# Shared weight + activation validation for mxfp4_moe_prefill & mxfp4_moe_decode
# ---------------------------------------------------------------------------


def _validate_mxfp4_moe_weights_and_act(
    op_name: str,
    dev: torch.device,
    h: int,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    activation: str,
    beta: float,
    linear_beta: Optional[float],
) -> tuple[int, int, float, float]:
    if activation not in _MOE_ACTIVATIONS:
        raise ValueError(f"{op_name}: activation must be 'situ' or 'silu', got {activation!r}")

    beta_f = _check_f32_scalar("beta", beta, positive=(activation == "situ"))
    if linear_beta is None:
        linear_beta_f = -1.0
    else:
        linear_beta_f = _check_f32_scalar("linear_beta", linear_beta, positive=(activation == "situ"))

    if (
        not isinstance(w13_q, torch.Tensor)
        or not w13_q.is_cuda
        or w13_q.device != dev
        or w13_q.dtype != torch.uint8
        or w13_q.ndim != 3
        or not w13_q.is_contiguous()
        or (w13_q.data_ptr() & 15) != 0
    ):
        raise ValueError(f"{op_name} requires 16B-aligned contiguous 3D CUDA uint8 w13_q [E, 2*I, H//2]")
    num_local_experts, two_i, h_half = w13_q.shape
    if num_local_experts < 1 or num_local_experts >= _INT32_MAX or two_i < 256 or (two_i % 256) != 0 or h_half != h // 2:
        raise ValueError(
            f"{op_name}: invalid w13_q shape {tuple(w13_q.shape)} for H={h} (requires E>=1, I>=128, I%128==0)"
        )
    inter = two_i // 2

    if (
        not isinstance(w13_sf, torch.Tensor)
        or not w13_sf.is_cuda
        or w13_sf.device != dev
        or w13_sf.dtype != torch.uint8
        or not w13_sf.is_contiguous()
        or w13_sf.shape != (num_local_experts, two_i, h // 32)
        or (w13_sf.data_ptr() & 15) != 0
    ):
        raise ValueError(
            f"{op_name}: w13_sf must be 16B-aligned contiguous uint8 {(num_local_experts, two_i, h // 32)}"
        )

    if (
        not isinstance(w2_q, torch.Tensor)
        or not w2_q.is_cuda
        or w2_q.device != dev
        or w2_q.dtype != torch.uint8
        or not w2_q.is_contiguous()
        or w2_q.shape != (num_local_experts, h, inter // 2)
        or (w2_q.data_ptr() & 15) != 0
    ):
        raise ValueError(
            f"{op_name}: w2_q must be 16B-aligned contiguous uint8 {(num_local_experts, h, inter // 2)}"
        )

    if (
        not isinstance(w2_sf, torch.Tensor)
        or not w2_sf.is_cuda
        or w2_sf.device != dev
        or w2_sf.dtype != torch.uint8
        or not w2_sf.is_contiguous()
        or w2_sf.shape != (num_local_experts, h, inter // 32)
        or (w2_sf.data_ptr() & 15) != 0
    ):
        raise ValueError(
            f"{op_name}: w2_sf must be 16B-aligned contiguous uint8 {(num_local_experts, h, inter // 32)}"
        )

    return num_local_experts, inter, beta_f, linear_beta_f


# ---------------------------------------------------------------------------
# 6. mxfp4_moe_prefill (full chained Prefill routed experts: TP & EP)
# ---------------------------------------------------------------------------


def mxfp4_moe_prefill(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    *,
    expert_offset: int = 0,
    activation: str = "situ",
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    residual: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Full Prefill routed experts (`MXFP8 x MXFP4`) using unified non-interleaved `[gate; up]` weights."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("mxfp4_moe_prefill requires CUDA bfloat16 input x [T, H]")
    _check_row_major_2d("mxfp4_moe_prefill", "x", x, align_bytes=16, stride_div=8)
    dev = x.device
    t, h = x.shape
    if h < 128 or (h % 128) != 0 or h > _INT32_MAX or t > _INT32_MAX:
        raise ValueError(f"mxfp4_moe_prefill: H={h} must be a positive multiple of 128")

    if (
        not isinstance(topk_ids, torch.Tensor)
        or not topk_ids.is_cuda
        or topk_ids.device != dev
        or topk_ids.dtype != torch.int32
        or topk_ids.ndim != 2
        or not topk_ids.is_contiguous()
        or topk_ids.shape[0] != t
        or topk_ids.shape[1] < 1
    ):
        raise ValueError(f"mxfp4_moe_prefill: topk_ids must be contiguous CUDA int32 [{t}, K>=1]")
    top_k = topk_ids.shape[1]
    expert_offset = _check_int("expert_offset", expert_offset, lo=0, hi=_INT32_MAX)

    num_local_experts, inter, beta_f, _ = _validate_mxfp4_moe_weights_and_act(
        "mxfp4_moe_prefill", dev, h, w13_q, w13_sf, w2_q, w2_sf, activation, beta, linear_beta
    )
    _, out_t = _validate_combine_tail(
        "mxfp4_moe_prefill",
        dev,
        t,
        top_k,
        h,
        topk_weights,
        residual,
        routed_scaling_factor,
        out,
        [x, topk_ids, w13_q, w13_sf, w2_q, w2_sf],
    )

    if t == 0:
        # Fail fast if any required AOT symbol in the prefill chain is missing even at T == 0.
        require_aot_kernel("moe_align_permute_mxfp8", _PERMUTE_KEYS[True], device_index=dev.index)
        require_aot_kernel(
            "mxfp4_grouped_gemm_prefill",
            _PREFILL_GEMM_KEYS[256 if ((2 * inter) % 256) == 0 else 128],
            device_index=dev.index,
        )
        require_aot_kernel(
            "mxfp4_grouped_gemm_prefill",
            _PREFILL_GEMM_KEYS[256 if (h % 256) == 0 else 128],
            device_index=dev.index,
        )
        act_op = "situ_and_mul_mxfp8_quant" if activation == "situ" else "silu_and_mul_mxfp8_quant"
        act_key = (
            canonicalize_key(
                dtype="bf16",
                has_linear_beta=(linear_beta is not None),
                swizzled=True,
                has_valid_rows=True,
            )
            if activation == "situ"
            else canonicalize_key(dtype="bf16", swizzled=True, has_valid_rows=True)
        )
        require_aot_kernel(act_op, act_key, device_index=dev.index)
        require_aot_kernel(
            "moe_unpermute_combine",
            _COMBINE_KEYS[(True, residual is not None, topk_weights.dtype)],
            device_index=dev.index,
        )
        return out_t

    m_max = moe_max_padded_tokens(t, top_k, num_local_experts, align=128)
    if m_max > _INT32_MAX:
        raise ValueError(f"mxfp4_moe_prefill: m_max={m_max} exceeds int32 range")
    padded_g_h = (((h // 32) + 3) // 4) * 4
    padded_g_i = (((inter // 32) + 3) // 4) * 4

    # Share disjoint-lifetime scratch buffers across Prefill stages (x_fp8/act_fp8,
    # x_sf/act_sf, fc1/fc2), halving peak VRAM in both eager and CUDA Graph capture.
    fp8_raw = get_workspace("moe_prefill_fp8", m_max * max(h, inter), dev)
    sf_raw = get_workspace("moe_prefill_sf", m_max * max(padded_g_h, padded_g_i), dev)
    bf16_raw = get_workspace("moe_prefill_bf16", m_max * max(2 * inter, h) * 2, dev)

    x_fp8_buf = fp8_raw[: m_max * h].view(torch.float8_e4m3fn).view(m_max, h)
    x_sf_buf = sf_raw[: m_max * padded_g_h].view(m_max, padded_g_h)
    m_idx_buf = get_typed_workspace("moe_prefill_m_idx", m_max, torch.int32, dev)
    off_buf = get_typed_workspace("moe_prefill_offsets", num_local_experts + 1, torch.int32, dev)
    tmap_buf = get_typed_workspace("moe_prefill_tmap", t * top_k, torch.int32, dev).view(t, top_k)
    npad_buf = get_typed_workspace("moe_prefill_npad", 1, torch.int32, dev)

    x_fp8, x_sf, m_indices, _, token_map, num_padded = moe_align_permute_mxfp8(
        x,
        topk_ids,
        num_local_experts,
        expert_offset=expert_offset,
        swizzled=True,
        out_x_fp8=x_fp8_buf,
        out_x_sf=x_sf_buf,
        out_m_indices=m_idx_buf,
        out_expert_offsets=off_buf,
        out_token_map=tmap_buf,
        out_num_padded=npad_buf,
    )

    fc1_buf = bf16_raw[: m_max * 2 * inter * 2].view(torch.bfloat16).view(m_max, 2 * inter)
    fc1 = mxfp4_grouped_gemm_prefill(x_fp8, x_sf, w13_q, w13_sf, m_indices, out=fc1_buf)

    act_fp8_buf = fp8_raw[: m_max * inter].view(torch.float8_e4m3fn).view(m_max, inter)
    act_sf_buf = sf_raw[: m_max * padded_g_i].view(m_max, padded_g_i)
    if activation == "situ":
        act_fp8, act_sf = situ_and_mul_mxfp8_quant(
            fc1,
            beta=beta_f,
            linear_beta=linear_beta,
            swizzled=True,
            out_q=act_fp8_buf,
            out_scale=act_sf_buf,
            num_valid_rows=num_padded,
        )
    else:
        act_fp8, act_sf = silu_and_mul_mxfp8_quant(
            fc1,
            swizzled=True,
            out_q=act_fp8_buf,
            out_scale=act_sf_buf,
            num_valid_rows=num_padded,
        )

    fc2_buf = bf16_raw[: m_max * h * 2].view(torch.bfloat16).view(m_max, h)
    fc2 = mxfp4_grouped_gemm_prefill(act_fp8, act_sf, w2_q, w2_sf, m_indices, out=fc2_buf)
    return moe_unpermute_combine(
        fc2,
        topk_weights,
        token_map=token_map,
        residual=residual,
        routed_scaling_factor=routed_scaling_factor,
        out=out_t,
    )


# ---------------------------------------------------------------------------
# 7. mxfp4_moe_decode (fused Swap-AB tcgen05 Decode routed experts: TP & EP)
# ---------------------------------------------------------------------------


def mxfp4_moe_decode(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    *,
    topk_weights: Optional[torch.Tensor] = None,
    x_sf: Optional[torch.Tensor] = None,
    expert_offset: int = 0,
    num_global_experts: Optional[int] = None,
    activation: str = "situ",
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    combine: bool = True,
    residual: Optional[torch.Tensor] = None,
    routed_scaling_factor: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused Decode routed experts (`MXFP8 x MXFP4` FC1 + SiTU/SiLU + MXFP8 + FC2) on SM103 `tcgen05`."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 2:
        raise ValueError("mxfp4_moe_decode requires 2D CUDA input x [T, H]")
    dev = x.device
    t, h = x.shape
    if h < 128 or (h % 128) != 0 or h > _INT32_MAX or t > _INT32_MAX:
        raise ValueError(f"mxfp4_moe_decode: H={h} must be a positive multiple of 128")
    expert_offset = _check_int("expert_offset", expert_offset, lo=0, hi=_INT32_MAX)
    if not isinstance(combine, bool):
        raise ValueError(f"mxfp4_moe_decode: combine must be bool, got {combine!r}")

    if (
        not isinstance(topk_ids, torch.Tensor)
        or not topk_ids.is_cuda
        or topk_ids.device != dev
        or topk_ids.dtype != torch.int32
        or topk_ids.ndim != 2
        or not topk_ids.is_contiguous()
        or topk_ids.shape[0] != t
        or topk_ids.shape[1] < 1
    ):
        raise ValueError(f"mxfp4_moe_decode: topk_ids must be contiguous CUDA int32 [{t}, K>=1]")
    top_k = topk_ids.shape[1]

    num_local_experts, inter, beta_f, linear_beta_f = _validate_mxfp4_moe_weights_and_act(
        "mxfp4_moe_decode", dev, h, w13_q, w13_sf, w2_q, w2_sf, activation, beta, linear_beta
    )
    min_global_experts = expert_offset + num_local_experts
    if num_global_experts is None:
        e_global = min_global_experts
    else:
        e_global = _check_int(
            "num_global_experts", num_global_experts, lo=min_global_experts, hi=_INT32_MAX
        )

    slots = t * top_k
    max_v_8 = min(slots, num_local_experts) + (slots // 8)
    max_v_32 = min(slots, num_local_experts) + (slots // 32)
    max_tiles = max(inter // 64, h // 128)
    if (
        slots > _INT32_MAX
        or num_local_experts * (2 * inter) > _INT32_MAX
        or num_local_experts * h > _INT32_MAX
        or max_v_32 * 32 > _INT32_MAX
        or max_v_8 * max_tiles > ((1 << 32) - 1) // 6
    ):
        raise ValueError("mxfp4_moe_decode: problem dimensions exceed 32-bit coordinate/scheduler range")

    if combine and topk_weights is None:
        raise ValueError("mxfp4_moe_decode: topk_weights is required when combine=True")
    if not combine and (residual is not None or out is not None):
        raise ValueError("mxfp4_moe_decode: residual and out are only valid when combine=True")

    if x.dtype == torch.bfloat16:
        if x_sf is not None:
            raise ValueError("mxfp4_moe_decode: x_sf must be None when x is bfloat16")
        _check_row_major_2d("mxfp4_moe_decode", "x", x, align_bytes=16, stride_div=8)
    elif x.dtype == torch.float8_e4m3fn:
        if (
            not x.is_contiguous()
            or (t > 0 and (x.data_ptr() & 15) != 0)
            or not isinstance(x_sf, torch.Tensor)
            or not x_sf.is_cuda
            or x_sf.device != dev
            or x_sf.dtype != torch.uint8
            or not x_sf.is_contiguous()
            or x_sf.shape != (t, h // 32)
            or (t > 0 and (x_sf.data_ptr() & 3) != 0)
        ):
            raise ValueError(
                f"mxfp4_moe_decode: pre-quantized mode requires 16B-aligned contiguous float8_e4m3fn x "
                f"and 4B-aligned contiguous uint8 x_sf {(t, h // 32)}"
            )
    else:
        raise ValueError(f"mxfp4_moe_decode: x must be bfloat16 or float8_e4m3fn, got {x.dtype}")

    out_t: Optional[torch.Tensor] = None
    if combine:
        extra_inputs = [x, topk_ids, w13_q, w13_sf, w2_q, w2_sf]
        if x_sf is not None:
            extra_inputs.append(x_sf)
        _, out_t = _validate_combine_tail(
            "mxfp4_moe_decode",
            dev,
            t,
            top_k,
            h,
            topk_weights,  # type: ignore[arg-type]
            residual,
            routed_scaling_factor,
            out,
            extra_inputs,
        )

    fn = require_aot_kernel("mxfp4_moe_decode", _MOE_ACTIVATIONS[activation], device_index=dev.index)

    if t == 0:
        if combine:
            return moe_unpermute_combine(
                torch.empty((0, h), dtype=torch.bfloat16, device=dev),
                topk_weights,  # type: ignore[arg-type]
                token_map=torch.empty((0, top_k), dtype=torch.int32, device=dev),
                residual=residual,
                routed_scaling_factor=routed_scaling_factor,
                out=out_t,
            )
        return (
            torch.empty((0, h), dtype=torch.bfloat16, device=dev),
            torch.empty((0, top_k), dtype=torch.int32, device=dev),
        )

    if x.dtype == torch.bfloat16:
        x_fp8, x_sf_lin = mxfp8_quant(x, swizzled=False)
    else:
        x_fp8, x_sf_lin = x, x_sf  # type: ignore[assignment]

    ws_bytes = mxfp4_moe_decode_workspace_bytes(t, top_k, num_local_experts, h, inter)
    ws = get_workspace("mxfp4_moe_decode_ws", ws_bytes, dev)

    if combine:
        out_slots = get_typed_workspace("mxfp4_moe_decode_slots", slots * h, torch.bfloat16, dev).view(slots, h)
        out_token_map = get_typed_workspace("mxfp4_moe_decode_tmap", slots, torch.int32, dev).view(t, top_k)
    else:
        out_slots = torch.empty((slots, h), dtype=torch.bfloat16, device=dev)
        out_token_map = torch.empty((t, top_k), dtype=torch.int32, device=dev)

    fn(
        x_fp8.view(torch.uint8),
        x_sf_lin,
        topk_ids,
        w13_q,
        w13_sf,
        w2_q,
        w2_sf,
        out_slots,
        out_token_map,
        ws,
        expert_offset,
        e_global,
        beta_f,
        linear_beta_f,
    )

    if not combine:
        return out_slots, out_token_map

    return moe_unpermute_combine(
        out_slots,
        topk_weights,  # type: ignore[arg-type]
        token_map=out_token_map,
        residual=residual,
        routed_scaling_factor=routed_scaling_factor,
        out=out_t,
    )


__all__ = [
    "moe_align_permute_mxfp8",
    "moe_max_padded_tokens",
    "moe_router_gemm",
    "moe_topk_routing",
    "moe_unpermute_combine",
    "mxfp4_grouped_gemm_prefill",
    "mxfp4_moe_decode",
    "mxfp4_moe_prefill",
    "pack_fp32_router_weight_bf16x2",
    "pack_mxfp4_moe_weights",
]
