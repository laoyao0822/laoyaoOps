"""Public single-launch fused MoE Router GEMM + Top-K Routing API (`moe_router_gemm_topk`).

Eliminates intermediate `[M, N]` logits HBM materialization, split-K reduce launches, and
separate `moe_topk_routing` launches, while supporting `max_ctas` SM budgeting so Stage 1
concurrent streams (`lamport_ag || router || routed_down`) never suffer SM starvation.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.moe.router_gemm_topk import (
    moe_router_gemm_topk_counter_bytes,
    moe_router_gemm_topk_workspace_bytes,
)

__all__ = ["moe_router_gemm_topk"]

_INT32_MAX = (1 << 31) - 1
_FLT32_MAX = 3.4028234e38
_SCORING_MODES: dict[str, int] = {"sigmoid": 0, "softmax": 1}
_ROUTER_GEMM_TOPK_KEY: StaticKey = canonicalize_key(dtype="bf16")
_FN_CACHE: dict[Optional[int], Any] = register_kernel_cache({})
_SM_COUNT_CACHE: dict[int, int] = {}
_get_raw_stream = getattr(
    torch._C, "_cuda_getCurrentRawStream", lambda idx: torch.cuda.current_stream(idx).cuda_stream
)
_is_capturing = getattr(
    torch._C, "_cuda_isCurrentStreamCapturing", torch.cuda.is_current_stream_capturing
)
# Per-device pre-zeroed counter slab for CUDA Graph capture so captured graphs get disjoint
# self-resetting counters without inserting a `cudaMemsetAsync` node into the graph.
_GRAPH_COUNTER_SLAB_BYTES = 512 * 1024
_GRAPH_COUNTER_REFILL_THRESH = 128 * 1024
# dev_idx -> [buf, offset, ready_event, alloc_stream_ptr, is_ready]
_GRAPH_COUNTER_SLABS: dict[int, list[Any]] = {}
_PINNED_GRAPH_COUNTER_SLABS: list[torch.Tensor] = []


def _alloc_counters(dev: torch.device, counter_bytes: int) -> torch.Tensor:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    aligned = max(256, (counter_bytes + 255) & ~255)
    cur_stream = _get_raw_stream(dev_idx)
    if _is_capturing():
        entry = _GRAPH_COUNTER_SLABS.get(dev_idx)
        if entry is not None:
            buf, off, _, alloc_stream, is_ready = entry
            if off + aligned <= buf.numel() and (is_ready or cur_stream == alloc_stream):
                entry[1] = off + aligned
                return buf[off : off + counter_bytes]
        return get_workspace("moe_router_gemm_topk_counters", counter_bytes, dev, zero_init=True)

    entry = _GRAPH_COUNTER_SLABS.get(dev_idx)
    if entry is not None and not entry[4] and entry[2].query():
        entry[4] = True
    if entry is None or (entry[0].numel() - entry[1]) < _GRAPH_COUNTER_REFILL_THRESH:
        if entry is not None:
            _PINNED_GRAPH_COUNTER_SLABS.append(entry[0])
        slab = torch.zeros((_GRAPH_COUNTER_SLAB_BYTES,), dtype=torch.uint8, device=dev)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dev_idx))
        _GRAPH_COUNTER_SLABS[dev_idx] = [slab, 0, ev, cur_stream, False]
    return get_workspace("moe_router_gemm_topk_counters", counter_bytes, dev, zero_init=True)


def _get_fn(dev_idx: Optional[int]) -> Any:
    fn = _FN_CACHE.get(dev_idx)
    if fn is None:
        fn = require_aot_kernel("moe_router_gemm_topk", _ROUTER_GEMM_TOPK_KEY, device_index=dev_idx)
        _FN_CACHE[dev_idx] = fn
    return fn


def _get_sm_count(dev_idx: Optional[int]) -> int:
    idx = dev_idx if dev_idx is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _check_int(name: str, val: object, *, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise ValueError(f"moe_router_gemm_topk: {name} must be an int in [{lo}, {hi}], got {val!r}")
    return val


def _check_row_major_2d(name: str, t: torch.Tensor, stride_div: int) -> None:
    if t.ndim != 2 or t.stride(1) != 1 or t.stride(0) < 0:
        raise ValueError(
            f"moe_router_gemm_topk: {name} must be row-major 2D with stride(1)==1 and stride(0)>=0, "
            f"got shape={tuple(t.shape)}, stride={t.stride()}"
        )
    rows, cols = t.shape
    if rows > 1 and cols > 0 and (t.stride(0) % stride_div) != 0:
        raise ValueError(
            f"moe_router_gemm_topk: multi-row {name}.stride(0)={t.stride(0)} must be divisible by {stride_div}"
        )
    if rows > 0 and cols > 0 and (t.data_ptr() & 15) != 0:
        raise ValueError(f"moe_router_gemm_topk: {name} must be 16-byte aligned")


def moe_router_gemm_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    *,
    top_k: int = 16,
    scoring_func: str = "sigmoid",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    is_padding: Optional[torch.Tensor] = None,
    weight_bf16x2: Optional[torch.Tensor] = None,
    max_ctas: Optional[int] = None,
    out_weights: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch SM100/SM103 fused MoE Router GEMM + Top-K Routing.

    Computes exact IEEE FP32 router logits `x [M, K] @ weight [N, K]^T` followed immediately by
    `moe_topk_routing` (`sigmoid`/`softmax`, optional `e_score_correction_bias`, optional grouped
    Top-K, unbiased renormalization, `routed_scaling_factor`, and `is_padding`) in ONE kernel
    launch, with optional `max_ctas` SM budgeting for concurrent stream overlap.
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype is not torch.bfloat16:
        raise ValueError("moe_router_gemm_topk requires CUDA bfloat16 input x")
    dev = x.device
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.device != dev
        or weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("moe_router_gemm_topk requires CUDA bfloat16 or float32 weight on x.device")

    w_is_fp32 = weight.dtype is torch.float32
    _check_row_major_2d("x", x, 8)
    _check_row_major_2d("weight", weight, 4 if w_is_fp32 else 8)

    m, k = x.shape
    n, kw = weight.shape
    if k != kw or n < 1 or n > _INT32_MAX or m > _INT32_MAX or (k & 7) != 0 or k > (_INT32_MAX - 5376):
        raise ValueError(
            f"moe_router_gemm_topk: invalid shapes x={(m, k)}, weight={(n, kw)} "
            f"(requires N >= 1, K == kw, K % 8 == 0)"
        )

    if weight_bf16x2 is not None:
        if not w_is_fp32:
            raise ValueError("moe_router_gemm_topk: weight_bf16x2 is only valid with float32 weight")
        if (
            not isinstance(weight_bf16x2, torch.Tensor)
            or not weight_bf16x2.is_cuda
            or weight_bf16x2.device != dev
            or weight_bf16x2.dtype is not torch.bfloat16
            or weight_bf16x2.shape != (2 * n, k)
            or not weight_bf16x2.is_contiguous()
            or (k > 0 and (weight_bf16x2.data_ptr() & 15) != 0)
        ):
            raise ValueError(
                f"moe_router_gemm_topk: weight_bf16x2 must be 16B-aligned contiguous CUDA bf16 {(2 * n, k)}"
            )
        w_arg = weight_bf16x2
        weight_mode = 1
    else:
        w_arg = weight
        weight_mode = 2 if w_is_fp32 else 0

    top_k = _check_int("top_k", top_k, lo=1, hi=n)
    scoring_mode = _SCORING_MODES.get(scoring_func)
    if scoring_mode is None:
        raise ValueError(
            f"moe_router_gemm_topk: scoring_func must be 'sigmoid' or 'softmax', got {scoring_func!r}"
        )
    if not isinstance(renormalize, bool):
        raise ValueError(f"moe_router_gemm_topk: renormalize must be bool, got {renormalize!r}")
    if isinstance(routed_scaling_factor, bool) or not isinstance(routed_scaling_factor, (int, float)):
        raise ValueError(
            f"moe_router_gemm_topk: routed_scaling_factor must be a finite float, got {routed_scaling_factor!r}"
        )
    scale_f = float(routed_scaling_factor)
    if not (-_FLT32_MAX <= scale_f <= _FLT32_MAX):
        raise ValueError(f"moe_router_gemm_topk: routed_scaling_factor out of FP32 range: {scale_f!r}")

    num_expert_group = _check_int("num_expert_group", num_expert_group, lo=1, hi=n)
    if (n % num_expert_group) != 0:
        raise ValueError(
            f"moe_router_gemm_topk: num_expert_group ({num_expert_group}) must divide N ({n})"
        )
    topk_group = _check_int("topk_group", topk_group, lo=1, hi=num_expert_group)
    if num_expert_group > 1 and topk_group < num_expert_group and top_k > topk_group * (n // num_expert_group):
        raise ValueError(
            f"moe_router_gemm_topk: top_k={top_k} exceeds selected group capacity "
            f"{topk_group * (n // num_expert_group)}"
        )

    max_ctas_i = 0 if max_ctas is None else _check_int("max_ctas", max_ctas, lo=1, hi=_INT32_MAX)

    bias = e_score_correction_bias
    if bias is None:
        bias_mode = 0
        bias_arg = get_dummy_tensor(dev, torch.float32, (1,))
    else:
        if (
            not isinstance(bias, torch.Tensor)
            or not bias.is_cuda
            or bias.device != dev
            or bias.ndim != 1
            or bias.shape[0] != n
            or not bias.is_contiguous()
            or bias.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError(
                f"moe_router_gemm_topk: e_score_correction_bias must be contiguous CUDA 1D [{n}] fp32/bf16"
            )
        bias_mode = 1 if bias.dtype is torch.float32 else 2
        bias_arg = bias

    if is_padding is None:
        pad_elem_bytes = 0
        pad_arg = get_dummy_tensor(dev, torch.uint8, (1,))
    else:
        if (
            not isinstance(is_padding, torch.Tensor)
            or not is_padding.is_cuda
            or is_padding.device != dev
            or is_padding.ndim != 1
            or is_padding.shape[0] != m
            or not is_padding.is_contiguous()
            or is_padding.dtype not in (torch.bool, torch.uint8, torch.int32)
        ):
            raise ValueError(
                f"moe_router_gemm_topk: is_padding must be contiguous CUDA 1D [{m}] bool/uint8/int32"
            )
        if is_padding.dtype is torch.int32 and m > 0 and (is_padding.data_ptr() & 3) != 0:
            raise ValueError("moe_router_gemm_topk: int32 is_padding must be 4-byte aligned")
        pad_elem_bytes = is_padding.element_size()
        pad_arg = is_padding if is_padding.dtype is torch.uint8 else is_padding.view(torch.uint8)

    if out_weights is None:
        out_weights = torch.empty((m, top_k), dtype=torch.float32, device=dev)
    elif (
        not isinstance(out_weights, torch.Tensor)
        or not out_weights.is_cuda
        or out_weights.device != dev
        or out_weights.dtype is not torch.float32
        or out_weights.shape != (m, top_k)
        or not out_weights.is_contiguous()
        or (m > 0 and (out_weights.data_ptr() & 3) != 0)
    ):
        raise ValueError(f"moe_router_gemm_topk: out_weights must be contiguous CUDA fp32 {(m, top_k)}")

    if out_ids is None:
        out_ids = torch.empty((m, top_k), dtype=torch.int32, device=dev)
    elif (
        not isinstance(out_ids, torch.Tensor)
        or not out_ids.is_cuda
        or out_ids.device != dev
        or out_ids.dtype is not torch.int32
        or out_ids.shape != (m, top_k)
        or not out_ids.is_contiguous()
        or (m > 0 and (out_ids.data_ptr() & 3) != 0)
    ):
        raise ValueError(f"moe_router_gemm_topk: out_ids must be contiguous CUDA int32 {(m, top_k)}")

    fn = _get_fn(dev.index)
    if m == 0:
        return out_weights, out_ids

    ws_bytes = moe_router_gemm_topk_workspace_bytes(
        m, n, k, top_k, weight_mode, _get_sm_count(dev.index), max_ctas_i
    )
    ws = get_workspace("moe_router_gemm_topk_ws", max(ws_bytes, 256), dev, zero_init=False)
    tma_ok = (k > 0) and (m <= 1 or x.stride(0) >= k) and (n <= 1 or w_arg.stride(0) >= k)
    counter_bytes = moe_router_gemm_topk_counter_bytes(m, weight_mode, tma_ok)
    counters = _alloc_counters(dev, counter_bytes)
    fn(
        x,
        w_arg,
        bias_arg,
        pad_arg,
        out_weights,
        out_ids,
        ws,
        counters,
        weight_mode,
        bias_mode,
        pad_elem_bytes,
        top_k,
        scoring_mode,
        1 if renormalize else 0,
        scale_f,
        num_expert_group,
        topk_group,
        max_ctas_i,
    )
    return out_weights, out_ids
