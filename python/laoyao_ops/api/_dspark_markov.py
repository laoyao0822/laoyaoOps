"""Public fused Markov head single-step sampling operator API (`dspark_markov_sample_step`).

Dispatches deterministically to the precompiled Blackwell SM100/SM103 standalone CUDA AOT
TVM-FFI kernel (`dspark_markov_sample_step[dtype=bf16]`) with strict Fail-Fast contract
validation, zero silent fallback, zero `cutlass` runtime import, and 100% CUDA Graph safety.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor, get_workspace
from laoyao_ops.kernels.sm100.basic.dspark_markov import dspark_markov_workspace_bytes

_INT32_MAX = (1 << 31) - 1
_MARKOV_KEY: StaticKey = canonicalize_key(dtype="bf16")
_SM_COUNT_CACHE: dict[int, int] = {}
_FN_CACHE: dict[int, Any] = register_kernel_cache({})


def _get_sm_count(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _validate_1d(
    op: str,
    name: str,
    tensor: torch.Tensor,
    batch_size: int,
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    *,
    require_contiguous: bool = True,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{op}: {name} must be a CUDA torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{op}: {name} must be on device {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{op}: {name} must have dtype in {dtypes}, got {tensor.dtype}")
    if tensor.shape != (batch_size,):
        raise ValueError(f"{op}: {name} must have shape ({batch_size},), got {tuple(tensor.shape)}")
    if require_contiguous:
        if not tensor.is_contiguous():
            raise ValueError(f"{op}: {name} must be contiguous")
    elif batch_size > 1 and tensor.stride(0) < 0:
        raise ValueError(f"{op}: {name} must have non-negative stride, got {tensor.stride(0)}")


def dspark_markov_sample_step(
    prev_token_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    base_logits: torch.Tensor,
    *,
    temperatures: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
    pos: Optional[torch.Tensor] = None,
    apply_temperature: bool = True,
    is_drafting: bool = False,
    out_token_ids: Optional[torch.Tensor] = None,
    out_draft_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Markov head single-step sampling kernel returning `[B]` int32 token IDs.

    Computes for each batch row `b in [0, B)` and vocab column `v in [0, V)`:
      1. `emb[b, :] = markov_w1[clamp(prev_token_ids[b], 0, V_in - 1), :]`
      2. `dot = sum_{r=0..R-1} float(emb[b, r]) * float(markov_w2[v, r])` (FP32)
      3. `logit_bf16 = bf16(float(base_logits[b, v]) + dot)` (single RNE round to BF16)
      4. Optionally stores `logit_bf16` to `out_draft_logits[b, v]` (supports in-place
         exact aliasing of `base_logits`, forbids partial overlap).
      5. Samples via exact Murmur3 32-bit Gumbel-noised argmax (or greedy when
         `temperatures is None`, `temperatures[b] <= 0`, or NaN) over `float(logit_bf16)`,
         matching `gumbel_noised_argmax` bit-for-bit (NaN -> `-inf`, lowest-index tie break).

    Always executes the precompiled SM100/SM103 AOT kernel (fail-fast, zero silent fallback,
    zero Host-Device sync, 100% CUDA Graph compatible).
    """
    op = "dspark_markov_sample_step"
    if not isinstance(apply_temperature, bool) or not isinstance(is_drafting, bool):
        raise ValueError(f"{op}: apply_temperature and is_drafting must be bool")

    if not isinstance(base_logits, torch.Tensor) or not base_logits.is_cuda:
        raise ValueError(f"{op}: base_logits must be a CUDA tensor")
    if (
        base_logits.ndim != 2
        or base_logits.dtype != torch.bfloat16
        or base_logits.stride(1) != 1
        or (base_logits.shape[0] > 1 and base_logits.stride(0) < 0)
    ):
        raise ValueError(
            f"{op}: base_logits must be 2D CUDA bfloat16 [B, V] with stride(1)==1 and stride(0)>=0, "
            f"got shape={tuple(base_logits.shape)}, dtype={base_logits.dtype}, stride={base_logits.stride()}"
        )
    dev = base_logits.device
    b, v = base_logits.shape
    if v <= 0 or v > _INT32_MAX:
        raise ValueError(f"{op}: requires 0 < V <= {_INT32_MAX}, got V={v}")
    if b > _INT32_MAX:
        raise ValueError(f"{op}: requires 0 <= B <= {_INT32_MAX}, got B={b}")

    if not isinstance(markov_w1, torch.Tensor) or not markov_w1.is_cuda or markov_w1.device != dev:
        raise ValueError(f"{op}: markov_w1 must be a CUDA tensor on {dev}")
    if markov_w1.ndim != 2 or markov_w1.dtype != torch.bfloat16 or not markov_w1.is_contiguous():
        raise ValueError(
            f"{op}: markov_w1 must be contiguous 2D bfloat16 [V_in, R], "
            f"got shape={tuple(markov_w1.shape)}, dtype={markov_w1.dtype}, contiguous={markov_w1.is_contiguous()}"
        )
    v_in, r = markov_w1.shape
    if v_in <= 0 or v_in > _INT32_MAX:
        raise ValueError(f"{op}: requires 0 < V_in <= {_INT32_MAX}, got V_in={v_in}")
    if r <= 0 or (r % 8) != 0 or r > _INT32_MAX:
        raise ValueError(f"{op}: requires R > 0, R % 8 == 0, R <= {_INT32_MAX}, got R={r}")
    if (markov_w1.data_ptr() & 15) != 0:
        raise ValueError(f"{op}: markov_w1 must be 16-byte aligned")

    if not isinstance(markov_w2, torch.Tensor) or not markov_w2.is_cuda or markov_w2.device != dev:
        raise ValueError(f"{op}: markov_w2 must be a CUDA tensor on {dev}")
    if (
        markov_w2.ndim != 2
        or markov_w2.dtype != torch.bfloat16
        or not markov_w2.is_contiguous()
        or markov_w2.shape != (v, r)
    ):
        raise ValueError(
            f"{op}: markov_w2 must be contiguous 2D bfloat16 ({v}, {r}), "
            f"got shape={tuple(markov_w2.shape)}, dtype={markov_w2.dtype}, contiguous={markov_w2.is_contiguous()}"
        )
    if (markov_w2.data_ptr() & 15) != 0:
        raise ValueError(f"{op}: markov_w2 must be 16-byte aligned")

    _validate_1d(
        op,
        "prev_token_ids",
        prev_token_ids,
        b,
        (torch.int32, torch.int64),
        dev,
        require_contiguous=False,
    )

    if temperatures is None:
        if seeds is not None:
            _validate_1d(op, "seeds", seeds, b, (torch.int64,), dev)
        if pos is not None:
            _validate_1d(op, "pos", pos, b, (torch.int32, torch.int64), dev)
        temp_arg = get_dummy_tensor(dev, torch.float32)
        seeds_arg = get_dummy_tensor(dev, torch.int64)
        pos_arg = seeds_arg
        has_temp = 0
    else:
        _validate_1d(op, "temperatures", temperatures, b, (torch.float32,), dev)
        if seeds is None or pos is None:
            raise ValueError(f"{op}: seeds and pos are required when temperatures is not None")
        _validate_1d(op, "seeds", seeds, b, (torch.int64,), dev)
        _validate_1d(op, "pos", pos, b, (torch.int32, torch.int64), dev)
        temp_arg, seeds_arg, pos_arg, has_temp = temperatures, seeds, pos, 1

    if out_token_ids is None:
        out_tok = torch.empty((b,), dtype=torch.int32, device=dev)
    else:
        _validate_1d(op, "out_token_ids", out_token_ids, b, (torch.int32,), dev)
        out_tok = out_token_ids

    if out_draft_logits is None:
        out_logits_arg = get_dummy_tensor(dev, torch.bfloat16, (1, 1))
        has_out_logits = 0
    else:
        if (
            not isinstance(out_draft_logits, torch.Tensor)
            or not out_draft_logits.is_cuda
            or out_draft_logits.device != dev
            or out_draft_logits.ndim != 2
            or out_draft_logits.dtype != torch.bfloat16
            or out_draft_logits.shape != (b, v)
            or out_draft_logits.stride(1) != 1
            or (b > 1 and out_draft_logits.stride(0) < v)
        ):
            raise ValueError(
                f"{op}: out_draft_logits must be 2D CUDA bfloat16 ({b}, {v}) with stride(1)==1 "
                f"and non-overlapping rows (stride(0) >= {v} when B > 1)"
            )
        out_logits_arg = out_draft_logits
        has_out_logits = 1

    dev_idx = dev.index
    aot_fn = _FN_CACHE.get(dev_idx)
    if aot_fn is None:
        aot_fn = require_aot_kernel(op, _MARKOV_KEY, device_index=dev_idx)
        _FN_CACHE[dev_idx] = aot_fn
    if b == 0:
        return out_tok

    ws_bytes = dspark_markov_workspace_bytes(b, v, r, _get_sm_count(dev))
    ws = (
        get_workspace("dspark_markov_sample_step", ws_bytes, dev)
        if ws_bytes > 0
        else get_dummy_tensor(dev, torch.uint8)
    )
    aot_fn(
        prev_token_ids,
        markov_w1,
        markov_w2,
        base_logits,
        temp_arg,
        seeds_arg,
        pos_arg,
        out_tok,
        out_logits_arg,
        ws,
        has_temp,
        has_out_logits,
        int(apply_temperature),
        int(is_drafting),
    )
    return out_tok


__all__ = ["dspark_markov_sample_step"]
