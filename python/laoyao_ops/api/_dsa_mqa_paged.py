"""Public API for Blackwell SM100/SM103 DSA Indexer Paged Decode & Verify MQA Logits."""

from __future__ import annotations

from typing import Optional

import torch

from laoyao_ops._core.dtypes import KVCacheFormat
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_typed_workspace

__all__ = ["dsa_indexer_mqa_logits_paged"]

_OP_NAME = "dsa_indexer_mqa_logits_paged"
_DSA_HEAD_DIM = 128

_FORMAT_KEYS: dict[KVCacheFormat, StaticKey] = {
    KVCacheFormat.FP8_E4M3: canonicalize_key(kv_format="fp8_e4m3"),
    KVCacheFormat.MXFP4: canonicalize_key(kv_format="mxfp4"),
}


def _resolve_kv_format(
    q: torch.Tensor, kv_cache: torch.Tensor, kv_format: Optional[KVCacheFormat | str]
) -> KVCacheFormat:
    if kv_format is not None:
        fmt = KVCacheFormat(kv_format)
        if fmt not in _FORMAT_KEYS:
            raise ValueError(
                f"{_OP_NAME}: kv_format must be KVCacheFormat.FP8_E4M3 or KVCacheFormat.MXFP4, got {fmt!r}"
            )
        return fmt
    if q.dtype == torch.float8_e4m3fn:
        return KVCacheFormat.FP8_E4M3
    if q.dtype == torch.uint8 and kv_cache.shape[-1] == 68:
        return KVCacheFormat.MXFP4
    raise ValueError(
        f"{_OP_NAME}: cannot infer kv_format from q.dtype={q.dtype} and kv_cache.shape={tuple(kv_cache.shape)}; "
        f"pass kv_format explicitly (KVCacheFormat.FP8_E4M3 or KVCacheFormat.MXFP4)"
    )


def _split_bq(t: torch.Tensor, b_size: int, q_len: int) -> torch.Tensor:
    """Zero-copy split of dim 0 `[B*Q, ...]` -> `[B, Q, ...]` preserving arbitrary row stride."""
    if b_size == 0:
        return torch.empty((0, q_len, *t.shape[1:]), dtype=t.dtype, device=t.device)
    s0 = t.stride(0)
    return torch.as_strided(
        t,
        (b_size, q_len, *t.shape[1:]),
        (q_len * s0, s0, *t.stride()[1:]),
        storage_offset=t.storage_offset(),
    )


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


def dsa_indexer_mqa_logits_paged(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    kv_format: Optional[KVCacheFormat | str] = None,
    next_n: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    mx_scale: bool = True,
    causal_verify: bool = True,
    per_token_seq_lens: Optional[torch.Tensor] = None,
    clean_logits: bool = True,
    skip_short_threshold: int = 0,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
    out_tops: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DSA Indexer Paged Decode & Verify MQA Logits (`tcgen05` SM103 FP8 E4M3 & MXFP4).

    Computes per-token indexer logits over a paged block-planar KV cache:
      - `KVCacheFormat.FP8_E4M3` (`entry_bytes=132`, `D=128`):
        `logits[b*Q + t, k] = k_scale[k] * sum_h(relu(q[b, t, h] . k[k]) * weights[b, t, h])`
      - `KVCacheFormat.MXFP4` (`entry_bytes=68`, `D=128`, packed E2M1 + UE8M0x4):
        `logits[b*Q + t, k] = sum_h(relu(dequant(q, q_scales)[b, t, h] . dequant(k, k_scales)[k]) * weights[b, t, h])`

    Verify-token packing packs all `Q` verify tokens of a request into `N = Q * 32` `tcgen05`
    columns (`1 <= Q <= 8`, and general `Q > 8` via chunks of 8) so each KV page is read from
    HBM only once across all verify tokens.

    Args:
        q: Query tensor on CUDA:
            - FP8: `[B, Q, H, 128]` or `[B*Q, H, 128]` `torch.float8_e4m3fn`
            - MXFP4: `[B, Q, H, 64]` or `[B*Q, H, 64]` `torch.uint8` (packed E2M1)
        kv_cache: Block-planar paged KV cache `[num_blocks, block_size, entry_bytes]` (or
            `[num_blocks, block_size, 1, entry_bytes]`) `torch.uint8` with arbitrary
            `block_stride_bytes = kv_cache.stride(0)`.
            For page `p` (`block_start = p * block_stride_bytes`):
              - FP8 (`entry_bytes=132`): data at `block_start + tok*128`, scales at
                `block_start + block_size*128 + tok*4` (`int32` UE8M0x4 when `mx_scale=True`,
                else `float32`).
              - MXFP4 (`entry_bytes=68`): data at `block_start + tok*64`, scales at
                `block_start + block_size*64 + tok*4` (`int32` UE8M0x4).
        weights: Head weights `[B, Q, H]` or `[B*Q, H]` (`torch.float32`, or `torch.bfloat16`).
        context_lens: `[B]` `int32` total context length `L_b` per request (including the `Q`
            tokens; when `causal_verify=True`, token `q_idx in [0, Q)` attends to
            `[0, max(L_b - Q + 1 + q_idx, 0))`). May also be 2D `[B, Q]` `int32` for direct
            per-token lengths when `per_token_seq_lens` is `None`.
        block_table: `[B, max_num_blocks]` `int32` logical-to-physical block IDs (block 0 is
            a safe padding sink).
        q_scales: Required for `KVCacheFormat.MXFP4`: `[B, Q, H]` or `[B*Q, H]` `int32`
            (4 packed UE8M0 bytes per head). Must be `None` for `KVCacheFormat.FP8_E4M3`.
        kv_format: `KVCacheFormat.MXFP4` or `KVCacheFormat.FP8_E4M3` (inferred from `q.dtype`
            and `kv_cache.shape[-1]` if omitted).
        next_n: Optional explicit `Q` (number of decode/verify tokens per request) when `q` is
            passed in flattened 3D `[B*Q, H, row_bytes]` form.
        max_seqlen_k: Output column width `max_logits_len` when `out` is `None`. Defaults to
            `out.shape[1]` if `out` is provided, else `block_table.shape[1] * block_size`.
        mx_scale: For `FP8_E4M3` cache: `True` interprets the 4-byte key scale word as packed
            UE8M0x4 (`int32`, per-token exponent in low byte); `False` interprets it as `float32`.
        causal_verify: When `context_lens` is 1D `[B]` and `per_token_seq_lens` is `None`,
            `True` applies causal verify end `max(L_b - Q + 1 + q_idx, 0)`; `False` uses `max(L_b, 0)`.
        per_token_seq_lens: Optional `[B, Q]` or `[B*Q]` `int32` explicit per-token valid key
            lengths (overrides `context_lens` / `causal_verify`).
        clean_logits: If `True`, writes `-inf` to all keys `>= valid_len` (and `0` to masked
            8-key maxima in `out_tops`).
        skip_short_threshold: If `> 0`, requests whose max valid length `<= skip_short_threshold`
            are skipped completely (short-context bypass).
        out_dtype: `torch.float32` (default when `out is None`) or `torch.bfloat16`.
        out: Optional preallocated output `[B * Q, max_logits_len]` (`float32` or `bfloat16`).
        out_tops: Optional preallocated order-preserving 8-key max table
            `[B * Q, cdiv(max_logits_len, 8)]` `torch.uint16`.

    Returns:
        Logits tensor of shape `[B * Q, max_logits_len]` with dtype `out_dtype`.
    """
    dev = q.device
    if dev.type != "cuda":
        raise ValueError(f"{_OP_NAME}: expected CUDA tensors, got device={dev}")

    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        kv_view = kv_cache.squeeze(2)
    elif kv_cache.ndim == 3:
        kv_view = kv_cache
    else:
        raise ValueError(
            f"{_OP_NAME}: kv_cache must be 3D [num_blocks, block_size, entry_bytes] "
            f"(or 4D with dim2==1), got shape={tuple(kv_cache.shape)}"
        )
    if kv_view.dtype != torch.uint8:
        raise ValueError(f"{_OP_NAME}: kv_cache must be uint8, got {kv_view.dtype}")

    fmt = _resolve_kv_format(q, kv_view, kv_format)
    is_fp4 = fmt == KVCacheFormat.MXFP4
    row_bytes = (_DSA_HEAD_DIM // 2) if is_fp4 else _DSA_HEAD_DIM
    entry_bytes = row_bytes + 4

    if is_fp4:
        if q.dtype != torch.uint8:
            raise ValueError(f"{_OP_NAME}: MXFP4 requires uint8 q, got {q.dtype}")
        if q_scales is None:
            raise ValueError(f"{_OP_NAME}: MXFP4 requires q_scales (int32 UE8M0x4)")
    else:
        if q.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{_OP_NAME}: FP8_E4M3 requires float8_e4m3fn q, got {q.dtype}")
        if q_scales is not None:
            raise ValueError(f"{_OP_NAME}: FP8_E4M3 does not accept q_scales (must be None)")

    num_blocks, block_size, kv_eb = kv_view.shape
    if num_blocks < 1 or block_size < 1 or kv_eb != entry_bytes:
        raise ValueError(
            f"{_OP_NAME}: kv_cache must have shape [>=1, >=1, {entry_bytes}], got {tuple(kv_view.shape)}"
        )
    if kv_view.stride(2) != 1 or (block_size > 1 and kv_view.stride(1) != entry_bytes):
        raise ValueError(
            f"{_OP_NAME}: kv_cache inner strides must be (..., {entry_bytes}, 1), got {kv_view.stride()}"
        )
    if num_blocks > 1 and kv_view.stride(0) < block_size * entry_bytes:
        raise ValueError(
            f"{_OP_NAME}: kv_cache.stride(0)={kv_view.stride(0)} < block_size*entry_bytes={block_size * entry_bytes}"
        )

    if block_table.ndim != 2 or block_table.dtype != torch.int32:
        raise ValueError(
            f"{_OP_NAME}: block_table must be 2D int32 [B, max_num_blocks], "
            f"got shape={tuple(block_table.shape)}, dtype={block_table.dtype}"
        )
    b_size, max_num_blocks = block_table.shape
    if max_num_blocks > 1 and block_table.stride(1) != 1:
        raise ValueError(f"{_OP_NAME}: block_table.stride(1) must be 1, got {block_table.stride()}")

    # Resolve (B, Q, H) and normalize q to 4D [B, Q, H, row_bytes] uint8 without copies.
    if q.ndim == 4:
        if q.shape[0] != b_size or q.shape[3] != row_bytes:
            raise ValueError(
                f"{_OP_NAME}: 4D q must have shape ({b_size}, Q, H, {row_bytes}), got {tuple(q.shape)}"
            )
        q_len, num_heads = q.shape[1], q.shape[2]
        if next_n is not None and next_n != q_len:
            raise ValueError(f"{_OP_NAME}: next_n={next_n} mismatches q.shape[1]={q_len}")
        if q.stride(3) != 1 or (num_heads > 1 and q.stride(2) != row_bytes):
            raise ValueError(f"{_OP_NAME}: 4D q inner strides must be (..., {row_bytes}, 1), got {q.stride()}")
        q_u8_4d = q.view(torch.uint8)
    elif q.ndim == 3:
        if q.shape[2] != row_bytes:
            raise ValueError(f"{_OP_NAME}: 3D q must have last dim {row_bytes}, got {tuple(q.shape)}")
        total_rows, num_heads = q.shape[0], q.shape[1]
        if next_n is not None:
            if next_n < 1:
                raise ValueError(f"{_OP_NAME}: next_n must be >= 1, got {next_n}")
            if total_rows != b_size * next_n:
                raise ValueError(
                    f"{_OP_NAME}: 3D q.shape[0]={total_rows} != B*next_n={b_size * next_n}"
                )
            q_len = next_n
        elif b_size == 0:
            if total_rows != 0:
                raise ValueError(f"{_OP_NAME}: q.shape[0]={total_rows} must be 0 when B=0")
            q_len = 1
        else:
            if total_rows % b_size != 0:
                raise ValueError(
                    f"{_OP_NAME}: 3D q.shape[0]={total_rows} is not divisible by B={b_size}"
                )
            q_len = total_rows // b_size
        if q.stride(2) != 1 or (num_heads > 1 and q.stride(1) != row_bytes):
            raise ValueError(f"{_OP_NAME}: 3D q inner strides must be (..., {row_bytes}, 1), got {q.stride()}")
        q_u8_4d = _split_bq(q.view(torch.uint8), b_size, q_len)
    else:
        raise ValueError(f"{_OP_NAME}: q must be 3D or 4D, got ndim={q.ndim}")

    if q_len < 1 or num_heads < 1:
        raise ValueError(f"{_OP_NAME}: Q and H must be >= 1, got Q={q_len}, H={num_heads}")

    # Normalize weights to 3D [B, Q, H].
    if weights.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{_OP_NAME}: weights must be float32 or bfloat16, got {weights.dtype}")
    if weights.ndim == 3:
        if weights.shape != (b_size, q_len, num_heads):
            raise ValueError(
                f"{_OP_NAME}: 3D weights must have shape ({b_size}, {q_len}, {num_heads}), "
                f"got {tuple(weights.shape)}"
            )
        w_3d = weights
    elif weights.ndim == 2:
        if weights.shape != (b_size * q_len, num_heads):
            raise ValueError(
                f"{_OP_NAME}: 2D weights must have shape ({b_size * q_len}, {num_heads}), "
                f"got {tuple(weights.shape)}"
            )
        w_3d = _split_bq(weights, b_size, q_len)
    else:
        raise ValueError(f"{_OP_NAME}: weights must be 2D or 3D, got ndim={weights.ndim}")
    if num_heads > 1 and w_3d.stride(2) != 1:
        raise ValueError(f"{_OP_NAME}: weights innermost stride must be 1, got {w_3d.stride()}")

    # Normalize q_scales to 3D [B, Q, H] int32 for MXFP4.
    if is_fp4:
        assert q_scales is not None
        if q_scales.dtype != torch.int32:
            raise ValueError(f"{_OP_NAME}: q_scales must be int32, got {q_scales.dtype}")
        if q_scales.ndim == 3:
            if q_scales.shape != (b_size, q_len, num_heads):
                raise ValueError(
                    f"{_OP_NAME}: 3D q_scales must have shape ({b_size}, {q_len}, {num_heads}), "
                    f"got {tuple(q_scales.shape)}"
                )
            qsc_3d = q_scales
        elif q_scales.ndim == 2:
            if q_scales.shape != (b_size * q_len, num_heads):
                raise ValueError(
                    f"{_OP_NAME}: 2D q_scales must have shape ({b_size * q_len}, {num_heads}), "
                    f"got {tuple(q_scales.shape)}"
                )
            qsc_3d = _split_bq(q_scales, b_size, q_len)
        else:
            raise ValueError(f"{_OP_NAME}: q_scales must be 2D or 3D, got ndim={q_scales.ndim}")
        if num_heads > 1 and qsc_3d.stride(2) != 1:
            raise ValueError(f"{_OP_NAME}: q_scales innermost stride must be 1, got {qsc_3d.stride()}")
    else:
        qsc_3d = get_typed_workspace("dsa_mqa_paged_dummy_i32", 1, torch.int32, dev)

    # Normalize context_lens / per_token_seq_lens.
    if per_token_seq_lens is not None:
        if per_token_seq_lens.dtype != torch.int32:
            raise ValueError(
                f"{_OP_NAME}: per_token_seq_lens must be int32, got {per_token_seq_lens.dtype}"
            )
        if per_token_seq_lens.ndim == 2 and per_token_seq_lens.shape == (b_size, q_len):
            ptl_2d = per_token_seq_lens
        elif per_token_seq_lens.ndim == 1 and per_token_seq_lens.shape == (b_size * q_len,):
            ptl_2d = _split_bq(per_token_seq_lens, b_size, q_len)
        else:
            raise ValueError(
                f"{_OP_NAME}: per_token_seq_lens must have shape ({b_size}, {q_len}) or "
                f"({b_size * q_len},), got {tuple(per_token_seq_lens.shape)}"
            )
        if q_len > 1 and ptl_2d.stride(1) != 1:
            raise ValueError(f"{_OP_NAME}: per_token_seq_lens stride(1) must be 1, got {ptl_2d.stride()}")
        ctx_arg = get_typed_workspace("dsa_mqa_paged_dummy_i32", 1, torch.int32, dev)
        ptl_arg = ptl_2d
        use_ptl = 1
    elif context_lens.ndim == 2:
        if context_lens.dtype != torch.int32 or context_lens.shape != (b_size, q_len):
            raise ValueError(
                f"{_OP_NAME}: 2D context_lens must be int32 ({b_size}, {q_len}), "
                f"got shape={tuple(context_lens.shape)}, dtype={context_lens.dtype}"
            )
        if q_len > 1 and context_lens.stride(1) != 1:
            raise ValueError(f"{_OP_NAME}: 2D context_lens stride(1) must be 1, got {context_lens.stride()}")
        ctx_arg = get_typed_workspace("dsa_mqa_paged_dummy_i32", 1, torch.int32, dev)
        ptl_arg = context_lens
        use_ptl = 1
    elif context_lens.ndim == 1:
        if context_lens.dtype != torch.int32 or context_lens.shape != (b_size,):
            raise ValueError(
                f"{_OP_NAME}: 1D context_lens must be int32 ({b_size},), "
                f"got shape={tuple(context_lens.shape)}, dtype={context_lens.dtype}"
            )
        if b_size > 1 and context_lens.stride(0) != 1:
            raise ValueError(f"{_OP_NAME}: context_lens must be contiguous, got stride={context_lens.stride()}")
        ctx_arg = context_lens
        ptl_arg = get_typed_workspace("dsa_mqa_paged_dummy_i32", 1, torch.int32, dev)
        use_ptl = 0
    else:
        raise ValueError(f"{_OP_NAME}: context_lens must be 1D or 2D, got ndim={context_lens.ndim}")

    # Resolve out_dtype and max_logits_len.
    if out is not None:
        if out.ndim != 2 or out.shape[0] != b_size * q_len:
            raise ValueError(
                f"{_OP_NAME}: out must be 2D ({b_size * q_len}, max_logits_len), got {tuple(out.shape)}"
            )
        if out.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{_OP_NAME}: out dtype must be float32 or bfloat16, got {out.dtype}")
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(f"{_OP_NAME}: out.dtype={out.dtype} mismatches out_dtype={out_dtype}")
        if max_seqlen_k is not None and out.shape[1] != max_seqlen_k:
            raise ValueError(
                f"{_OP_NAME}: out.shape[1]={out.shape[1]} mismatches max_seqlen_k={max_seqlen_k}"
            )
        if (out.shape[1] > 1 and out.stride(1) != 1) or out.stride(0) < 0 or (
            b_size * q_len > 1 and out.stride(0) < out.shape[1]
        ):
            raise ValueError(f"{_OP_NAME}: out must be row-major with non-overlapping rows, got {out.stride()}")
        max_logits_len = out.shape[1]
        out_buf = out
    else:
        resolved_dtype = torch.float32 if out_dtype is None else out_dtype
        if resolved_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{_OP_NAME}: out_dtype must be float32 or bfloat16, got {resolved_dtype}")
        max_logits_len = (max_num_blocks * block_size) if max_seqlen_k is None else int(max_seqlen_k)
        if max_logits_len < 0:
            raise ValueError(f"{_OP_NAME}: max_seqlen_k must be >= 0, got {max_logits_len}")
        out_buf = torch.empty((b_size * q_len, max_logits_len), dtype=resolved_dtype, device=dev)

    tops_cols = (max_logits_len + 7) // 8
    if out_tops is not None:
        if out_tops.ndim != 2 or out_tops.dtype != torch.uint16 or out_tops.shape != (b_size * q_len, tops_cols):
            raise ValueError(
                f"{_OP_NAME}: out_tops must be uint16 ({b_size * q_len}, {tops_cols}), "
                f"got shape={tuple(out_tops.shape)}, dtype={out_tops.dtype}"
            )
        if (tops_cols > 1 and out_tops.stride(1) != 1) or out_tops.stride(0) < 0 or (
            b_size * q_len > 1 and out_tops.stride(0) < tops_cols
        ):
            raise ValueError(
                f"{_OP_NAME}: out_tops must be row-major with non-overlapping rows, got {out_tops.stride()}"
            )
        tops_arg = out_tops.view(torch.int16)
        has_tops = 1
    else:
        tops_arg = get_typed_workspace("dsa_mqa_paged_dummy_i16", 1, torch.int16, dev)
        has_tops = 0

    if skip_short_threshold < 0:
        raise ValueError(f"{_OP_NAME}: skip_short_threshold must be >= 0, got {skip_short_threshold}")

    # Validate same CUDA device across all input/output tensors.
    inputs = [q_u8_4d, kv_view, w_3d, block_table]
    if is_fp4:
        inputs.append(qsc_3d)
    inputs.append(ptl_arg if use_ptl else ctx_arg)

    for t in inputs:
        if t.device != dev:
            raise ValueError(f"{_OP_NAME}: all tensors must be on {dev}, got {t.device}")
    if out_buf.device != dev:
        raise ValueError(f"{_OP_NAME}: out must be on {dev}, got {out_buf.device}")
    if out_tops is not None and out_tops.device != dev:
        raise ValueError(f"{_OP_NAME}: out_tops must be on {dev}, got {out_tops.device}")

    if out is not None:
        for inp in inputs:
            if _buffers_overlap(out_buf, inp):
                raise ValueError(f"{_OP_NAME}: out must not alias input tensors")
    if out_tops is not None:
        if _buffers_overlap(out_tops, out_buf):
            raise ValueError(f"{_OP_NAME}: out_tops must not overlap out")
        for inp in inputs:
            if _buffers_overlap(out_tops, inp):
                raise ValueError(f"{_OP_NAME}: out_tops must not alias input tensors")

    fn = require_aot_kernel(_OP_NAME, _FORMAT_KEYS[fmt], device_index=dev.index)
    if b_size == 0 or max_logits_len == 0:
        return out_buf

    fn(
        q_u8_4d,
        qsc_3d,
        kv_view,
        w_3d,
        ctx_arg,
        ptl_arg,
        block_table,
        out_buf,
        tops_arg,
        1 if mx_scale else 0,
        1 if causal_verify else 0,
        use_ptl,
        1 if clean_logits else 0,
        has_tops,
        int(skip_short_threshold),
    )
    return out_buf
