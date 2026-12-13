"""Pure PyTorch FP32-compute mathematical reference for `paged_gqa_fwd`."""

from __future__ import annotations

from typing import Optional, Union

import torch

__all__ = ["paged_gqa_fwd_ref"]


def _as_strided_kv_4d(
    t: torch.Tensor,
    block_stride: Optional[int],
) -> torch.Tensor:
    """Reinterpret 4D `[num_blocks, P, H_kv, D]` tensor with an explicit element `block_stride`."""
    if block_stride is None or block_stride == t.stride(0):
        return t
    return torch.as_strided(
        t,
        size=t.shape,
        stride=(int(block_stride), t.stride(1), t.stride(2), t.stride(3)),
        storage_offset=t.storage_offset(),
    )


def paged_gqa_fwd_ref(
    q: torch.Tensor,
    kv_cache: Optional[torch.Tensor] = None,
    *,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    sm_scale: Optional[float] = None,
    k_scale: Optional[Union[torch.Tensor, float]] = None,
    v_scale: Optional[Union[torch.Tensor, float]] = None,
    sliding_window: Optional[int] = None,
    causal: bool = True,
    page_size: Optional[int] = None,
    block_stride: Optional[int] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    out_lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Exact FP32-accumulation PyTorch mathematical ground truth for `paged_gqa_fwd`."""
    del max_q_len  # host launch hint unused in mathematical reference
    dev = q.device
    head_dim = q.size(-1)
    scale = float(head_dim**-0.5 if sm_scale is None else sm_scale)
    win = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0

    b_size = seq_lens.size(0)
    is_4d = q.ndim == 4
    is_varlen = cu_seqlens_q is not None
    if is_4d:
        q_len_uniform = q.size(1)
        num_q_heads = q.size(2)
        t_total = b_size * q_len_uniform
        out_shape: tuple[int, ...] = (b_size, q_len_uniform, num_q_heads, head_dim)
        lse_shape: tuple[int, ...] = (b_size, q_len_uniform, num_q_heads)
    else:
        t_total = q.size(0)
        num_q_heads = q.size(1)
        q_len_uniform = 0 if (is_varlen or b_size == 0) else (t_total // b_size)
        out_shape = (t_total, num_q_heads, head_dim)
        lse_shape = (t_total, num_q_heads)

    out_t = torch.zeros(out_shape, dtype=torch.bfloat16, device=dev) if out is None else out
    lse_t: Optional[torch.Tensor] = (
        (
            torch.full(lse_shape, float("-inf"), dtype=torch.float32, device=dev)
            if out_lse is None
            else out_lse
        )
        if return_lse
        else None
    )

    if b_size == 0 or t_total == 0:
        return (out_t, lse_t) if return_lse else out_t

    if kv_cache is not None:
        k_4d = _as_strided_kv_4d(kv_cache.select(1, 0), block_stride)
        v_4d = _as_strided_kv_4d(kv_cache.select(1, 1), block_stride)
    else:
        assert k_cache is not None and v_cache is not None
        k_4d = _as_strided_kv_4d(k_cache, block_stride)
        v_4d = _as_strided_kv_4d(v_cache, block_stride)

    if k_4d.dtype == torch.uint8:
        k_4d = k_4d.view(torch.float8_e4m3fn)
    if v_4d.dtype == torch.uint8:
        v_4d = v_4d.view(torch.float8_e4m3fn)
    ks_f = (
        1.0
        if k_scale is None
        else (float(k_scale.item()) if isinstance(k_scale, torch.Tensor) else float(k_scale))
    )
    vs_f = (
        1.0
        if v_scale is None
        else (float(v_scale.item()) if isinstance(v_scale, torch.Tensor) else float(v_scale))
    )

    eff_page_size = k_4d.size(1) if page_size is None else int(page_size)
    num_kv_heads = k_4d.size(2)
    gqa = num_q_heads // num_kv_heads
    max_blocks = block_table.size(1)

    seq_lens_cpu = seq_lens.cpu().tolist()
    cu_q_cpu = cu_seqlens_q.cpu().tolist() if is_varlen and cu_seqlens_q is not None else None

    for b in range(b_size):
        if is_varlen:
            assert cu_q_cpu is not None
            bos = int(cu_q_cpu[b])
            eos = int(cu_q_cpu[b + 1])
            q_len = max(0, eos - bos)
            if q_len == 0:
                continue
            q_req = q[bos:eos].float()  # [q_len, H_q, D]
        elif is_4d:
            q_len = q_len_uniform
            bos = b * q_len
            q_req = q[b].float()  # [q_len, H_q, D]
        else:
            q_len = q_len_uniform
            bos = b * q_len
            q_req = q[bos : bos + q_len].float()  # [q_len, H_q, D]

        kv_len = max(0, int(seq_lens_cpu[b]))
        eff_kv = min(kv_len, max_blocks * eff_page_size)

        if kv_len <= 0 or eff_kv <= 0:
            if is_4d:
                out_t[b].zero_()
                if lse_t is not None:
                    lse_t[b].fill_(float("-inf"))
            else:
                out_t[bos : bos + q_len].zero_()
                if lse_t is not None:
                    lse_t[bos : bos + q_len].fill_(float("-inf"))
            continue

        # Compute exact union span across this request so we never touch out-of-window blocks
        q_pos_first = kv_len - q_len
        q_pos_last = kv_len - 1
        req_lo = max(0, q_pos_first - win + 1) if win > 0 else 0
        if causal:
            req_hi = min(eff_kv, q_pos_last + 1)
        elif win > 0:
            req_hi = min(eff_kv, q_pos_last + win)
        else:
            req_hi = eff_kv

        if req_lo >= req_hi:
            if is_4d:
                out_t[b].zero_()
                if lse_t is not None:
                    lse_t[b].fill_(float("-inf"))
            else:
                out_t[bos : bos + q_len].zero_()
                if lse_t is not None:
                    lse_t[bos : bos + q_len].fill_(float("-inf"))
            continue

        k_indices = torch.arange(req_lo, req_hi, device=dev, dtype=torch.int64)
        l_blk = torch.div(k_indices, eff_page_size, rounding_mode="floor")
        t_off = k_indices - l_blk * eff_page_size
        p_blk = block_table[b, l_blk].to(torch.int64)
        valid_k = p_blk >= 0
        p_blk_safe = p_blk.clamp(min=0)

        # Gather [span, H_kv, D] in FP32, apply FP8 scales, and zero any invalid (-1) slots
        k_span = k_4d[p_blk_safe, t_off].float() * ks_f  # [span, H_kv, D]
        v_span = v_4d[p_blk_safe, t_off].float() * vs_f  # [span, H_kv, D]
        if not bool(valid_k.all().item()):
            zero_kv = torch.zeros_like(k_span)
            k_span = torch.where(valid_k[:, None, None], k_span, zero_kv)
            v_span = torch.where(valid_k[:, None, None], v_span, zero_kv)

        # Compute attention in FP32 (chunked along q_len to bound peak memory on long prefills)
        k_pos_vec = k_indices.unsqueeze(0)  # [1, span]
        out_f32_full = torch.empty((q_len, num_q_heads, head_dim), dtype=torch.float32, device=dev)
        lse_f32_full = (
            torch.empty((q_len, num_q_heads), dtype=torch.float32, device=dev)
            if lse_t is not None
            else None
        )

        q_chunk = 512
        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            qc = q1 - q0
            q_grp = q_req[q0:q1].view(qc, num_kv_heads, gqa, head_dim)
            scores = torch.einsum("qkgd,skd->kqgs", q_grp, k_span) * scale

            q_pos_col = (torch.arange(q0, q1, device=dev, dtype=torch.int64) + (kv_len - q_len)).unsqueeze(1)
            mask = valid_k.unsqueeze(0).expand(qc, -1)
            if causal:
                mask = mask & (k_pos_vec <= q_pos_col)
            if win > 0:
                mask = mask & (k_pos_vec >= (q_pos_col - win + 1))
                if not causal:
                    mask = mask & (k_pos_vec <= (q_pos_col + win - 1))

            row_has_any = mask.any(dim=-1)  # [qc]
            scores = scores.masked_fill(~mask[None, :, None, :], float("-inf"))

            m = scores.amax(dim=-1, keepdim=True)
            m_safe = torch.where(row_has_any[None, :, None, None], m, torch.zeros_like(m))
            exp_s = torch.where(
                mask[None, :, None, :],
                torch.exp(scores - m_safe),
                torch.zeros_like(scores),
            )
            sum_exp = exp_s.sum(dim=-1, keepdim=True)
            probs = torch.where(
                row_has_any[None, :, None, None],
                exp_s / sum_exp.clamp(min=1e-38),
                torch.zeros_like(exp_s),
            )

            out_c = torch.einsum("kqgs,skd->qkgd", probs, v_span).reshape(qc, num_q_heads, head_dim)
            out_f32_full[q0:q1] = torch.where(row_has_any[:, None, None], out_c, torch.zeros_like(out_c))
            if lse_f32_full is not None:
                lse_c = torch.where(
                    row_has_any[None, :, None],
                    (m_safe + torch.log(sum_exp.clamp(min=1e-38))).squeeze(-1),
                    torch.full((num_kv_heads, qc, gqa), float("-inf"), dtype=torch.float32, device=dev),
                ).permute(1, 0, 2).reshape(qc, num_q_heads)
                lse_f32_full[q0:q1] = lse_c

        if is_4d:
            out_t[b].copy_(out_f32_full.to(torch.bfloat16))
            if lse_t is not None and lse_f32_full is not None:
                lse_t[b].copy_(lse_f32_full)
        else:
            out_t[bos : bos + q_len].copy_(out_f32_full.to(torch.bfloat16))
            if lse_t is not None and lse_f32_full is not None:
                lse_t[bos : bos + q_len].copy_(lse_f32_full)

    return (out_t, lse_t) if return_lse else out_t
