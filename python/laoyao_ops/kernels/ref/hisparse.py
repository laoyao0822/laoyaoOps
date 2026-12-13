"""Pure PyTorch mathematical reference implementations for HiSparse KV offload operators."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

__all__ = [
    "hisparse_gather_compact_ref",
    "hisparse_gather_plan_ref",
    "hisparse_invalidate_written_slots_ref",
    "hisparse_resolve_residency_ref",
]


def hisparse_resolve_residency_ref(
    logical_topk: torch.Tensor,
    req_slots: torch.Tensor,
    host_block_table: torch.Tensor,
    hot_block_table: torch.Tensor,
    device_global_indices: torch.Tensor,
    lru_slots: torch.Tensor,
    *,
    block_size: int,
    host_num_rows: int,
    gpu_block_stride_rows: Optional[int] = None,
    tail_min_page: Optional[torch.Tensor] = None,
    tail_gpu_blocks: Optional[torch.Tensor] = None,
    resident_block_table: Optional[torch.Tensor] = None,
    valid_tokens: Optional[torch.Tensor] = None,
    max_union_rows: Optional[int] = None,
    out_stats: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact reference for `hisparse_resolve_residency` (mutates dgi, lru_slots, out_stats in-place)."""
    dev = logical_topk.device
    num_tokens, top_k = logical_topk.shape
    max_reqs, hot_size = device_global_indices.shape
    stride_rows = block_size if gpu_block_stride_rows is None else gpu_block_stride_rows
    union_cap = min(max(1, num_tokens * top_k), hot_size) if max_union_rows is None else max_union_rows

    out_phys = torch.full((num_tokens, top_k), -1, dtype=torch.int32)
    out_vc = torch.zeros((num_tokens,), dtype=torch.int32)
    out_mh = torch.full((num_tokens, top_k), -1, dtype=torch.int32)
    out_mg = torch.full((num_tokens, top_k), -1, dtype=torch.int32)
    out_mc = torch.zeros((num_tokens,), dtype=torch.int32)

    if num_tokens == 0:
        return (
            out_phys.to(dev),
            out_vc.to(dev),
            out_mh.to(dev),
            out_mg.to(dev),
            out_mc.to(dev),
        )

    topk_cpu = logical_topk.detach().cpu().tolist()
    req_cpu = req_slots.detach().cpu().tolist()
    host_bt = host_block_table.detach().cpu().tolist()
    hot_bt = hot_block_table.detach().cpu().tolist()
    dgi_cpu = device_global_indices.detach().cpu().tolist()
    lru_cpu = lru_slots.detach().cpu().tolist()
    tail_min_cpu = tail_min_page.detach().cpu().tolist() if tail_min_page is not None else None
    tail_bt = tail_gpu_blocks.detach().cpu().tolist() if tail_gpu_blocks is not None else None
    tail_pages = tail_gpu_blocks.size(1) if tail_gpu_blocks is not None else 0
    res_bt = resident_block_table.detach().cpu().tolist() if resident_block_table is not None else None
    max_host_blocks = host_block_table.size(1)
    max_res_blocks = resident_block_table.size(1) if resident_block_table is not None else 0

    valid_rows = num_tokens
    if valid_tokens is not None:
        valid_rows = max(0, min(int(valid_tokens.detach().cpu().view(-1)[0].item()), num_tokens))

    def active_slot(r: int) -> int:
        if r >= valid_rows:
            return -1
        s = int(req_cpu[r])
        return s if 0 <= s < max_reqs else -1

    total_hits_all = 0
    total_misses_all = 0

    row = 0
    while row < num_tokens:
        s = active_slot(row)
        if s < 0:
            row += 1
            continue
        end_row = row + 1
        while end_row < valid_rows and active_slot(end_row) == s:
            end_row += 1

        # Phase 1: resident check + host translation
        raw_rows: list[list[tuple[str, int]]] = []
        host_positions = 0
        union_set: set[int] = set()
        for r in range(row, end_row):
            entries: list[tuple[str, int]] = []
            for c in range(top_k):
                tok = int(topk_cpu[r][c])
                if tok < 0:
                    entries.append(("inv", -1))
                    continue
                page = tok // block_size
                off = tok % block_size
                res_blk = 0
                if tail_bt is not None and tail_min_cpu is not None and page >= int(tail_min_cpu[s]):
                    res_blk = int(tail_bt[s][page % tail_pages])
                if res_blk <= 0 and res_bt is not None and page < max_res_blocks:
                    res_blk = int(res_bt[s][page])
                if res_blk > 0:
                    entries.append(("res", res_blk * stride_rows + off))
                    continue
                if page < max_host_blocks:
                    hblk = int(host_bt[s][page])
                    if hblk > 0:
                        g = hblk * block_size + off
                        if g < host_num_rows:
                            entries.append(("host", g))
                            host_positions += 1
                            union_set.add(g)
                            continue
                entries.append(("inv", -1))
            raw_rows.append(entries)

        if host_positions == 0:
            for idx_r, r in enumerate(range(row, end_row)):
                valid_vals = [val for kind, val in raw_rows[idx_r] if kind == "res"]
                vc = len(valid_vals)
                out_vc[r] = vc
                out_mc[r] = 0
                if vc > 0:
                    out_phys[r, :vc] = torch.tensor(valid_vals, dtype=torch.int32)
            row = end_row
            continue

        if len(union_set) > union_cap:
            raise RuntimeError(
                f"hisparse_resolve_residency_ref: req_slot {s} union size {len(union_set)} > max_union_rows {union_cap}"
            )

        # Phase 2: probe dgi & partition LRU
        row_dgi = dgi_cpu[s]
        row_lru = lru_cpu[s]
        hit_map: dict[int, int] = {}
        hit_slot_set: set[int] = set()
        for slot_idx, cached_g in enumerate(row_dgi):
            if cached_g >= 0 and cached_g in union_set:
                hit_map[cached_g] = slot_idx
                hit_slot_set.add(slot_idx)

        hit_lru = [sl for sl in row_lru if sl in hit_slot_set]
        evict_lru = [sl for sl in row_lru if sl not in hit_slot_set]

        # Phase 3: deterministic (row, col) miss eviction + per-row compact miss plan
        miss_map: dict[int, int] = {}
        miss_idx = 0
        for idx_r, r in enumerate(range(row, end_row)):
            valid_vals: list[int] = []
            row_mh: list[int] = []
            row_mg: list[int] = []
            for kind, val in raw_rows[idx_r]:
                if kind == "inv":
                    continue
                if kind == "res":
                    valid_vals.append(val)
                    continue
                g = val
                if g in hit_map:
                    slot = hit_map[g]
                    total_hits_all += 1
                elif g in miss_map:
                    slot = miss_map[g]
                    total_hits_all += 1
                else:
                    slot = evict_lru[miss_idx]
                    miss_idx += 1
                    miss_map[g] = slot
                    row_dgi[slot] = g
                    hblk_gpu = int(hot_bt[s][slot // block_size])
                    hoff = slot % block_size
                    row_mh.append(g)
                    row_mg.append(hblk_gpu * block_size + hoff)
                    total_misses_all += 1
                hblk_gpu = int(hot_bt[s][slot // block_size])
                hoff = slot % block_size
                valid_vals.append(hblk_gpu * stride_rows + hoff)

            vc = len(valid_vals)
            mc = len(row_mh)
            out_vc[r] = vc
            out_mc[r] = mc
            if vc > 0:
                out_phys[r, :vc] = torch.tensor(valid_vals, dtype=torch.int32)
            if mc > 0:
                out_mh[r, :mc] = torch.tensor(row_mh, dtype=torch.int32)
                out_mg[r, :mc] = torch.tensor(row_mg, dtype=torch.int32)

        # Phase 5: LRU writeback [untouched evictables | newly loaded misses | hits]
        lru_cpu[s] = evict_lru[miss_idx:] + evict_lru[:miss_idx] + hit_lru
        row = end_row

    device_global_indices.copy_(torch.tensor(dgi_cpu, dtype=torch.int32, device=dev))
    lru_slots.copy_(torch.tensor(lru_cpu, dtype=torch.int16, device=dev))
    if out_stats is not None:
        out_stats[0] += total_hits_all
        out_stats[1] += total_misses_all

    return (
        out_phys.to(dev),
        out_vc.to(dev),
        out_mh.to(dev),
        out_mg.to(dev),
        out_mc.to(dev),
    )


def _write_dst_row(
    gpu_flat_bytes: torch.Tensor,
    dst: int,
    block_size: int,
    gpu_block_stride_bytes: int,
    row_bytes: int,
    src_bytes: Optional[torch.Tensor],
) -> None:
    blk = dst // block_size
    off = dst % block_size
    byte_start = blk * gpu_block_stride_bytes + off * row_bytes
    if src_bytes is None:
        gpu_flat_bytes[byte_start : byte_start + row_bytes].zero_()
    else:
        gpu_flat_bytes[byte_start : byte_start + row_bytes].copy_(src_bytes)


def hisparse_gather_compact_ref(
    host_cache: torch.Tensor,
    gpu_cache: torch.Tensor,
    miss_host_rows: torch.Tensor,
    miss_gpu_rows: torch.Tensor,
    miss_counts: torch.Tensor,
    *,
    block_size: int,
    gpu_block_stride_bytes: Optional[int] = None,
) -> None:
    """Exact reference for `hisparse_gather_compact` (mutates `gpu_cache` in-place)."""
    host_u8 = host_cache.view(torch.uint8)
    gpu_u8 = gpu_cache.view(torch.uint8)
    host_num_rows, row_bytes = host_u8.shape
    gpu_num_blocks, bs, _ = gpu_u8.shape
    assert bs == block_size
    gpu_total_rows = gpu_num_blocks * block_size
    eff_stride = gpu_u8.stride(0) if gpu_block_stride_bytes is None else gpu_block_stride_bytes

    num_rows, top_k = miss_host_rows.shape
    if num_rows == 0 or top_k == 0 or gpu_num_blocks == 0:
        return

    mh = miss_host_rows.detach().cpu().tolist()
    mg = miss_gpu_rows.detach().cpu().tolist()
    mc = miss_counts.detach().cpu().tolist()

    # Copy backing storage as a flat 1D byte buffer on CPU, mutate, then copy back.
    storage = gpu_u8.untyped_storage()
    offset = gpu_u8.storage_offset()
    total_span = (gpu_num_blocks - 1) * eff_stride + block_size * row_bytes
    gpu_raw = torch.empty((), dtype=torch.uint8, device=gpu_u8.device).set_(
        storage, offset, (total_span,), (1,)
    )
    gpu_cpu = gpu_raw.cpu()
    host_cpu = host_u8.detach().cpu()

    for r in range(num_rows):
        cnt = min(max(int(mc[r]), 0), top_k)
        for c in range(cnt):
            g = int(mh[r][c])
            dst = int(mg[r][c])
            if g < 0 or dst < 0 or dst >= gpu_total_rows:
                continue
            src = host_cpu[g] if g < host_num_rows else None
            _write_dst_row(gpu_cpu, dst, block_size, eff_stride, row_bytes, src)

    gpu_raw.copy_(gpu_cpu)


def hisparse_gather_plan_ref(
    host_cache: torch.Tensor,
    staged_gpu_cache: torch.Tensor,
    miss_mask: torch.Tensor,
    host_rows: torch.Tensor,
    dst_rows: torch.Tensor,
    *,
    block_size: Optional[int] = None,
    gpu_block_stride_bytes: Optional[int] = None,
) -> None:
    """Exact reference for `hisparse_gather_plan` (mutates `staged_gpu_cache` in-place)."""
    host_u8 = host_cache.view(torch.uint8)
    gpu_u8 = staged_gpu_cache.view(torch.uint8)
    host_num_rows, row_bytes = host_u8.shape

    if gpu_u8.ndim == 2:
        staged_total_rows = gpu_u8.size(0)
        eff_bs = 1 if block_size is None else block_size
        eff_stride = (
            gpu_u8.stride(0) * eff_bs
            if gpu_block_stride_bytes is None
            else gpu_block_stride_bytes
        )
        num_blocks = (staged_total_rows + eff_bs - 1) // eff_bs
    else:
        num_blocks, bs, _ = gpu_u8.shape
        eff_bs = bs if block_size is None else block_size
        assert eff_bs == bs
        staged_total_rows = num_blocks * eff_bs
        eff_stride = gpu_u8.stride(0) if gpu_block_stride_bytes is None else gpu_block_stride_bytes

    num_rows, top_k = host_rows.shape
    if num_rows == 0 or top_k == 0 or staged_total_rows == 0:
        return

    mask_cpu = miss_mask.detach().cpu().tolist()
    hr_cpu = host_rows.detach().cpu().tolist()
    dr_cpu = dst_rows.detach().cpu().tolist()

    storage = gpu_u8.untyped_storage()
    offset = gpu_u8.storage_offset()
    last_blk = (staged_total_rows - 1) // eff_bs
    last_off = (staged_total_rows - 1) % eff_bs
    total_span = last_blk * eff_stride + (last_off + 1) * row_bytes
    gpu_raw = torch.empty((), dtype=torch.uint8, device=gpu_u8.device).set_(
        storage, offset, (total_span,), (1,)
    )
    gpu_cpu = gpu_raw.cpu()
    host_cpu = host_u8.detach().cpu()

    for r in range(num_rows):
        for c in range(top_k):
            if not bool(mask_cpu[r][c]):
                continue
            g = int(hr_cpu[r][c])
            dst = int(dr_cpu[r][c])
            if g < 0 or dst < 0 or dst >= staged_total_rows:
                continue
            src = host_cpu[g] if g < host_num_rows else None
            _write_dst_row(gpu_cpu, dst, eff_bs, eff_stride, row_bytes, src)

    gpu_raw.copy_(gpu_cpu)


def hisparse_invalidate_written_slots_ref(
    dgi_buffers: Sequence[torch.Tensor],
    written_host_slots: torch.Tensor,
    *,
    valid_written: Optional[torch.Tensor] = None,
) -> None:
    """Exact reference for `hisparse_invalidate_written_slots` (mutates each dgi tensor in-place)."""
    t_len = written_host_slots.numel()
    if t_len == 0 or not dgi_buffers:
        return
    n_valid = t_len
    if valid_written is not None:
        n_valid = max(0, min(int(valid_written.detach().cpu().view(-1)[0].item()), t_len))
    if n_valid == 0:
        return

    ws = written_host_slots[:n_valid]
    valid_slots = ws[ws >= 0]
    if valid_slots.numel() == 0:
        return
    for dgi in dgi_buffers:
        if dgi.numel() == 0:
            continue
        mask = torch.isin(dgi, valid_slots.to(dgi.device))
        dgi.masked_fill_(mask, -1)
