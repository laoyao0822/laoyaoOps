"""GPU E2E verification suite for HiSparse SM100/SM103 KV Offload Operators.

Covers:
1. `hisparse_resolve_residency`:
   - `q_per_req in {1, 2, 4, 8}`, `K in {64, 2048}`, `hot_size in {128, 4096, 18432}`
     (including `q=8, K=2048, hot_size=18432` dynamic SMEM on Blackwell B300).
   - `block_size in {16, 64, 12}` (pow2 & non-pow2), `gpu_block_stride_rows != block_size`.
   - Fast path (100% GPU resident via ring tail AND `resident_block_table`, verifying
     `device_global_indices`, `lru_slots`, and `out_stats` remain completely untouched).
   - Mixed tail + resident + hot hit + hot miss + intra-row & inter-row MTP duplicates +
     negative/OOB host_rows + scattered `-1` compaction + `valid_tokens` truncation +
     `out_stats` `[hits, misses]` accounting.
   - 24-step sequential LRU eviction parity vs exact reference.
   - Full CUDA Graph capture & mutated replay.
2. `hisparse_gather_compact`:
   - Real pinned Host DRAM -> GPU Hot Cache UVA transfer (`row_bytes in {576, 656, 1152}`),
     `block_size in {16, 64, 12}`, custom `gpu_block_stride_bytes` preserving sentinel padding,
     OOB zero-fill, negative/OOB-dst skips, `T > 64` grid wraparound, CUDA Graph replay,
     and Fail-Fast on unpinned CPU tensor.
3. End-to-End Decode Chain:
   - `hisparse_resolve_residency -> hisparse_gather_compact -> sparse_mla_fwd_fp8` verified
     against `dense_mla_fwd_ref` (both contiguous and packed strided KV slabs, mixed resident
     tail + host-backed hot cache, MTP `q=4`, native `H=96`, scattered `-1`s).
4. `hisparse_gather_plan`:
   - 2D linear & 3D paged/strided `staged_gpu_cache`, `uint8`/`bool`/`int32` `miss_mask`,
     `row_bytes in {576, 656, 1152}`, OOB zero-fill, skips, CUDA Graph replay, Fail-Fast.
5. `hisparse_invalidate_written_slots`:
   - Small (`T <= 32`), SMEM hash (`T in {64, 512, 4096}`), and multi-chunk (`T = 10000`)
     invalidation across `G in {1, 8, 32}` groups, non-multiple-of-4 `dgi_numel`,
     `valid_written` truncation, CUDA Graph replay, Fail-Fast.
6. Zero `cutlass` runtime import & AOT spec check.
"""

from __future__ import annotations

import math
import sys

import pytest
import torch

from laoyao_ops import KVCacheFormat, sparse_mla_fwd_fp8
from laoyao_ops.api.hisparse import (
    hisparse_gather_compact,
    hisparse_gather_plan,
    hisparse_invalidate_written_slots,
    hisparse_resolve_residency,
)
from laoyao_ops.kernels.ref.hisparse import (
    hisparse_gather_compact_ref,
    hisparse_gather_plan_ref,
    hisparse_invalidate_written_slots_ref,
    hisparse_resolve_residency_ref,
)
from laoyao_ops.kernels.ref.mla_dense_merge import dense_mla_fwd_ref
from laoyao_ops.kernels.sm100.hisparse import get_hisparse_aot_specs

_DEV = torch.device("cuda:0")


def _assert_equal_resolve(
    got: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dgi_got: torch.Tensor,
    dgi_ref: torch.Tensor,
    lru_got: torch.Tensor,
    lru_ref: torch.Tensor,
    stats_got: torch.Tensor | None = None,
    stats_ref: torch.Tensor | None = None,
    label: str = "",
) -> None:
    phys_g, vc_g, mh_g, mg_g, mc_g = got
    phys_r, vc_r, mh_r, mg_r, mc_r = ref
    torch.testing.assert_close(phys_g, phys_r, rtol=0, atol=0, msg=f"{label}: out_physical_topk")
    torch.testing.assert_close(vc_g, vc_r, rtol=0, atol=0, msg=f"{label}: out_valid_counts")
    torch.testing.assert_close(mc_g, mc_r, rtol=0, atol=0, msg=f"{label}: out_miss_counts")
    # Compare compact miss rows strictly on [0 .. mc[r]) for each row.
    mc_list = mc_r.cpu().tolist()
    for r, mc in enumerate(mc_list):
        if mc > 0:
            torch.testing.assert_close(
                mh_g[r, :mc], mh_r[r, :mc], rtol=0, atol=0, msg=f"{label}: out_miss_host_rows[{r}]"
            )
            torch.testing.assert_close(
                mg_g[r, :mc], mg_r[r, :mc], rtol=0, atol=0, msg=f"{label}: out_miss_gpu_rows[{r}]"
            )
    torch.testing.assert_close(dgi_got, dgi_ref, rtol=0, atol=0, msg=f"{label}: device_global_indices")
    torch.testing.assert_close(lru_got, lru_ref, rtol=0, atol=0, msg=f"{label}: lru_slots")
    if stats_got is not None and stats_ref is not None:
        torch.testing.assert_close(stats_got, stats_ref, rtol=0, atol=0, msg=f"{label}: out_stats")


def _make_resolve_state(
    max_reqs: int,
    max_host_blocks: int,
    hot_size: int,
    block_size: int,
    *,
    seed: int = 0,
    prefill_dgi_frac: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Assign distinct positive host block IDs per (req, page), leaving occasional 0 (invalid) holes.
    total_host_blocks = max_reqs * max_host_blocks + 2
    host_bt = torch.arange(1, max_reqs * max_host_blocks + 1, dtype=torch.int32).view(
        max_reqs, max_host_blocks
    )
    hot_blocks_per_req = math.ceil(hot_size / block_size)
    hot_bt = torch.arange(1, max_reqs * hot_blocks_per_req + 1, dtype=torch.int32).view(
        max_reqs, hot_blocks_per_req
    )
    host_num_rows = total_host_blocks * block_size

    dgi = torch.full((max_reqs, hot_size), -1, dtype=torch.int32)
    if prefill_dgi_frac > 0.0:
        max_tok = max_host_blocks * block_size
        n_fill = min(hot_size, max_tok, int(hot_size * prefill_dgi_frac))
        for r in range(max_reqs):
            # Populate unique host rows from request r's pages
            perm = torch.randperm(max_tok, generator=gen)[:n_fill]
            pages = perm // block_size
            offs = perm % block_size
            g_rows = host_bt[r, pages] * block_size + offs
            slots = torch.randperm(hot_size, generator=gen)[:n_fill]
            dgi[r, slots] = g_rows.to(torch.int32)

    lru = torch.arange(hot_size, dtype=torch.int16).unsqueeze(0).expand(max_reqs, hot_size).contiguous()
    for r in range(max_reqs):
        lru[r] = lru[r, torch.randperm(hot_size, generator=gen)]

    return (
        host_bt.to(_DEV),
        hot_bt.to(_DEV),
        dgi.to(_DEV),
        lru.to(_DEV),
        host_num_rows,
    )


# ---------------------------------------------------------------------------
# 1. hisparse_resolve_residency Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_reqs", "q_per_req", "top_k", "hot_size", "block_size", "stride_rows"),
    [
        (4, 1, 64, 128, 16, 16),
        (3, 2, 64, 192, 16, 24),
        (2, 4, 64, 320, 64, 80),
        (2, 2, 64, 180, 12, 16),  # non-power-of-2 block_size + custom stride
        (3, 1, 2048, 4096, 64, 64),
        (2, 4, 2048, 10240, 64, 80),
        (2, 8, 2048, 18432, 64, 64),  # full B300 dynamic SMEM configuration!
    ],
)
def test_resolve_residency_matrix(
    num_reqs: int,
    q_per_req: int,
    top_k: int,
    hot_size: int,
    block_size: int,
    stride_rows: int,
):
    gen = torch.Generator(device="cpu").manual_seed(100 + q_per_req * 31 + top_k + block_size)
    max_reqs = num_reqs + 1
    max_host_blocks = max(16, math.ceil((q_per_req * top_k + hot_size // 2) / block_size) + 4)
    host_bt, hot_bt, dgi, lru, host_num_rows = _make_resolve_state(
        max_reqs, max_host_blocks, hot_size, block_size, seed=7, prefill_dgi_frac=0.45
    )
    # Introduce a zero (invalid) host block on page 0 for req 0.
    host_bt[0, 0] = 0

    t_rows = num_reqs * q_per_req
    req_slots = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32), q_per_req
    ).to(_DEV)
    seq_len = max_host_blocks * block_size
    logical_topk = torch.randint(0, seq_len, (t_rows, top_k), dtype=torch.int32, generator=gen)
    # Add duplicates across MTP rows and within same row + scattered -1s.
    if q_per_req >= 2:
        logical_topk[1, : top_k // 3] = logical_topk[0, : top_k // 3]
    logical_topk[:, 0] = -1
    logical_topk[:, top_k // 2] = -1
    if top_k >= 8:
        logical_topk[0, 3] = logical_topk[0, 2]
        logical_topk[0, 4] = seq_len + 100  # OOB page -> invalid
    logical_topk = logical_topk.to(_DEV)

    # Ring tail (last 2 pages) + resident_block_table (page 1 resident for req 0)
    tail_pages = 3  # non-pow2 tail ring size!
    tail_min_page = torch.full((max_reqs,), max_host_blocks - 2, dtype=torch.int32, device=_DEV)
    tail_gpu_blocks = torch.randint(
        500, 900, (max_reqs, tail_pages), dtype=torch.int32, generator=gen
    ).to(_DEV)
    res_bt = torch.zeros((max_reqs, max_host_blocks), dtype=torch.int32, device=_DEV)
    res_bt[0, 1] = 999

    dgi_ref = dgi.clone()
    lru_ref = lru.clone()
    stats_got = torch.zeros((2,), dtype=torch.int64, device=_DEV)
    stats_ref = torch.zeros((2,), dtype=torch.int64, device=_DEV)

    got = hisparse_resolve_residency(
        logical_topk,
        req_slots,
        host_bt,
        hot_bt,
        dgi,
        lru,
        block_size=block_size,
        host_num_rows=host_num_rows,
        gpu_block_stride_rows=stride_rows,
        tail_min_page=tail_min_page,
        tail_gpu_blocks=tail_gpu_blocks,
        resident_block_table=res_bt,
        out_stats=stats_got,
    )
    ref = hisparse_resolve_residency_ref(
        logical_topk,
        req_slots,
        host_bt,
        hot_bt,
        dgi_ref,
        lru_ref,
        block_size=block_size,
        host_num_rows=host_num_rows,
        gpu_block_stride_rows=stride_rows,
        tail_min_page=tail_min_page,
        tail_gpu_blocks=tail_gpu_blocks,
        resident_block_table=res_bt,
        out_stats=stats_ref,
    )
    _assert_equal_resolve(
        got, ref, dgi, dgi_ref, lru, lru_ref, stats_got, stats_ref,
        label=f"q={q_per_req},K={top_k},hot={hot_size},bs={block_size},str={stride_rows}",
    )
    # Verify compacted invariant: [0..vc) all >= 0, [vc..K) all == -1
    phys, vc = got[0], got[1]
    for r in range(t_rows):
        v = int(vc[r].item())
        assert (phys[r, :v] >= 0).all()
        assert (phys[r, v:] == -1).all()


@pytest.mark.parametrize("mode", ["tail_only", "resident_only", "both_with_holes"])
def test_resolve_residency_fast_path_untouched_lru(mode: str):
    """100% GPU resident path must bypass hot cache and leave dgi/lru/stats untouched."""
    block_size = 64
    max_reqs, hot_size, q_per_req, top_k = 3, 256, 4, 64
    host_bt, hot_bt, dgi, lru, host_num_rows = _make_resolve_state(
        max_reqs, 8, hot_size, block_size, seed=42, prefill_dgi_frac=0.5
    )
    # Zero out host_bt completely to prove resident pages don't depend on host_block_table!
    host_bt.zero_()

    req_slots = torch.tensor([0, 0, 0, 0, 2, 2, 2, 2], dtype=torch.int32, device=_DEV)
    logical_topk = torch.randint(0, 4 * block_size, (8, top_k), dtype=torch.int32, device=_DEV)
    if mode == "both_with_holes":
        logical_topk[:, 1] = -1
        logical_topk[:, 7] = -1
        logical_topk[:, 15] = -1

    tail_min_page = None
    tail_gpu_blocks = None
    res_bt = None
    if mode in ("tail_only", "both_with_holes"):
        tail_min_page = torch.zeros((max_reqs,), dtype=torch.int32, device=_DEV)
        tail_gpu_blocks = torch.arange(10, 10 + max_reqs * 4, dtype=torch.int32, device=_DEV).view(
            max_reqs, 4
        )
    if mode in ("resident_only", "both_with_holes"):
        res_bt = torch.arange(100, 100 + max_reqs * 8, dtype=torch.int32, device=_DEV).view(
            max_reqs, 8
        )
        if mode == "both_with_holes":
            tail_min_page.fill_(2)  # pages 0..1 from res_bt, pages 2..3 from tail

    dgi_before = dgi.clone()
    lru_before = lru.clone()
    stats = torch.tensor([11, 22], dtype=torch.int64, device=_DEV)

    dgi_ref = dgi.clone()
    lru_ref = lru.clone()
    stats_ref = stats.clone()

    got = hisparse_resolve_residency(
        logical_topk,
        req_slots,
        host_bt,
        hot_bt,
        dgi,
        lru,
        block_size=block_size,
        host_num_rows=host_num_rows,
        gpu_block_stride_rows=80,
        tail_min_page=tail_min_page,
        tail_gpu_blocks=tail_gpu_blocks,
        resident_block_table=res_bt,
        out_stats=stats,
    )
    ref = hisparse_resolve_residency_ref(
        logical_topk,
        req_slots,
        host_bt,
        hot_bt,
        dgi_ref,
        lru_ref,
        block_size=block_size,
        host_num_rows=host_num_rows,
        gpu_block_stride_rows=80,
        tail_min_page=tail_min_page,
        tail_gpu_blocks=tail_gpu_blocks,
        resident_block_table=res_bt,
        out_stats=stats_ref,
    )
    _assert_equal_resolve(got, ref, dgi, dgi_ref, lru, lru_ref, stats, stats_ref, label=mode)
    torch.testing.assert_close(dgi, dgi_before, rtol=0, atol=0)
    torch.testing.assert_close(lru, lru_before, rtol=0, atol=0)
    torch.testing.assert_close(stats, torch.tensor([11, 22], dtype=torch.int64, device=_DEV))
    assert (got[4] == 0).all()


def test_resolve_residency_multistep_lru_and_valid_tokens():
    """24 consecutive decode/MTP steps verifying exact LRU->MRU order & valid_tokens truncation."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    max_reqs, block_size, top_k, hot_size = 4, 16, 48, 128
    max_host_blocks = 24
    host_bt, hot_bt, dgi, lru, host_num_rows = _make_resolve_state(
        max_reqs, max_host_blocks, hot_size, block_size, seed=13, prefill_dgi_frac=0.0
    )
    dgi_ref = dgi.clone()
    lru_ref = lru.clone()
    stats_got = torch.zeros((2,), dtype=torch.int64, device=_DEV)
    stats_ref = torch.zeros((2,), dtype=torch.int64, device=_DEV)

    # Batch has 10 rows: req 0 (2 rows), req 1 (3 rows), req 2 (2 rows), padding rows (3 rows)
    req_slots = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, -1, 3], dtype=torch.int32, device=_DEV)
    valid_tokens = torch.tensor([7], dtype=torch.int32, device=_DEV)  # rows 7..9 skipped!
    tail_min = torch.tensor([22, 23, 20, 24], dtype=torch.int32, device=_DEV)
    tail_blks = torch.arange(200, 200 + max_reqs * 4, dtype=torch.int32, device=_DEV).view(max_reqs, 4)

    for step in range(24):
        # Shifting working set with overlap to exercise both hits and multi-wave LRU evictions.
        base = (step * 19) % (max_host_blocks * block_size)
        offsets = torch.randint(0, 140, (10, top_k), dtype=torch.int32, generator=gen)
        topk = (base + offsets) % (max_host_blocks * block_size)
        # Inject occasional OOB host_row & negative entries
        topk[step % 7, 3] = -1
        if step % 3 == 0:
            topk[1, :10] = topk[0, :10]  # cross-row MTP duplicate
        topk = topk.to(_DEV)
        # Also vary valid_tokens dynamically
        valid_tokens.fill_(5 if step % 5 == 0 else 7)

        dgi_req3_before = dgi[3].clone()
        lru_req3_before = lru[3].clone()

        got = hisparse_resolve_residency(
            topk,
            req_slots,
            host_bt,
            hot_bt,
            dgi,
            lru,
            block_size=block_size,
            host_num_rows=host_num_rows,
            tail_min_page=tail_min,
            tail_gpu_blocks=tail_blks,
            valid_tokens=valid_tokens,
            out_stats=stats_got,
        )
        ref = hisparse_resolve_residency_ref(
            topk,
            req_slots,
            host_bt,
            hot_bt,
            dgi_ref,
            lru_ref,
            block_size=block_size,
            host_num_rows=host_num_rows,
            tail_min_page=tail_min,
            tail_gpu_blocks=tail_blks,
            valid_tokens=valid_tokens,
            out_stats=stats_ref,
        )
        _assert_equal_resolve(
            got, ref, dgi, dgi_ref, lru, lru_ref, stats_got, stats_ref, label=f"step={step}"
        )
        # Inactive req 3 must never be mutated; rows >= valid_tokens must output -1 / 0.
        torch.testing.assert_close(dgi[3], dgi_req3_before, rtol=0, atol=0)
        torch.testing.assert_close(lru[3], lru_req3_before, rtol=0, atol=0)
        vt = int(valid_tokens.item())
        assert (got[0][vt:] == -1).all()
        assert (got[1][vt:] == 0).all()
        assert (got[4][vt:] == 0).all()

    assert int(stats_got[0].item()) > 0 and int(stats_got[1].item()) > 0


def test_resolve_residency_cudagraph():
    """Full CUDA Graph capture & multi-step mutated replay with preallocated outputs."""
    max_reqs, q_per_req, top_k, hot_size, block_size = 4, 4, 128, 1024, 64
    t_rows = max_reqs * q_per_req
    host_bt, hot_bt, dgi, lru, host_num_rows = _make_resolve_state(
        max_reqs, 32, hot_size, block_size, seed=99, prefill_dgi_frac=0.25
    )
    req_slots = torch.repeat_interleave(
        torch.arange(max_reqs, dtype=torch.int32), q_per_req
    ).to(_DEV)
    valid_tokens = torch.tensor([t_rows], dtype=torch.int32, device=_DEV)
    tail_min = torch.full((max_reqs,), 30, dtype=torch.int32, device=_DEV)
    tail_blks = torch.arange(500, 500 + max_reqs * 2, dtype=torch.int32, device=_DEV).view(max_reqs, 2)

    topk_buf = torch.randint(0, 32 * block_size, (t_rows, top_k), dtype=torch.int32, device=_DEV)
    out_phys = torch.empty((t_rows, top_k), dtype=torch.int32, device=_DEV)
    out_vc = torch.empty((t_rows,), dtype=torch.int32, device=_DEV)
    out_mh = torch.empty((t_rows, top_k), dtype=torch.int32, device=_DEV)
    out_mg = torch.empty((t_rows, top_k), dtype=torch.int32, device=_DEV)
    out_mc = torch.empty((t_rows,), dtype=torch.int32, device=_DEV)
    out_stats = torch.zeros((2,), dtype=torch.int64, device=_DEV)

    # Warmup outside graph on dedicated stream
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        hisparse_resolve_residency(
            topk_buf, req_slots, host_bt, hot_bt, dgi.clone(), lru.clone(),
            block_size=block_size, host_num_rows=host_num_rows,
            tail_min_page=tail_min, tail_gpu_blocks=tail_blks,
            valid_tokens=valid_tokens,
            out_physical_topk=out_phys, out_valid_counts=out_vc,
            out_miss_host_rows=out_mh, out_miss_gpu_rows=out_mg,
            out_miss_counts=out_mc, out_stats=torch.zeros_like(out_stats),
        )
    s.synchronize()

    dgi_ref = dgi.clone()
    lru_ref = lru.clone()
    stats_ref = out_stats.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        hisparse_resolve_residency(
            topk_buf, req_slots, host_bt, hot_bt, dgi, lru,
            block_size=block_size, host_num_rows=host_num_rows,
            tail_min_page=tail_min, tail_gpu_blocks=tail_blks,
            valid_tokens=valid_tokens,
            out_physical_topk=out_phys, out_valid_counts=out_vc,
            out_miss_host_rows=out_mh, out_miss_gpu_rows=out_mg,
            out_miss_counts=out_mc, out_stats=out_stats,
        )

    gen = torch.Generator(device="cpu").manual_seed(777)
    for step in range(6):
        new_topk = torch.randint(0, 32 * block_size, (t_rows, top_k), dtype=torch.int32, generator=gen)
        if step % 2 == 1:
            new_topk[:, 5] = -1
        topk_buf.copy_(new_topk)
        valid_tokens.fill_(t_rows - 4 if step == 3 else t_rows)
        graph.replay()
        torch.cuda.synchronize()

        ref = hisparse_resolve_residency_ref(
            topk_buf, req_slots, host_bt, hot_bt, dgi_ref, lru_ref,
            block_size=block_size, host_num_rows=host_num_rows,
            tail_min_page=tail_min, tail_gpu_blocks=tail_blks,
            valid_tokens=valid_tokens, out_stats=stats_ref,
        )
        _assert_equal_resolve(
            (out_phys, out_vc, out_mh, out_mg, out_mc), ref,
            dgi, dgi_ref, lru, lru_ref, out_stats, stats_ref, label=f"graph_step={step}",
        )


def test_resolve_residency_fail_fast():
    host_bt, hot_bt, dgi, lru, host_num_rows = _make_resolve_state(2, 4, 64, 16, seed=1)
    topk = torch.zeros((2, 16), dtype=torch.int32, device=_DEV)
    req_slots = torch.tensor([0, 1], dtype=torch.int32, device=_DEV)

    # hot_size > 32768
    big_dgi = torch.full((1, 32769), -1, dtype=torch.int32, device=_DEV)
    big_lru = torch.zeros((1, 32769), dtype=torch.int16, device=_DEV)
    with pytest.raises(ValueError, match="hot_size"):
        hisparse_resolve_residency(
            topk[:1], req_slots[:1], host_bt[:1], torch.zeros((1, 2049), dtype=torch.int32, device=_DEV),
            big_dgi, big_lru, block_size=16, host_num_rows=host_num_rows,
        )

    # SMEM overflow (hot_size=32768, max_union_rows=32768 needs ~330 KiB > 227 KiB optin)
    smem_dgi = torch.full((1, 32768), -1, dtype=torch.int32, device=_DEV)
    smem_lru = torch.arange(32768, dtype=torch.int16, device=_DEV).view(1, 32768)
    smem_hot_bt = torch.arange(512, dtype=torch.int32, device=_DEV).view(1, 512)
    with pytest.raises(ValueError, match="SMEM"):
        hisparse_resolve_residency(
            topk[:1], req_slots[:1], host_bt[:1], smem_hot_bt,
            smem_dgi, smem_lru, block_size=64, host_num_rows=host_num_rows, max_union_rows=32768,
        )

    # Mismatched tail_min_page / tail_gpu_blocks
    with pytest.raises(ValueError, match="together"):
        hisparse_resolve_residency(
            topk, req_slots, host_bt, hot_bt, dgi, lru,
            block_size=16, host_num_rows=host_num_rows,
            tail_min_page=torch.zeros((2,), dtype=torch.int32, device=_DEV),
        )

    # gpu_block_stride_rows < block_size
    with pytest.raises(ValueError, match="gpu_block_stride_rows"):
        hisparse_resolve_residency(
            topk, req_slots, host_bt, hot_bt, dgi, lru,
            block_size=16, host_num_rows=host_num_rows, gpu_block_stride_rows=8,
        )


# ---------------------------------------------------------------------------
# 2. hisparse_gather_compact Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row_bytes", [576, 656, 1152])
@pytest.mark.parametrize(
    ("num_rows", "block_size", "extra_stride_bytes"),
    [
        (1, 64, 0),
        (8, 16, 256),   # custom packed block stride
        (65, 64, 512),  # > 64 rows (grid_y=4) + custom stride
        (17, 12, 64),   # non-pow2 block_size + custom stride
    ],
)
def test_gather_compact_uva(
    row_bytes: int, num_rows: int, block_size: int, extra_stride_bytes: int
):
    top_k = 37
    host_num_rows = num_rows * top_k
    host = (
        torch.arange(host_num_rows * row_bytes, dtype=torch.int64)
        .remainder_(251)
        .to(torch.uint8)
        .view(host_num_rows, row_bytes)
        .pin_memory()
    )
    gpu_num_blocks = math.ceil(host_num_rows / block_size)
    blk_bytes = block_size * row_bytes
    stride_bytes = blk_bytes + extra_stride_bytes
    sentinel = 0x5A

    backing_got = torch.full((gpu_num_blocks, stride_bytes), sentinel, dtype=torch.uint8, device=_DEV)
    backing_ref = backing_got.clone()
    gpu_got = backing_got.as_strided((gpu_num_blocks, block_size, row_bytes), (stride_bytes, row_bytes, 1))
    gpu_ref = backing_ref.as_strided((gpu_num_blocks, block_size, row_bytes), (stride_bytes, row_bytes, 1))

    gpu_total_rows = gpu_num_blocks * block_size
    dst = torch.arange(host_num_rows, dtype=torch.int32).view(num_rows, top_k)
    src = dst.flip(1).contiguous()
    # Edge cases: negative src, OOB src (zero-fill!), negative dst, OOB dst (skip!)
    src[:, 0] = -1
    src[:, 1] = host_num_rows + 7
    dst[:, 2] = -5
    dst[:, 3] = gpu_total_rows + 3
    counts = torch.tensor(
        [[top_k + 4, 0, -2, top_k // 2][r % 4] for r in range(num_rows)],
        dtype=torch.int32,
        device=_DEV,
    )
    src_gpu = src.to(_DEV)
    dst_gpu = dst.to(_DEV)

    hisparse_gather_compact(
        host, gpu_got, src_gpu, dst_gpu, counts,
        block_size=block_size,
        gpu_block_stride_bytes=stride_bytes if extra_stride_bytes > 0 else None,
    )
    hisparse_gather_compact_ref(
        host, gpu_ref, src_gpu, dst_gpu, counts,
        block_size=block_size,
        gpu_block_stride_bytes=stride_bytes if extra_stride_bytes > 0 else None,
    )
    torch.cuda.synchronize()
    # Check full backing slab including sentinel padding bytes!
    torch.testing.assert_close(backing_got, backing_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("bs", "q_per_req", "top_k", "extra_stride_bytes"),
    [
        (16, 6, 192, 0),    # T=96 (>64), MTP first_row=6*r, grid_y=4 col wraparound
        (175, 6, 80, 256),  # T=1050 (>1021 prime grid_x cap), MTP first_row=6*r + wraparound
    ],
)
def test_gather_compact_mtp_concentrated_rows(
    bs: int, q_per_req: int, top_k: int, extra_stride_bytes: int
):
    """Verify gather_compact when misses concentrate on even first_row = q * r (T >= 72 and > 1021)."""
    row_bytes, block_size = 576, 64
    num_rows = bs * q_per_req
    counts = torch.zeros((num_rows,), dtype=torch.int32)
    src = torch.full((num_rows, top_k), -1, dtype=torch.int32)
    dst = torch.full((num_rows, top_k), -1, dtype=torch.int32)

    next_slot = 0
    for r in range(bs):
        first_row = r * q_per_req
        mc_first = top_k - (r % 17)
        counts[first_row] = mc_first
        slots = torch.arange(next_slot, next_slot + mc_first, dtype=torch.int32)
        dst[first_row, :mc_first] = slots
        src[first_row, :mc_first] = slots.flip(0)
        next_slot += mc_first
        if r % 4 == 0 and q_per_req > 1:
            sec_row = first_row + 1
            mc_sec = 7
            counts[sec_row] = mc_sec
            sec_slots = torch.arange(next_slot, next_slot + mc_sec, dtype=torch.int32)
            dst[sec_row, :mc_sec] = sec_slots
            src[sec_row, :mc_sec] = sec_slots
            next_slot += mc_sec

    host = (
        torch.arange(next_slot * row_bytes, dtype=torch.int64)
        .remainder_(251)
        .to(torch.uint8)
        .view(next_slot, row_bytes)
        .pin_memory()
    )
    gpu_num_blocks = math.ceil(next_slot / block_size)
    stride_bytes = block_size * row_bytes + extra_stride_bytes
    backing_got = torch.full((gpu_num_blocks, stride_bytes), 0x5A, dtype=torch.uint8, device=_DEV)
    backing_ref = backing_got.clone()
    gpu_got = backing_got.as_strided((gpu_num_blocks, block_size, row_bytes), (stride_bytes, row_bytes, 1))
    gpu_ref = backing_ref.as_strided((gpu_num_blocks, block_size, row_bytes), (stride_bytes, row_bytes, 1))

    src_gpu = src.to(_DEV)
    dst_gpu = dst.to(_DEV)
    counts_gpu = counts.to(_DEV)
    hisparse_gather_compact(
        host, gpu_got, src_gpu, dst_gpu, counts_gpu,
        block_size=block_size,
        gpu_block_stride_bytes=stride_bytes if extra_stride_bytes > 0 else None,
    )
    hisparse_gather_compact_ref(
        host, gpu_ref, src_gpu, dst_gpu, counts_gpu,
        block_size=block_size,
        gpu_block_stride_bytes=stride_bytes if extra_stride_bytes > 0 else None,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(backing_got, backing_ref, rtol=0, atol=0)


def test_gather_compact_cudagraph_and_fail_fast():
    row_bytes, block_size, num_rows, top_k = 576, 64, 16, 64
    host_rows = num_rows * top_k
    host = torch.randint(0, 255, (host_rows, row_bytes), dtype=torch.uint8).pin_memory()
    num_blocks = math.ceil(host_rows / block_size)
    gpu_cache = torch.full((num_blocks, block_size, row_bytes), 0x33, dtype=torch.uint8, device=_DEV)
    mh = torch.arange(host_rows, dtype=torch.int32, device=_DEV).view(num_rows, top_k)
    mg = mh.clone()
    mc = torch.full((num_rows,), 32, dtype=torch.int32, device=_DEV)

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        hisparse_gather_compact(host, gpu_cache, mh, mg, mc, block_size=block_size)
    s.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        hisparse_gather_compact(host, gpu_cache, mh, mg, mc, block_size=block_size)

    # Replay 1: all 64 misses/row
    gpu_cache.fill_(0x33)
    mc.fill_(top_k)
    graph.replay()
    torch.cuda.synchronize()
    expected = host.view(num_blocks, block_size, row_bytes).to(_DEV)
    torch.testing.assert_close(gpu_cache, expected, rtol=0, atol=0)

    # Replay 2: 0 misses/row -> sentinel completely untouched
    gpu_cache.fill_(0x77)
    mc.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert (gpu_cache == 0x77).all()

    # Fail-Fast on unpinned CPU tensor
    unpinned = torch.zeros((64, row_bytes), dtype=torch.uint8)
    with pytest.raises((ValueError, RuntimeError)):
        hisparse_gather_compact(unpinned, gpu_cache, mh[:1], mg[:1], mc[:1], block_size=block_size)

    # Fail-Fast on non-16B-aligned row_bytes
    bad_host = torch.zeros((16, 568), dtype=torch.uint8).pin_memory()
    bad_gpu = torch.zeros((1, 16, 568), dtype=torch.uint8, device=_DEV)
    with pytest.raises(ValueError, match="16-byte"):
        hisparse_gather_compact(bad_host, bad_gpu, mh[:1], mg[:1], mc[:1], block_size=16)


# ---------------------------------------------------------------------------
# 3. End-to-End Decode Chain: resolve -> gather_compact -> sparse_mla_fwd_fp8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("packed_extra_bytes", [0, 1024])
def test_e2e_hisparse_decode_chain_fp8(packed_extra_bytes: int):
    """Verify resolve_residency -> gather_compact -> sparse_mla_fwd_fp8 against dense_mla_fwd_ref."""
    gen = torch.Generator(device="cpu").manual_seed(31415 + packed_extra_bytes)
    num_reqs = 2
    q_per_req = 4
    t_rows = num_reqs * q_per_req
    num_heads = 96
    head_dim = 576  # 512 latent + 64 RoPE (Plain FP8 E4M3FN)
    block_size = 64
    top_k = 192
    seq_pages = 8
    seq_len = seq_pages * block_size  # 512 tokens per request
    tail_pages = 2  # last 2 pages (pages 6, 7) live on GPU resident tail
    hot_blocks_per_req = 12  # 768 hot rows per request >= q_per_req * top_k
    hot_size = hot_blocks_per_req * block_size

    # Full ground-truth FP8 KV sequences per request [num_reqs, seq_len, 576]
    kv_f32 = torch.randn((num_reqs, seq_len, head_dim), dtype=torch.float32, generator=gen) * 0.4
    kv_fp8 = kv_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    # Pinned Host DRAM holds all historical pages (block 0 unused/padding).
    total_host_blocks = 1 + num_reqs * seq_pages
    host_kv = torch.zeros((total_host_blocks * block_size, head_dim), dtype=torch.uint8).pin_memory()
    host_bt = torch.zeros((num_reqs, seq_pages), dtype=torch.int32)
    next_hblk = 1
    for r in range(num_reqs):
        for p in range(seq_pages):
            host_bt[r, p] = next_hblk
            s0 = next_hblk * block_size
            host_kv[s0 : s0 + block_size].copy_(
                kv_fp8[r, p * block_size : (p + 1) * block_size].view(torch.uint8)
            )
            next_hblk += 1

    # GPU slab holds block 0 (sink) + resident tail blocks + per-request hot blocks.
    total_gpu_blocks = 1 + num_reqs * (tail_pages + hot_blocks_per_req)
    mla_blk_bytes = block_size * head_dim
    # For packed slabs, stride_bytes must also be a multiple of head_dim so block_stride_rows is exact.
    extra_rows = 8 if packed_extra_bytes > 0 else 0
    gpu_block_stride_rows = block_size + extra_rows
    gpu_block_stride_bytes = gpu_block_stride_rows * head_dim

    gpu_pool = torch.zeros((total_gpu_blocks, gpu_block_stride_bytes), dtype=torch.uint8, device=_DEV)
    gpu_kv_u8 = gpu_pool.as_strided(
        (total_gpu_blocks, block_size, head_dim), (gpu_block_stride_bytes, head_dim, 1)
    )

    tail_min_page = torch.full((num_reqs,), seq_pages - tail_pages, dtype=torch.int32)
    tail_gpu_blocks = torch.zeros((num_reqs, tail_pages), dtype=torch.int32)
    hot_bt = torch.zeros((num_reqs, hot_blocks_per_req), dtype=torch.int32)

    next_gblk = 1
    for r in range(num_reqs):
        for p in range(seq_pages - tail_pages, seq_pages):
            tail_gpu_blocks[r, p % tail_pages] = next_gblk
            gpu_kv_u8[next_gblk].copy_(
                kv_fp8[r, p * block_size : (p + 1) * block_size].view(torch.uint8).to(_DEV)
            )
            next_gblk += 1
        for hb in range(hot_blocks_per_req):
            hot_bt[r, hb] = next_gblk
            next_gblk += 1

    host_bt = host_bt.to(_DEV)
    hot_bt = hot_bt.to(_DEV)
    tail_min_page = tail_min_page.to(_DEV)
    tail_gpu_blocks = tail_gpu_blocks.to(_DEV)

    dgi = torch.full((num_reqs, hot_size), -1, dtype=torch.int32, device=_DEV)
    lru = torch.arange(hot_size, dtype=torch.int16, device=_DEV).unsqueeze(0).expand(num_reqs, hot_size).contiguous()
    req_slots = torch.repeat_interleave(torch.arange(num_reqs, dtype=torch.int32), q_per_req).to(_DEV)

    # Run 2 steps so Step 2 exercises BOTH hot hits, hot misses, and resident tail hits!
    sm_scale = 192.0 ** -0.5
    for step in range(2):
        # Distinct logical top-k tokens per row with scattered -1s to verify compaction into sparse_mla_fwd_fp8!
        logical_topk = torch.full((t_rows, top_k), -1, dtype=torch.int32)
        for row in range(t_rows):
            perm = torch.randperm(seq_len, generator=gen)[: top_k - 6].to(torch.int32)
            # Place valid indices with scattered -1 holes at columns 0, 5, 17, 63, 120, 191
            holes = {0, 5, 17, 63, 120, 191}
            idx_iter = iter(perm.tolist())
            for c in range(top_k):
                if c not in holes:
                    logical_topk[row, c] = next(idx_iter)
        logical_topk_gpu = logical_topk.to(_DEV)

        # 1) HiSparse resolve residency
        phys_topk, valid_counts, miss_h, miss_g, miss_cnt = hisparse_resolve_residency(
            logical_topk_gpu,
            req_slots,
            host_bt,
            hot_bt,
            dgi,
            lru,
            block_size=block_size,
            host_num_rows=host_kv.size(0),
            gpu_block_stride_rows=gpu_block_stride_rows,
            tail_min_page=tail_min_page,
            tail_gpu_blocks=tail_gpu_blocks,
        )

        # 2) HiSparse UVA Host -> GPU compact gather
        hisparse_gather_compact(
            host_kv,
            gpu_kv_u8,
            miss_h,
            miss_g,
            miss_cnt,
            block_size=block_size,
            gpu_block_stride_bytes=gpu_block_stride_bytes,
        )

        # 3) Sparse MLA FP8 forward (passing BOTH compacted phys_topk AND valid_counts!)
        q_fp8 = (
            (torch.randn((t_rows, num_heads, head_dim), dtype=torch.float32, generator=gen) * 0.4)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .to(_DEV)
        )
        got_out, got_lse = sparse_mla_fwd_fp8(
            q_fp8,
            gpu_kv_u8,
            phys_topk,
            valid_counts=valid_counts,
            sm_scale=sm_scale,
            block_size=block_size,
            block_stride_rows=gpu_block_stride_rows,
            return_lse=True,
        )

        # 4) Dense reference over each row's exact selected ground-truth FP8 tokens!
        for row in range(t_rows):
            r_id = row // q_per_req
            sel = logical_topk[row]
            sel = sel[sel >= 0].to(torch.long)
            kv_sel = kv_fp8[r_id, sel].to(_DEV).unsqueeze(0)  # [1, M_valid, 576]
            bt_sel = torch.zeros((1, 1), dtype=torch.int32, device=_DEV)
            sl_sel = torch.tensor([kv_sel.size(1)], dtype=torch.int32, device=_DEV)
            ref_out, ref_lse = dense_mla_fwd_ref(
                q_fp8[row : row + 1],
                kv_sel,
                bt_sel,
                sl_sel,
                sm_scale=sm_scale,
                causal=False,
                return_lse=True,
                kv_format=KVCacheFormat.FP8_E4M3,
            )
            go = got_out[row : row + 1].float()
            ro = ref_out.float()
            cos = torch.nn.functional.cosine_similarity(go.flatten(), ro.flatten(), dim=0).item()
            rel = (go - ro).norm().item() / max(ro.norm().item(), 1e-12)
            lse_err = (got_lse[row : row + 1] - ref_lse).abs().max().item()
            assert cos >= 0.999, f"step={step},row={row}: cos={cos}"
            assert rel <= 3.5e-2, f"step={step},row={row}: rel={rel}"
            assert lse_err <= 8.0e-3, f"step={step},row={row}: lse_err={lse_err}"


# ---------------------------------------------------------------------------
# 4. hisparse_gather_plan Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row_bytes", [576, 656, 1152])
@pytest.mark.parametrize("mask_dtype", [torch.uint8, torch.bool, torch.int32])
@pytest.mark.parametrize("layout", ["2d_linear", "3d_contig", "3d_strided"])
def test_gather_plan_uva(row_bytes: int, mask_dtype: torch.dtype, layout: str):
    gen = torch.Generator(device="cpu").manual_seed(404 + row_bytes)
    num_rows, top_k, block_size = 5, 96, 32
    host_num_rows = num_rows * top_k
    host = (
        torch.arange(host_num_rows * row_bytes, dtype=torch.int64)
        .remainder_(241)
        .to(torch.uint8)
        .view(host_num_rows, row_bytes)
        .pin_memory()
    )
    num_blocks = math.ceil(host_num_rows / block_size)
    sentinel = 0xA5

    if layout == "2d_linear":
        backing_got = torch.full((host_num_rows, row_bytes), sentinel, dtype=torch.uint8, device=_DEV)
        backing_ref = backing_got.clone()
        staged_got, staged_ref = backing_got, backing_ref
        bs_arg, stride_arg = None, None
        total_dst = host_num_rows
    elif layout == "3d_contig":
        backing_got = torch.full((num_blocks, block_size, row_bytes), sentinel, dtype=torch.uint8, device=_DEV)
        backing_ref = backing_got.clone()
        staged_got, staged_ref = backing_got, backing_ref
        bs_arg, stride_arg = block_size, None
        total_dst = num_blocks * block_size
    else:
        stride_bytes = block_size * row_bytes + 256
        backing_got = torch.full((num_blocks, stride_bytes), sentinel, dtype=torch.uint8, device=_DEV)
        backing_ref = backing_got.clone()
        staged_got = backing_got.as_strided((num_blocks, block_size, row_bytes), (stride_bytes, row_bytes, 1))
        staged_ref = backing_ref.as_strided((num_blocks, block_size, row_bytes), (stride_bytes, row_bytes, 1))
        bs_arg, stride_arg = block_size, stride_bytes
        total_dst = num_blocks * block_size

    dst_rows = torch.arange(host_num_rows, dtype=torch.int32).view(num_rows, top_k)
    host_rows = dst_rows.flip(1).contiguous()
    host_rows[:, 0] = -1
    host_rows[:, 1] = host_num_rows + 5  # OOB -> zero-fill
    dst_rows[:, 2] = -3
    dst_rows[:, 3] = total_dst + 2       # OOB dst -> skip

    raw_mask = torch.randint(0, 2, (num_rows, top_k), generator=gen)
    raw_mask[:, :4] = 1  # exercise all 4 edge columns actively!
    miss_mask = raw_mask.to(mask_dtype).to(_DEV)
    hr_gpu = host_rows.to(_DEV)
    dr_gpu = dst_rows.to(_DEV)

    hisparse_gather_plan(
        host, staged_got, miss_mask, hr_gpu, dr_gpu,
        block_size=bs_arg, gpu_block_stride_bytes=stride_arg,
    )
    hisparse_gather_plan_ref(
        host, staged_ref, miss_mask, hr_gpu, dr_gpu,
        block_size=bs_arg, gpu_block_stride_bytes=stride_arg,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(backing_got, backing_ref, rtol=0, atol=0)


def test_gather_plan_cudagraph_and_fail_fast():
    row_bytes, num_rows, top_k = 576, 4, 64
    host = torch.randint(0, 255, (num_rows * top_k, row_bytes), dtype=torch.uint8).pin_memory()
    staged = torch.full((num_rows * top_k, row_bytes), 0x22, dtype=torch.uint8, device=_DEV)
    hr = torch.arange(num_rows * top_k, dtype=torch.int32, device=_DEV).view(num_rows, top_k)
    dr = hr.clone()
    mask = torch.ones((num_rows, top_k), dtype=torch.bool, device=_DEV)

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        hisparse_gather_plan(host, staged, mask, hr, dr)
    s.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        hisparse_gather_plan(host, staged, mask, hr, dr)

    staged.fill_(0x22)
    mask.zero_()
    mask[0, :16] = True
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(staged[:16], host[:16].to(_DEV), rtol=0, atol=0)
    assert (staged[16:] == 0x22).all()

    unpinned = torch.zeros((32, row_bytes), dtype=torch.uint8)
    with pytest.raises((ValueError, RuntimeError)):
        hisparse_gather_plan(unpinned, staged, mask, hr, dr)


# ---------------------------------------------------------------------------
# 5. hisparse_invalidate_written_slots Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_groups", "dgi_numel", "num_written", "valid_n"),
    [
        (1, 1024, 1, None),
        (4, 2048, 16, None),
        (8, 4099, 32, 17),       # non-multiple-of-4 dgi_numel + small path + valid_written
        (8, 16384, 64, None),    # SMEM hash path
        (16, 32768, 512, 300),   # multi-group + valid_written
        (4, 16384, 4096, None),  # medium hash table
        (2, 16384, 10000, 9500), # >8192 multi-chunk hash path!
        (4, 4096, 64, 0),        # valid_written == 0 -> no-op
    ],
)
def test_invalidate_written_slots(
    num_groups: int, dgi_numel: int, num_written: int, valid_n: int | None
):
    gen = torch.Generator(device="cpu").manual_seed(900 + num_groups * 7 + num_written)
    max_id = max(2048, num_written * 2)
    dgis_got = [
        torch.randint(-1, max_id, (dgi_numel,), dtype=torch.int32, generator=gen).to(_DEV)
        for _ in range(num_groups)
    ]
    dgis_ref = [t.clone() for t in dgis_got]
    dgi_ptrs = torch.tensor([t.data_ptr() for t in dgis_got], dtype=torch.int64, device=_DEV)

    written = torch.randint(-5, max_id, (num_written,), dtype=torch.int32, generator=gen).to(_DEV)
    valid_written = (
        torch.tensor([valid_n], dtype=torch.int32, device=_DEV) if valid_n is not None else None
    )

    hisparse_invalidate_written_slots(
        dgi_ptrs, written, dgi_numel=dgi_numel, valid_written=valid_written
    )
    hisparse_invalidate_written_slots_ref(
        dgis_ref, written, valid_written=valid_written
    )
    torch.cuda.synchronize()
    for g in range(num_groups):
        torch.testing.assert_close(dgis_got[g], dgis_ref[g], rtol=0, atol=0, msg=f"group={g}")


def test_invalidate_written_slots_cudagraph_and_fail_fast():
    dgi0 = torch.arange(4096, dtype=torch.int32, device=_DEV)
    dgi1 = torch.arange(4096, dtype=torch.int32, device=_DEV)
    dgi_ptrs = torch.tensor([dgi0.data_ptr(), dgi1.data_ptr()], dtype=torch.int64, device=_DEV)
    written = torch.full((128,), -1, dtype=torch.int32, device=_DEV)
    valid_w = torch.tensor([0], dtype=torch.int32, device=_DEV)

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        hisparse_invalidate_written_slots(dgi_ptrs, written, dgi_numel=4096, valid_written=valid_w)
    s.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        hisparse_invalidate_written_slots(dgi_ptrs, written, dgi_numel=4096, valid_written=valid_w)

    # Replay 1: invalidate slots [10, 20, 30]
    written[:3] = torch.tensor([10, 20, 30], dtype=torch.int32, device=_DEV)
    valid_w.fill_(3)
    graph.replay()
    torch.cuda.synchronize()
    for buf in (dgi0, dgi1):
        assert buf[10].item() == -1 and buf[20].item() == -1 and buf[30].item() == -1
        assert buf[11].item() == 11

    # Replay 2: valid_w == 0 must NOT invalidate written[0..2]
    dgi0.copy_(torch.arange(4096, dtype=torch.int32, device=_DEV))
    valid_w.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert dgi0[10].item() == 10

    # Fail-Fast checks
    with pytest.raises(ValueError, match="dgi_ptrs"):
        hisparse_invalidate_written_slots(dgi_ptrs.to(torch.int32), written, dgi_numel=4096)
    with pytest.raises(ValueError, match="dgi_numel"):
        hisparse_invalidate_written_slots(dgi_ptrs, written, dgi_numel=-1)


# ---------------------------------------------------------------------------
# 6. AOT Spec & Zero-Cutlass Runtime Check
# ---------------------------------------------------------------------------


def test_aot_specs_and_no_cutlass_import():
    specs = get_hisparse_aot_specs()
    assert len(specs) == 4
    names = {s.op_name for s in specs}
    assert names == {
        "hisparse_resolve_residency",
        "hisparse_invalidate_written_slots",
        "hisparse_gather_compact",
        "hisparse_gather_plan",
    }
    assert "cutlass" not in sys.modules


# ---------------------------------------------------------------------------
# 7. Non-divisible Shapes, Fast Overflow Trap, Growing SMEM & Aux-Stream Stress
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_reqs", "q_per_req", "top_k", "hot_size", "block_size"),
    [
        (3, 1, 37, 131, 13),
        (2, 3, 127, 509, 16),
        (5, 1, 257, 1021, 64),
        (1, 7, 193, 2053, 24),
    ],
)
def test_resolve_residency_non_divisible_shapes(
    num_reqs: int, q_per_req: int, top_k: int, hot_size: int, block_size: int
):
    """Verify exact parity on non-divisible/prime T, K, hot_size, and block_size."""
    gen = torch.Generator(device="cpu").manual_seed(5500 + top_k + hot_size)
    max_reqs = num_reqs + 1
    max_host_blocks = max(12, math.ceil((q_per_req * top_k + hot_size) / block_size) + 2)
    host_bt, hot_bt, dgi, lru, host_num_rows = _make_resolve_state(
        max_reqs, max_host_blocks, hot_size, block_size, seed=19, prefill_dgi_frac=0.4
    )
    t_rows = num_reqs * q_per_req
    req_slots = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32), q_per_req
    ).to(_DEV)
    seq_len = max_host_blocks * block_size
    topk = torch.randint(0, seq_len, (t_rows, top_k), dtype=torch.int32, generator=gen)
    topk[:, 0] = -1
    topk = topk.to(_DEV)

    dgi_ref, lru_ref = dgi.clone(), lru.clone()
    got = hisparse_resolve_residency(
        topk, req_slots, host_bt, hot_bt, dgi, lru,
        block_size=block_size, host_num_rows=host_num_rows,
    )
    ref = hisparse_resolve_residency_ref(
        topk, req_slots, host_bt, hot_bt, dgi_ref, lru_ref,
        block_size=block_size, host_num_rows=host_num_rows,
    )
    _assert_equal_resolve(got, ref, dgi, dgi_ref, lru, lru_ref, label=f"nondiv T={t_rows} K={top_k} hot={hot_size}")


def test_resolve_residency_overflow_fast_trap_no_hang():
    """Regression: signed int32 overflow in unique counter MUST trigger fast __trap() (not infinite while-loop)."""
    import subprocess

    code = (
        "import torch\n"
        "from laoyao_ops.api.hisparse import hisparse_resolve_residency\n"
        "dev = torch.device('cuda')\n"
        "bs, hot_size, max_union_rows, T, K = 64, 16384, 16384, 10, 16000\n"
        "total = T * K\n"
        "nhb = (total + bs - 1) // bs + 2\n"
        "host_bt = torch.arange(1, nhb + 1, dtype=torch.int32, device=dev).unsqueeze(0)\n"
        "hot_bt = torch.arange(1, hot_size // bs + 1, dtype=torch.int32, device=dev).unsqueeze(0)\n"
        "dgi = torch.full((1, hot_size), -1, dtype=torch.int32, device=dev)\n"
        "dgi[0, 0] = 999999\n"
        "lru = torch.arange(hot_size, dtype=torch.int16, device=dev).unsqueeze(0).contiguous()\n"
        "req_slots = torch.zeros((T,), dtype=torch.int32, device=dev)\n"
        "topk = torch.arange(total, dtype=torch.int32, device=dev).view(T, K).contiguous()\n"
        "hisparse_resolve_residency(topk, req_slots, host_bt, hot_bt, dgi, lru, "
        "block_size=bs, host_num_rows=(nhb + 2) * bs, max_union_rows=max_union_rows)\n"
        "torch.cuda.synchronize()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0, "Expected fast CUDA __trap() on hash-table overflow, but exited 0!"
    combined = (proc.stdout + proc.stderr).lower()
    assert ("illegal" in combined) or ("trap" in combined) or ("cuda error" in combined) or ("accelerator" in combined), (
        f"Expected CUDA trap error, got rc={proc.returncode}:\n{proc.stderr}"
    )


def test_resolve_residency_growing_smem_cudagraph_and_aux_stream():
    """Verify growing SMEM (64 -> 4096 -> 18432) never re-invokes cudaFuncSetAttribute mid-run or
    during CUDA Graph capture, and survives concurrent high-priority aux_stream stress."""
    bs = 64
    # 1. Warmup ONLY with tiny hot_size=64 (< 48 KiB SMEM)
    host_bt_s, hot_bt_s, dgi_s, lru_s, h_rows_s = _make_resolve_state(1, 8, 64, bs, seed=1)
    topk_s = torch.arange(32, dtype=torch.int32, device=_DEV).view(1, 32)
    req_s = torch.zeros((1,), dtype=torch.int32, device=_DEV)
    hisparse_resolve_residency(topk_s, req_s, host_bt_s, hot_bt_s, dgi_s, lru_s, block_size=bs, host_num_rows=h_rows_s)
    torch.cuda.synchronize()

    # 2. Jump directly to large hot_size=18432 (~224 KiB SMEM) INSIDE CUDA Graph capture!
    hot_big, q_big, k_big = 18432, 8, 2048
    max_hb = 320
    host_bt, hot_bt, dgi, lru, h_rows = _make_resolve_state(2, max_hb, hot_big, bs, seed=2, prefill_dgi_frac=0.3)
    req_slots = torch.zeros((q_big,), dtype=torch.int32, device=_DEV)
    topk_buf = torch.randint(0, max_hb * bs, (q_big, k_big), dtype=torch.int32, device=_DEV)
    out_p = torch.empty((q_big, k_big), dtype=torch.int32, device=_DEV)
    out_vc = torch.empty((q_big,), dtype=torch.int32, device=_DEV)
    out_mh = torch.empty((q_big, k_big), dtype=torch.int32, device=_DEV)
    out_mg = torch.empty((q_big, k_big), dtype=torch.int32, device=_DEV)
    out_mc = torch.empty((q_big,), dtype=torch.int32, device=_DEV)

    dgi_ref, lru_ref = dgi.clone(), lru.clone()
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        hisparse_resolve_residency(
            topk_buf, req_slots, host_bt, hot_bt, dgi, lru,
            block_size=bs, host_num_rows=h_rows,
            out_physical_topk=out_p, out_valid_counts=out_vc,
            out_miss_host_rows=out_mh, out_miss_gpu_rows=out_mg, out_miss_counts=out_mc,
        )

    # Replay under concurrent high-priority aux_stream stress
    aux_stream = torch.cuda.Stream(priority=-1)
    a_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=_DEV)
    b_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=_DEV)
    for step in range(4):
        new_topk = torch.randint(0, max_hb * bs, (q_big, k_big), dtype=torch.int32, device=_DEV)
        topk_buf.copy_(new_topk)
        with torch.cuda.stream(aux_stream):
            _ = torch.matmul(a_aux, b_aux)
        with torch.cuda.stream(cap_stream):
            graph.replay()
        torch.cuda.synchronize()
        ref = hisparse_resolve_residency_ref(
            topk_buf, req_slots, host_bt, hot_bt, dgi_ref, lru_ref,
            block_size=bs, host_num_rows=h_rows,
        )
        _assert_equal_resolve(
            (out_p, out_vc, out_mh, out_mg, out_mc), ref,
            dgi, dgi_ref, lru, lru_ref, label=f"growing_smem_cg_step={step}",
        )
