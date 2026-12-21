"""GPU E2E verification suite for Blackwell SM103 AOT `dsa_fused_mqa_topk_paged`.

Covers:
1. Pre-quantized `q` for BOTH `KVCacheFormat.MXFP4` (68B) and `KVCacheFormat.FP8_E4M3`
   (132B, `mx_scale=True` and `mx_scale=False`):
   - `B in {0, 1, 8, 32, 48, 128}` (all Split-KV regimes: direct `kv_splits=1`,
     register-resident merge `2/4/8`, streaming merge `>8`)
   - `Q in {1, 2, 4, 6, 7, 8}` (single-row WGs, dual-row WGs, balanced Q-chunking)
   - `S in {0, 128, 2048, 4096, 8192, 32768, 100000}`
   - 3D `[B*Q, H, D]` (with `next_n`) and 4D `[B, Q, H, D]` `q`, FP32 & BF16 weights,
     `causal_verify=True/False`, `per_token_seq_lens` (1D & 2D), 2D `context_lens`,
     preallocated (including strided) `out_indices` & `out_valid_counts`.
2. Fused BF16 `q` quantization & weight folding (`q.dtype == torch.bfloat16`,
   `weight_scale`) verified bit-exact against `dsa_indexer_q_quant_fold` ->
   `dsa_indexer_mqa_logits_paged(fp32)` -> `dsa_topk_select` -> `sparse_mla_index_remap`.
3. Direct MLA block-table remap (`mla_block_table`, distinct from indexer `block_table`):
   - `mla_block_size in {64, 16, 48}` (pow2 and non-pow2)
   - `compact_to_front=True` and `False`
   - In-bounds AND out-of-bounds (`max_mla_blocks * mla_block_size < valid_len`) across
     short rows, single-split, register merge, streaming merge, and general path.
4. Arbitrary `block_stride_bytes`: contiguous, HiSparse (`4608`B MXFP4 / `8704`B FP8),
   and packed `[MLA | Indexer]` strides (`41216`B MXFP4 / `50432`B FP8) with poisoned
   block-0 and MLA regions.
5. General path (zero shape whitelists): `block_size in {16, 32, 48}`,
   `H in {1, 8, 16, 64}`, unaligned `q`/`kv_cache` views, pre-quantized & fused BF16 `q`.
6. Adversarial distributions: ReLU all-zeros, constant finite plateau, recency spike,
   attention sink, NaN/+Inf/-Inf weights, negative weights, mixed short+medium+long batch,
   non-default `top_k in {64, 512, 1500, 4096}`, `max_num_blocks=0`, `B=0`.
7. Full CUDA Graph capture & dynamically mutated `context_lens` replay across short-bypass,
   zero-length padding, medium, long, and mixed regimes.
8. Fail-fast API validation and AOT spec verification.
"""

from __future__ import annotations

import math
import sys
from typing import Optional

import pytest
import torch

from laoyao_ops import (
    KVCacheFormat,
    dsa_indexer_mqa_logits_paged,
    dsa_indexer_q_quant_fold,
    dsa_topk_select,
    sparse_mla_index_remap,
)
from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.api._dsa_mqa_topk_paged import dsa_fused_mqa_topk_paged
from laoyao_ops.kernels.ref import (
    dsa_indexer_mqa_logits_paged_ref,
    dsa_indexer_q_quant_fold_ref,
)
from laoyao_ops.kernels.sm100.mla_dsa.indexer.fused_mqa_topk_paged import (
    dsa_fused_mqa_topk_paged_workspace_bytes,
    get_dsa_fused_mqa_topk_paged_aot_specs,
)


@pytest.fixture(scope="module")
def dev() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda:0")


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _make_mxfp4_q(b: int, q: int, h: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    q_u8 = torch.randint(0, 256, (b, q, h, 64), dtype=torch.uint8, device=dev)
    sc_bytes = torch.randint(122, 131, (b, q, h, 4), dtype=torch.uint8, device=dev)
    q_sc = sc_bytes.view(torch.int32).squeeze(-1).contiguous()
    return q_u8, q_sc


def _make_fp8_q(b: int, q: int, h: int, dev: torch.device) -> torch.Tensor:
    return (torch.randn((b, q, h, 128), dtype=torch.float32, device=dev) * 0.75).to(torch.float8_e4m3fn)


def _make_bf16_q(b: int, q: int, h: int, dev: torch.device) -> torch.Tensor:
    return (torch.randn((b, q, h, 128), dtype=torch.float32, device=dev) * 1.25).to(torch.bfloat16)


def _make_kv_cache_and_table(
    context_lens: list[int],
    *,
    fmt: KVCacheFormat,
    block_size: int = 64,
    block_stride_bytes: Optional[int] = None,
    mx_scale: bool = True,
    poison_block0: bool = True,
    shared_pool_blocks: Optional[int] = None,
    min_max_blocks: int = 0,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate block-planar paged KV cache + shuffled block_table.

    When `shared_pool_blocks` is set, physical blocks are sampled from a smaller shared pool
    of size `shared_pool_blocks` (still distinct per page via modulo/random permutation) so
    large-B × 100K tests stay fast and memory-light while exercising arbitrary page tables.
    """
    is_fp4 = fmt == KVCacheFormat.MXFP4
    row_bytes = 64 if is_fp4 else 128
    entry_bytes = row_bytes + 4
    used_bytes = block_size * entry_bytes
    stride_bytes = used_bytes if block_stride_bytes is None else block_stride_bytes
    assert stride_bytes >= used_bytes

    b = len(context_lens)
    pages_per_req = [(max(0, L) + block_size - 1) // block_size for L in context_lens]
    max_num_blocks = max(max(pages_per_req, default=0), min_max_blocks)
    if shared_pool_blocks is not None:
        num_blocks = max(2, shared_pool_blocks + 1)
    else:
        num_blocks = max(2, sum(pages_per_req) + 2)

    pool = torch.randint(0, 256, (num_blocks, stride_bytes), dtype=torch.uint8, device=dev)
    if poison_block0:
        pool[0].fill_(0xFF)

    n_fill = num_blocks - 1
    data_bytes = block_size * row_bytes
    if is_fp4:
        k_data = torch.randint(0, 256, (n_fill, data_bytes), dtype=torch.uint8, device=dev)
        k_sc = torch.randint(123, 130, (n_fill, block_size, 4), dtype=torch.uint8, device=dev).reshape(
            n_fill, block_size * 4
        )
    else:
        k_fp8 = (torch.randn((n_fill, block_size, 128), dtype=torch.float32, device=dev) * 0.75).to(
            torch.float8_e4m3fn
        )
        k_data = k_fp8.view(torch.uint8).reshape(n_fill, data_bytes)
        if mx_scale:
            k_sc = torch.randint(123, 130, (n_fill, block_size, 4), dtype=torch.uint8, device=dev).reshape(
                n_fill, block_size * 4
            )
        else:
            sc_f32 = torch.rand((n_fill, block_size), dtype=torch.float32, device=dev) * 0.9 + 0.1
            k_sc = sc_f32.view(torch.uint8).reshape(n_fill, block_size * 4)

    pool[1:, :data_bytes].copy_(k_data)
    pool[1:, data_bytes : data_bytes + block_size * 4].copy_(k_sc)

    kv_cache = torch.as_strided(
        pool,
        (num_blocks, block_size, entry_bytes),
        (stride_bytes, entry_bytes, 1),
    )

    if max_num_blocks == 0:
        bt = torch.empty((b, 0), dtype=torch.int32, device=dev)
    else:
        bt = torch.zeros((b, max_num_blocks), dtype=torch.int32, device=dev)
        if shared_pool_blocks is not None:
            for i in range(b):
                p_cnt = pages_per_req[i]
                if p_cnt > 0:
                    bt[i, :p_cnt] = torch.randint(1, num_blocks, (p_cnt,), dtype=torch.int32, device=dev)
        else:
            perm = torch.randperm(num_blocks - 1, dtype=torch.int32, device=dev) + 1
            cur = 0
            for i, p_cnt in enumerate(pages_per_req):
                if p_cnt > 0:
                    bt[i, :p_cnt] = perm[cur : cur + p_cnt]
                    cur += p_cnt

    ctx = torch.tensor(context_lens, dtype=torch.int32, device=dev)
    return kv_cache, bt, ctx


def _make_mla_block_table(
    b: int,
    max_mla_blocks: int,
    dev: torch.device,
    *,
    num_phys_blocks: int = 8192,
) -> torch.Tensor:
    if max_mla_blocks == 0:
        return torch.empty((b, 0), dtype=torch.int32, device=dev)
    # Distinct physical block IDs per request so any wrong-request or wrong-block indexing is caught.
    return torch.randint(1, num_phys_blocks, (b, max_mla_blocks), dtype=torch.int32, device=dev)


def _compute_valid_lens_1d(
    context_lens: torch.Tensor,
    b: int,
    q: int,
    max_k_cap: int,
    causal_verify: bool,
    per_token_seq_lens: Optional[torch.Tensor],
) -> torch.Tensor:
    dev = context_lens.device
    if b == 0:
        return torch.empty((0,), dtype=torch.int32, device=dev)
    if per_token_seq_lens is not None:
        vl = per_token_seq_lens.reshape(b * q).to(torch.int32)
    elif context_lens.ndim == 2:
        vl = context_lens.reshape(b * q).to(torch.int32)
    else:
        ctx = context_lens.reshape(b, 1).expand(b, q).to(torch.int32)
        if causal_verify:
            q_arange = torch.arange(q, dtype=torch.int32, device=dev).view(1, q)
            vl = ctx - q + 1 + q_arange
        else:
            vl = ctx
        vl = vl.reshape(b * q)
    return torch.clamp(vl, min=0, max=max_k_cap).to(torch.int32).contiguous()


def _ref_chain(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    weight_scale: Optional[float] = None,
    kv_format: Optional[KVCacheFormat] = None,
    top_k: int = 2048,
    next_n: Optional[int] = None,
    mx_scale: bool = True,
    causal_verify: bool = True,
    per_token_seq_lens: Optional[torch.Tensor] = None,
    mla_block_table: Optional[torch.Tensor] = None,
    mla_block_size: Optional[int] = None,
    compact_to_front: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 3/4-kernel chain matching production Base4L(bf16) bit-for-bit (or FP32 for recall)."""
    dev = q.device
    entry_bytes = int(kv_cache.size(2))
    fmt = kv_format if kv_format is not None else (KVCacheFormat.MXFP4 if entry_bytes == 68 else KVCacheFormat.FP8_E4M3)
    b = int(context_lens.size(0))
    if q.ndim == 4:
        q_dim = int(q.size(1))
    else:
        q_dim = next_n if next_n is not None else (int(context_lens.size(1)) if context_lens.ndim == 2 else 1)
    t_rows = b * q_dim

    if t_rows == 0:
        return (
            torch.empty((0, top_k), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
        )

    block_size = int(kv_cache.size(1))
    max_k_cap = int(block_table.size(1)) * block_size
    valid_lens = _compute_valid_lens_1d(context_lens, b, q_dim, max_k_cap, causal_verify, per_token_seq_lens)

    if max_k_cap == 0:
        return (
            torch.full((t_rows, top_k), -1, dtype=torch.int32, device=dev),
            torch.zeros((t_rows,), dtype=torch.int32, device=dev),
        )

    if q.dtype == torch.bfloat16:
        ws = 1.0 if weight_scale is None else float(weight_scale)
        q_3d = q.reshape(t_rows, int(q.size(-2)), int(q.size(-1)))
        w_2d = weights.reshape(t_rows, int(q.size(-2)))
        if fmt == KVCacheFormat.MXFP4:
            q_quant, q_sc_ref, w_ref = dsa_indexer_q_quant_fold(
                q_3d, w_2d, weight_scale=ws, quant_format=fmt
            )
        else:
            q_quant, w_ref = dsa_indexer_q_quant_fold(
                q_3d, w_2d, weight_scale=ws, quant_format=fmt
            )
            q_sc_ref = None
    else:
        q_quant = q.reshape(t_rows, int(q.size(-2)), int(q.size(-1)))
        q_sc_ref = q_scales.reshape(t_rows, int(q.size(-2))) if q_scales is not None else None
        w_ref = weights.reshape(t_rows, int(q.size(-2)))

    # Clamp reference logits allocation to actual max valid_len for 100K tests (or max_k_cap if small)
    max_vl = int(valid_lens.max().item()) if t_rows > 0 else 0
    if max_vl == 0:
        return (
            torch.full((t_rows, top_k), -1, dtype=torch.int32, device=dev),
            torch.zeros((t_rows,), dtype=torch.int32, device=dev),
        )
    max_seqlen_k = ((max_vl + block_size - 1) // block_size) * block_size

    logits = dsa_indexer_mqa_logits_paged(
        q_quant,
        kv_cache,
        w_ref,
        context_lens,
        block_table,
        q_scales=q_sc_ref,
        kv_format=fmt,
        next_n=q_dim,
        max_seqlen_k=max_seqlen_k,
        mx_scale=mx_scale,
        out_dtype=out_dtype,
        causal_verify=causal_verify,
        per_token_seq_lens=per_token_seq_lens,
    )
    topk_logical = dsa_topk_select(logits, seq_lens=valid_lens, top_k=top_k)

    if mla_block_table is not None:
        mla_bs = block_size if mla_block_size is None else mla_block_size
        req_ids = torch.arange(b, dtype=torch.int32, device=dev).repeat_interleave(q_dim).contiguous()
        return sparse_mla_index_remap(
            req_ids,
            mla_block_table,
            topk_logical,
            block_size=mla_bs,
            compact_to_front=compact_to_front,
        )

    vc = torch.clamp(valid_lens, min=0, max=top_k).to(torch.int32)
    return topk_logical, vc


def _ref_pytorch_fp32(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    q_scales: Optional[torch.Tensor] = None,
    weight_scale: Optional[float] = None,
    kv_format: Optional[KVCacheFormat] = None,
    top_k: int = 2048,
    next_n: Optional[int] = None,
    mx_scale: bool = True,
    causal_verify: bool = True,
    per_token_seq_lens: Optional[torch.Tensor] = None,
    mla_block_table: Optional[torch.Tensor] = None,
    mla_block_size: Optional[int] = None,
    compact_to_front: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch FP32 reference (zero laoyao_ops GPU kernels!).

    Returns `(ref_indices, ref_valid_counts, ref_logits_fp32)`.
    """
    dev = q.device
    entry_bytes = int(kv_cache.size(2))
    fmt = kv_format if kv_format is not None else (KVCacheFormat.MXFP4 if entry_bytes == 68 else KVCacheFormat.FP8_E4M3)
    b = int(context_lens.size(0))
    if q.ndim == 4:
        q_dim = int(q.size(1))
    else:
        q_dim = next_n if next_n is not None else (int(context_lens.size(1)) if context_lens.ndim == 2 else 1)
    t_rows = b * q_dim
    block_size = int(kv_cache.size(1))
    max_k_cap = int(block_table.size(1)) * block_size
    valid_lens = _compute_valid_lens_1d(context_lens, b, q_dim, max_k_cap, causal_verify, per_token_seq_lens)

    if t_rows == 0:
        return (
            torch.empty((0, top_k), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0, 0), dtype=torch.float32, device=dev),
        )
    max_vl = int(valid_lens.max().item())
    if max_k_cap == 0 or max_vl == 0:
        return (
            torch.full((t_rows, top_k), -1, dtype=torch.int32, device=dev),
            torch.zeros((t_rows,), dtype=torch.int32, device=dev),
            torch.full((t_rows, max(1, max_vl)), float("-inf"), dtype=torch.float32, device=dev),
        )

    if q.dtype == torch.bfloat16:
        ws = 1.0 if weight_scale is None else float(weight_scale)
        q_3d = q.reshape(t_rows, int(q.size(-2)), int(q.size(-1)))
        w_2d = weights.reshape(t_rows, int(q.size(-2)))
        if fmt == KVCacheFormat.MXFP4:
            q_quant, q_sc_ref, w_ref = dsa_indexer_q_quant_fold_ref(
                q_3d, w_2d, ws, quant_format=fmt
            )
        else:
            q_quant, w_ref = dsa_indexer_q_quant_fold_ref(
                q_3d, w_2d, ws, quant_format=fmt
            )
            q_sc_ref = None
    else:
        q_quant = q.reshape(t_rows, int(q.size(-2)), int(q.size(-1)))
        q_sc_ref = q_scales.reshape(t_rows, int(q.size(-2))) if q_scales is not None else None
        w_ref = weights.reshape(t_rows, int(q.size(-2)))

    max_seqlen_k = ((max_vl + block_size - 1) // block_size) * block_size
    logits_f32 = dsa_indexer_mqa_logits_paged_ref(
        q_quant,
        kv_cache,
        w_ref,
        context_lens,
        block_table,
        q_scales=q_sc_ref,
        kv_format=fmt,
        next_n=q_dim,
        max_seqlen_k=max_seqlen_k,
        mx_scale=mx_scale,
        out_dtype=torch.float32,
        causal_verify=causal_verify,
        per_token_seq_lens=per_token_seq_lens,
    )

    out_idx = torch.full((t_rows, top_k), -1, dtype=torch.int32, device=dev)
    out_vc = torch.zeros((t_rows,), dtype=torch.int32, device=dev)
    mla_bs = block_size if mla_block_size is None else mla_block_size
    max_mla_blocks = int(mla_block_table.size(1)) if mla_block_table is not None else 0

    vls_cpu = valid_lens.detach().cpu().tolist()
    for r, vl in enumerate(vls_cpu):
        if vl <= 0:
            continue
        if vl <= top_k:
            logical = torch.arange(vl, dtype=torch.int32, device=dev)
        else:
            row_scores = logits_f32[r, :vl].clone()
            row_scores = torch.where(torch.isnan(row_scores), torch.full_like(row_scores, float("-inf")), row_scores)
            _, top_pos = torch.topk(row_scores, k=top_k, largest=True, sorted=True)
            logical = top_pos.to(torch.int32)

        if mla_block_table is None:
            out_idx[r, : logical.numel()] = logical
            out_vc[r] = logical.numel()
        else:
            req_i = r // q_dim
            blk_idx = torch.div(logical, mla_bs, rounding_mode="floor")
            tok_off = logical - blk_idx * mla_bs
            in_bounds = (blk_idx >= 0) & (blk_idx < max_mla_blocks)
            safe_blk = torch.where(in_bounds, blk_idx, torch.zeros_like(blk_idx))
            phys_blk = mla_block_table[req_i, safe_blk.long()]
            valid_map = in_bounds & (phys_blk >= 0)
            mapped = torch.where(valid_map, phys_blk * mla_bs + tok_off, torch.full_like(logical, -1))
            if compact_to_front:
                kept = mapped[valid_map]
                out_idx[r, : kept.numel()] = kept
                out_vc[r] = kept.numel()
            else:
                out_idx[r, : mapped.numel()] = mapped
                out_vc[r] = int(valid_map.sum().item())

    return out_idx, out_vc, logits_f32


def _assert_matches_pytorch_fp32_ref(
    got_idx: torch.Tensor,
    got_vc: torch.Tensor,
    ref_idx: torch.Tensor,
    ref_vc: torch.Tensor,
    ref_logits: torch.Tensor,
    valid_lens: torch.Tensor,
    top_k: int,
    label: str,
    *,
    min_recall: float = 0.99,
) -> None:
    """Verify fused GPU top-k output directly against independent PyTorch FP32 reference."""
    assert got_idx.shape == ref_idx.shape and got_idx.dtype == torch.int32, f"{label}: idx shape/dtype mismatch"
    assert got_vc.shape == ref_vc.shape and got_vc.dtype == torch.int32, f"{label}: vc shape/dtype mismatch"
    assert torch.equal(got_vc.cpu(), ref_vc.cpu()), f"{label}: valid_counts mismatch vs FP32 PyTorch ref"
    g_cpu = got_idx.detach().cpu()
    r_cpu = ref_idx.detach().cpu()
    vls = valid_lens.detach().cpu().tolist()
    for row, vl in enumerate(vls):
        vc = int(ref_vc[row].item())
        if vl <= top_k:
            assert torch.equal(g_cpu[row], r_cpu[row]), f"{label} row {row} short mismatch vs FP32 ref"
            continue
        assert bool((g_cpu[row, :vc] >= 0).all().item()), f"{label} row {row}: negative in valid prefix"
        if vc < top_k:
            assert bool((g_cpu[row, vc:] == -1).all().item()), f"{label} row {row}: non-(-1) in tail"
        gs = set(g_cpu[row, :vc].tolist())
        rs = set(r_cpu[row, :vc].tolist())
        assert len(gs) == vc, f"{label} row {row}: duplicate indices in fused output"
        recall = len(gs & rs) / max(vc, 1)
        if recall < min_recall:
            # Allow tie-boundary equality (when BF16 rounding ties near the k-th threshold).
            row_l = ref_logits[row, :vl].float()
            kth = float(torch.topk(row_l, k=top_k).values[-1].item())
            got_scores = row_l[g_cpu[row, :vc].long()]
            # Every selected key must be within BF16 rounding tolerance of the k-th threshold.
            tol = max(abs(kth) * 0.02, 1e-2)
            min_got = float(got_scores.min().item())
            assert min_got >= kth - tol, (
                f"{label} row {row}: recall={recall:.4f} < {min_recall} and min_got={min_got} < kth={kth} - {tol}"
            )


def _assert_exact_match(
    got_idx: torch.Tensor,
    got_vc: torch.Tensor,
    ref_idx: torch.Tensor,
    ref_vc: torch.Tensor,
    valid_lens: torch.Tensor,
    top_k: int,
    label: str,
    *,
    compact_to_front: bool = True,
    has_mla_bt: bool = False,
) -> None:
    assert got_idx.shape == ref_idx.shape and got_idx.dtype == torch.int32, (
        f"{label}: idx shape/dtype mismatch got={got_idx.shape}/{got_idx.dtype} ref={ref_idx.shape}/{ref_idx.dtype}"
    )
    assert got_vc.shape == ref_vc.shape and got_vc.dtype == torch.int32, (
        f"{label}: vc shape/dtype mismatch got={got_vc.shape}/{got_vc.dtype} ref={ref_vc.shape}/{ref_vc.dtype}"
    )

    g_vc = got_vc.detach().cpu()
    r_vc = ref_vc.detach().cpu()
    assert torch.equal(g_vc, r_vc), f"{label}: valid_counts mismatch got={g_vc.tolist()[:16]} ref={r_vc.tolist()[:16]}"

    g_idx = got_idx.detach().cpu()
    r_idx = ref_idx.detach().cpu()
    vls = valid_lens.detach().cpu().tolist()

    for r, vl in enumerate(vls):
        vc = int(r_vc[r].item())
        gr = g_idx[r]
        rr = r_idx[r]
        if vl <= top_k:
            # Short rows must match exact order [0, 1, ..., vl-1, -1, ...] (or exact remapped order)
            assert torch.equal(gr, rr), (
                f"{label} row {r} (short vl={vl}, vc={vc}): got={gr[:16].tolist()} ref={rr[:16].tolist()}"
            )
            continue

        if compact_to_front:
            # Tail [vc:top_k] must be all -1
            if vc < top_k:
                assert bool((gr[vc:] == -1).all().item()), (
                    f"{label} row {r} (vl={vl}, vc={vc}): non-(-1) in tail {gr[vc:vc+8].tolist()}"
                )
            if vc > 0:
                assert bool((gr[:vc] >= 0).all().item()), (
                    f"{label} row {r} (vl={vl}, vc={vc}): negative entry in valid prefix"
                )
            gs = torch.sort(gr[:vc]).values
            rs = torch.sort(rr[:vc]).values
            assert torch.equal(gs, rs), (
                f"{label} row {r} (vl={vl}, vc={vc}): sorted top-k mismatch "
                f"(diff={(gs != rs).sum().item()}/{vc}; got[:8]={gs[:8].tolist()} ref[:8]={rs[:8].tolist()})"
            )
            if not has_mla_bt:
                assert torch.unique(gs).numel() == vc, f"{label} row {r}: duplicate indices!"
        else:
            # Non-compacted OOB mode: multiset of all top_k slots (including -1s) must match exactly
            gs = torch.sort(gr).values
            rs = torch.sort(rr).values
            assert torch.equal(gs, rs), (
                f"{label} row {r} (non-compact vl={vl}, vc={vc}): sorted multiset mismatch "
                f"(diff={(gs != rs).sum().item()}/{top_k})"
            )


def _run_case(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    label: str,
    *,
    q_scales: Optional[torch.Tensor] = None,
    weight_scale: Optional[float] = None,
    kv_format: Optional[KVCacheFormat] = None,
    top_k: int = 2048,
    next_n: Optional[int] = None,
    mx_scale: bool = True,
    causal_verify: bool = True,
    per_token_seq_lens: Optional[torch.Tensor] = None,
    mla_block_table: Optional[torch.Tensor] = None,
    mla_block_size: Optional[int] = None,
    compact_to_front: bool = True,
    out_indices: Optional[torch.Tensor] = None,
    out_valid_counts: Optional[torch.Tensor] = None,
) -> None:
    got_idx, got_vc = dsa_fused_mqa_topk_paged(
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        q_scales=q_scales,
        weight_scale=weight_scale,
        kv_format=kv_format,
        top_k=top_k,
        next_n=next_n,
        mx_scale=mx_scale,
        causal_verify=causal_verify,
        per_token_seq_lens=per_token_seq_lens,
        mla_block_table=mla_block_table,
        mla_block_size=mla_block_size,
        compact_to_front=compact_to_front,
        out_indices=out_indices,
        out_valid_counts=out_valid_counts,
    )
    if out_indices is not None:
        assert got_idx.data_ptr() == out_indices.data_ptr()
    if out_valid_counts is not None:
        assert got_vc.data_ptr() == out_valid_counts.data_ptr()

    ref_idx, ref_vc = _ref_chain(
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        q_scales=q_scales,
        weight_scale=weight_scale,
        kv_format=kv_format,
        top_k=top_k,
        next_n=next_n,
        mx_scale=mx_scale,
        causal_verify=causal_verify,
        per_token_seq_lens=per_token_seq_lens,
        mla_block_table=mla_block_table,
        mla_block_size=mla_block_size,
        compact_to_front=compact_to_front,
    )
    b = int(context_lens.size(0))
    q_dim = int(q.size(1)) if q.ndim == 4 else (next_n if next_n is not None else (int(context_lens.size(1)) if context_lens.ndim == 2 else 1))
    max_k_cap = int(block_table.size(1)) * int(kv_cache.size(1))
    valid_lens = _compute_valid_lens_1d(context_lens, b, q_dim, max_k_cap, causal_verify, per_token_seq_lens)
    _assert_exact_match(
        got_idx,
        got_vc,
        ref_idx,
        ref_vc,
        valid_lens,
        top_k,
        label,
        compact_to_front=compact_to_front,
        has_mla_bt=mla_block_table is not None,
    )


def test_prequant_mxfp4_and_fp8(dev: torch.device) -> None:
    print("[1/8] Pre-quantized MXFP4 & FP8 (mx_scale=True/False, B=1..128, Q=1..8, S=0..100K)...")
    torch.manual_seed(1001)

    # Core B × Q × S matrix covering every Split-KV & Q-chunk regime
    configs = [
        # (fmt, mx_scale, B, Q, S_list, causal, w_dtype, as_3d)
        (KVCacheFormat.MXFP4, True, 1, 1, [0], True, torch.float32, False),
        (KVCacheFormat.MXFP4, True, 1, 1, [128], True, torch.float32, False),
        (KVCacheFormat.MXFP4, True, 1, 6, [2048], True, torch.bfloat16, False),
        (KVCacheFormat.MXFP4, True, 1, 6, [4096], True, torch.float32, True),
        (KVCacheFormat.MXFP4, True, 1, 6, [8192], True, torch.float32, False),
        (KVCacheFormat.MXFP4, True, 1, 6, [32768], True, torch.bfloat16, True),
        (KVCacheFormat.MXFP4, True, 1, 6, [100000], True, torch.float32, False),
        (KVCacheFormat.MXFP4, True, 8, 2, [512, 2048, 2049, 4096, 8192, 16384, 32768, 65536], True, torch.float32, False),
        (KVCacheFormat.MXFP4, True, 32, 4, [8192] * 32, True, torch.bfloat16, True),
        (KVCacheFormat.MXFP4, True, 48, 6, [32768] * 48, False, torch.float32, False),
        (KVCacheFormat.MXFP4, True, 128, 6, [4096] * 128, True, torch.float32, True),
        (KVCacheFormat.MXFP4, True, 8, 7, [12000] * 8, True, torch.float32, False),
        (KVCacheFormat.MXFP4, True, 8, 8, [16384] * 8, True, torch.bfloat16, True),
        # FP8 mx_scale=True
        (KVCacheFormat.FP8_E4M3, True, 1, 6, [100000], True, torch.float32, False),
        (KVCacheFormat.FP8_E4M3, True, 8, 6, [0, 128, 2048, 4096, 8192, 16384, 32768, 45000], True, torch.bfloat16, False),
        (KVCacheFormat.FP8_E4M3, True, 32, 6, [8192] * 32, True, torch.float32, True),
        (KVCacheFormat.FP8_E4M3, True, 48, 6, [32768] * 48, True, torch.float32, False),
        (KVCacheFormat.FP8_E4M3, True, 128, 1, [8192] * 128, False, torch.bfloat16, True),
        (KVCacheFormat.FP8_E4M3, True, 4, 8, [12288] * 4, True, torch.float32, False),
        # FP8 mx_scale=False (FP32 k_scales)
        (KVCacheFormat.FP8_E4M3, False, 1, 6, [32768], True, torch.float32, False),
        (KVCacheFormat.FP8_E4M3, False, 16, 6, [8192] * 16, True, torch.bfloat16, True),
        (KVCacheFormat.FP8_E4M3, False, 128, 2, [4096] * 128, True, torch.float32, False),
    ]

    for idx, (fmt, mx_sc, b, q_dim, s_list, causal, w_dtype, as_3d) in enumerate(configs):
        shared_pool = 512 if (b * max(s_list) > 64 * 8192) else None
        kv, bt, ctx = _make_kv_cache_and_table(
            s_list, fmt=fmt, mx_scale=mx_sc, shared_pool_blocks=shared_pool, dev=dev
        )
        if fmt == KVCacheFormat.MXFP4:
            q_t, q_sc = _make_mxfp4_q(b, q_dim, 32, dev)
        else:
            q_t, q_sc = _make_fp8_q(b, q_dim, 32, dev), None
        w = (torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev) * 0.5).to(w_dtype)

        if as_3d:
            q_in = q_t.reshape(b * q_dim, 32, q_t.size(-1))
            q_sc_in = q_sc.reshape(b * q_dim, 32) if q_sc is not None else None
            w_in = w.reshape(b * q_dim, 32)
            nn = q_dim
        else:
            q_in, q_sc_in, w_in, nn = q_t, q_sc, w, None

        _run_case(
            q_in,
            kv,
            w_in,
            ctx,
            bt,
            f"prequant#{idx}({fmt.value},mx={mx_sc},B={b},Q={q_dim},Smax={max(s_list)})",
            q_scales=q_sc_in,
            kv_format=None if (idx % 2 == 0) else fmt,
            next_n=nn,
            mx_scale=mx_sc,
            causal_verify=causal,
        )

    # Test 2D context_lens, 1D & 2D per_token_seq_lens, and preallocated strided outputs
    b, q_dim = 6, 4
    s_list = [4096, 8192, 2048, 6000, 128, 12000]
    kv, bt, ctx = _make_kv_cache_and_table(s_list, fmt=KVCacheFormat.MXFP4, dev=dev)
    q_t, q_sc = _make_mxfp4_q(b, q_dim, 32, dev)
    w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev)
    ptl_2d = torch.stack([torch.clamp(ctx - q_dim + 1 + r, min=0) for r in range(q_dim)], dim=1).contiguous()
    ptl_2d[3, 1] = 2048  # mixed short + long within the SAME request!
    ptl_2d[3, 2] = 0
    _run_case(q_t, kv, w, ptl_2d, bt, "ctx_2d_mixed_within_req", q_scales=q_sc)
    _run_case(q_t, kv, w, ctx, bt, "ptl_2d", q_scales=q_sc, per_token_seq_lens=ptl_2d)
    _run_case(
        q_t.reshape(b * q_dim, 32, 64),
        kv,
        w.reshape(b * q_dim, 32),
        ctx,
        bt,
        "ptl_1d_strided_out",
        q_scales=q_sc.reshape(b * q_dim, 32),
        next_n=q_dim,
        per_token_seq_lens=ptl_2d.reshape(b * q_dim),
        out_indices=torch.empty((b * q_dim, 2048 + 16), dtype=torch.int32, device=dev)[:, :2048],
        out_valid_counts=torch.empty((b * q_dim,), dtype=torch.int32, device=dev),
    )
    print("  OK")


def test_fused_bf16_q_quant_fold(dev: torch.device) -> None:
    print("[2/8] Fused BF16 Q quant + weight folding (MXFP4 & FP8, bit-exact vs 4-kernel chain)...")
    torch.manual_seed(2002)

    cases = [
        (KVCacheFormat.MXFP4, True, 1, 6, [32768], 1.0),
        (KVCacheFormat.MXFP4, True, 16, 6, [8192] * 16, 128.0**-0.5),
        (KVCacheFormat.MXFP4, True, 48, 6, [16384] * 48, 0.375),
        (KVCacheFormat.MXFP4, True, 4, 8, [12000, 2048, 0, 8192], None),
        (KVCacheFormat.FP8_E4M3, True, 1, 6, [32768], 128.0**-0.5),
        (KVCacheFormat.FP8_E4M3, True, 16, 6, [8192] * 16, 0.25),
        (KVCacheFormat.FP8_E4M3, True, 48, 6, [16384] * 48, 1.0),
        (KVCacheFormat.FP8_E4M3, False, 8, 6, [10000] * 8, 0.5),
        # Multi-macro-batch test: B=80, Q=6, S=100K -> 96 MiB > 80 MiB cap -> 2 macro-batches!
        (KVCacheFormat.MXFP4, True, 80, 6, [100000] * 80, 128.0**-0.5),
    ]
    for idx, (fmt, mx_sc, b, q_dim, s_list, ws) in enumerate(cases):
        shared_pool = 512 if (b * max(s_list) > 64 * 8192) else None
        kv, bt, ctx = _make_kv_cache_and_table(
            s_list, fmt=fmt, mx_scale=mx_sc, shared_pool_blocks=shared_pool, dev=dev
        )
        q_bf16 = _make_bf16_q(b, q_dim, 32, dev)
        w = torch.randn((b, q_dim, 32), dtype=torch.bfloat16 if (idx % 2 == 0) else torch.float32, device=dev)
        mla_bt = _make_mla_block_table(b, max(1, int(bt.size(1))), dev)
        _run_case(
            q_bf16,
            kv,
            w,
            ctx,
            bt,
            f"bf16_q#{idx}({fmt.value},mx={mx_sc},B={b},Q={q_dim},ws={ws})",
            weight_scale=ws,
            kv_format=fmt,
            mx_scale=mx_sc,
            mla_block_table=mla_bt,
        )

    # Also verify >= 99.5% recall against FP32 reference for BOTH MXFP4 and FP8!
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        b, q_dim = 4, 6
        kv, bt, ctx = _make_kv_cache_and_table([16384] * b, fmt=fmt, dev=dev)
        q_bf16 = _make_bf16_q(b, q_dim, 32, dev)
        w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev)
        got_i, _ = dsa_fused_mqa_topk_paged(
            q_bf16, kv, w, ctx, bt, weight_scale=128.0**-0.5, kv_format=fmt, top_k=2048
        )
        ref32_i, _ = _ref_chain(
            q_bf16, kv, w, ctx, bt, weight_scale=128.0**-0.5, kv_format=fmt, top_k=2048,
            out_dtype=torch.float32,
        )
        got_cpu = got_i.cpu().tolist()
        ref_cpu = ref32_i.cpu().tolist()
        min_recall = min(len(set(g) & set(r)) / 2048.0 for g, r in zip(got_cpu, ref_cpu))
        assert min_recall >= 0.995, f"FP32 recall too low for {fmt.value}: {min_recall:.4f}"
    print("  OK")


def test_mla_block_table_remap(dev: torch.device) -> None:
    print("[3/8] Direct MLA block-table remap (block_size=64/16/48, compact=True/False, in-bounds & OOB)...")
    torch.manual_seed(3003)

    # Cover all Stage 1 / Stage 2 remap paths:
    # B=128 -> kv_splits=1 (Stage 1 direct remap)
    # B=32  -> kv_splits=4 (Stage 2 register merge remap)
    # B=1   -> kv_splits=32 (Stage 2 streaming merge remap)
    # Short rows (vl <= top_k) with in-bounds & OOB mla_bt
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        for b, s_val, mla_bs, oob_ratio, compact in [
            (1, 32768, 64, 1.0, True),
            (1, 32768, 16, 1.0, True),
            (1, 32768, 48, 0.5, True),    # streaming merge + non-pow2 + OOB compact
            (1, 32768, 48, 0.5, False),   # streaming merge + non-pow2 + OOB non-compact
            (16, 8192, 64, 1.0, True),
            (16, 8192, 16, 0.6, True),    # register merge + bs=16 + OOB compact
            (16, 8192, 16, 0.6, False),   # register merge + bs=16 + OOB non-compact
            (96, 4096, 64, 1.0, True),    # single-split direct remap
            (96, 4096, 48, 0.5, True),    # single-split + non-pow2 + OOB compact
            (96, 4096, 48, 0.5, False),   # single-split + non-pow2 + OOB non-compact
            (4, 1024, 16, 0.5, True),     # short rows + OOB
        ]:
            q_dim = 6 if b <= 16 else 2
            s_list = [s_val] * b
            if b >= 4 and s_val > 2048:
                s_list[0] = 0
                s_list[1] = 512
                s_list[2] = 2048
            shared_pool = 512 if (b * s_val > 32 * 8192) else None
            kv, bt, ctx = _make_kv_cache_and_table(s_list, fmt=fmt, shared_pool_blocks=shared_pool, dev=dev)
            if fmt == KVCacheFormat.MXFP4:
                q_t, q_sc = _make_mxfp4_q(b, q_dim, 32, dev)
            else:
                q_t, q_sc = _make_fp8_q(b, q_dim, 32, dev), None
            w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev)
            full_mla_blocks = (s_val + mla_bs - 1) // mla_bs
            max_mla_blocks = max(1, int(full_mla_blocks * oob_ratio))
            mla_bt = _make_mla_block_table(b, max_mla_blocks, dev)
            # Also test strided mla_block_table when oob_ratio < 1
            if oob_ratio < 1.0:
                mla_bt_pad = torch.full((b, max_mla_blocks + 7), -99, dtype=torch.int32, device=dev)
                mla_bt_pad[:, :max_mla_blocks].copy_(mla_bt)
                mla_bt = mla_bt_pad[:, :max_mla_blocks]
            _run_case(
                q_t,
                kv,
                w,
                ctx,
                bt,
                f"remap({fmt.value},B={b},S={s_val},mbs={mla_bs},oob={oob_ratio},cmp={compact})",
                q_scales=q_sc,
                mla_block_table=mla_bt,
                mla_block_size=mla_bs,
                compact_to_front=compact,
            )
    print("  OK")


def test_arbitrary_block_stride_bytes(dev: torch.device) -> None:
    print("[4/8] Arbitrary block_stride_bytes (HiSparse & packed [MLA | Indexer] pools)...")
    torch.manual_seed(4004)

    stride_cases = [
        (KVCacheFormat.MXFP4, 4608),   # HiSparse aligned MXFP4
        (KVCacheFormat.MXFP4, 41216),  # Packed [MLA | Indexer] MXFP4
        (KVCacheFormat.FP8_E4M3, 8704),   # HiSparse aligned FP8
        (KVCacheFormat.FP8_E4M3, 50432),  # Packed [MLA | Indexer] FP8
    ]
    for fmt, stride_b in stride_cases:
        b, q_dim = 8, 6
        s_list = [8192, 4096, 2048, 12000, 0, 128, 16384, 6000]
        kv, bt, ctx = _make_kv_cache_and_table(
            s_list, fmt=fmt, block_stride_bytes=stride_b, poison_block0=True, dev=dev
        )
        q_bf16 = _make_bf16_q(b, q_dim, 32, dev)
        w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev)
        mla_bt = _make_mla_block_table(b, int(bt.size(1)), dev)
        _run_case(
            q_bf16,
            kv,
            w,
            ctx,
            bt,
            f"stride({fmt.value},stride={stride_b})",
            weight_scale=0.125,
            kv_format=fmt,
            mla_block_table=mla_bt,
        )
    print("  OK")


def test_general_path(dev: torch.device) -> None:
    print("[5/8] General path (block_size=16/32/48, H=1/8/16/64, unaligned views, BF16 & pre-quant)...")
    torch.manual_seed(5005)

    general_cases = [
        (KVCacheFormat.MXFP4, True, 16, 32, 3, 2, [0, 128, 4096], False),
        (KVCacheFormat.MXFP4, True, 32, 16, 2, 4, [3000, 5000], True),
        (KVCacheFormat.MXFP4, True, 48, 64, 2, 2, [2048, 6000], False),
        (KVCacheFormat.MXFP4, True, 64, 1, 3, 3, [512, 2048, 4500], True),
        (KVCacheFormat.FP8_E4M3, True, 16, 8, 2, 3, [2500, 6000], False),
        (KVCacheFormat.FP8_E4M3, False, 32, 32, 2, 4, [1000, 4200], True),
        (KVCacheFormat.FP8_E4M3, True, 48, 64, 2, 2, [5000, 3000], False),
    ]
    for idx, (fmt, mx_sc, bs, h, b, q_dim, s_list, use_bf16) in enumerate(general_cases):
        kv, bt, ctx = _make_kv_cache_and_table(
            s_list, fmt=fmt, block_size=bs, mx_scale=mx_sc, dev=dev
        )
        if use_bf16:
            q_t, q_sc, ws = _make_bf16_q(b, q_dim, h, dev), None, 0.25
        elif fmt == KVCacheFormat.MXFP4:
            q_t, q_sc, ws = *_make_mxfp4_q(b, q_dim, h, dev), None
        else:
            q_t, q_sc, ws = _make_fp8_q(b, q_dim, h, dev), None, None
        w = torch.randn((b, q_dim, h), dtype=torch.float32, device=dev)
        mla_bt = _make_mla_block_table(b, max(1, int(bt.size(1)) // 2), dev) if (idx % 2 == 0) else None
        _run_case(
            q_t,
            kv,
            w,
            ctx,
            bt,
            f"general#{idx}({fmt.value},bs={bs},H={h},bf16={use_bf16})",
            q_scales=q_sc,
            weight_scale=ws,
            kv_format=fmt,
            mx_scale=mx_sc,
            mla_block_table=mla_bt,
            mla_block_size=bs if mla_bt is not None else None,
            compact_to_front=(idx % 3 != 0),
        )

    # Unaligned kv_cache view (offset by 4 bytes so TMA 16B alignment check routes to general path)
    b, q_dim = 2, 2
    s_list = [4096, 6000]
    kv_base, bt, ctx = _make_kv_cache_and_table(s_list, fmt=KVCacheFormat.MXFP4, block_size=64, dev=dev)
    num_blk, bs, eb = kv_base.shape
    raw_unaligned = torch.zeros((num_blk * bs * eb + 16,), dtype=torch.uint8, device=dev)
    raw_unaligned[4 : 4 + num_blk * bs * eb].copy_(kv_base.reshape(-1))
    kv_unaligned = raw_unaligned[4 : 4 + num_blk * bs * eb].view(num_blk, bs, eb)
    q_t, q_sc = _make_mxfp4_q(b, q_dim, 32, dev)
    w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev)
    _run_case(q_t, kv_unaligned, w, ctx, bt, "general_unaligned_kv", q_scales=q_sc)
    print("  OK")


def test_adversarial_distributions(dev: torch.device) -> None:
    print("[6/8] Adversarial distributions (ReLU zeros, constant plateau, spikes, sinks, NaN/Inf, top_k, B=0)...")
    torch.manual_seed(6006)

    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        is_fp4 = fmt == KVCacheFormat.MXFP4
        row_bytes = 64 if is_fp4 else 128
        entry_bytes = row_bytes + 4

        # (a) All-ReLU-zeros: positive Q, negative K (or all-zero Q) -> every score == 0.0 -> exact [0..top_k-1]
        for b, s_val in [(1, 16384), (48, 8192), (128, 4096)]:
            q_dim = 6 if b <= 48 else 2
            kv, bt, ctx = _make_kv_cache_and_table([s_val] * b, fmt=fmt, shared_pool_blocks=128, dev=dev)
            if is_fp4:
                q_t = torch.zeros((b, q_dim, 32, 64), dtype=torch.uint8, device=dev)
                q_sc = torch.full((b, q_dim, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
            else:
                q_t = torch.zeros((b, q_dim, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
                q_sc = None
            w = torch.ones((b, q_dim, 32), dtype=torch.float32, device=dev)
            _run_case(q_t, kv, w, ctx, bt, f"adv_all_zero({fmt.value},B={b},S={s_val})", q_scales=q_sc)

        # (b) Constant non-zero finite plateau (all blocks identical -> every key has identical score > 0)
        for b, s_val in [(1, 32768), (16, 16384), (96, 8192)]:
            q_dim = 4
            num_blocks = 3
            pool = torch.zeros((num_blocks, 64, entry_bytes), dtype=torch.uint8, device=dev)
            if is_fp4:
                pool[1, :, :64].fill_(0x22)  # E2M1 +1.0 in every nibble
                pool[1, :, 64:].fill_(127)   # UE8M0 2^0 = 1.0
                q_t = torch.full((b, q_dim, 32, 64), 0x22, dtype=torch.uint8, device=dev)
                q_sc = torch.full((b, q_dim, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
            else:
                one_u8 = torch.ones((1,), dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8).item()
                pool[1, :, :128].fill_(one_u8)
                pool[1, :, 128:].fill_(127)
                q_t = torch.ones((b, q_dim, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
                q_sc = None
            n_pages = s_val // 64
            bt = torch.ones((b, n_pages), dtype=torch.int32, device=dev)
            ctx = torch.full((b,), s_val, dtype=torch.int32, device=dev)
            w = torch.ones((b, q_dim, 32), dtype=torch.float32, device=dev)
            _run_case(q_t, pool, w, ctx, bt, f"adv_const_plateau({fmt.value},B={b},S={s_val})", q_scales=q_sc)

        # (c) Recency spike + Attention sink + Sparse mid-body spikes (adversarial for stratified tau!)
        b, q_dim, s_val = 4, 6, 32768
        n_pages = s_val // 64  # 512 pages
        # Block 1 = low background, Block 2 = medium, Block 3 = huge spike!
        pool = torch.zeros((4, 64, entry_bytes), dtype=torch.uint8, device=dev)
        if is_fp4:
            pool[1, :, :64].fill_(0x11)  # +0.5
            pool[1, :, 64:].fill_(124)   # 2^-3
            pool[2, :, :64].fill_(0x33)  # +1.5
            pool[2, :, 64:].fill_(127)   # 2^0
            pool[3, :, :64].fill_(0x77)  # +6.0
            pool[3, :, 64:].fill_(132)   # 2^5
            q_t = torch.full((b, q_dim, 32, 64), 0x22, dtype=torch.uint8, device=dev)
            q_sc = torch.full((b, q_dim, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
        else:
            v_lo = torch.full((1,), 0.25, dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8).item()
            v_md = torch.full((1,), 1.5, dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8).item()
            v_hi = torch.full((1,), 16.0, dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8).item()
            pool[1, :, :128].fill_(v_lo); pool[1, :, 128:].fill_(125)
            pool[2, :, :128].fill_(v_md); pool[2, :, 128:].fill_(127)
            pool[3, :, :128].fill_(v_hi); pool[3, :, 128:].fill_(131)
            q_t = torch.ones((b, q_dim, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
            q_sc = None

        bt = torch.ones((b, n_pages), dtype=torch.int32, device=dev)
        # Req 0: recency spike (last 8 pages = 512 keys huge)
        bt[0, -8:] = 3
        # Req 1: attention sink (first 4 pages huge) + 1 isolated spike in the middle
        bt[1, :4] = 3
        bt[1, 200:204] = 3
        # Req 2: 20 scattered spike pages (1280 spike keys < 2048 so tau must drop cleanly to body!)
        for sp_p in range(17, n_pages - 10, 25):
            bt[2, sp_p] = 3
        # Req 3: 40 medium pages + 10 spike pages (forces compaction / exact recovery stress)
        bt[3, 100:140] = 2
        bt[3, 300:310] = 3
        ctx = torch.full((b,), s_val, dtype=torch.int32, device=dev)
        w = torch.ones((b, q_dim, 32), dtype=torch.float32, device=dev)
        _run_case(q_t, pool, w, ctx, bt, f"adv_spikes_sinks({fmt.value})", q_scales=q_sc)

        # (c2) Forced exact_recover_4pass_128 trigger (single-split B=128, S=16384 -> T=128 tiles):
        # Put high-score keys ONLY on exact sampled tiles with 24/64 keys hot -> sample predicts >2048
        # hot keys across T=128 tiles, setting high tau, while actual hot keys < 2048 -> underflow recovery!
        pool_rec = pool.clone()
        # Make block 3 half-hot (first 24 keys hot, last 40 keys low)
        pool_rec[3, 24:, :].copy_(pool[1, 24:, :])
        b_rec, q_rec, s_rec = 128, 2, 16384
        n_pages_rec = s_rec // 64
        bt_rec = torch.ones((b_rec, n_pages_rec), dtype=torch.int32, device=dev)
        # Put block 3 on every 8th page pair (hits most sampled tiles, total hot keys = 16*2*24 = 768 < 2048!)
        for p0 in range(0, n_pages_rec, 16):
            bt_rec[:, p0 : min(p0 + 2, n_pages_rec)] = 3
        bt_rec[:, -6:] = 3
        # Put medium block 2 on some unsampled pages so recovery must distinguish block 2 vs block 1!
        bt_rec[:, 5:35] = 2
        ctx_rec = torch.full((b_rec,), s_rec, dtype=torch.int32, device=dev)
        if is_fp4:
            q_rec_t = torch.full((b_rec, q_rec, 32, 64), 0x22, dtype=torch.uint8, device=dev)
            q_rec_sc = torch.full((b_rec, q_rec, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
        else:
            q_rec_t = torch.ones((b_rec, q_rec, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
            q_rec_sc = None
        w_rec = torch.ones((b_rec, q_rec, 32), dtype=torch.float32, device=dev)
        mla_bt_rec = _make_mla_block_table(b_rec, n_pages_rec, dev)
        _run_case(
            q_rec_t, pool_rec, w_rec, ctx_rec, bt_rec,
            f"adv_exact_recover({fmt.value})",
            q_scales=q_rec_sc,
            mla_block_table=mla_bt_rec,
        )

        # (d) NaN / +Inf / -Inf weights & negative weights
        b, q_dim = 4, 4
        kv, bt, ctx = _make_kv_cache_and_table([8192, 4096, 16384, 3000], fmt=fmt, dev=dev)
        if is_fp4:
            q_t, q_sc = _make_mxfp4_q(b, q_dim, 32, dev)
        else:
            q_t, q_sc = _make_fp8_q(b, q_dim, 32, dev), None
        w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev)
        w[0, 0, 0] = float("nan")     # whole row becomes NaN -> canonicalized to -inf -> [0..top_k-1]
        w[1, :, :] = -torch.abs(w[1]) - 0.1  # all negative scores!
        w[2, 1, 3] = float("inf")
        w[3, 2, 5] = float("-inf")
        _run_case(q_t, kv, w, ctx, bt, f"adv_nan_inf_neg({fmt.value})", q_scales=q_sc)

    # (e) Mixed short + long batch + non-default top_k (64, 512, 1500, 4096)
    s_mixed = [0, 1, 63, 64, 512, 2048, 2049, 4096, 8192, 32768]
    kv, bt, ctx = _make_kv_cache_and_table(s_mixed, fmt=KVCacheFormat.MXFP4, dev=dev)
    q_t, q_sc = _make_mxfp4_q(len(s_mixed), 6, 32, dev)
    w = torch.randn((len(s_mixed), 6, 32), dtype=torch.float32, device=dev)
    for k in (64, 512, 1500, 4096):
        _run_case(q_t, kv, w, ctx, bt, f"adv_mixed_topk_{k}", q_scales=q_sc, top_k=k)

    # (f) B=0 and max_num_blocks=0 edge cases
    kv0, bt0, ctx0 = _make_kv_cache_and_table([], fmt=KVCacheFormat.MXFP4, dev=dev)
    q0 = torch.empty((0, 6, 32, 64), dtype=torch.uint8, device=dev)
    qsc0 = torch.empty((0, 6, 32), dtype=torch.int32, device=dev)
    w0 = torch.empty((0, 6, 32), dtype=torch.float32, device=dev)
    out_i0, out_v0 = dsa_fused_mqa_topk_paged(q0, kv0, w0, ctx0, bt0, q_scales=qsc0)
    assert out_i0.shape == (0, 2048) and out_v0.shape == (0,)

    kv_z, bt_z, ctx_z = _make_kv_cache_and_table([0, 0, 0], fmt=KVCacheFormat.FP8_E4M3, min_max_blocks=0, dev=dev)
    q_z = _make_fp8_q(3, 6, 32, dev)
    w_z = torch.randn((3, 6, 32), dtype=torch.float32, device=dev)
    out_iz, out_vz = dsa_fused_mqa_topk_paged(q_z, kv_z, w_z, ctx_z, bt_z)
    assert out_iz.shape == (18, 2048) and bool((out_iz == -1).all().item())
    assert out_vz.shape == (18,) and bool((out_vz == 0).all().item())
    print("  OK")


def test_cuda_graph_capture_and_mutated_replay(dev: torch.device) -> None:
    print("[7/8] Full CUDA Graph capture & dynamically mutated context_lens replay...")
    torch.manual_seed(7007)

    for fmt, use_bf16, b in [
        (KVCacheFormat.MXFP4, True, 16),   # kv_splits = 8 (register merge)
        (KVCacheFormat.MXFP4, False, 1),   # kv_splits = 32 (streaming merge)
        (KVCacheFormat.FP8_E4M3, True, 48),  # kv_splits = 3 (register merge)
        (KVCacheFormat.FP8_E4M3, False, 16),
    ]:
        q_dim = 6
        max_cap = 32768
        kv, bt, ctx = _make_kv_cache_and_table(
            [max_cap] * b, fmt=fmt, shared_pool_blocks=512, dev=dev
        )
        mla_bt = _make_mla_block_table(b, int(bt.size(1)), dev)
        if use_bf16:
            q_t, q_sc, ws = _make_bf16_q(b, q_dim, 32, dev), None, 128.0**-0.5
        elif fmt == KVCacheFormat.MXFP4:
            q_t, q_sc, ws = *_make_mxfp4_q(b, q_dim, 32, dev), None
        else:
            q_t, q_sc, ws = _make_fp8_q(b, q_dim, 32, dev), None, None
        w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev)
        out_i = torch.empty((b * q_dim, 2048), dtype=torch.int32, device=dev)
        out_v = torch.empty((b * q_dim,), dtype=torch.int32, device=dev)

        # Warmup on default stream to populate static workspace cache
        dsa_fused_mqa_topk_paged(
            q_t, kv, w, ctx, bt,
            q_scales=q_sc, weight_scale=ws, kv_format=fmt,
            mla_block_table=mla_bt, out_indices=out_i, out_valid_counts=out_v,
        )
        torch.cuda.synchronize(dev)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            dsa_fused_mqa_topk_paged(
                q_t, kv, w, ctx, bt,
                q_scales=q_sc, weight_scale=ws, kv_format=fmt,
                mla_block_table=mla_bt, out_indices=out_i, out_valid_counts=out_v,
            )

        # Replay the SAME captured graph across dramatically different runtime context_lens!
        schedules = [
            [8192] * b,
            [512] * b,      # short bypass inside captured split-KV graph!
            [32768] * b,    # full 32K
            [0] * b,        # all-zero padding batch!
            [([0, 2048, 8192, 32768])[i % 4] for i in range(b)],  # mixed short+long!
            [16384] * b,
        ]
        for step, lens in enumerate(schedules):
            ctx.copy_(torch.tensor(lens, dtype=torch.int32, device=dev))
            out_i.fill_(-777)
            out_v.fill_(-777)
            g.replay()
            torch.cuda.synchronize(dev)
            ref_i, ref_v = _ref_chain(
                q_t, kv, w, ctx, bt,
                q_scales=q_sc, weight_scale=ws, kv_format=fmt,
                mla_block_table=mla_bt,
            )
            vl = _compute_valid_lens_1d(ctx, b, q_dim, int(bt.size(1)) * 64, True, None)
            _assert_exact_match(
                out_i, out_v, ref_i, ref_v, vl, 2048,
                f"cudagraph({fmt.value},bf16={use_bf16},B={b},step={step})",
                has_mla_bt=True,
            )

    clear_workspaces()
    print("  OK")


def test_fail_fast_contracts_and_aot_specs(dev: torch.device) -> None:
    print("[8/8] Fail-fast API contracts & AOT spec verification...")
    specs = get_dsa_fused_mqa_topk_paged_aot_specs()
    assert len(specs) == 2
    assert all(s.op_name == "dsa_fused_mqa_topk_paged" for s in specs)
    keys = {dict(s.static_key)["kv_format"] for s in specs}
    assert keys == {"mxfp4", "fp8_e4m3"}
    ws_16 = dsa_fused_mqa_topk_paged_workspace_bytes(16, 6, 256, 64, 2048, 148)
    assert ws_16 > 0
    # Macro-batching bounds workspace even for huge B=512, S=128K!
    ws_huge = dsa_fused_mqa_topk_paged_workspace_bytes(512, 6, 2048, 64, 2048, 148)
    assert 0 < ws_huge <= 85 * 1024 * 1024, f"expected bounded L2-hot workspace, got {ws_huge}"
    assert dsa_fused_mqa_topk_paged_workspace_bytes(16, 6, 32, 64, 2048, 148) == 256  # static short-circuit

    kv4, bt, ctx = _make_kv_cache_and_table([4096, 4096], fmt=KVCacheFormat.MXFP4, dev=dev)
    kv8, _, _ = _make_kv_cache_and_table([4096, 4096], fmt=KVCacheFormat.FP8_E4M3, dev=dev)
    q4, qsc4 = _make_mxfp4_q(2, 6, 32, dev)
    q8 = _make_fp8_q(2, 6, 32, dev)
    qbf = _make_bf16_q(2, 6, 32, dev)
    w = torch.randn((2, 6, 32), dtype=torch.float32, device=dev)

    # weight_scale with pre-quantized q must fail-fast
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q4, kv4, w, ctx, bt, q_scales=qsc4, weight_scale=0.5),
        "weight_scale with pre-quantized MXFP4 q",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q8, kv8, w, ctx, bt, weight_scale=0.5),
        "weight_scale with pre-quantized FP8 q",
    )
    # q_scales with BF16 or FP8 q must fail-fast
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(qbf, kv4, w, ctx, bt, q_scales=qsc4),
        "q_scales with BF16 q",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q8, kv8, w, ctx, bt, q_scales=qsc4),
        "q_scales with FP8 q",
    )
    # missing q_scales for pre-quantized MXFP4 must fail-fast
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q4, kv4, w, ctx, bt),
        "missing q_scales for MXFP4 q",
    )
    # mismatched kv_format vs kv_cache entry bytes
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q4, kv8, w, ctx, bt, q_scales=qsc4, kv_format=KVCacheFormat.MXFP4),
        "mismatched kv_format vs kv_cache",
    )
    # invalid top_k / non-finite weight_scale / aliasing
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q4, kv4, w, ctx, bt, q_scales=qsc4, top_k=0),
        "top_k=0",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(qbf, kv4, w, ctx, bt, weight_scale=math.nan),
        "NaN weight_scale",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q4, kv4, w, ctx, bt, q_scales=qsc4, out_valid_counts=ctx[:12]),
        "wrong out_valid_counts shape",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_mqa_topk_paged(q4, kv4, w, ctx, bt, q_scales=qsc4, mla_block_size=64),
        "mla_block_size without mla_block_table",
    )
    print("  OK")


def test_pytorch_fp32_ref_and_non_div4_heads_regression(dev: torch.device) -> None:
    """Verify against independent pure-PyTorch FP32 ref AND non-div-4 H FP8+BF16 deadlock regression."""
    print("[9/11] Pure-PyTorch FP32 ref & non-div-4 H (1,3,5,7,13,31,33) FP8+BF16 regression...")
    torch.manual_seed(9001)

    # 1. Regression for Bug 2: fused_mqa_topk_paged_general_kernel with FP8_E4M3 + BF16 Q + vlen > top_k + H % 4 != 0
    for h in (1, 3, 5, 7, 13, 31, 33):
        for fmt in (KVCacheFormat.FP8_E4M3, KVCacheFormat.MXFP4):
            b, q_dim, top_k = 2, 3, 64
            s_list = [192, 320]  # both > top_k so general kernel enters top-k path
            kv, bt, ctx = _make_kv_cache_and_table(s_list, fmt=fmt, block_size=64, dev=dev)
            q_bf16 = _make_bf16_q(b, q_dim, h, dev)
            w = torch.randn((b, q_dim, h), dtype=torch.float32, device=dev) * 0.5
            got_i, got_v = dsa_fused_mqa_topk_paged(
                q_bf16, kv, w, ctx, bt, weight_scale=0.125, kv_format=fmt, top_k=top_k
            )
            ref_i, ref_v, ref_l = _ref_pytorch_fp32(
                q_bf16, kv, w, ctx, bt, weight_scale=0.125, kv_format=fmt, top_k=top_k
            )
            vl = _compute_valid_lens_1d(ctx, b, q_dim, int(bt.size(1)) * 64, True, None)
            _assert_matches_pytorch_fp32_ref(
                got_i, got_v, ref_i, ref_v, ref_l, vl, top_k,
                f"fp32_ref_nondiv4({fmt.value},H={h})",
            )

    # 2. Fast-path pure-PyTorch FP32 ref verification (MXFP4 & FP8, BF16 Q & pre-quant, mixed varlen)
    varlen = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        kv, bt, ctx = _make_kv_cache_and_table(varlen, fmt=fmt, block_size=64, dev=dev)
        b = len(varlen)
        for q_dim, top_k in ((1, 64), (3, 512), (7, 2048)):
            q_bf16 = _make_bf16_q(b, q_dim, 32, dev)
            w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev) * 0.5
            got_i, got_v = dsa_fused_mqa_topk_paged(
                q_bf16, kv, w, ctx, bt, weight_scale=0.125, kv_format=fmt, top_k=top_k
            )
            ref_i, ref_v, ref_l = _ref_pytorch_fp32(
                q_bf16, kv, w, ctx, bt, weight_scale=0.125, kv_format=fmt, top_k=top_k
            )
            vl = _compute_valid_lens_1d(ctx, b, q_dim, int(bt.size(1)) * 64, True, None)
            _assert_matches_pytorch_fp32_ref(
                got_i, got_v, ref_i, ref_v, ref_l, vl, top_k,
                f"fp32_ref_varlen({fmt.value},Q={q_dim},K={top_k})",
            )
    print("  OK")


def test_pdl_chained_context_lens_writer(dev: torch.device) -> None:
    """Regression for Bug 3: GPU producer writes context_lens immediately before fused_mqa_topk_paged (PDL)."""
    print("[10/11] PDL-chained context_lens writer stress (eager + CUDA Graph)...")
    torch.manual_seed(9002)

    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        b, q_dim, max_s = 16, 6, 8192
        kv, bt, _ = _make_kv_cache_and_table([max_s] * b, fmt=fmt, shared_pool_blocks=256, dev=dev)
        q_bf16 = _make_bf16_q(b, q_dim, 32, dev)
        w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev) * 0.5
        ctx_dyn = torch.zeros((b,), dtype=torch.int32, device=dev)
        ctx_src = torch.full((b,), max_s, dtype=torch.int32, device=dev)
        out_i = torch.empty((b * q_dim, 2048), dtype=torch.int32, device=dev)
        out_v = torch.empty((b * q_dim,), dtype=torch.int32, device=dev)
        # Heavy GPU producer work to create real PDL overlap with fused_mqa_paged_fast_kernel
        mat_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
        mat_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
        mat_c = torch.empty((1024, 1024), dtype=torch.bfloat16, device=dev)

        def step_fn() -> None:
            torch.mm(mat_a, mat_b, out=mat_c)
            # Producer kernel writes context_lens immediately before fused_mqa_topk_paged!
            torch.add(ctx_src, 0, out=ctx_dyn)
            dsa_fused_mqa_topk_paged(
                q_bf16, kv, w, ctx_dyn, bt,
                weight_scale=0.125, kv_format=fmt, top_k=2048,
                out_indices=out_i, out_valid_counts=out_v,
            )

        step_fn()
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step_fn()

        schedules = [
            [0] * b,
            [128] * b,
            [8192] * b,
            [0, 1, 63, 64, 65, 257, 2048, 2049, 4096, 8192, 0, 17, 1023, 5000, 3000, 8192],
            [4096] * b,
            [0, 8192] * (b // 2),
        ]
        for idx, lens in enumerate(schedules):
            ctx_src.copy_(torch.tensor(lens, dtype=torch.int32, device=dev))
            ctx_dyn.zero_()  # Stale 0 before GPU producer writes lens -> catches missing PDL wait!
            g.replay()
            torch.cuda.synchronize(dev)
            ref_i, ref_v = _ref_chain(q_bf16, kv, w, ctx_src, bt, weight_scale=0.125, kv_format=fmt, top_k=2048)
            vl = _compute_valid_lens_1d(ctx_src, b, q_dim, int(bt.size(1)) * 64, True, None)
            _assert_exact_match(out_i, out_v, ref_i, ref_v, vl, 2048, f"pdl_ctx({fmt.value},step={idx})")
    print("  OK")


def test_aux_stream_sm_contention_hang_stress(dev: torch.device) -> None:
    """High-priority aux_stream (priority=-1) concurrent SM-contention hang stress test."""
    print("[11/11] High-priority aux_stream (priority=-1) SM-contention hang stress...")
    torch.manual_seed(9003)
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    main_stream = torch.cuda.current_stream(dev)
    ma = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    mb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)

    varlen = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    cases = []
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        kv, bt, ctx = _make_kv_cache_and_table(varlen, fmt=fmt, block_size=64, dev=dev)
        q_fast = _make_bf16_q(len(varlen), 6, 32, dev)
        w_fast = torch.randn((len(varlen), 6, 32), dtype=torch.float32, device=dev)
        q_gen = _make_bf16_q(len(varlen), 2, 13, dev)
        w_gen = torch.randn((len(varlen), 2, 13), dtype=torch.float32, device=dev)
        cases.append((fmt, kv, bt, ctx, q_fast, w_fast, q_gen, w_gen))

    for it in range(12):
        with torch.cuda.stream(aux_stream):
            _ = torch.mm(ma, mb)
            _ = torch.mm(ma, mb)
        with torch.cuda.stream(main_stream):
            for fmt, kv, bt, ctx, q_fast, w_fast, q_gen, w_gen in cases:
                dsa_fused_mqa_topk_paged(q_fast, kv, w_fast, ctx, bt, weight_scale=0.125, kv_format=fmt, top_k=512)
                dsa_fused_mqa_topk_paged(q_gen, kv, w_gen, ctx, bt, weight_scale=0.125, kv_format=fmt, top_k=64)
    torch.cuda.synchronize(dev)
    print("  OK")


def test_general_exact_ge_and_evicted_mla_remap_regression(dev: torch.device) -> None:
    """Regressions for Agent 13 bugs in fused_mqa_topk_paged_general_kernel:
    1. Coarse bin exact_ge (match_eq == rem) with both (ok & 0xFF) == 0 and (ok & 0xFF) > 0.
    2. finalize_gen_remap with vlen <= max_mla_blocks * mla_block_size and evicted (-1) MLA blocks.
    """
    print("[12/12] General kernel exact_ge coarse-bin & evicted (-1) MLA block remap regressions...")
    torch.manual_seed(9004)

    # 1. Exact_ge coarse bin regression (FP8 mx_scale=False, H=8 general path, vlen=256, top_k=64)
    #    score(k) = k_scale[k] because q=1, k=1 (dot=128) and w=1/(8*128).
    #    bf16(2.0)=0x4000 -> ord 0xC000 (lo=0x00), bf16(2.5)=0x4020 -> ord 0xC020 (lo=0x20 > 0),
    #    bf16(1.0)=0x3F80 -> ord 0xBF80 (hi=0xBF), bf16(16.0)=0x4180 -> ord 0xC180 (hi=0xC1).
    for case_name, scales_256 in (
        ("total_gt_0", [2.0] * 32 + [2.5] * 32 + [1.0] * 192),
        ("total_gt_16", [16.0] * 16 + [2.0] * 24 + [2.5] * 24 + [1.0] * 192),
    ):
        b, q_dim, h, bs, top_k = 1, 1, 8, 64, 64
        num_blocks = 5  # block 0 sink + blocks 1..4
        pool = torch.zeros((num_blocks, bs * 132), dtype=torch.uint8, device=dev)
        one_u8 = torch.ones((1,), dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8).item()
        sc_t = torch.tensor(scales_256, dtype=torch.float32, device=dev).view(4, bs)
        for blk in range(4):
            pool[blk + 1, : bs * 128].fill_(one_u8)
            pool[blk + 1, bs * 128 : bs * 132].copy_(sc_t[blk].view(torch.uint8).reshape(bs * 4))
        kv = pool.view(num_blocks, bs, 132)
        q_t = torch.ones((b, q_dim, h, 128), dtype=torch.float8_e4m3fn, device=dev)
        w = torch.full((b, q_dim, h), 1.0 / (h * 128.0), dtype=torch.float32, device=dev)
        ctx = torch.tensor([256], dtype=torch.int32, device=dev)
        bt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=dev)
        out_i = torch.full((1, top_k), -777, dtype=torch.int32, device=dev)
        out_v = torch.full((1,), -777, dtype=torch.int32, device=dev)

        got_i, got_v = dsa_fused_mqa_topk_paged(
            q_t, kv, w, ctx, bt, kv_format=KVCacheFormat.FP8_E4M3, top_k=top_k, mx_scale=False,
            out_indices=out_i, out_valid_counts=out_v,
        )
        assert int(got_v[0].item()) == top_k, f"{case_name}: bad vc={got_v[0].item()}"
        got_sorted = torch.sort(got_i[0]).values.cpu().tolist()
        assert got_sorted == list(range(64)), (
            f"{case_name}: exact_ge corrupted output! got_sorted[:16]={got_sorted[:16]}, tail={got_sorted[-16:]}"
        )

    # 2. Evicted (-1) MLA block when vlen <= max_mla_blocks * mla_block_size (both short & top-k rows, compact=True/False)
    for compact in (True, False):
        for vlen, top_k in ((128, 256), (256, 64)):
            b, q_dim, h, bs = 2, 2, 8, 64
            kv, bt, ctx = _make_kv_cache_and_table([vlen, vlen], fmt=KVCacheFormat.FP8_E4M3, block_size=bs, dev=dev)
            q_bf = _make_bf16_q(b, q_dim, h, dev)
            w = torch.randn((b, q_dim, h), dtype=torch.float32, device=dev) * 0.5
            n_mla_blks = vlen // bs  # max_mla_tok == vlen -> hits vlen <= max_mla_tok branch!
            mla_bt = torch.arange(10, 10 + b * n_mla_blks, dtype=torch.int32, device=dev).view(b, n_mla_blks)
            mla_bt[0, 0] = -1  # evicted block 0 for req 0!
            mla_bt[1, -1] = -1  # evicted last block for req 1!
            if n_mla_blks >= 3:
                mla_bt[0, 2] = -1
            got_i, got_v = dsa_fused_mqa_topk_paged(
                q_bf, kv, w, ctx, bt, weight_scale=0.125, kv_format=KVCacheFormat.FP8_E4M3,
                top_k=top_k, mla_block_table=mla_bt, mla_block_size=bs, compact_to_front=compact,
            )
            ref_i, ref_v, _ = _ref_pytorch_fp32(
                q_bf, kv, w, ctx, bt, weight_scale=0.125, kv_format=KVCacheFormat.FP8_E4M3,
                top_k=top_k, mla_block_table=mla_bt, mla_block_size=bs, compact_to_front=compact,
            )
            vl = _compute_valid_lens_1d(ctx, b, q_dim, int(bt.size(1)) * bs, True, None)
            if vlen <= top_k:
                _assert_exact_match(
                    got_i, got_v, ref_i, ref_v, vl, top_k,
                    f"evicted_mla_bt_short(vlen={vlen},K={top_k},compact={compact})",
                    compact_to_front=compact, has_mla_bt=True,
                )
            else:
                assert torch.equal(got_v.cpu(), ref_v.cpu()), (
                    f"evicted_mla_bt(vlen={vlen},K={top_k},compact={compact}): vc got={got_v.tolist()} ref={ref_v.tolist()}"
                )
                g_cpu = got_i.cpu()
                for row in range(b * q_dim):
                    vc = int(got_v[row].item())
                    if compact:
                        assert bool((g_cpu[row, :vc] >= 0).all().item())
                        assert bool((g_cpu[row, vc:] == -1).all().item())
                    else:
                        assert int((g_cpu[row] >= 0).sum().item()) == vc
    print("  OK")


def test_long_context_cluster_uncached(dev: torch.device) -> None:
    """Verify long-context cluster uncached paths (Cluster2 >163K, Cluster4 >327K, Cluster8 >655K),
    adversarial !cached radix recovery (constant plateau / all-zero / NaN), and CUDA Graph replay."""
    print("[13/13] Long-context cluster uncached (Cluster2/4/8, adversarial recovery, CUDA Graph 512K)...")
    torch.manual_seed(9005)

    # 1. Mixed cached + uncached cluster boundary cases across MXFP4 & FP8
    long_cases = [
        # (fmt, B, Q, s_list, label)
        (KVCacheFormat.MXFP4, 4, 8, [200_000, 327_680, 327_681, 450_000], "cluster4_mxfp4_boundary"),
        (KVCacheFormat.FP8_E4M3, 4, 8, [327_680, 400_000, 450_003, 524_288], "cluster4_fp8_512k"),
        (KVCacheFormat.MXFP4, 2, 8, [655_360, 700_007], "cluster8_mxfp4_700k"),
        (KVCacheFormat.MXFP4, 8, 8, [163_840, 200_005, 163_841, 220_000, 100_000, 250_000, 2048, 180_000], "cluster2_mxfp4_250k"),
    ]
    for fmt, b, q_dim, s_list, label in long_cases:
        kv, bt, ctx = _make_kv_cache_and_table(s_list, fmt=fmt, shared_pool_blocks=512, dev=dev)
        mla_bt = _make_mla_block_table(b, int(bt.size(1)), dev)
        q_bf = _make_bf16_q(b, q_dim, 32, dev)
        w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev) * 0.5
        _run_case(
            q_bf, kv, w, ctx, bt, label,
            weight_scale=128.0**-0.5, kv_format=fmt, mla_block_table=mla_bt,
        )

    # 2. Adversarial Cluster4 !cached (L=400,000): constant plateau + all-zero + NaN row + recency spike
    #    Forces Cluster-TP overflow/underflow into vectorized Exact Radix Recovery + deterministic ties!
    b, q_dim, s_adv = 4, 8, 400_000
    n_pages = (s_adv + 63) // 64
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        is_fp4 = fmt == KVCacheFormat.MXFP4
        entry_bytes = 68 if is_fp4 else 132
        pool = torch.zeros((4, 64, entry_bytes), dtype=torch.uint8, device=dev)
        if is_fp4:
            pool[1, :, :64].fill_(0x22)
            pool[1, :, 64:].fill_(127)
            pool[2, :, :64].fill_(0x77)
            pool[2, :, 64:].fill_(132)
            q_t = torch.full((b, q_dim, 32, 64), 0x22, dtype=torch.uint8, device=dev)
            q_sc = torch.full((b, q_dim, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
        else:
            one_u8 = torch.ones((1,), dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8).item()
            hi_u8 = torch.full((1,), 16.0, dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8).item()
            pool[1, :, :128].fill_(one_u8)
            pool[1, :, 128:].fill_(127)
            pool[2, :, :128].fill_(hi_u8)
            pool[2, :, 128:].fill_(131)
            q_t = torch.ones((b, q_dim, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
            q_sc = None
        bt = torch.ones((b, n_pages), dtype=torch.int32, device=dev)
        bt[3, -10:] = 2  # recency spike (640 hot keys + 399,360 tied background keys -> exact ties!)
        ctx = torch.full((b,), s_adv, dtype=torch.int32, device=dev)
        w = torch.ones((b, q_dim, 32), dtype=torch.float32, device=dev)
        w[1, :, :] = 0.0            # all-zero plateau
        w[2, 0, 0] = float("nan")   # NaN row -> tau_key == 0 -> exact recovery
        _run_case(
            q_t, pool, w, ctx, bt, f"adv_cluster4_uncached({fmt.value})",
            q_scales=q_sc, kv_format=fmt,
        )

    # 3. CUDA Graph capture at bs=4, Q=8, max_k_cap=524,288 replayed across short / cached / uncached!
    b, q_dim, max_cap = 4, 8, 524_288
    kv, bt, ctx = _make_kv_cache_and_table([max_cap] * b, fmt=KVCacheFormat.MXFP4, shared_pool_blocks=512, dev=dev)
    mla_bt = _make_mla_block_table(b, int(bt.size(1)), dev)
    q_bf = _make_bf16_q(b, q_dim, 32, dev)
    w = torch.randn((b, q_dim, 32), dtype=torch.float32, device=dev) * 0.5
    out_i = torch.empty((b * q_dim, 2048), dtype=torch.int32, device=dev)
    out_v = torch.empty((b * q_dim,), dtype=torch.int32, device=dev)

    dsa_fused_mqa_topk_paged(
        q_bf, kv, w, ctx, bt,
        weight_scale=128.0**-0.5, kv_format=KVCacheFormat.MXFP4,
        mla_block_table=mla_bt, out_indices=out_i, out_valid_counts=out_v,
    )
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dsa_fused_mqa_topk_paged(
            q_bf, kv, w, ctx, bt,
            weight_scale=128.0**-0.5, kv_format=KVCacheFormat.MXFP4,
            mla_block_table=mla_bt, out_indices=out_i, out_valid_counts=out_v,
        )

    for step, lens in enumerate([
        [1024] * b,
        [200_000] * b,
        [450_000] * b,
        [524_288] * b,
        [1024, 200_000, 327_680, 450_000],
    ]):
        ctx.copy_(torch.tensor(lens, dtype=torch.int32, device=dev))
        out_i.fill_(-777)
        out_v.fill_(-777)
        g.replay()
        torch.cuda.synchronize(dev)
        ref_i, ref_v = _ref_chain(
            q_bf, kv, w, ctx, bt,
            weight_scale=128.0**-0.5, kv_format=KVCacheFormat.MXFP4, mla_block_table=mla_bt,
        )
        vl = _compute_valid_lens_1d(ctx, b, q_dim, max_cap, True, None)
        _assert_exact_match(out_i, out_v, ref_i, ref_v, vl, 2048, f"cudagraph_512k(step={step})", has_mla_bt=True)

    clear_workspaces()
    print("  OK")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(dev)
    print(f"Running test_dsa_fused_mqa_topk_paged on {torch.cuda.get_device_name(dev)} (SM {cap[0]}.{cap[1]})")

    test_prequant_mxfp4_and_fp8(dev)
    test_fused_bf16_q_quant_fold(dev)
    test_mla_block_table_remap(dev)
    test_arbitrary_block_stride_bytes(dev)
    test_general_path(dev)
    test_adversarial_distributions(dev)
    test_cuda_graph_capture_and_mutated_replay(dev)
    test_fail_fast_contracts_and_aot_specs(dev)
    test_pytorch_fp32_ref_and_non_div4_heads_regression(dev)
    test_pdl_chained_context_lens_writer(dev)
    test_aux_stream_sm_contention_hang_stress(dev)
    test_general_exact_ge_and_evicted_mla_remap_regression(dev)
    test_long_context_cluster_uncached(dev)

    print("ALL test_dsa_fused_mqa_topk_paged TESTS PASSED!")


if __name__ == "__main__":
    main()
    sys.exit(0)
