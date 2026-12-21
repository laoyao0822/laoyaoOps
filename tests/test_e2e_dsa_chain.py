"""End-to-end Kimi K3.1 Pro DSA + MLA pipeline verification (public `laoyao_ops` API).

Chains the complete DSA + MLA operator stack through public `laoyao_ops` exports:
1. Prefill DSA chain across all 3 MLA KV formats (`FP8_E4M3`, `FP8_DS_MLA`, `BF16`)
   x both Indexer formats (`MXFP4`, `FP8_E4M3`):
   `index_rope` -> `dsa_fused_prologue` -> `dsa_indexer_q_quant_fold` ->
   `dsa_indexer_k_gather` -> (`dsa_indexer_mqa_logits_prefill` + `dsa_topk_select`
   cross-checked with `dsa_fused_mqa_topk_prefill`) -> `sparse_mla_index_remap` ->
   `mla_q_concat_quant` -> unified `sparse_mla_fwd` -> `mla_value_gate`.
2. Decode (`Q=1`) & Speculative Verify (`Q=6`, `causal_verify=True/False`) paged DSA chain:
   `dsa_fused_prologue` -> `dsa_indexer_q_quant_fold` -> `dsa_indexer_mqa_logits_paged` ->
   `dsa_topk_select` -> `sparse_mla_index_remap` -> `mla_q_concat_quant` ->
   unified `sparse_mla_fwd` -> `mla_value_gate`, including single-graph CUDA Graph
   capture + mutated replay bit-exactness vs eager.
3. Short-context `dense_mla_fwd` (causal & DSpark-5 non-causal) + `merge_attn_states`
   + `mla_value_gate` cross-consistency.
4. Strict zero-`cutlass` runtime import verification.
"""

from __future__ import annotations

import math
import sys

import torch

from laoyao_ops import (
    KVCacheFormat,
    dense_mla_fwd,
    dsa_fused_mqa_topk_prefill,
    dsa_fused_prologue,
    dsa_indexer_k_gather,
    dsa_indexer_mqa_logits_paged,
    dsa_indexer_mqa_logits_prefill,
    dsa_indexer_q_quant_fold,
    dsa_topk_select,
    index_rope,
    merge_attn_states,
    mla_kv_cache_insert,
    mla_q_concat_quant,
    mla_value_gate,
    sparse_mla_fwd,
    sparse_mla_index_remap,
)
from laoyao_ops.kernels.ref import (
    dense_mla_fwd_ref,
    dsa_fused_prologue_ref,
    mla_value_gate_ref,
    sparse_mla_fwd_ref,
)

_H_MLA = 96
_H_IDX = 32
_KV_DIM = 512
_ROPE_DIM = 64
_IDX_DIM = 128
_V_DIM = 128
_Q_LORA_DIM = 1536
_BLOCK_SIZE = 64
_SM_SCALE = 192.0**-0.5


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        return 1.0
    return torch.nn.functional.cosine_similarity(af, bf, dim=0).item()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-12)


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return (a.float() - b.float()).abs().max().item()


def _alloc_mla_cache(num_blocks: int, fmt: KVCacheFormat, dev: torch.device) -> torch.Tensor:
    if fmt == KVCacheFormat.BF16:
        return torch.zeros((num_blocks, _BLOCK_SIZE, _KV_DIM + _ROPE_DIM), dtype=torch.bfloat16, device=dev)
    if fmt == KVCacheFormat.FP8_E4M3:
        return torch.zeros((num_blocks, _BLOCK_SIZE, _KV_DIM + _ROPE_DIM), dtype=torch.uint8, device=dev)
    if fmt == KVCacheFormat.FP8_DS_MLA:
        return torch.zeros((num_blocks, _BLOCK_SIZE, 656), dtype=torch.uint8, device=dev)
    raise AssertionError(fmt)


def _alloc_idx_cache(num_blocks: int, fmt: KVCacheFormat, dev: torch.device) -> torch.Tensor:
    entry = 68 if fmt == KVCacheFormat.MXFP4 else 132
    return torch.zeros((num_blocks, _BLOCK_SIZE, entry), dtype=torch.uint8, device=dev)


def test_e2e_dsa_prefill_chain() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")

    seq_lens = [192, 128]
    t_total = sum(seq_lens)
    top_k = 64
    num_blocks = 12
    max_blocks = 4

    block_table = torch.tensor(
        [[1, 3, 5, 0], [2, 6, 0, 0]], dtype=torch.int32, device=dev
    )
    cu_seq_lens = torch.tensor([0, seq_lens[0], t_total], dtype=torch.int32, device=dev)
    token_to_seq = torch.cat(
        [torch.full((s,), i, dtype=torch.int32, device=dev) for i, s in enumerate(seq_lens)]
    )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)

    slots = []
    positions = []
    ks_list = []
    ke_list = []
    offset = 0
    for req_id, sl in enumerate(seq_lens):
        for p in range(sl):
            phys_blk = int(block_table[req_id, p // _BLOCK_SIZE].item())
            slots.append(phys_blk * _BLOCK_SIZE + (p % _BLOCK_SIZE))
            positions.append(p)
            ks_list.append(offset)
            ke_list.append(offset + p + 1)
        offset += sl

    slot_mapping = torch.tensor(slots, dtype=torch.int32, device=dev)
    pos_t = torch.tensor(positions, dtype=torch.int32, device=dev)
    cu_ks = torch.tensor(ks_list, dtype=torch.int32, device=dev)
    cu_ke = torch.tensor(ke_list, dtype=torch.int32, device=dev)
    row_starts = torch.zeros(t_total, dtype=torch.int32, device=dev)
    row_ends = cu_ke - cu_ks

    cos_sin = torch.randn((512, _ROPE_DIM), dtype=torch.float32, device=dev)
    q_norm_w = torch.ones(_Q_LORA_DIM, dtype=torch.bfloat16, device=dev)
    kv_norm_w = torch.ones(_KV_DIM, dtype=torch.bfloat16, device=dev)
    k_norm_w = torch.ones(_IDX_DIM, dtype=torch.bfloat16, device=dev)
    k_norm_b = torch.zeros(_IDX_DIM, dtype=torch.bfloat16, device=dev)
    w_uv = torch.randn((_H_MLA, _KV_DIM, _V_DIM), dtype=torch.bfloat16, device=dev) * 0.05
    gate = torch.randn((t_total, _H_MLA, _V_DIM), dtype=torch.bfloat16, device=dev) * 0.5
    q_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    k_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)

    for mla_fmt in (KVCacheFormat.FP8_E4M3, KVCacheFormat.FP8_DS_MLA, KVCacheFormat.BF16):
        for idx_fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
            q_c = torch.randn((t_total, _Q_LORA_DIM), dtype=torch.bfloat16, device=dev) * 0.5
            kv_c = torch.randn((t_total, _KV_DIM), dtype=torch.bfloat16, device=dev) * 0.5
            k_pe = torch.randn((t_total, _ROPE_DIM), dtype=torch.bfloat16, device=dev) * 0.5
            idx_q = torch.randn((t_total, _H_IDX, _IDX_DIM), dtype=torch.bfloat16, device=dev) * 0.5
            idx_k = torch.randn((t_total, _IDX_DIM), dtype=torch.bfloat16, device=dev) * 0.5
            idx_w = torch.randn((t_total, _H_IDX), dtype=torch.float32, device=dev) * 0.1

            index_rope(idx_q, idx_k, pos_t, cos_sin, _ROPE_DIM, True)

            mla_cache = _alloc_mla_cache(num_blocks, mla_fmt, dev)
            idx_cache = _alloc_idx_cache(num_blocks, idx_fmt, dev)
            topk_init = torch.empty((t_total, top_k), dtype=torch.int32, device=dev)

            out_q_c, out_kv_c = dsa_fused_prologue(
                q_c,
                kv_c,
                k_pe,
                idx_k,
                q_norm_w,
                kv_norm_w,
                k_norm_w,
                k_norm_b,
                1e-6,
                topk_init,
                mla_cache,
                slot_mapping,
                idx_cache,
                slot_mapping,
                mla_kv_format=mla_fmt,
                index_kv_format=idx_fmt,
                mla_k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
            )
            assert out_q_c.shape == (t_total, _Q_LORA_DIM)
            assert out_kv_c.shape == (t_total, _KV_DIM)
            assert (topk_init == -1).all()
            ref_q_c, ref_kv_c = dsa_fused_prologue_ref(
                q_c,
                kv_c,
                k_pe,
                idx_k,
                q_norm_w,
                kv_norm_w,
                k_norm_w,
                k_norm_b,
                1e-6,
                mla_kv_format=mla_fmt,
                index_kv_format=idx_fmt,
                mla_k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
            )
            assert _rel_l2(out_q_c, ref_q_c) < 2e-3 and _max_abs(out_q_c, ref_q_c) < 2e-2, (
                f"{mla_fmt}/{idx_fmt}: prologue out_q_c mismatch"
            )
            assert _rel_l2(out_kv_c, ref_kv_c) < 2e-3 and _max_abs(out_kv_c, ref_kv_c) < 2e-2, (
                f"{mla_fmt}/{idx_fmt}: prologue out_kv_c mismatch"
            )

            if idx_fmt == KVCacheFormat.MXFP4:
                q_quant, q_sc, w_fold = dsa_indexer_q_quant_fold(
                    idx_q, idx_w, 1.0 / math.sqrt(_H_IDX * _IDX_DIM), quant_format=idx_fmt
                )
            else:
                q_quant, w_fold = dsa_indexer_q_quant_fold(
                    idx_q, idx_w, 1.0 / math.sqrt(_H_IDX * _IDX_DIM), quant_format=idx_fmt
                )
                q_sc = None
            k_gath, k_sc = dsa_indexer_k_gather(
                idx_cache, block_table, cu_seq_lens, token_to_seq, seq_lens_t, kv_format=idx_fmt
            )

            max_k = max(seq_lens)
            logits = dsa_indexer_mqa_logits_prefill(
                q_quant,
                k_gath,
                k_sc,
                w_fold,
                cu_ks,
                cu_ke,
                q_scales=q_sc if idx_fmt == KVCacheFormat.MXFP4 else None,
                kv_format=idx_fmt,
                max_seqlen_k=max_k,
            )
            topk_unfused = dsa_topk_select(logits, row_starts, row_ends, top_k=top_k)
            topk_fused = dsa_fused_mqa_topk_prefill(
                q_quant,
                k_gath,
                k_sc,
                w_fold,
                cu_ks,
                cu_ke,
                q_scales=q_sc if idx_fmt == KVCacheFormat.MXFP4 else None,
                kv_format=idx_fmt,
                top_k=top_k,
            )
            # Every row's valid top-k set must agree tightly between fused and unfused paths.
            for t in range(t_total):
                s_u = set(topk_unfused[t][topk_unfused[t] >= 0].tolist())
                s_f = set(topk_fused[t][topk_fused[t] >= 0].tolist())
                assert len(s_u) == min(int(row_ends[t].item()), top_k)
                assert len(s_u & s_f) >= max(len(s_u) - 1, 0), (
                    f"{mla_fmt}/{idx_fmt} row {t}: fused vs unfused overlap {len(s_u & s_f)}/{len(s_u)}"
                )

            phys_topk, valid_counts = sparse_mla_index_remap(
                token_to_seq, block_table, topk_fused, block_size=_BLOCK_SIZE, compact_to_front=True
            )
            q_nope = torch.randn((t_total, _H_MLA, _KV_DIM), dtype=torch.bfloat16, device=dev) * 0.3
            q_pe = torch.randn((t_total, _H_MLA, _ROPE_DIM), dtype=torch.bfloat16, device=dev) * 0.3
            q_mla = mla_q_concat_quant(
                q_nope,
                q_pe,
                q_scale=q_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
            )

            latent_out = sparse_mla_fwd(
                q_mla,
                mla_cache,
                phys_topk,
                kv_format=mla_fmt,
                valid_counts=valid_counts,
                q_scale=q_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                sm_scale=_SM_SCALE,
            )
            latent_ref = sparse_mla_fwd_ref(
                q_mla,
                mla_cache,
                phys_topk,
                kv_format=mla_fmt,
                valid_counts=valid_counts,
                q_scale=q_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                sm_scale=_SM_SCALE,
            )
            cos_mla = _cos_sim(latent_out, latent_ref)
            rel_mla = _rel_l2(latent_out, latent_ref)
            abs_mla = _max_abs(latent_out, latent_ref)
            rel_tol_mla = 3.5e-2 if mla_fmt == KVCacheFormat.FP8_E4M3 else 1.5e-2
            abs_tol_mla = 1.0e-1 if mla_fmt == KVCacheFormat.FP8_E4M3 else 2.5e-2
            assert cos_mla > 0.999 and rel_mla < rel_tol_mla and abs_mla < abs_tol_mla, (
                f"{mla_fmt}/{idx_fmt}: sparse_mla_fwd cos={cos_mla:.6f} rel_l2={rel_mla:.5f} max_abs={abs_mla:.5f}"
            )

            final_out = mla_value_gate(latent_out, w_uv, gate)
            final_ref = mla_value_gate_ref(latent_out, w_uv, gate)
            cos_val = _cos_sim(final_out, final_ref)
            rel_val = _rel_l2(final_out, final_ref)
            abs_val = _max_abs(final_out, final_ref)
            assert cos_val > 0.9995 and rel_val < 1e-2 and abs_val < 5e-2, (
                f"{mla_fmt}/{idx_fmt}: mla_value_gate cos={cos_val:.6f} rel_l2={rel_val:.5f} max_abs={abs_val:.5f}"
            )


def test_e2e_dsa_decode_and_verify_chain_cuda_graph() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda")

    for batch_size, q_len, causal_verify, mla_fmt, idx_fmt in (
        (8, 1, True, KVCacheFormat.FP8_E4M3, KVCacheFormat.MXFP4),
        (4, 6, True, KVCacheFormat.BF16, KVCacheFormat.FP8_E4M3),
        (4, 6, False, KVCacheFormat.FP8_DS_MLA, KVCacheFormat.MXFP4),
    ):
        t_total = batch_size * q_len
        top_k = 64
        ctx_lens = torch.tensor(
            [140 + 17 * b for b in range(batch_size)], dtype=torch.int32, device=dev
        )
        max_blocks = (int(ctx_lens.max().item()) + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        num_blocks = batch_size * max_blocks + 2
        block_table = torch.arange(
            1, 1 + batch_size * max_blocks, dtype=torch.int32, device=dev
        ).view(batch_size, max_blocks)
        req_ids = torch.repeat_interleave(
            torch.arange(batch_size, dtype=torch.int32, device=dev), q_len
        )

        # Populate prefix history in paged MLA + Indexer caches.
        mla_cache = _alloc_mla_cache(num_blocks, mla_fmt, dev)
        idx_cache = _alloc_idx_cache(num_blocks, idx_fmt, dev)
        q_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
        k_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
        q_norm_w = torch.ones(_Q_LORA_DIM, dtype=torch.bfloat16, device=dev)
        kv_norm_w = torch.ones(_KV_DIM, dtype=torch.bfloat16, device=dev)
        k_norm_w = torch.ones(_IDX_DIM, dtype=torch.bfloat16, device=dev)
        k_norm_b = torch.zeros(_IDX_DIM, dtype=torch.bfloat16, device=dev)

        hist_slots = []
        new_slots = []
        for b in range(batch_size):
            cl = int(ctx_lens[b].item())
            for p in range(cl - q_len):
                hist_slots.append(int(block_table[b, p // _BLOCK_SIZE].item()) * _BLOCK_SIZE + (p % _BLOCK_SIZE))
            for q_i in range(q_len):
                p = cl - q_len + q_i
                new_slots.append(int(block_table[b, p // _BLOCK_SIZE].item()) * _BLOCK_SIZE + (p % _BLOCK_SIZE))

        hist_slots_t = torch.tensor(hist_slots, dtype=torch.int32, device=dev)
        n_hist = len(hist_slots)
        dsa_fused_prologue(
            torch.randn((n_hist, _Q_LORA_DIM), dtype=torch.bfloat16, device=dev) * 0.4,
            torch.randn((n_hist, _KV_DIM), dtype=torch.bfloat16, device=dev) * 0.4,
            torch.randn((n_hist, _ROPE_DIM), dtype=torch.bfloat16, device=dev) * 0.4,
            torch.randn((n_hist, _IDX_DIM), dtype=torch.bfloat16, device=dev) * 0.4,
            q_norm_w,
            kv_norm_w,
            k_norm_w,
            k_norm_b,
            1e-6,
            None,
            mla_cache,
            hist_slots_t,
            idx_cache,
            hist_slots_t,
            mla_kv_format=mla_fmt,
            index_kv_format=idx_fmt,
            mla_k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
        )

        # Static buffers for eager + CUDA Graph capture/replay.
        slot_new = torch.tensor(new_slots, dtype=torch.int32, device=dev)
        q_c = torch.randn((t_total, _Q_LORA_DIM), dtype=torch.bfloat16, device=dev) * 0.4
        kv_c = torch.randn((t_total, _KV_DIM), dtype=torch.bfloat16, device=dev) * 0.4
        k_pe = torch.randn((t_total, _ROPE_DIM), dtype=torch.bfloat16, device=dev) * 0.4
        idx_k = torch.randn((t_total, _IDX_DIM), dtype=torch.bfloat16, device=dev) * 0.4
        idx_q = torch.randn((t_total, _H_IDX, _IDX_DIM), dtype=torch.bfloat16, device=dev) * 0.4
        idx_w = torch.randn((t_total, _H_IDX), dtype=torch.float32, device=dev) * 0.1
        q_nope = torch.randn((t_total, _H_MLA, _KV_DIM), dtype=torch.bfloat16, device=dev) * 0.3
        q_pe = torch.randn((t_total, _H_MLA, _ROPE_DIM), dtype=torch.bfloat16, device=dev) * 0.3
        w_uv = torch.randn((_H_MLA, _KV_DIM, _V_DIM), dtype=torch.bfloat16, device=dev) * 0.05
        gate = torch.randn((t_total, _H_MLA, _V_DIM), dtype=torch.bfloat16, device=dev) * 0.5

        out_q_c = torch.empty_like(q_c)
        out_kv_c = torch.empty_like(kv_c)
        q_idx_buf = torch.empty(
            (t_total, _H_IDX, 64 if idx_fmt == KVCacheFormat.MXFP4 else 128),
            dtype=torch.uint8 if idx_fmt == KVCacheFormat.MXFP4 else torch.float8_e4m3fn,
            device=dev,
        )
        w_fold_buf = torch.empty((t_total, _H_IDX), dtype=torch.float32, device=dev)
        q_sc_buf = torch.empty((t_total, _H_IDX), dtype=torch.int32, device=dev)
        logits_buf = torch.empty((t_total, max_blocks * _BLOCK_SIZE), dtype=torch.float32, device=dev)
        topk_buf = torch.empty((t_total, top_k), dtype=torch.int32, device=dev)
        phys_buf = torch.empty((t_total, top_k), dtype=torch.int32, device=dev)
        vc_buf = torch.empty((t_total,), dtype=torch.int32, device=dev)
        q_mla_buf = torch.empty(
            (t_total, _H_MLA, _KV_DIM + _ROPE_DIM),
            dtype=torch.float8_e4m3fn if mla_fmt == KVCacheFormat.FP8_E4M3 else torch.bfloat16,
            device=dev,
        )
        latent_buf = torch.empty((t_total, _H_MLA, _KV_DIM), dtype=torch.bfloat16, device=dev)
        out_buf = torch.empty((t_total, _H_MLA, _V_DIM), dtype=torch.bfloat16, device=dev)

        per_tok_lens = []
        for b in range(batch_size):
            cl = int(ctx_lens[b].item())
            for qi in range(q_len):
                per_tok_lens.append(cl - q_len + 1 + qi if causal_verify else cl)
        seq_lens_tok = torch.tensor(per_tok_lens, dtype=torch.int32, device=dev)

        def _run_step() -> None:
            dsa_fused_prologue(
                q_c,
                kv_c,
                k_pe,
                idx_k,
                q_norm_w,
                kv_norm_w,
                k_norm_w,
                k_norm_b,
                1e-6,
                topk_buf,
                mla_cache,
                slot_new,
                idx_cache,
                slot_new,
                mla_kv_format=mla_fmt,
                index_kv_format=idx_fmt,
                mla_k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                out_q=out_q_c,
                out_kv=out_kv_c,
            )
            dsa_indexer_q_quant_fold(
                idx_q,
                idx_w,
                1.0 / math.sqrt(_H_IDX * _IDX_DIM),
                quant_format=idx_fmt,
                out_q=q_idx_buf,
                out_weights=w_fold_buf,
                out_q_scale=q_sc_buf if idx_fmt == KVCacheFormat.MXFP4 else None,
            )
            dsa_indexer_mqa_logits_paged(
                q_idx_buf,
                idx_cache,
                w_fold_buf,
                ctx_lens,
                block_table,
                q_scales=q_sc_buf if idx_fmt == KVCacheFormat.MXFP4 else None,
                kv_format=idx_fmt,
                next_n=q_len,
                causal_verify=causal_verify,
                out=logits_buf,
            )
            dsa_topk_select(logits_buf, None, None, seq_lens=seq_lens_tok, top_k=top_k, out=topk_buf)
            sparse_mla_index_remap(
                req_ids,
                block_table,
                topk_buf,
                block_size=_BLOCK_SIZE,
                compact_to_front=True,
                out_indices=phys_buf,
                out_valid_counts=vc_buf,
            )
            mla_q_concat_quant(
                q_nope,
                q_pe,
                q_scale=q_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                out=q_mla_buf,
            )
            sparse_mla_fwd(
                q_mla_buf,
                mla_cache,
                phys_buf,
                kv_format=mla_fmt,
                valid_counts=vc_buf,
                q_scale=q_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
                sm_scale=_SM_SCALE,
                out=latent_buf,
            )
            mla_value_gate(latent_buf, w_uv, gate, out=out_buf)

        # Warmup + capture full chain into 1 CUDA Graph.
        _run_step()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run_step()

        # Mutate inputs and compare graph replay vs eager execution.
        q_nope.normal_(0.0, 0.3)
        q_pe.normal_(0.0, 0.3)
        idx_q.normal_(0.0, 0.4)
        kv_c.normal_(0.0, 0.4)
        out_buf.zero_()
        g.replay()
        torch.cuda.synchronize()
        graph_logits = logits_buf.clone()
        graph_topk_sorted = torch.sort(topk_buf, dim=-1).values
        graph_vc = vc_buf.clone()
        graph_out = out_buf.clone()

        out_buf.zero_()
        _run_step()
        torch.cuda.synchronize()
        eager_topk_sorted = torch.sort(topk_buf, dim=-1).values
        assert torch.equal(graph_logits, logits_buf), (
            f"CUDA Graph logits mismatch for B={batch_size} Q={q_len} {mla_fmt}/{idx_fmt}"
        )
        assert torch.equal(graph_topk_sorted, eager_topk_sorted), (
            f"CUDA Graph topk set mismatch for B={batch_size} Q={q_len} {mla_fmt}/{idx_fmt}"
        )
        assert torch.equal(graph_vc, vc_buf), (
            f"CUDA Graph valid_counts mismatch for B={batch_size} Q={q_len} {mla_fmt}/{idx_fmt}"
        )
        # dsa_topk_select emits the exact top-k set in warp-atomic order, so BF16
        # attention summation order can differ by <= 1 ULP between runs.
        assert _cos_sim(graph_out, out_buf) > 0.99999 and torch.allclose(
            graph_out, out_buf, atol=2e-2, rtol=2e-2
        ), f"CUDA Graph output mismatch for B={batch_size} Q={q_len} {mla_fmt}/{idx_fmt}"

        # Also cross-check the captured replay output against PyTorch reference.
        latent_ref = sparse_mla_fwd_ref(
            q_mla_buf,
            mla_cache,
            phys_buf,
            kv_format=mla_fmt,
            valid_counts=vc_buf,
            q_scale=q_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
            k_scale=k_scale if mla_fmt == KVCacheFormat.FP8_E4M3 else None,
            sm_scale=_SM_SCALE,
        )
        final_ref = mla_value_gate_ref(latent_ref, w_uv, gate)
        rel_cg_ref = _rel_l2(graph_out, final_ref)
        abs_cg_ref = _max_abs(graph_out, final_ref)
        rel_cg_tol = 4e-2 if mla_fmt == KVCacheFormat.FP8_E4M3 else 2e-2
        abs_cg_tol = 6e-2 if mla_fmt == KVCacheFormat.FP8_E4M3 else 3e-2
        assert _cos_sim(graph_out, final_ref) > 0.999 and rel_cg_ref < rel_cg_tol and abs_cg_ref < abs_cg_tol, (
            f"CUDA Graph vs ref mismatch for B={batch_size} Q={q_len} {mla_fmt}/{idx_fmt}: "
            f"cos={_cos_sim(graph_out, final_ref):.6f} rel_l2={rel_cg_ref:.5f} max_abs={abs_cg_ref:.5f}"
        )


def test_e2e_short_context_dense_mla_and_merge() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    batch_size, q_len = 4, 6
    num_blocks = 20
    max_blocks = 4
    block_table = torch.arange(
        1, 1 + batch_size * max_blocks, dtype=torch.int32, device=dev
    ).view(batch_size, max_blocks)
    seq_lens = torch.tensor([96, 128, 160, 192], dtype=torch.int32, device=dev)
    k_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    q_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    w_uv = torch.randn((_H_MLA, _KV_DIM, _V_DIM), dtype=torch.bfloat16, device=dev) * 0.05

    for fmt in (KVCacheFormat.FP8_E4M3, KVCacheFormat.BF16):
        kv_cache = _alloc_mla_cache(num_blocks, fmt, dev)
        slots = []
        for b in range(batch_size):
            for p in range(int(seq_lens[b].item())):
                slots.append(int(block_table[b, p // _BLOCK_SIZE].item()) * _BLOCK_SIZE + (p % _BLOCK_SIZE))
        slots_t = torch.tensor(slots, dtype=torch.int32, device=dev)
        mla_kv_cache_insert(
            torch.randn((len(slots), _KV_DIM), dtype=torch.bfloat16, device=dev) * 0.4,
            torch.randn((len(slots), _ROPE_DIM), dtype=torch.bfloat16, device=dev) * 0.4,
            kv_cache,
            slots_t,
            kv_format=fmt,
            k_scale=k_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
        )

        q_bf16 = torch.randn((batch_size, q_len, _H_MLA, _KV_DIM + _ROPE_DIM), dtype=torch.bfloat16, device=dev) * 0.3
        q_in = (
            mla_q_concat_quant(
                q_bf16[..., :_KV_DIM].reshape(-1, _H_MLA, _KV_DIM),
                q_bf16[..., _KV_DIM:].reshape(-1, _H_MLA, _ROPE_DIM),
                q_scale=q_scale,
            ).view(batch_size, q_len, _H_MLA, _KV_DIM + _ROPE_DIM)
            if fmt == KVCacheFormat.FP8_E4M3
            else q_bf16
        )

        # DSpark-5 non-causal full vs split-prefix + suffix merged with merge_attn_states.
        full_out, full_lse = dense_mla_fwd(
            q_in,
            kv_cache,
            block_table,
            seq_lens,
            kv_format=fmt,
            sm_scale=_SM_SCALE,
            q_scale=q_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            k_scale=k_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            causal=False,
            return_lse=True,
        )
        ref_out, _ = dense_mla_fwd_ref(
            q_in,
            kv_cache,
            block_table,
            seq_lens,
            kv_format=fmt,
            sm_scale=_SM_SCALE,
            q_scale=q_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            k_scale=k_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            causal=False,
            return_lse=True,
        )
        assert _cos_sim(full_out, ref_out) > 0.999
        assert _rel_l2(full_out, ref_out) < (3.5e-2 if fmt == KVCacheFormat.FP8_E4M3 else 1e-2)
        assert _max_abs(full_out, ref_out) < (4e-2 if fmt == KVCacheFormat.FP8_E4M3 else 2e-2)

        # Split at 1 block (64 tokens) -> merge prefix + suffix.
        pre_lens = torch.full((batch_size,), _BLOCK_SIZE, dtype=torch.int32, device=dev)
        suf_lens = seq_lens - _BLOCK_SIZE
        pre_out, pre_lse = dense_mla_fwd(
            q_in,
            kv_cache,
            block_table[:, :1].contiguous(),
            pre_lens,
            kv_format=fmt,
            sm_scale=_SM_SCALE,
            q_scale=q_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            k_scale=k_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            causal=False,
            return_lse=True,
        )
        suf_out, suf_lse = dense_mla_fwd(
            q_in,
            kv_cache,
            block_table[:, 1:].contiguous(),
            suf_lens,
            kv_format=fmt,
            sm_scale=_SM_SCALE,
            q_scale=q_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            k_scale=k_scale if fmt == KVCacheFormat.FP8_E4M3 else None,
            causal=False,
            return_lse=True,
        )
        merged_out, merged_lse = merge_attn_states(
            pre_out.reshape(-1, _H_MLA, _KV_DIM),
            pre_lse.reshape(-1, _H_MLA),
            suf_out.reshape(-1, _H_MLA, _KV_DIM),
            suf_lse.reshape(-1, _H_MLA),
            return_lse=True,
        )
        full_flat = full_out.reshape(-1, _H_MLA, _KV_DIM)
        assert _cos_sim(merged_out, full_flat) > 0.9998
        assert _rel_l2(merged_out, full_flat) < 1e-2 and _max_abs(merged_out, full_flat) < 2e-2
        assert torch.allclose(merged_lse, full_lse.reshape(-1, _H_MLA), atol=2e-2, rtol=1e-2)

        val_out = mla_value_gate(merged_out, w_uv, None)
        val_ref = mla_value_gate_ref(merged_out, w_uv, None)
        assert _cos_sim(val_out, val_ref) > 0.9998
        assert _rel_l2(val_out, val_ref) < 1e-2 and _max_abs(val_out, val_ref) < 2e-2


def test_e2e_zero_cutlass_runtime_import() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NEVER be imported at runtime!"
