"""GPU E2E verification suite for DSA Prologue & Indexer KV/Q AOT operators.

Covers all 4 DSA prologue/indexer operators through `laoyao_ops.api._dsa_prologue`:
1. `dsa_fused_prologue`         (all 6 MLA x Indexer format combos, strided [T, 2272] slices,
   spread-padded & packed pool block_stride_bytes, int32/int64 slots, slot=-1, block-0 sink,
   optional caches/topk, dynamic shapes, T=0)
2. `dsa_indexer_k_quant_insert` (FP8 mx_scale=True/False & MXFP4, custom block_stride_bytes,
   int32/int64 slots, slot=-1, block-0 sink, optional topk fill, num_tokens slice, T=0)
3. `dsa_indexer_k_gather`       (FP8 & MXFP4, arbitrary block_stride_bytes incl. unaligned,
   strided block_table, seq_lens present/None, padding token_to_seq=-1, insert->gather
   round-trip, bit-exact verification, N=0)
4. `dsa_indexer_q_quant_fold`   (FP8 & MXFP4, strided index_q/index_weights BF16/FP32,
   padded_num_heads > H with pre-poisoned buffers, decode & prefill grid regimes, dynamic D,
   bit-exact verification, T=0)

Plus unified CUDA Graph capture/replay across all 4 operators, strict Fail-Fast contract
tests, and zero-`cutlass` runtime import verification.
"""

from __future__ import annotations

import sys

import torch

from laoyao_ops import (
    KVCacheFormat,
    dsa_fused_prologue,
    dsa_indexer_k_gather,
    dsa_indexer_k_quant_insert,
    dsa_indexer_q_quant_fold,
)
from laoyao_ops._core.loader import clear_loader_cache
from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.kernels.ref import (
    dequantize_mxfp4_indexer_ref,
    dsa_fused_prologue_ref,
    dsa_indexer_k_gather_ref,
    dsa_indexer_k_quant_insert_ref,
    dsa_indexer_q_quant_fold_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        return 1.0
    return torch.nn.functional.cosine_similarity(af, bf, dim=0).item()


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return (a.float() - b.float()).abs().max().item()


def _make_strided_cache(
    num_blocks: int,
    block_size: int,
    entry_bytes: int,
    block_stride_bytes: int,
    fill_byte: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate raw `[num_blocks, block_stride_bytes]` pool and return `(raw, strided_view)`."""
    assert block_stride_bytes >= block_size * entry_bytes
    raw = torch.full((num_blocks, block_stride_bytes), fill_byte, dtype=torch.uint8, device=dev)
    view = torch.as_strided(raw, (num_blocks, block_size, entry_bytes), (block_stride_bytes, entry_bytes, 1))
    return raw, view


def _dequant_mla_entry(
    entry_u8: torch.Tensor,
    mla_fmt: KVCacheFormat,
    kv_dim: int,
    rope_dim: int,
    k_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mla_fmt == KVCacheFormat.FP8_E4M3:
        kv = entry_u8[:kv_dim].view(torch.float8_e4m3fn).float() * k_scale
        pe = (
            entry_u8[kv_dim : kv_dim + rope_dim].view(torch.float8_e4m3fn).float() * k_scale
            if rope_dim > 0
            else torch.empty((0,), dtype=torch.float32, device=entry_u8.device)
        )
        return kv, pe
    if mla_fmt == KVCacheFormat.FP8_DS_MLA:
        num_tiles = kv_dim // 128
        q = entry_u8[:kv_dim].view(torch.float8_e4m3fn).float().view(num_tiles, 128)
        sc = entry_u8[kv_dim : kv_dim + num_tiles * 4].clone().view(torch.float32)
        kv = (q * sc.unsqueeze(-1)).reshape(kv_dim)
        pe = (
            entry_u8[kv_dim + num_tiles * 4 : kv_dim + num_tiles * 4 + rope_dim * 2]
            .clone()
            .view(torch.bfloat16)
            .float()
            if rope_dim > 0
            else torch.empty((0,), dtype=torch.float32, device=entry_u8.device)
        )
        return kv, pe
    kv = entry_u8[: kv_dim * 2].clone().view(torch.bfloat16).float()
    pe = (
        entry_u8[kv_dim * 2 : (kv_dim + rope_dim) * 2].clone().view(torch.bfloat16).float()
        if rope_dim > 0
        else torch.empty((0,), dtype=torch.float32, device=entry_u8.device)
    )
    return kv, pe


def _dequant_index_slot(
    cache_u8: torch.Tensor,
    slot: int,
    index_dim: int,
    idx_fmt: KVCacheFormat,
    mx_scale: bool,
) -> torch.Tensor:
    block_size, entry_bytes = cache_u8.shape[1], cache_u8.shape[2]
    b_idx = slot // block_size
    t_off = slot % block_size
    blk = torch.as_strided(cache_u8[b_idx], (block_size * entry_bytes,), (1,))
    if idx_fmt == KVCacheFormat.MXFP4:
        db = index_dim // 2
        sb = index_dim // 32
        packed = blk[t_off * db : (t_off + 1) * db]
        ue8m0 = blk[block_size * db + t_off * sb : block_size * db + (t_off + 1) * sb]
        return dequantize_mxfp4_indexer_ref(packed, ue8m0)
    q = blk[t_off * index_dim : (t_off + 1) * index_dim].view(torch.float8_e4m3fn).float()
    s_raw = blk[block_size * index_dim + t_off * 4 : block_size * index_dim + (t_off + 1) * 4]
    if mx_scale:
        exp_byte = s_raw[0].to(torch.float32)
        scale = torch.exp2(exp_byte - 127.0)
    else:
        scale = s_raw.clone().view(torch.float32)[0]
    return q * scale


# ---------------------------------------------------------------------------
# 1. dsa_fused_prologue
# ---------------------------------------------------------------------------


def test_dsa_fused_prologue_all_6_formats() -> None:
    torch.manual_seed(201)
    dev = torch.device("cuda")
    t_tokens = 37
    q_dim, kv_dim, rope_dim, index_dim, topk = 1536, 512, 64, 128, 2048
    block_size = 64
    num_blocks = 6

    # Strided slices from a fused projection [T, 2272] = 1536 + 512 + 64 + 128 + 32
    fused_in = torch.randn((t_tokens, 2272), dtype=torch.bfloat16, device=dev) * 0.7
    # Make token 0 all-zero to test exact quantization floors (2^-13, 2^-22, ue8m0=1).
    fused_in[0].zero_()
    q_c = fused_in[:, 0:1536]
    kv_c = fused_in[:, 1536:2048]
    k_pe = fused_in[:, 2048:2112]
    index_k = fused_in[:, 2112:2240]

    q_w = torch.randn((q_dim,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    kv_w = torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    k_w_bf16 = torch.randn((index_dim,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    k_b_fp32 = torch.randn((index_dim,), dtype=torch.float32, device=dev) * 0.1
    # Ensure token 0 produces exact zero after LayerNorm for exact floor check when bias is 0
    k_b_zero = torch.zeros((index_dim,), dtype=torch.float32, device=dev)

    # Mix: block 0 sink (slots 0, 1), skipped slots (-1), valid blocks 1..4, plus num_slots < T tail!
    slots_list = [0, 1, -1, 64, 65, 127, 128, 191, -1, 192, 255, 256, 300] + [
        64 + 10 + i for i in range(t_tokens - 16)
    ]  # length = T - 3, so last 3 tokens are >= num_slots and must skip insert!

    for mla_fmt in (KVCacheFormat.FP8_E4M3, KVCacheFormat.FP8_DS_MLA, KVCacheFormat.BF16):
        for idx_fmt in (KVCacheFormat.FP8_E4M3, KVCacheFormat.MXFP4):
            slot_dtype = torch.int32 if (mla_fmt == KVCacheFormat.BF16) else torch.int64
            mla_slots = torch.tensor(slots_list, dtype=slot_dtype, device=dev)
            idx_slots = torch.tensor(slots_list, dtype=slot_dtype, device=dev)

            mla_entry = (
                kv_dim + rope_dim
                if mla_fmt == KVCacheFormat.FP8_E4M3
                else (kv_dim + (kv_dim // 128) * 4 + rope_dim * 2 if mla_fmt == KVCacheFormat.FP8_DS_MLA else (kv_dim + rope_dim) * 2)
            )
            idx_entry = (index_dim // 2 + index_dim // 32) if idx_fmt == KVCacheFormat.MXFP4 else (index_dim + 4)

            # Packed KV pool sharing one underlying buffer per block row (65536B/block stride)
            # AND custom gap between MLA and Indexer regions to test arbitrary block_stride_bytes!
            pool_stride = 96 * 1024
            mla_off = 0
            idx_off = ((block_size * mla_entry + 4095) // 4096) * 4096
            pool_got = torch.full((num_blocks, pool_stride), 0x5A, dtype=torch.uint8, device=dev)
            pool_ref = pool_got.clone()

            mla_got = torch.as_strided(
                pool_got[:, mla_off:], (num_blocks, block_size, mla_entry), (pool_stride, mla_entry, 1)
            )
            mla_ref = torch.as_strided(
                pool_ref[:, mla_off:], (num_blocks, block_size, mla_entry), (pool_stride, mla_entry, 1)
            )
            idx_got = torch.as_strided(
                pool_got[:, idx_off:], (num_blocks, block_size, idx_entry), (pool_stride, idx_entry, 1)
            )
            idx_ref = torch.as_strided(
                pool_ref[:, idx_off:], (num_blocks, block_size, idx_entry), (pool_stride, idx_entry, 1)
            )

            topk_got = torch.full((t_tokens + 5, topk), 12345, dtype=torch.int32, device=dev)
            topk_ref = topk_got.clone()

            mla_k_scale = (
                torch.tensor([0.37], dtype=torch.float32, device=dev)
                if mla_fmt == KVCacheFormat.FP8_E4M3
                else None
            )
            mx_scale = idx_fmt == KVCacheFormat.FP8_E4M3
            k_bias = k_b_zero if idx_fmt == KVCacheFormat.MXFP4 else k_b_fp32

            oq_got, okv_got = dsa_fused_prologue(
                q_c,
                kv_c,
                k_pe,
                index_k,
                q_w,
                kv_w,
                k_w_bf16,
                k_bias,
                1e-6,
                topk_indices_buffer=topk_got,
                mla_cache=mla_got,
                mla_slot_mapping=mla_slots,
                index_cache=idx_got,
                index_slot_mapping=idx_slots,
                mla_kv_format=mla_fmt,
                index_kv_format=idx_fmt,
                mla_k_scale=mla_k_scale,
                index_mx_scale=mx_scale,
                k_norm_eps=1e-5,
            )
            oq_ref, okv_ref = dsa_fused_prologue_ref(
                q_c,
                kv_c,
                k_pe,
                index_k,
                q_w,
                kv_w,
                k_w_bf16,
                k_bias,
                1e-6,
                topk_indices_buffer=topk_ref,
                mla_cache=mla_ref,
                mla_slot_mapping=mla_slots,
                index_cache=idx_ref,
                index_slot_mapping=idx_slots,
                mla_kv_format=mla_fmt,
                index_kv_format=idx_fmt,
                mla_k_scale=mla_k_scale,
                index_mx_scale=mx_scale,
                k_norm_eps=1e-5,
            )

            label = f"prologue {mla_fmt.value}/{idx_fmt.value}"
            assert _rel_l2(oq_got, oq_ref) < 2e-3 and _max_abs(oq_got, oq_ref) < 2e-2, f"{label}: out_q mismatch"
            assert _rel_l2(okv_got, okv_ref) < 2e-3 and _max_abs(okv_got, okv_ref) < 2e-2, f"{label}: out_kv mismatch"
            assert torch.equal(topk_got, topk_ref), f"{label}: topk_indices_buffer mismatch"
            assert (topk_got[t_tokens:] == 12345).all(), f"{label}: topk mutated rows >= T!"

            # Sentinel gap bytes between MLA and Indexer regions and block 5 (unused) must be 100% untouched.
            assert (pool_got[:, block_size * mla_entry : idx_off] == 0x5A).all(), f"{label}: MLA overflowed gap!"
            assert (pool_got[:, idx_off + block_size * idx_entry :] == 0x5A).all(), f"{label}: Indexer overflowed!"
            assert (pool_got[5] == 0x5A).all(), f"{label}: unused block 5 mutated!"

            # Check every written slot (including block-0 sink slots 0, 1).
            k_scale_val = 0.37 if mla_k_scale is not None else 1.0
            for tok, s in enumerate(slots_list):
                if s < 0:
                    continue
                b_idx, t_off = s // block_size, s % block_size
                kv_g, pe_g = _dequant_mla_entry(mla_got[b_idx, t_off], mla_fmt, kv_dim, rope_dim, k_scale_val)
                kv_r, pe_r = _dequant_mla_entry(mla_ref[b_idx, t_off], mla_fmt, kv_dim, rope_dim, k_scale_val)
                assert _cos_sim(kv_g, kv_r) > 0.9999, f"{label} tok={tok} MLA kv cos={_cos_sim(kv_g, kv_r)}"
                mla_rel_tol = 2e-3 if mla_fmt == KVCacheFormat.BF16 else 2.5e-2
                mla_abs_tol = 2e-2 if mla_fmt == KVCacheFormat.BF16 else 2.5e-1
                assert _rel_l2(kv_g, kv_r) < mla_rel_tol and _max_abs(kv_g, kv_r) < mla_abs_tol, (
                    f"{label} tok={tok} MLA kv rel_l2={_rel_l2(kv_g, kv_r):.5f} max_abs={_max_abs(kv_g, kv_r):.5f}"
                )
                assert torch.equal(pe_g, pe_r), f"{label} tok={tok} MLA k_pe mismatch"

                ik_g = _dequant_index_slot(idx_got, s, index_dim, idx_fmt, mx_scale)
                ik_r = _dequant_index_slot(idx_ref, s, index_dim, idx_fmt, mx_scale)
                idx_rel_tol = 6e-2 if idx_fmt == KVCacheFormat.MXFP4 else 2.5e-2
                idx_abs_tol = 6e-1 if idx_fmt == KVCacheFormat.MXFP4 else 2.5e-1
                assert _cos_sim(ik_g, ik_r) > 0.999, f"{label} tok={tok} index_k cos={_cos_sim(ik_g, ik_r)}"
                assert _rel_l2(ik_g, ik_r) < idx_rel_tol and _max_abs(ik_g, ik_r) < idx_abs_tol, (
                    f"{label} tok={tok} index_k rel_l2={_rel_l2(ik_g, ik_r):.5f} max_abs={_max_abs(ik_g, ik_r):.5f}"
                )

            # Exact byte check on all-zero token 0 (slot 0) to verify floor exponents!
            assert torch.equal(mla_got[0, 0], mla_ref[0, 0]), f"{label}: zero-token MLA floor bytes mismatch"
            if idx_fmt == KVCacheFormat.MXFP4:
                blk0_g = torch.as_strided(idx_got[0], (block_size * idx_entry,), (1,))
                blk0_r = torch.as_strided(idx_ref[0], (block_size * idx_entry,), (1,))
                s_off = block_size * (index_dim // 2)
                assert torch.equal(blk0_g[: index_dim // 2], blk0_r[: index_dim // 2])
                assert torch.equal(blk0_g[s_off : s_off + index_dim // 32], blk0_r[s_off : s_off + index_dim // 32])
                assert (blk0_g[s_off : s_off + index_dim // 32] == 1).all(), "MXFP4 zero-row ue8m0 must be 1"

    # Also test: BF16 mla_cache typed as bfloat16, FP8_E4M3 with mla_k_scale=None (unit scale),
    # FP8 index_mx_scale=False (FP32 scale), spread-padded 4608B stride, and optional None args.
    _, idx_spread_got = _make_strided_cache(4, 64, 68, 4608, 0xCC, dev)
    _, idx_spread_ref = _make_strided_cache(4, 64, 68, 4608, 0xCC, dev)
    mla_bf16_got = torch.zeros((4, 64, kv_dim + rope_dim), dtype=torch.bfloat16, device=dev)
    mla_bf16_ref = mla_bf16_got.clone()
    slots_i32 = torch.arange(t_tokens, dtype=torch.int32, device=dev) + 64
    oq_pre = torch.empty((t_tokens, q_dim), dtype=torch.bfloat16, device=dev)
    okv_pre = torch.empty((t_tokens, kv_dim), dtype=torch.bfloat16, device=dev)

    oq1, okv1 = dsa_fused_prologue(
        q_c, kv_c, k_pe, index_k, q_w, kv_w, k_w_bf16, k_b_fp32, 1e-6,
        topk_indices_buffer=None,
        mla_cache=mla_bf16_got,
        mla_slot_mapping=slots_i32,
        index_cache=idx_spread_got,
        index_slot_mapping=slots_i32,
        mla_kv_format=KVCacheFormat.BF16,
        index_kv_format=KVCacheFormat.MXFP4,
        out_q=oq_pre,
        out_kv=okv_pre,
    )
    assert oq1.data_ptr() == oq_pre.data_ptr() and okv1.data_ptr() == okv_pre.data_ptr()
    dsa_fused_prologue_ref(
        q_c, kv_c, k_pe, index_k, q_w, kv_w, k_w_bf16, k_b_fp32, 1e-6,
        topk_indices_buffer=None,
        mla_cache=mla_bf16_ref,
        mla_slot_mapping=slots_i32,
        index_cache=idx_spread_ref,
        index_slot_mapping=slots_i32,
        mla_kv_format=KVCacheFormat.BF16,
        index_kv_format=KVCacheFormat.MXFP4,
    )
    assert _rel_l2(mla_bf16_got, mla_bf16_ref) < 2e-3 and _max_abs(mla_bf16_got, mla_bf16_ref) < 2e-2
    assert torch.equal(mla_bf16_got[0], mla_bf16_ref[0]) and torch.equal(mla_bf16_got[2:], mla_bf16_ref[2:])
    for s in slots_i32.tolist():
        ig = _dequant_index_slot(idx_spread_got, s, index_dim, KVCacheFormat.MXFP4, True)
        ir = _dequant_index_slot(idx_spread_ref, s, index_dim, KVCacheFormat.MXFP4, True)
        assert _rel_l2(ig, ir) < 6e-2 and _max_abs(ig, ir) < 6e-1

    # Optional None caches (profile run) + FP8 unit scale + index_mx_scale=False
    oq_prof, okv_prof = dsa_fused_prologue(
        q_c, kv_c, k_pe, index_k, q_w, kv_w, k_w_bf16, k_b_fp32, 1e-6,
        mla_cache=None, mla_slot_mapping=None, index_cache=None, index_slot_mapping=None,
        mla_kv_format=KVCacheFormat.FP8_E4M3, index_kv_format=KVCacheFormat.FP8_E4M3,
        mla_k_scale=None, index_mx_scale=False,
    )
    oq_prof_ref, okv_prof_ref = dsa_fused_prologue_ref(
        q_c, kv_c, k_pe, index_k, q_w, kv_w, k_w_bf16, k_b_fp32, 1e-6,
        mla_cache=None, mla_slot_mapping=None, index_cache=None, index_slot_mapping=None,
        mla_kv_format=KVCacheFormat.FP8_E4M3, index_kv_format=KVCacheFormat.FP8_E4M3,
        mla_k_scale=None, index_mx_scale=False,
    )
    assert oq_prof.shape == (t_tokens, q_dim) and okv_prof.shape == (t_tokens, kv_dim)
    assert _rel_l2(oq_prof, oq_prof_ref) < 2e-3 and _max_abs(oq_prof, oq_prof_ref) < 2e-2
    assert _rel_l2(okv_prof, okv_prof_ref) < 2e-3 and _max_abs(okv_prof, okv_prof_ref) < 2e-2


def test_dsa_fused_prologue_dynamic_shapes_and_t0() -> None:
    torch.manual_seed(202)
    dev = torch.device("cuda")

    configs = [
        # (T, q_dim, kv_dim, rope_dim, index_dim, block_size, topk, mla_fmt, idx_fmt, mx_scale)
        (0, 1536, 512, 64, 128, 64, 2048, KVCacheFormat.FP8_E4M3, KVCacheFormat.MXFP4, True),
        (5, 33, 64, 0, 77, 1, 7, KVCacheFormat.FP8_E4M3, KVCacheFormat.FP8_E4M3, False),
        (9, 2560, 256, 32, 96, 16, 131, KVCacheFormat.FP8_DS_MLA, KVCacheFormat.MXFP4, True),
        (7, 777, 768, 96, 256, 100, 0, KVCacheFormat.FP8_DS_MLA, KVCacheFormat.FP8_E4M3, True),
        (4, 128, 128, 16, 32, 8, 1, KVCacheFormat.BF16, KVCacheFormat.MXFP4, True),
        # Large-T persistent fused regime (T > 64) across standard and non-standard dims
        (137, 1536, 512, 64, 128, 64, 2048, KVCacheFormat.FP8_DS_MLA, KVCacheFormat.MXFP4, True),
        (137, 1536, 512, 64, 128, 64, 256, KVCacheFormat.FP8_E4M3, KVCacheFormat.FP8_E4M3, True),
        (137, 1536, 512, 64, 128, 64, 128, KVCacheFormat.BF16, KVCacheFormat.MXFP4, True),
    ]
    for T, qd, kvd, rd, idxd, bs, topk, mla_fmt, idx_fmt, mx_sc in configs:
        q_c = torch.randn((T, qd), dtype=torch.bfloat16, device=dev)
        kv_c = torch.randn((T, kvd), dtype=torch.bfloat16, device=dev)
        k_pe = torch.randn((T, rd), dtype=torch.bfloat16, device=dev)
        idx_k = torch.randn((T, idxd), dtype=torch.bfloat16, device=dev)
        q_w = torch.randn((qd,), dtype=torch.bfloat16, device=dev)
        kv_w = torch.randn((kvd,), dtype=torch.float32, device=dev)
        k_w = torch.randn((idxd,), dtype=torch.float32, device=dev)
        k_b = torch.randn((idxd,), dtype=torch.bfloat16, device=dev)

        mla_entry = (
            kvd + rd
            if mla_fmt == KVCacheFormat.FP8_E4M3
            else (kvd + (kvd // 128) * 4 + rd * 2 if mla_fmt == KVCacheFormat.FP8_DS_MLA else (kvd + rd) * 2)
        )
        idx_entry = (idxd // 2 + idxd // 32) if idx_fmt == KVCacheFormat.MXFP4 else (idxd + 4)
        num_blks = max(2, (T + bs - 1) // bs + 1)

        _, mla_g = _make_strided_cache(num_blks, bs, mla_entry, bs * mla_entry + 17, 0x33, dev)
        mla_r = mla_g.clone()
        _, idx_g = _make_strided_cache(num_blks, bs, idx_entry, bs * idx_entry + 29, 0x44, dev)
        idx_r = idx_g.clone()
        slots = torch.arange(T, dtype=torch.int32, device=dev)
        # Unaligned topk buffer row stride when topk > 0
        topk_full_g = torch.full((T, topk + 1), 99, dtype=torch.int32, device=dev)
        topk_g = topk_full_g[:, :topk]
        topk_full_r = topk_full_g.clone()
        topk_r = topk_full_r[:, :topk]

        oq_g, okv_g = dsa_fused_prologue(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-5,
            topk_indices_buffer=topk_g,
            mla_cache=mla_g, mla_slot_mapping=slots,
            index_cache=idx_g, index_slot_mapping=slots,
            mla_kv_format=mla_fmt, index_kv_format=idx_fmt,
            index_mx_scale=mx_sc,
        )
        oq_r, okv_r = dsa_fused_prologue_ref(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-5,
            topk_indices_buffer=topk_r,
            mla_cache=mla_r, mla_slot_mapping=slots,
            index_cache=idx_r, index_slot_mapping=slots,
            mla_kv_format=mla_fmt, index_kv_format=idx_fmt,
            index_mx_scale=mx_sc,
        )
        assert oq_g.shape == (T, qd) and okv_g.shape == (T, kvd)
        if T > 0:
            assert _rel_l2(oq_g, oq_r) < 3e-3
            assert _rel_l2(okv_g, okv_r) < 3e-3
            assert torch.equal(topk_g, topk_r)
            assert (topk_full_g[:, topk:] == 99).all()
            for tok in range(T):
                b_idx, t_off = tok // bs, tok % bs
                kv_g, pe_g = _dequant_mla_entry(mla_g[b_idx, t_off], mla_fmt, kvd, rd, 1.0)
                kv_r, pe_r = _dequant_mla_entry(mla_r[b_idx, t_off], mla_fmt, kvd, rd, 1.0)
                mla_rel_tol = 3e-3 if mla_fmt == KVCacheFormat.BF16 else 3.5e-2
                mla_abs_tol = 3e-2 if mla_fmt == KVCacheFormat.BF16 else 3.5e-1
                assert _cos_sim(kv_g, kv_r) > 0.999
                assert _rel_l2(kv_g, kv_r) < mla_rel_tol and _max_abs(kv_g, kv_r) < mla_abs_tol
                assert torch.equal(pe_g, pe_r)
                ik_g = _dequant_index_slot(idx_g, tok, idxd, idx_fmt, mx_sc)
                ik_r = _dequant_index_slot(idx_r, tok, idxd, idx_fmt, mx_sc)
                idx_rel_tol = 7e-2 if idx_fmt == KVCacheFormat.MXFP4 else 3.5e-2
                idx_abs_tol = 7e-1 if idx_fmt == KVCacheFormat.MXFP4 else 3.5e-1
                assert _cos_sim(ik_g, ik_r) > 0.998
                assert _rel_l2(ik_g, ik_r) < idx_rel_tol and _max_abs(ik_g, ik_r) < idx_abs_tol


# ---------------------------------------------------------------------------
# 2. dsa_indexer_k_quant_insert
# ---------------------------------------------------------------------------


def test_dsa_indexer_k_quant_insert() -> None:
    torch.manual_seed(203)
    dev = torch.device("cuda")

    for idx_fmt, mx_sc, head_dim, stride_pad in [
        (KVCacheFormat.MXFP4, True, 128, 4608 - 64 * 68),
        (KVCacheFormat.MXFP4, True, 96, 13),  # odd num_groups=3, unaligned stride
        (KVCacheFormat.MXFP4, True, 256, 256),
        (KVCacheFormat.FP8_E4M3, True, 128, 128),
        (KVCacheFormat.FP8_E4M3, False, 128, 0),
        (KVCacheFormat.FP8_E4M3, True, 77, 19),
    ]:
        total_rows, num_toks, bs = 25, 19, 64
        k_wide = torch.randn((total_rows, head_dim + 16), dtype=torch.bfloat16, device=dev)
        k_wide[0].zero_()
        k_in = k_wide[:, :head_dim]
        w = torch.randn((head_dim,), dtype=torch.bfloat16, device=dev) + 1.0
        b = torch.zeros((head_dim,), dtype=torch.float32, device=dev)

        entry_b = (head_dim // 2 + head_dim // 32) if idx_fmt == KVCacheFormat.MXFP4 else (head_dim + 4)
        blk_stride = bs * entry_b + stride_pad
        raw_g, cache_g = _make_strided_cache(4, bs, entry_b, blk_stride, 0x77, dev)
        raw_r, cache_r = _make_strided_cache(4, bs, entry_b, blk_stride, 0x77, dev)

        # Include block-0 sink, -1 skip, and slot_mapping shorter than num_toks
        slots_vals = [0, -1, 64, 65, 127, 128, 130, -1, 190, 191, 66, 67, 68, 69, 70, 71]
        slots = torch.tensor(
            slots_vals, dtype=torch.int32 if head_dim == 96 else torch.int64, device=dev
        )
        topk_g = torch.full((total_rows, 2048), 42, dtype=torch.int32, device=dev)
        topk_r = topk_g.clone()

        dsa_indexer_k_quant_insert(
            k_in, w, b, 1e-6, cache_g, slots,
            kv_format=idx_fmt, mx_scale=mx_sc, topk_indices_buffer=topk_g, num_tokens=num_toks,
        )
        dsa_indexer_k_quant_insert_ref(
            k_in, w, b, 1e-6, cache_r, slots,
            kv_format=idx_fmt, mx_scale=mx_sc, topk_indices_buffer=topk_r, num_tokens=num_toks,
        )
        assert torch.equal(topk_g, topk_r)
        assert (topk_g[num_toks:] == 42).all()
        assert (raw_g[:, bs * entry_b :] == 0x77).all(), "mutated block padding bytes!"
        for s in slots_vals:
            if s < 0:
                continue
            g_dq = _dequant_index_slot(cache_g, s, head_dim, idx_fmt, mx_sc)
            r_dq = _dequant_index_slot(cache_r, s, head_dim, idx_fmt, mx_sc)
            rel_tol = 7e-2 if idx_fmt == KVCacheFormat.MXFP4 else 3.5e-2
            abs_tol = 7e-1 if idx_fmt == KVCacheFormat.MXFP4 else 3.5e-1
            assert _cos_sim(g_dq, r_dq) > 0.998
            assert _rel_l2(g_dq, r_dq) < rel_tol and _max_abs(g_dq, r_dq) < abs_tol

        # Exact floor check on zero token at slot 0
        blk_g = torch.as_strided(cache_g[0], (bs * entry_b,), (1,))
        blk_r = torch.as_strided(cache_r[0], (bs * entry_b,), (1,))
        if idx_fmt == KVCacheFormat.MXFP4:
            db, sb = head_dim // 2, head_dim // 32
            assert torch.equal(blk_g[:db], blk_r[:db])
            assert torch.equal(blk_g[bs * db : bs * db + sb], blk_r[bs * db : bs * db + sb])
        else:
            assert torch.equal(blk_g[:head_dim], blk_r[:head_dim])
            assert torch.equal(blk_g[bs * head_dim : bs * head_dim + 4], blk_r[bs * head_dim : bs * head_dim + 4])

    # Large-T persistent regimes (T > 64) both with and without topk_indices_buffer
    for idx_fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        for with_topk in (True, False):
            t_big, hd, bs = 137, 128, 64
            k_big = torch.randn((t_big, hd), dtype=torch.bfloat16, device=dev)
            w_big = torch.randn((hd,), dtype=torch.bfloat16, device=dev) + 1.0
            b_big = torch.randn((hd,), dtype=torch.bfloat16, device=dev) * 0.1
            entry_b = 68 if idx_fmt == KVCacheFormat.MXFP4 else 132
            blk_stride = 4608 if idx_fmt == KVCacheFormat.MXFP4 else bs * entry_b
            _, cg = _make_strided_cache(4, bs, entry_b, blk_stride, 0x55, dev)
            cr = cg.clone()
            slots_big = torch.arange(t_big, dtype=torch.int64, device=dev)
            slots_big[5] = -1
            tk_g = torch.full((t_big, 256), 77, dtype=torch.int32, device=dev) if with_topk else None
            tk_r = tk_g.clone() if tk_g is not None else None
            dsa_indexer_k_quant_insert(
                k_big, w_big, b_big, 1e-6, cg, slots_big,
                kv_format=idx_fmt, mx_scale=True, topk_indices_buffer=tk_g,
            )
            dsa_indexer_k_quant_insert_ref(
                k_big, w_big, b_big, 1e-6, cr, slots_big,
                kv_format=idx_fmt, mx_scale=True, topk_indices_buffer=tk_r,
            )
            if with_topk:
                assert torch.equal(tk_g, tk_r)
            for s in slots_big.tolist():
                if s < 0:
                    continue
                g_dq = _dequant_index_slot(cg, s, hd, idx_fmt, True)
                r_dq = _dequant_index_slot(cr, s, hd, idx_fmt, True)
                rel_tol = 7e-2 if idx_fmt == KVCacheFormat.MXFP4 else 3.5e-2
                abs_tol = 7e-1 if idx_fmt == KVCacheFormat.MXFP4 else 3.5e-1
                assert _cos_sim(g_dq, r_dq) > 0.998
                assert _rel_l2(g_dq, r_dq) < rel_tol and _max_abs(g_dq, r_dq) < abs_tol

    # T == 0 no-op + topk_indices_buffer=None
    _, c0 = _make_strided_cache(2, 64, 68, 4352, 0xEE, dev)
    dsa_indexer_k_quant_insert(
        torch.empty((0, 128), dtype=torch.bfloat16, device=dev),
        torch.ones((128,), dtype=torch.bfloat16, device=dev),
        torch.zeros((128,), dtype=torch.bfloat16, device=dev),
        1e-6, c0, torch.empty((0,), dtype=torch.int32, device=dev),
        kv_format=KVCacheFormat.MXFP4, topk_indices_buffer=None,
    )
    assert (c0 == 0xEE).all()


# ---------------------------------------------------------------------------
# 3. dsa_indexer_k_gather
# ---------------------------------------------------------------------------


def test_dsa_indexer_k_gather() -> None:
    torch.manual_seed(204)
    dev = torch.device("cuda")

    cases = [
        # (kv_format, D, block_size, stride_pad, use_seq_lens, scale_mode)
        (KVCacheFormat.MXFP4, 128, 64, 4608 - 64 * 68, False, "default"),
        (KVCacheFormat.MXFP4, 128, 64, 65536 - 64 * 68, True, "u8"),
        (KVCacheFormat.MXFP4, 64, 32, 0, False, "default"),
        (KVCacheFormat.MXFP4, 96, 17, 7, True, "default"),  # unaligned general gather path!
        (KVCacheFormat.MXFP4, 256, 64, 128, False, "i32"),
        (KVCacheFormat.FP8_E4M3, 128, 64, 256, False, "default"),
        (KVCacheFormat.FP8_E4M3, 128, 64, 0, True, "fp32"),
        (KVCacheFormat.FP8_E4M3, 128, 64, 0, False, "u8"),
        (KVCacheFormat.FP8_E4M3, 77, 16, 11, False, "default"),  # odd D unaligned path!
    ]
    for fmt, head_dim, bs, pad, use_sl, sc_mode in cases:
        entry_b = (head_dim // 2 + head_dim // 32) if fmt == KVCacheFormat.MXFP4 else (head_dim + 4)
        data_b = head_dim // 2 if fmt == KVCacheFormat.MXFP4 else head_dim
        scale_b = head_dim // 32 if fmt == KVCacheFormat.MXFP4 else 4
        num_blks = 16
        blk_stride = bs * entry_b + pad

        raw = torch.randint(0, 256, (num_blks, blk_stride), dtype=torch.uint8, device=dev)
        cache = torch.as_strided(raw, (num_blks, bs, entry_b), (blk_stride, entry_b, 1))

        # 4 requests of varied lengths + trailing padding tokens (-1 in token_to_seq)
        lens = [bs * 2 + 5, 1, bs, bs + 11]
        cu_list = [0]
        t2s_list: list[int] = []
        for r, l in enumerate(lens):
            cu_list.append(cu_list[-1] + l)
            t2s_list.extend([r] * l)
        # Add 7 padding rows at end (CUDA Graph upper bound)
        t2s_list.extend([-1] * 7)
        num_toks = len(t2s_list)

        cu = torch.tensor(cu_list, dtype=torch.int32, device=dev)
        t2s = torch.tensor(t2s_list, dtype=torch.int32, device=dev)
        # Strided block table (column-sliced from wider table)
        bt_wide = torch.full((4, 12), -1, dtype=torch.int32, device=dev)
        bt_wide[0, :3] = torch.tensor([1, 5, 9], dtype=torch.int32, device=dev)
        bt_wide[1, :1] = torch.tensor([0], dtype=torch.int32, device=dev)  # block 0 valid read!
        bt_wide[2, :1] = torch.tensor([3], dtype=torch.int32, device=dev)
        bt_wide[3, :2] = torch.tensor([7, 14], dtype=torch.int32, device=dev)
        bt = bt_wide[:, :6]

        sl = torch.tensor([lens[0] - 2, lens[1], lens[2], lens[3]], dtype=torch.int32, device=dev) if use_sl else None

        # Pre-poison outputs so untouched padding rows are proven untouched!
        k_dtype = torch.uint8 if fmt == KVCacheFormat.MXFP4 else torch.float8_e4m3fn
        ok_g = torch.full((num_toks, data_b), 0xA5, dtype=torch.uint8, device=dev).view(k_dtype)
        ok_r = ok_g.clone()

        if sc_mode == "default":
            out_s_arg_g, out_s_arg_r = None, None
            # For default allocation, only compare valid rows (padding rows are uninitialized in torch.empty)
            got_k, got_s = dsa_indexer_k_gather(
                cache, bt, cu, t2s, sl, kv_format=fmt, out_k=ok_g, out_scale=None
            )
            ref_k, ref_s = dsa_indexer_k_gather_ref(
                cache, bt, cu, t2s, sl, kv_format=fmt, out_k=ok_r, out_scale=None
            )
            assert got_k.dtype == k_dtype and got_s.dtype == ref_s.dtype and got_s.shape == ref_s.shape
            assert torch.equal(got_k.view(torch.uint8), ref_k.view(torch.uint8))
            valid_n = sum(lens)
            # Check valid rows excluding any masked by sl[0] < lens[0]
            for r in range(4):
                r_start = cu_list[r]
                r_len = (lens[r] - 2) if (use_sl and r == 0) else lens[r]
                assert torch.equal(got_s[r_start : r_start + r_len], ref_s[r_start : r_start + r_len])
            assert (got_k.view(torch.uint8)[valid_n:] == 0xA5).all()
        else:
            if sc_mode == "u8":
                os_g = torch.full((num_toks, scale_b), 0xB6, dtype=torch.uint8, device=dev)
            elif sc_mode == "fp32":
                os_g = torch.full((num_toks,), 123.0, dtype=torch.float32, device=dev)
            else:
                os_g = torch.full((num_toks, scale_b // 4), 777, dtype=torch.int32, device=dev)
            os_r = os_g.clone()
            got_k, got_s = dsa_indexer_k_gather(
                cache, bt, cu, t2s, sl, kv_format=fmt, out_k=ok_g, out_scale=os_g
            )
            ref_k, ref_s = dsa_indexer_k_gather_ref(
                cache, bt, cu, t2s, sl, kv_format=fmt, out_k=ok_r, out_scale=os_r
            )
            assert torch.equal(got_k.view(torch.uint8), ref_k.view(torch.uint8))
            assert torch.equal(got_s.view(torch.uint8), ref_s.view(torch.uint8))

    # End-to-end insert -> gather round-trip (MXFP4, spread-padded 4608B)
    k_src = torch.randn((80, 128), dtype=torch.bfloat16, device=dev)
    kw = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    kb = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    _, idx_cache = _make_strided_cache(4, 64, 68, 4608, 0x00, dev)
    # Place 80 tokens across blocks 2 (64 toks) and 1 (16 toks)
    slots_rt = torch.cat([
        torch.arange(64, dtype=torch.int32, device=dev) + 2 * 64,
        torch.arange(16, dtype=torch.int32, device=dev) + 1 * 64,
    ])
    dsa_indexer_k_quant_insert(k_src, kw, kb, 1e-6, idx_cache, slots_rt, kv_format=KVCacheFormat.MXFP4)
    bt_rt = torch.tensor([[2, 1]], dtype=torch.int32, device=dev)
    cu_rt = torch.tensor([0, 80], dtype=torch.int32, device=dev)
    t2s_rt = torch.zeros((80,), dtype=torch.int32, device=dev)
    gk, gs = dsa_indexer_k_gather(idx_cache, bt_rt, cu_rt, t2s_rt, kv_format=KVCacheFormat.MXFP4)
    rk, rs = dsa_indexer_k_gather_ref(idx_cache, bt_rt, cu_rt, t2s_rt, kv_format=KVCacheFormat.MXFP4)
    assert torch.equal(gk, rk) and torch.equal(gs, rs)

    # Empty gather (N_k == 0)
    k0, s0 = dsa_indexer_k_gather(
        idx_cache, bt_rt, torch.tensor([0, 0], dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev), kv_format=KVCacheFormat.MXFP4,
    )
    assert k0.shape == (0, 64) and s0.shape == (0,) and s0.dtype == torch.int32


# ---------------------------------------------------------------------------
# 4. dsa_indexer_q_quant_fold
# ---------------------------------------------------------------------------


def test_dsa_indexer_q_quant_fold() -> None:
    torch.manual_seed(205)
    dev = torch.device("cuda")

    cases = [
        # (T, H, P, D, fmt, w_dtype)
        (0, 32, 32, 128, KVCacheFormat.MXFP4, torch.bfloat16),
        (0, 32, 64, 128, KVCacheFormat.FP8_E4M3, torch.float32),
        (1, 32, 32, 128, KVCacheFormat.MXFP4, torch.bfloat16),     # decode (warps/CTA=1)
        (4, 24, 32, 128, KVCacheFormat.MXFP4, torch.float32),      # padded_num_heads > H
        (4, 24, 32, 128, KVCacheFormat.FP8_E4M3, torch.bfloat16),  # padded_num_heads > H
        (64, 32, 64, 128, KVCacheFormat.MXFP4, torch.bfloat16),    # prefill (warps/CTA=4)
        (64, 32, 64, 128, KVCacheFormat.FP8_E4M3, torch.float32),  # prefill (warps/CTA=4)
        (7, 16, 20, 64, KVCacheFormat.MXFP4, torch.bfloat16),      # D != 128 -> [T, P, 2] u8
        (7, 16, 20, 96, KVCacheFormat.MXFP4, torch.float32),       # odd num_groups=3
        (5, 8, 12, 256, KVCacheFormat.MXFP4, torch.bfloat16),      # D = 256 -> [T, P, 8] u8
        (5, 8, 12, 77, KVCacheFormat.FP8_E4M3, torch.bfloat16),    # odd D for FP8
    ]
    for T, H, P, D, fmt, w_dtype in cases:
        # Strided Q and strided weights!
        q_wide = torch.randn((T, H + 4, D + 16), dtype=torch.bfloat16, device=dev) * 2.0
        if T > 0:
            q_wide[0, 0, :].zero_()  # test exact floor on all-zero head
        q = q_wide[:, :H, :D]
        w_wide = torch.randn((T, H * 2 + 3), dtype=w_dtype, device=dev)
        w = w_wide[:, : H * 2 : 2]  # non-unit stride(1) == 2!

        if fmt == KVCacheFormat.FP8_E4M3:
            # Pre-poison outputs to prove in-kernel [H, P) zeroing!
            oq = torch.full((T, P, D), 0xAB, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            ow = torch.full((T, P), 999.0, dtype=torch.float32, device=dev)
            gq, gw = dsa_indexer_q_quant_fold(
                q, w, 0.015625, quant_format=fmt, padded_num_heads=P, out_q=oq, out_weights=ow
            )
            rq, rw = dsa_indexer_q_quant_fold_ref(
                q, w, 0.015625, quant_format=fmt, padded_num_heads=P
            )
            assert gq.data_ptr() == oq.data_ptr() and gw.data_ptr() == ow.data_ptr()
            assert torch.equal(gq.view(torch.uint8), rq.view(torch.uint8)), f"Q FP8 mismatch ({T},{H},{P},{D})"
            assert _max_abs(gw, rw) < 1e-6, f"W FP8 mismatch ({T},{H},{P},{D}): {_max_abs(gw, rw)}"
            if T > 0 and P > H:
                assert (gq.view(torch.uint8)[:, H:, :] == 0).all()
                assert (gw[:, H:] == 0.0).all()
        else:
            oq = torch.full((T, P, D // 2), 0xCD, dtype=torch.uint8, device=dev)
            ow = torch.full((T, P), 999.0, dtype=torch.float32, device=dev)
            if D == 128:
                oqs = torch.full((T, P), -777, dtype=torch.int32, device=dev)
            else:
                oqs = torch.full((T, P, D // 32), 0xEF, dtype=torch.uint8, device=dev)
            gq, gqs, gw = dsa_indexer_q_quant_fold(
                q, w, 0.015625, quant_format=fmt, padded_num_heads=P,
                out_q=oq, out_weights=ow, out_q_scale=oqs,
            )
            rq, rqs, rw = dsa_indexer_q_quant_fold_ref(
                q, w, 0.015625, quant_format=fmt, padded_num_heads=P
            )
            assert gq.data_ptr() == oq.data_ptr() and gqs.data_ptr() == oqs.data_ptr()
            assert torch.equal(gq, rq), f"Q MXFP4 packed mismatch ({T},{H},{P},{D})"
            assert torch.equal(gqs, rqs), f"Q MXFP4 scale mismatch ({T},{H},{P},{D})"
            assert _max_abs(gw, rw) < 1e-6, f"W MXFP4 mismatch ({T},{H},{P},{D})"
            if T > 0 and P > H:
                assert (gq[:, H:, :] == 0).all()
                assert (gqs[:, H:] == 0).all()
                assert (gw[:, H:] == 0.0).all()
            if T > 0:
                s0 = gqs[0:1, 0:1].view(torch.uint8) if D == 128 else gqs[0, 0]
                assert (s0 == 1).all(), "MXFP4 all-zero head ue8m0 must be 1"

    # Also test D=128 with explicit [T, P, 4] uint8 out_q_scale
    q128 = torch.randn((3, 8, 128), dtype=torch.bfloat16, device=dev)
    w128 = torch.randn((3, 8), dtype=torch.bfloat16, device=dev)
    qs_u8 = torch.empty((3, 16, 4), dtype=torch.uint8, device=dev)
    gq, gqs, gw = dsa_indexer_q_quant_fold(
        q128, w128, quant_format=KVCacheFormat.MXFP4, padded_num_heads=16, out_q_scale=qs_u8
    )
    rq, rqs, rw = dsa_indexer_q_quant_fold_ref(
        q128, w128, quant_format=KVCacheFormat.MXFP4, padded_num_heads=16,
        out_q_scale=torch.empty_like(qs_u8),
    )
    assert gqs.shape == (3, 16, 4) and gqs.dtype == torch.uint8
    assert torch.equal(gq, rq) and torch.equal(gqs, rqs) and _max_abs(gw, rw) < 1e-6


# ---------------------------------------------------------------------------
# 5. CUDA Graph Capture + Mutated Replay (All 4 Operators)
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_replay_all_4_ops() -> None:
    torch.manual_seed(206)
    dev = torch.device("cuda")
    T, H, P, D = 16, 32, 32, 128
    q_dim, kv_dim, rope_dim, topk = 1536, 512, 64, 2048

    # Static GPU buffers for CUDA Graph
    q_c = torch.randn((T, q_dim), dtype=torch.bfloat16, device=dev)
    kv_c = torch.randn((T, kv_dim), dtype=torch.bfloat16, device=dev)
    k_pe = torch.randn((T, rope_dim), dtype=torch.bfloat16, device=dev)
    idx_k = torch.randn((T, D), dtype=torch.bfloat16, device=dev)
    q_w = torch.randn((q_dim,), dtype=torch.bfloat16, device=dev)
    kv_w = torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)
    k_w = torch.randn((D,), dtype=torch.bfloat16, device=dev)
    k_b = torch.randn((D,), dtype=torch.float32, device=dev)
    mla_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)

    out_q = torch.empty((T, q_dim), dtype=torch.bfloat16, device=dev)
    out_kv = torch.empty((T, kv_dim), dtype=torch.bfloat16, device=dev)
    topk_buf = torch.zeros((T, topk), dtype=torch.int32, device=dev)

    _, mla_cache = _make_strided_cache(4, 64, kv_dim + rope_dim, 64 * (kv_dim + rope_dim), 0, dev)
    _, idx_cache = _make_strided_cache(4, 64, 68, 4608, 0, dev)
    _, idx_cache_2 = _make_strided_cache(4, 64, 132, 64 * 132, 0, dev)
    slots = torch.arange(T, dtype=torch.int32, device=dev) + 64

    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=dev)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    t2s = torch.zeros((T,), dtype=torch.int32, device=dev)
    gather_k = torch.empty((T, D // 2), dtype=torch.uint8, device=dev)
    gather_s = torch.empty((T,), dtype=torch.int32, device=dev)

    idx_q = torch.randn((T, H, D), dtype=torch.bfloat16, device=dev)
    idx_w = torch.randn((T, H), dtype=torch.bfloat16, device=dev)
    q_out = torch.empty((T, P, D // 2), dtype=torch.uint8, device=dev)
    qs_out = torch.empty((T, P), dtype=torch.int32, device=dev)
    w_out = torch.empty((T, P), dtype=torch.float32, device=dev)

    def run_all() -> None:
        dsa_fused_prologue(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-6,
            topk_indices_buffer=topk_buf,
            mla_cache=mla_cache, mla_slot_mapping=slots,
            index_cache=idx_cache, index_slot_mapping=slots,
            mla_kv_format=KVCacheFormat.FP8_E4M3, index_kv_format=KVCacheFormat.MXFP4,
            mla_k_scale=mla_scale, out_q=out_q, out_kv=out_kv,
        )
        dsa_indexer_k_quant_insert(
            idx_k, k_w, k_b, 1e-6, idx_cache_2, slots, kv_format=KVCacheFormat.FP8_E4M3, mx_scale=True,
        )
        dsa_indexer_k_gather(
            idx_cache, bt, cu, t2s, kv_format=KVCacheFormat.MXFP4, out_k=gather_k, out_scale=gather_s,
        )
        dsa_indexer_q_quant_fold(
            idx_q, idx_w, 0.015625, quant_format=KVCacheFormat.MXFP4, padded_num_heads=P,
            out_q=q_out, out_weights=w_out, out_q_scale=qs_out,
        )

    # Warmup
    run_all()
    torch.cuda.synchronize()

    # Capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_all()

    # Mutate inputs and replay twice
    for step in range(2):
        q_c.normal_(0, 1.0)
        kv_c.normal_(0, 1.0)
        k_pe.normal_(0, 1.0)
        idx_k.normal_(0, 1.0)
        idx_q.normal_(0, 1.0)
        idx_w.normal_(0, 1.0)
        topk_buf.fill_(step + 7)
        slots.copy_(torch.arange(T, dtype=torch.int32, device=dev) + (128 if step == 1 else 64))
        bt[0, 0] = 2 if step == 1 else 1

        g.replay()
        torch.cuda.synchronize()

        # Verify against reference (including mla_cache and idx_cache_2 from CG replay!)
        mla_ref_cg = torch.zeros_like(mla_cache)
        idx_ref_cg = torch.zeros_like(idx_cache)
        ref_q, ref_kv = dsa_fused_prologue_ref(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-6,
            mla_cache=mla_ref_cg, mla_slot_mapping=slots,
            index_cache=idx_ref_cg, index_slot_mapping=slots,
            mla_kv_format=KVCacheFormat.FP8_E4M3, index_kv_format=KVCacheFormat.MXFP4,
            mla_k_scale=mla_scale,
        )
        assert _rel_l2(out_q, ref_q) < 2e-3 and _max_abs(out_q, ref_q) < 2e-2
        assert _rel_l2(out_kv, ref_kv) < 2e-3 and _max_abs(out_kv, ref_kv) < 2e-2
        assert (topk_buf == -1).all()

        idx_cache_2_ref = torch.zeros_like(idx_cache_2)
        dsa_indexer_k_quant_insert_ref(
            idx_k, k_w, k_b, 1e-6, idx_cache_2_ref, slots, kv_format=KVCacheFormat.FP8_E4M3, mx_scale=True,
        )
        for s in slots.tolist():
            b_idx, t_off = s // 64, s % 64
            kv_g, pe_g = _dequant_mla_entry(mla_cache[b_idx, t_off], KVCacheFormat.FP8_E4M3, kv_dim, rope_dim, 0.5)
            kv_r, pe_r = _dequant_mla_entry(mla_ref_cg[b_idx, t_off], KVCacheFormat.FP8_E4M3, kv_dim, rope_dim, 0.5)
            assert _rel_l2(kv_g, kv_r) < 3.5e-2 and _max_abs(kv_g, kv_r) < 3.5e-1
            assert torch.equal(pe_g, pe_r)
            ik2_g = _dequant_index_slot(idx_cache_2, s, D, KVCacheFormat.FP8_E4M3, True)
            ik2_r = _dequant_index_slot(idx_cache_2_ref, s, D, KVCacheFormat.FP8_E4M3, True)
            assert _rel_l2(ik2_g, ik2_r) < 3.5e-2 and _max_abs(ik2_g, ik2_r) < 3.5e-1

        rk, rs = dsa_indexer_k_gather_ref(idx_cache, bt, cu, t2s, kv_format=KVCacheFormat.MXFP4)
        assert torch.equal(gather_k, rk) and torch.equal(gather_s, rs)

        rq, rqs, rw = dsa_indexer_q_quant_fold_ref(
            idx_q, idx_w, 0.015625, quant_format=KVCacheFormat.MXFP4, padded_num_heads=P
        )
        assert torch.equal(q_out, rq) and torch.equal(qs_out, rqs) and _max_abs(w_out, rw) < 1e-6


# ---------------------------------------------------------------------------
# 6. Fail-Fast Contract & Zero-Cutlass Runtime Check
# ---------------------------------------------------------------------------


def test_fail_fast_and_zero_cutlass_import() -> None:
    assert "cutlass" not in sys.modules, "cutlass must not be imported at runtime!"
    dev = torch.device("cuda")

    q_c = torch.randn((4, 1536), dtype=torch.bfloat16, device=dev)
    kv_c = torch.randn((4, 512), dtype=torch.bfloat16, device=dev)
    k_pe = torch.randn((4, 64), dtype=torch.bfloat16, device=dev)
    idx_k = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    q_w = torch.ones((1536,), dtype=torch.bfloat16, device=dev)
    kv_w = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    k_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    k_b = torch.zeros((128,), dtype=torch.bfloat16, device=dev)

    _assert_raises(
        ValueError,
        lambda: dsa_fused_prologue(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-6,
            mla_kv_format=KVCacheFormat.MXFP4,  # invalid MLA format
        ),
        "invalid mla_kv_format",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_prologue(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-6,
            mla_kv_format=KVCacheFormat.FP8_DS_MLA,
            mla_k_scale=torch.ones((1,), dtype=torch.float32, device=dev),
        ),
        "mla_k_scale with FP8_DS_MLA",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_prologue(
            q_c, torch.randn((4, 64), dtype=torch.bfloat16, device=dev), k_pe, idx_k,
            q_w, torch.ones((64,), dtype=torch.bfloat16, device=dev), k_w, k_b, 1e-6,
            mla_kv_format=KVCacheFormat.FP8_DS_MLA,  # kv_dim=64 not % 128
        ),
        "FP8_DS_MLA kv_dim % 128",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_k_quant_insert(
            torch.randn((4, 90), dtype=torch.bfloat16, device=dev),
            torch.ones((90,), dtype=torch.bfloat16, device=dev),
            torch.zeros((90,), dtype=torch.bfloat16, device=dev),
            1e-6,
            torch.empty((2, 64, 68), dtype=torch.uint8, device=dev),
            torch.arange(4, dtype=torch.int32, device=dev),
            kv_format=KVCacheFormat.MXFP4,  # 90 not % 32
        ),
        "MXFP4 head_dim % 32",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_q_quant_fold(
            torch.randn((2, 16, 128), dtype=torch.bfloat16, device=dev),
            torch.randn((2, 16), dtype=torch.bfloat16, device=dev),
            quant_format=KVCacheFormat.FP8_E4M3,
            out_q_scale=torch.empty((2, 16), dtype=torch.int32, device=dev),
        ),
        "out_q_scale with FP8",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_q_quant_fold(
            torch.randn((2, 16, 128), dtype=torch.bfloat16, device=dev),
            torch.randn((2, 16), dtype=torch.bfloat16, device=dev),
            padded_num_heads=8,  # < num_heads
        ),
        "padded_num_heads < num_heads",
    )

    _assert_raises(
        ValueError,
        lambda: dsa_fused_prologue(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-6,
            out_kv=torch.empty((4, 512), dtype=torch.bfloat16, device=dev),
            write_kv_out=False,
        ),
        "out_kv with write_kv_out=False",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_fused_prologue(
            q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-6,
            write_kv_out=1,  # type: ignore[arg-type]
        ),
        "non-bool write_kv_out",
    )

    # Verify write_kv_out=False produces bit-exact out_q and caches without allocating out_kv
    for kv_dim, is_fast in ((512, True), (256, False)):
        t_n = 12
        qc = torch.randn((t_n, 1536), dtype=torch.bfloat16, device=dev)
        kvc = torch.randn((t_n, kv_dim), dtype=torch.bfloat16, device=dev)
        kpe = torch.randn((t_n, 64), dtype=torch.bfloat16, device=dev)
        ik = torch.randn((t_n, 128), dtype=torch.bfloat16, device=dev)
        qw = torch.randn((1536,), dtype=torch.bfloat16, device=dev)
        kvw = torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)
        kw = torch.randn((128,), dtype=torch.bfloat16, device=dev)
        kb = torch.randn((128,), dtype=torch.bfloat16, device=dev)
        slots = torch.tensor([-1, 0, 5, 65, -1, 70, 2, 127, -1, 3, 19, 64], dtype=torch.int32, device=dev)
        for mla_fmt, mla_eb in (
            (KVCacheFormat.FP8_E4M3, kv_dim + 64),
            (KVCacheFormat.FP8_DS_MLA, kv_dim + (kv_dim // 128) * 4 + 128),
            (KVCacheFormat.BF16, (kv_dim + 64) * 2),
        ):
            _, mc_ref = _make_strided_cache(4, 64, mla_eb, 64 * mla_eb, 0x5A, dev)
            _, mc_nw = _make_strided_cache(4, 64, mla_eb, 64 * mla_eb, 0x5A, dev)
            _, ic_ref = _make_strided_cache(4, 64, 68, 64 * 68, 0x3C, dev)
            _, ic_nw = _make_strided_cache(4, 64, 68, 64 * 68, 0x3C, dev)
            oq_ref, okv_ref = dsa_fused_prologue(
                qc, kvc, kpe, ik, qw, kvw, kw, kb, 1e-6, None, mc_ref, slots, ic_ref, slots,
                mla_kv_format=mla_fmt, index_kv_format=KVCacheFormat.MXFP4, write_kv_out=True,
            )
            oq_nw, okv_nw = dsa_fused_prologue(
                qc, kvc, kpe, ik, qw, kvw, kw, kb, 1e-6, None, mc_nw, slots, ic_nw, slots,
                mla_kv_format=mla_fmt, index_kv_format=KVCacheFormat.MXFP4, write_kv_out=False,
            )
            assert okv_ref is not None and okv_nw is None
            assert torch.equal(oq_ref, oq_nw), f"out_q mismatch (fast={is_fast}, fmt={mla_fmt})"
            assert torch.equal(mc_ref, mc_nw), f"mla_cache mismatch (fast={is_fast}, fmt={mla_fmt})"
            assert torch.equal(ic_ref, ic_nw), f"idx_cache mismatch (fast={is_fast}, fmt={mla_fmt})"

        # T=0 and no-cache write_kv_out=False
        oq_no_cache, okv_no_cache = dsa_fused_prologue(
            qc, kvc, kpe, ik, qw, kvw, kw, kb, 1e-6, write_kv_out=False
        )
        oq_no_cache_ref, _ = dsa_fused_prologue(
            qc, kvc, kpe, ik, qw, kvw, kw, kb, 1e-6, write_kv_out=True
        )
        assert okv_no_cache is None and torch.equal(oq_no_cache, oq_no_cache_ref)
        oq_z, okv_z = dsa_fused_prologue(
            qc[:0], kvc[:0], kpe[:0], ik[:0], qw, kvw, kw, kb, 1e-6, write_kv_out=False
        )
        assert oq_z.shape == (0, 1536) and okv_z is None

    # Verify clear_loader_cache() + clear_workspaces() cleanly reloads all 4 AOT symbols.
    clear_loader_cache()
    clear_workspaces()
    oq, okv = dsa_fused_prologue(q_c, kv_c, k_pe, idx_k, q_w, kv_w, k_w, k_b, 1e-6)
    assert oq.shape == (4, 1536) and okv.shape == (4, 512)
    _, c_tmp = _make_strided_cache(2, 64, 68, 4352, 0, dev)
    dsa_indexer_k_quant_insert(idx_k, k_w, k_b, 1e-6, c_tmp, torch.arange(4, dtype=torch.int32, device=dev))
    gk, gs = dsa_indexer_k_gather(
        c_tmp,
        torch.tensor([[0]], dtype=torch.int32, device=dev),
        torch.tensor([0, 4], dtype=torch.int32, device=dev),
        torch.zeros((4,), dtype=torch.int32, device=dev),
    )
    assert gk.shape == (4, 64) and gs.shape == (4,)
    gq, gqs, gw = dsa_indexer_q_quant_fold(
        torch.randn((2, 32, 128), dtype=torch.bfloat16, device=dev),
        torch.randn((2, 32), dtype=torch.bfloat16, device=dev),
    )
    assert gq.shape == (2, 32, 64) and gqs.shape == (2, 32) and gw.shape == (2, 32)


if __name__ == "__main__":
    test_dsa_fused_prologue_all_6_formats()
    test_dsa_fused_prologue_dynamic_shapes_and_t0()
    test_dsa_indexer_k_quant_insert()
    test_dsa_indexer_k_gather()
    test_dsa_indexer_q_quant_fold()
    test_cuda_graph_capture_replay_all_4_ops()
    test_fail_fast_and_zero_cutlass_import()
    print("ALL DSA Prologue & Indexer KV/Q tests PASSED!")
