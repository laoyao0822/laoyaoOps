"""GPU E2E verification suite for Dense MLA, FP8 DS-MLA, and Merge Attention States:
1. `sparse_mla_fwd_fp8_ds`: Sparse MLA over 656B/tok `fp8_ds_mla` paged KV caches
   (native H=96 without 128-head padding, H in {12, 48, 96}, T in {0, 1, 6, 33, 128},
   K_topk in {64, 512, 2048}, valid_counts incl. 0, custom block_stride_bytes, return_lse, CUDA Graph).
2. `dense_mla_fwd`: Dense MLA Forward for short-context & DSpark-5 `non_causal_multi_token_decode`
   (Plain FP8 576B & BF16 1152B, causal=True/False, Q in {1, 4, 6}, seq_lens incl. 0/1/63/64/129/2048,
   BF16 & FP8 Q with q_scale/k_scale, custom block_stride_bytes, return_lse, CUDA Graph).
3. `merge_attn_states`: Vectorized 128-bit LSE online-softmax combine
   (BF16 & FP32, D in {128, 512}, -inf/+inf/NaN LSE edge cases with NaN-poisoned outputs,
   in-place out=prefix_output & out_lse=prefix_lse, transposed LSE views, T=0, CUDA Graph).
4. Cross-consistency: Split-prefix + suffix `dense_mla_fwd` -> `merge_attn_states` == full `dense_mla_fwd`,
   plus zero-`cutlass` runtime import check.
"""

from __future__ import annotations

import math
import sys

import torch

from laoyao_ops import (
    KVCacheFormat,
    dense_mla_fwd,
    merge_attn_states,
    sparse_mla_fwd_fp8_ds,
)
from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.kernels.ref import (
    dense_mla_fwd_ref,
    merge_attn_states_ref,
    pack_fp8_ds_mla_kv_ref,
    sparse_mla_fwd_fp8_ds_ref,
    sparse_mla_fwd_ref,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    an, bn = af.norm().item(), bf.norm().item()
    if an == 0.0 and bn == 0.0:
        return 1.0
    return torch.nn.functional.cosine_similarity(af, bf, dim=0).item()


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return (a.float() - b.float()).abs().max().item()


def _assert_lse_close(got: torch.Tensor, exp: torch.Tensor, tol: float, label: str) -> None:
    assert got.shape == exp.shape and got.dtype == torch.float32, f"{label}: LSE shape/dtype mismatch"
    exp_inf = torch.isneginf(exp)
    got_inf = torch.isneginf(got)
    assert torch.equal(got_inf, exp_inf), (
        f"{label}: -inf LSE mask mismatch (got {got_inf.sum().item()} vs exp {exp_inf.sum().item()})"
    )
    finite_mask = ~exp_inf
    if finite_mask.any():
        assert torch.isfinite(got[finite_mask]).all(), f"{label}: non-finite LSE where finite expected"
        err = (got[finite_mask] - exp[finite_mask]).abs().max().item()
        assert err < tol, f"{label}: LSE max_abs={err} >= {tol}"


def _make_fp8_ds_cache(
    num_blocks: int,
    block_size: int,
    dev: torch.device,
    *,
    block_stride_bytes: int | None = None,
) -> torch.Tensor:
    """Create a 656B/tok `fp8_ds_mla` cache with optional padded `block_stride_bytes` (poisoned padding)."""
    row_bytes = 656
    compact_block_bytes = block_size * row_bytes
    stride_b = compact_block_bytes if block_stride_bytes is None else block_stride_bytes
    assert stride_b >= compact_block_bytes and (stride_b % 16) == 0

    kv_c = torch.randn((num_blocks, block_size, 512), dtype=torch.bfloat16, device=dev) * 0.5
    k_pe = torch.randn((num_blocks, block_size, 64), dtype=torch.bfloat16, device=dev) * 0.5
    packed = pack_fp8_ds_mla_kv_ref(kv_c, k_pe)  # [num_blocks, block_size, 656] uint8

    # Poison block 0 padding sink and inter-block padding bytes with 0xFF (FP8/FP32/BF16 NaN)
    pool = torch.full((num_blocks, stride_b), 0xFF, dtype=torch.uint8, device=dev)
    pool[:, :compact_block_bytes].copy_(packed.view(num_blocks, compact_block_bytes))
    pool[0].fill_(0xFF)
    return pool[:, :compact_block_bytes].view(num_blocks, block_size, row_bytes)


def _make_dense_kv_cache(
    num_blocks: int,
    block_size: int,
    kv_format: KVCacheFormat,
    dev: torch.device,
    *,
    k_scale: float = 1.0,
    block_stride_bytes: int | None = None,
    as_u8_for_bf16: bool = False,
) -> torch.Tensor:
    """Create a paged Plain FP8 (576B) or BF16 (1152B) KV cache with poisoned inter-block padding."""
    raw = torch.randn((num_blocks, block_size, 576), dtype=torch.bfloat16, device=dev) * 0.6
    if kv_format == KVCacheFormat.FP8_E4M3:
        row_bytes = 576
        q_kv = torch.clamp(raw.float() / k_scale, -448.0, 448.0).to(torch.float8_e4m3fn)
        data_u8 = q_kv.view(torch.uint8).reshape(num_blocks, block_size * row_bytes)
    else:
        row_bytes = 1152
        data_u8 = raw.view(torch.uint8).reshape(num_blocks, block_size * row_bytes)

    compact_block_bytes = block_size * row_bytes
    stride_b = compact_block_bytes if block_stride_bytes is None else block_stride_bytes
    assert stride_b >= compact_block_bytes and (stride_b % 16) == 0

    pool = torch.full((num_blocks, stride_b), 0xFF, dtype=torch.uint8, device=dev)
    pool[:, :compact_block_bytes].copy_(data_u8)
    pool[0].fill_(0xFF)

    slice_u8 = pool[:, :compact_block_bytes].view(num_blocks, block_size, row_bytes)
    if kv_format == KVCacheFormat.FP8_E4M3:
        return slice_u8.view(torch.float8_e4m3fn)
    if as_u8_for_bf16:
        return slice_u8
    return slice_u8.view(torch.bfloat16)


# ---------------------------------------------------------------------------
# 1. sparse_mla_fwd_fp8_ds
# ---------------------------------------------------------------------------


def test_sparse_mla_fwd_fp8_ds() -> None:
    torch.manual_seed(2110)
    dev = torch.device("cuda")
    block_size = 64
    num_blocks = 64  # block 0 is poisoned padding sink; blocks 1..63 hold 4032 valid tokens
    kv_cache = _make_fp8_ds_cache(num_blocks, block_size, dev)

    # Sweep H across all kN tiles {16, 32, 48, 64, 96}, Way-1/Way-2 Surgical Tail-Split & multi-wave persistent!
    cases = [
        (0, 96, 64, False),
        (1, 96, 2048, False),   # Single-request decode Way-2 Split-KV, native H=96 (zero 128 pad!)
        (6, 96, 2048, True),    # Spec-decode verify Q=6 Way-2 Split-KV, native H=96 + valid_counts
        (33, 48, 512, True),    # Mid-batch odd T, H=48 + valid_counts incl. 0
        (128, 12, 64, True),    # High-T, H=12 (kN=16 non-mult-of-16 predicated)
        (6, 12, 512, False),    # Small H=12 Split-KV
        (1, 48, 64, False),     # Single tile no-split (kN=48)
        (4, 32, 512, False),    # Native kN=32 Split-KV
        (4, 64, 512, True),     # Native kN=64 Split-KV + valid_counts
        (2, 140, 256, False),   # Multi-H-tile (H=140 > 128, kN=64)
        (100, 96, 512, True),   # Way-1 chunk-partitioned Split-KV (rem_tasks*2 > sm_count, 1-2 tail segs/SM)
        (192, 96, 512, True),   # Persistent full-wave unsplit + Way-2 Surgical Tail-Split + valid_counts
        (296, 96, 512, False),  # Pure persistent multi-wave unsplit (rem_tasks == 0 on SM=148)
    ]
    for t_total, h, k_topk, use_vc in cases:
        q = torch.randn((t_total, h, 576), dtype=torch.bfloat16, device=dev) * 0.4
        # Valid physical token indices strictly in blocks 1..63 ([64 .. 4031])
        physical_topk = torch.randint(block_size, num_blocks * block_size, (t_total, k_topk), dtype=torch.int32, device=dev)
        if t_total >= 1 and k_topk >= 8:
            # Sprinkle scattered -1 masks
            physical_topk[:, ::11] = -1
        if t_total >= 3:
            # Make token 1 have all -1 indices (zero valid keys without valid_counts!)
            physical_topk[1, :] = -1

        vc = None
        if use_vc:
            vc = torch.randint(0, k_topk + 1, (t_total,), dtype=torch.int32, device=dev)
            if t_total >= 1:
                vc[0] = 0          # Explicit valid_counts == 0
            if t_total >= 2:
                vc[1] = 1          # Single valid key edge case
            if t_total >= 4:
                vc[2] = min(33, k_topk)  # Cross-tile boundary (32 + 1)

        out, lse = sparse_mla_fwd_fp8_ds(
            q, kv_cache, physical_topk, valid_counts=vc, sm_scale=192.0**-0.5, return_lse=True
        )
        ref_out, ref_lse = sparse_mla_fwd_fp8_ds_ref(
            q, kv_cache, physical_topk, valid_counts=vc, sm_scale=192.0**-0.5, return_lse=True
        )
        if t_total == 0:
            assert out.shape == (0, h, 512) and lse.shape == (0, h)
            continue

        assert _cos_sim(out, ref_out) > 0.9995, f"sparse_ds T={t_total},H={h},K={k_topk}: cos={_cos_sim(out, ref_out)}"
        assert _max_abs(out, ref_out) < 2.0e-2, f"sparse_ds T={t_total},H={h},K={k_topk}: max_abs={_max_abs(out, ref_out)}"
        _assert_lse_close(lse, ref_lse, 1.5e-2, f"sparse_ds T={t_total},H={h},K={k_topk}")

        if use_vc:
            assert (out[0] == 0).all() and torch.isneginf(lse[0]).all(), "valid_counts==0 must yield (0, -inf)"
        if t_total >= 3:
            assert (out[1] == 0).all() and torch.isneginf(lse[1]).all(), "all -1 topk must yield (0, -inf)"

    # Custom block_stride_bytes: (A) 64 KiB aligned (non-multiple of 656), (B) interleaved 80-row blocks
    kv_64k = _make_fp8_ds_cache(32, block_size, dev, block_stride_bytes=65536)
    q_s = torch.randn((6, 96, 576), dtype=torch.bfloat16, device=dev) * 0.4
    topk_s = torch.randint(block_size, 32 * block_size, (6, 512), dtype=torch.int32, device=dev)
    o_64k, l_64k = sparse_mla_fwd_fp8_ds(q_s, kv_64k, topk_s, return_lse=True)
    ro_64k, rl_64k = sparse_mla_fwd_fp8_ds_ref(q_s, kv_64k, topk_s, return_lse=True)
    assert _cos_sim(o_64k, ro_64k) > 0.9995 and _max_abs(o_64k, ro_64k) < 2.0e-2
    _assert_lse_close(l_64k, rl_64k, 1.5e-2, "sparse_ds 64KiB stride")

    kv_inter = _make_fp8_ds_cache(24, block_size, dev, block_stride_bytes=80 * 656)
    blks = torch.randint(1, 24, (4, 256), dtype=torch.int32, device=dev)
    offs = torch.randint(0, block_size, (4, 256), dtype=torch.int32, device=dev)
    topk_inter = blks * 80 + offs
    o_i, l_i = sparse_mla_fwd_fp8_ds(q_s[:4], kv_inter, topk_inter, block_stride_rows=80, return_lse=True)
    ro_i, rl_i = sparse_mla_fwd_fp8_ds_ref(q_s[:4], kv_inter, topk_inter, block_stride_rows=80, return_lse=True)
    assert _cos_sim(o_i, ro_i) > 0.9995 and _max_abs(o_i, ro_i) < 2.0e-2
    _assert_lse_close(l_i, rl_i, 1.5e-2, "sparse_ds block_stride_rows=80")

    # CUDA Graph capture + mutated replay (with clear_workspaces() UAF safety check)
    g_q = torch.randn((6, 96, 576), dtype=torch.bfloat16, device=dev) * 0.4
    g_topk = torch.randint(block_size, 32 * block_size, (6, 2048), dtype=torch.int32, device=dev)
    g_vc = torch.tensor([0, 64, 129, 512, 1024, 2048], dtype=torch.int32, device=dev)
    g_out = torch.empty((6, 96, 512), dtype=torch.bfloat16, device=dev)
    g_lse = torch.empty((6, 96), dtype=torch.float32, device=dev)
    # Warmup
    sparse_mla_fwd_fp8_ds(g_q, kv_64k, g_topk, valid_counts=g_vc, return_lse=True, out=g_out, out_lse=g_lse)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sparse_mla_fwd_fp8_ds(g_q, kv_64k, g_topk, valid_counts=g_vc, return_lse=True, out=g_out, out_lse=g_lse)
    clear_workspaces()  # Graph must use its private pool, never dangling stream workspace!

    # Mutate inputs in-place and replay
    g_q.copy_(torch.randn_like(g_q) * 0.4)
    g_topk.copy_(torch.randint(block_size, 32 * block_size, (6, 2048), dtype=torch.int32, device=dev))
    g_vc.copy_(torch.tensor([2048, 0, 1, 63, 777, 1500], dtype=torch.int32, device=dev))
    graph.replay()
    torch.cuda.synchronize()

    exp_go, exp_gl = sparse_mla_fwd_fp8_ds_ref(g_q, kv_64k, g_topk, valid_counts=g_vc, return_lse=True)
    assert _cos_sim(g_out, exp_go) > 0.9995 and _max_abs(g_out, exp_go) < 2.0e-2
    _assert_lse_close(g_lse, exp_gl, 1.5e-2, "sparse_ds cudagraph replay")

    # Delayed-rescale trigger: late KV chunk has >10x larger logits than early chunks
    kv_c_jmp = torch.randn((8, block_size, 512), dtype=torch.bfloat16, device=dev) * 0.2
    k_pe_jmp = torch.randn((8, block_size, 64), dtype=torch.bfloat16, device=dev) * 0.2
    kv_c_jmp[6] = 2.0
    k_pe_jmp[6] = 2.0
    packed_jmp = pack_fp8_ds_mla_kv_ref(kv_c_jmp, k_pe_jmp)
    q_jmp = torch.ones((2, 96, 576), dtype=torch.bfloat16, device=dev) * 0.6
    topk_jmp = (
        torch.arange(block_size, 7 * block_size, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(2, -1)
        .contiguous()
    )
    o_jmp, l_jmp = sparse_mla_fwd_fp8_ds(q_jmp, packed_jmp, topk_jmp, sm_scale=0.25, return_lse=True)
    ro_jmp, rl_jmp = sparse_mla_fwd_fp8_ds_ref(q_jmp, packed_jmp, topk_jmp, sm_scale=0.25, return_lse=True)
    assert _cos_sim(o_jmp, ro_jmp) > 0.9995 and _max_abs(o_jmp, ro_jmp) < 2.0e-2
    _assert_lse_close(l_jmp, rl_jmp, 1.5e-2, "sparse_ds delayed-rescale jump")

    # Fail-fast contracts
    _assert_raises(
        ValueError,
        lambda: sparse_mla_fwd_fp8_ds(g_q, kv_64k, g_topk, return_lse=False, out_lse=g_lse),
        "out_lse with return_lse=False",
    )
    _assert_raises(
        ValueError,
        lambda: sparse_mla_fwd_fp8_ds(g_q, kv_64k, g_topk, block_stride_bytes=65540),
        "unaligned block_stride_bytes",
    )
    print("[PASS] test_sparse_mla_fwd_fp8_ds")


# ---------------------------------------------------------------------------
# 2. dense_mla_fwd
# ---------------------------------------------------------------------------


def test_dense_mla_fwd() -> None:
    torch.manual_seed(2111)
    dev = torch.device("cuda")
    block_size = 64
    seq_lens_mix = [0, 1, 3, 63, 64, 129, 2048]
    max_blocks = (max(seq_lens_mix) + block_size - 1) // block_size  # 32 blocks
    num_blocks = 1 + len(seq_lens_mix) * max_blocks

    # Build distinct block_table (blocks >= 1, block 0 poisoned!)
    b_mix = len(seq_lens_mix)
    bt_mix = torch.zeros((b_mix, max_blocks), dtype=torch.int32, device=dev)
    next_blk = 1
    for b, sl in enumerate(seq_lens_mix):
        nb = (sl + block_size - 1) // block_size
        for lb in range(nb):
            bt_mix[b, lb] = next_blk
            next_blk += 1
    sl_t = torch.tensor(seq_lens_mix, dtype=torch.int32, device=dev)

    # Sweep Plain FP8 & BF16, causal=True & causal=False (DSpark-5), Q in {1, 4, 6}, 3D & 4D, BF16 & FP8 Q
    configs = [
        (KVCacheFormat.FP8_E4M3, torch.bfloat16, True, 1, 96, True, None, False),
        (KVCacheFormat.FP8_E4M3, torch.float8_e4m3fn, False, 6, 96, True, None, False),   # DSpark-5 non-causal FP8 Q/KV, H=96
        (KVCacheFormat.FP8_E4M3, torch.float8_e4m3fn, True, 4, 16, False, 65536, False),   # 3D Q, custom 64KiB stride
        (KVCacheFormat.BF16, torch.bfloat16, True, 6, 96, True, None, False),              # Causal verify BF16, H=96
        (KVCacheFormat.BF16, torch.bfloat16, False, 4, 48, False, 81920, True),            # Non-causal uint8 BF16 view + custom stride
        (KVCacheFormat.BF16, torch.bfloat16, True, 4, 12, True, None, False),              # H=12, Q=4 -> packed M=48!
    ]
    for fmt, q_dtype, causal, q_len, h, use_4d, custom_bsb, as_u8 in configs:
        k_sc_val = 0.35 if fmt == KVCacheFormat.FP8_E4M3 else 1.0
        q_sc_val = 0.25 if q_dtype == torch.float8_e4m3fn else 1.0
        kv_cache = _make_dense_kv_cache(
            num_blocks,
            block_size,
            fmt,
            dev,
            k_scale=k_sc_val,
            block_stride_bytes=custom_bsb,
            as_u8_for_bf16=as_u8,
        )
        q_raw = torch.randn((b_mix, q_len, h, 576), dtype=torch.bfloat16, device=dev) * 0.4
        if q_dtype == torch.float8_e4m3fn:
            q_in = torch.clamp(q_raw.float() / q_sc_val, -448.0, 448.0).to(torch.float8_e4m3fn)
            q_scale = torch.tensor([q_sc_val], dtype=torch.float32, device=dev)
        else:
            q_in = q_raw
            q_scale = None
        k_scale = torch.tensor(k_sc_val, dtype=torch.float32, device=dev) if fmt == KVCacheFormat.FP8_E4M3 else None
        if not use_4d:
            q_in = q_in.reshape(b_mix * q_len, h, 576)

        out, lse = dense_mla_fwd(
            q_in,
            kv_cache,
            bt_mix,
            sl_t,
            kv_format=fmt,
            sm_scale=192.0**-0.5,
            q_scale=q_scale,
            k_scale=k_scale,
            causal=causal,
            return_lse=True,
        )
        ref_out, ref_lse = dense_mla_fwd_ref(
            q_in,
            kv_cache,
            bt_mix,
            sl_t,
            kv_format=fmt,
            sm_scale=192.0**-0.5,
            q_scale=q_scale,
            k_scale=k_scale,
            causal=causal,
            return_lse=True,
        )
        tag = f"dense_mla {fmt.value}/{q_dtype}/causal={causal}/Q={q_len}/H={h}"
        assert _cos_sim(out, ref_out) > 0.9995, f"{tag}: cos={_cos_sim(out, ref_out)}"
        assert _max_abs(out, ref_out) < 2.0e-2, f"{tag}: max_abs={_max_abs(out, ref_out)}"
        _assert_lse_close(lse, ref_lse, 1.5e-2, tag)

        # seq_lens[0] == 0 must yield exact zeros & -inf LSE
        o4 = out.view(b_mix, q_len, h, 512)
        l3 = lse.view(b_mix, q_len, h)
        assert (o4[0] == 0).all() and torch.isneginf(l3[0]).all(), f"{tag}: seq_len=0 mismatch"

    # Single-request decode Split-KV stress (B=1, Q=1, H=96, seq_len=2048) & B=0 empty batch
    kv_fp8 = _make_dense_kv_cache(40, block_size, KVCacheFormat.FP8_E4M3, dev, k_scale=0.5)
    bt1 = torch.arange(1, 33, dtype=torch.int32, device=dev).unsqueeze(0)
    sl1 = torch.tensor([2048], dtype=torch.int32, device=dev)
    q1 = torch.randn((1, 1, 96, 576), dtype=torch.bfloat16, device=dev) * 0.4
    ks1 = torch.tensor([0.5], dtype=torch.float32, device=dev)
    o1, l1 = dense_mla_fwd(q1, kv_fp8, bt1, sl1, kv_format=KVCacheFormat.FP8_E4M3, k_scale=ks1, return_lse=True)
    ro1, rl1 = dense_mla_fwd_ref(q1, kv_fp8, bt1, sl1, kv_format=KVCacheFormat.FP8_E4M3, k_scale=ks1, return_lse=True)
    assert _cos_sim(o1, ro1) > 0.9995 and _max_abs(o1, ro1) < 2.0e-2
    _assert_lse_close(l1, rl1, 1.5e-2, "dense_mla B=1 Split-KV")

    q0 = torch.empty((0, 4, 96, 576), dtype=torch.bfloat16, device=dev)
    bt0 = torch.empty((0, 4), dtype=torch.int32, device=dev)
    sl0 = torch.empty((0,), dtype=torch.int32, device=dev)
    o0, l0 = dense_mla_fwd(q0, kv_fp8, bt0, sl0, kv_format=KVCacheFormat.FP8_E4M3, return_lse=True)
    assert o0.shape == (0, 4, 96, 512) and l0.shape == (0, 4, 96)

    # CUDA Graph capture + mutated seq_lens replay (proving zero .item() / dynamic seq_lens under Split-KV!)
    g_q = torch.randn((1, 6, 96, 576), dtype=torch.bfloat16, device=dev) * 0.4
    g_sl = torch.tensor([2048], dtype=torch.int32, device=dev)
    g_out = torch.empty((1, 6, 96, 512), dtype=torch.bfloat16, device=dev)
    g_lse = torch.empty((1, 6, 96), dtype=torch.float32, device=dev)
    dense_mla_fwd(
        g_q, kv_fp8, bt1, g_sl, kv_format=KVCacheFormat.FP8_E4M3, k_scale=ks1,
        causal=False, return_lse=True, out=g_out, out_lse=g_lse,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dense_mla_fwd(
            g_q, kv_fp8, bt1, g_sl, kv_format=KVCacheFormat.FP8_E4M3, k_scale=ks1,
            causal=False, return_lse=True, out=g_out, out_lse=g_lse,
        )
    clear_workspaces()

    for new_len in (0, 1, 63, 129, 2048):
        g_q.copy_(torch.randn_like(g_q) * 0.4)
        g_sl.fill_(new_len)
        graph.replay()
        torch.cuda.synchronize()
        eo, el = dense_mla_fwd_ref(
            g_q, kv_fp8, bt1, g_sl, kv_format=KVCacheFormat.FP8_E4M3, k_scale=ks1,
            causal=False, return_lse=True,
        )
        assert _cos_sim(g_out, eo) > 0.9995 and _max_abs(g_out, eo) < 2.0e-2
        _assert_lse_close(g_lse, el, 1.5e-2, f"dense_mla cudagraph seq_len={new_len}")

    # Non-multiple-of-8 block_size (tma_rows==0 cp.async path), multi-sub-tile 3D TMA (block_size=16),
    # multi-M-tile (H=140), and delayed-rescale logit-jump trigger across all 3 dense kernels!
    for bs_extra in (12, 16):
        sl_extra = torch.tensor([0, 1, bs_extra + 5, 195], dtype=torch.int32, device=dev)
        mb_extra = (195 + bs_extra - 1) // bs_extra
        bt_extra = torch.arange(1, 1 + 4 * mb_extra, dtype=torch.int32, device=dev).view(4, mb_extra)
        for fmt_e, qdt_e in (
            (KVCacheFormat.FP8_E4M3, torch.float8_e4m3fn),
            (KVCacheFormat.FP8_E4M3, torch.bfloat16),
            (KVCacheFormat.BF16, torch.bfloat16),
        ):
            kv_e = _make_dense_kv_cache(1 + 4 * mb_extra, bs_extra, fmt_e, dev, k_scale=0.5)
            # Spike the last blocks to guarantee tile_m > m_run + 8.0f delayed-rescale triggers!
            if fmt_e == KVCacheFormat.FP8_E4M3:
                kv_e[-4:].copy_(torch.full(kv_e[-4:].shape, 8.0, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn))
            else:
                kv_e[-4:].fill_(4.0)
            q_bf = torch.ones((4, 2, 140, 576), dtype=torch.bfloat16, device=dev) * 0.5
            q_e = (
                torch.clamp(q_bf.float() / 0.25, -448.0, 448.0).to(torch.float8_e4m3fn)
                if qdt_e == torch.float8_e4m3fn
                else q_bf
            )
            qs_e = torch.tensor([0.25], dtype=torch.float32, device=dev) if qdt_e == torch.float8_e4m3fn else None
            ks_e = torch.tensor([0.5], dtype=torch.float32, device=dev) if fmt_e == KVCacheFormat.FP8_E4M3 else None
            oe, le = dense_mla_fwd(
                q_e, kv_e, bt_extra, sl_extra, kv_format=fmt_e, sm_scale=0.1,
                q_scale=qs_e, k_scale=ks_e, causal=False, return_lse=True,
            )
            roe, rle = dense_mla_fwd_ref(
                q_e, kv_e, bt_extra, sl_extra, kv_format=fmt_e, sm_scale=0.1,
                q_scale=qs_e, k_scale=ks_e, causal=False, return_lse=True,
            )
            tag_e = f"dense_mla bs={bs_extra}/{fmt_e.value}/{qdt_e}/H=140/rescale"
            assert _cos_sim(oe, roe) > 0.9995, f"{tag_e}: cos={_cos_sim(oe, roe)}"
            assert _max_abs(oe, roe) < 2.0e-2, f"{tag_e}: max_abs={_max_abs(oe, roe)}"
            _assert_lse_close(le, rle, 1.5e-2, tag_e)

    # Fail-fast contracts
    _assert_raises(
        ValueError,
        lambda: dense_mla_fwd(q1, kv_fp8, bt1, sl1, kv_format=KVCacheFormat.FP8_DS_MLA),
        "unsupported kv_format",
    )
    _assert_raises(
        ValueError,
        lambda: dense_mla_fwd(q1, kv_fp8, bt1, sl1, kv_format=KVCacheFormat.FP8_E4M3, return_lse=False, out_lse=l1),
        "out_lse with return_lse=False",
    )
    print("[PASS] test_dense_mla_fwd")


# ---------------------------------------------------------------------------
# 3. merge_attn_states
# ---------------------------------------------------------------------------


def test_merge_attn_states() -> None:
    torch.manual_seed(2112)
    dev = torch.device("cuda")

    for dtype in (torch.bfloat16, torch.float32):
        for head_dim in (128, 512):
            t_total, h = 19, 96
            p_out = torch.randn((t_total, h, head_dim), dtype=dtype, device=dev) * 0.7
            s_out = torch.randn((t_total, h, head_dim), dtype=dtype, device=dev) * 0.7
            p_lse = torch.randn((t_total, h), dtype=torch.float32, device=dev) * 3.0
            s_lse = torch.randn((t_total, h), dtype=torch.float32, device=dev) * 3.0

            # Inject comprehensive non-finite LSE edge cases + NaN-poisoned unused outputs!
            # Row 0: p_lse = -inf (p_out poisoned with NaN -> must take exact s_out, zero NaN leak!)
            p_lse[0] = float("-inf")
            p_out[0] = float("nan")
            # Row 1: s_lse = -inf (s_out poisoned with NaN -> must take exact p_out!)
            s_lse[1] = float("-inf")
            s_out[1] = float("nan")
            # Row 2: both -inf (both outputs poisoned with NaN -> must emit exact 0.0 and -inf!)
            p_lse[2] = float("-inf")
            s_lse[2] = float("-inf")
            p_out[2] = float("nan")
            s_out[2] = float("nan")
            # Row 3: p_lse = NaN, s_lse finite
            p_lse[3] = float("nan")
            p_out[3] = float("nan")
            # Row 4: s_lse = NaN, p_lse finite
            s_lse[4] = float("nan")
            s_out[4] = float("nan")
            # Row 5: both NaN / +inf mix -> must emit exact 0.0 and -inf!
            p_lse[5] = float("nan")
            s_lse[5] = float("inf")
            p_out[5] = float("nan")
            s_out[5] = float("nan")
            # Row 6: extreme finite difference (|p_lse - s_lse| = 120 -> no overflow/NaN)
            p_lse[6] = 100.0
            s_lse[6] = -20.0

            out, out_lse = merge_attn_states(p_out, p_lse, s_out, s_lse, return_lse=True)
            ref_out, ref_lse = merge_attn_states_ref(p_out, p_lse, s_out, s_lse, return_lse=True)

            tol_o = 5e-3 if dtype == torch.bfloat16 else 1e-5
            assert torch.isfinite(out).all(), f"merge {dtype}/D={head_dim}: NaN/inf leaked into output!"
            assert _max_abs(out, ref_out) < tol_o, f"merge {dtype}/D={head_dim}: max_abs={_max_abs(out, ref_out)}"
            _assert_lse_close(out_lse, ref_lse, 1e-5, f"merge {dtype}/D={head_dim}")
            assert (out[2] == 0).all() and torch.isneginf(out_lse[2]).all()
            assert (out[5] == 0).all() and torch.isneginf(out_lse[5]).all()

            # Transposed non-contiguous LSE views ([H, T].T -> [T, H]) + return_lse=False
            p_lse_t = p_lse.transpose(0, 1).contiguous().transpose(0, 1)
            s_lse_t = s_lse.transpose(0, 1).contiguous().transpose(0, 1)
            out_nolse = merge_attn_states(p_out, p_lse_t, s_out, s_lse_t, return_lse=False)
            assert torch.equal(out_nolse, out), f"merge {dtype}/D={head_dim}: transposed LSE mismatch"

            # In-place out is prefix_output AND out_lse is prefix_lse (race-free check!)
            p_out_ip = p_out.clone()
            p_lse_ip = p_lse.clone()
            o_ip, l_ip = merge_attn_states(
                p_out_ip, p_lse_ip, s_out, s_lse, out=p_out_ip, out_lse=p_lse_ip, return_lse=True
            )
            assert o_ip.data_ptr() == p_out_ip.data_ptr() and l_ip.data_ptr() == p_lse_ip.data_ptr()
            assert torch.equal(o_ip, out), f"merge {dtype}/D={head_dim}: in-place out mismatch"
            _assert_lse_close(l_ip, out_lse, 1e-6, f"merge {dtype}/D={head_dim} in-place lse")

    # T == 0 empty batch
    e_out = torch.empty((0, 96, 512), dtype=torch.bfloat16, device=dev)
    e_lse = torch.empty((0, 96), dtype=torch.float32, device=dev)
    eo, el = merge_attn_states(e_out, e_lse, e_out, e_lse, return_lse=True)
    assert eo.shape == (0, 96, 512) and el.shape == (0, 96)

    # CUDA Graph capture + mutated replay (in-place!)
    g_p = torch.randn((8, 96, 512), dtype=torch.bfloat16, device=dev)
    g_s = torch.randn((8, 96, 512), dtype=torch.bfloat16, device=dev)
    g_pl = torch.randn((8, 96), dtype=torch.float32, device=dev)
    g_sl = torch.randn((8, 96), dtype=torch.float32, device=dev)
    g_o = torch.empty_like(g_p)
    g_ol = torch.empty_like(g_pl)
    merge_attn_states(g_p, g_pl, g_s, g_sl, out=g_o, out_lse=g_ol, return_lse=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        merge_attn_states(g_p, g_pl, g_s, g_sl, out=g_o, out_lse=g_ol, return_lse=True)

    g_p.copy_(torch.randn_like(g_p))
    g_s.copy_(torch.randn_like(g_s))
    g_pl.copy_(torch.randn_like(g_pl))
    g_sl.copy_(torch.randn_like(g_sl))
    g_pl[0] = float("-inf")
    g_p[0] = float("nan")
    graph.replay()
    torch.cuda.synchronize()
    ro, rl = merge_attn_states_ref(g_p, g_pl, g_s, g_sl, return_lse=True)
    assert _max_abs(g_o, ro) < 5e-3
    _assert_lse_close(g_ol, rl, 1e-5, "merge cudagraph replay")

    # Fail-fast contracts
    _assert_raises(
        ValueError,
        lambda: merge_attn_states(g_p[:, :, :130], g_pl, g_s[:, :, :130], g_sl),
        "D not divisible by 8 for BF16",
    )
    _assert_raises(
        ValueError,
        lambda: merge_attn_states(g_p, g_pl, g_s, g_sl, return_lse=False, out_lse=g_ol),
        "out_lse with return_lse=False",
    )
    print("[PASS] test_merge_attn_states")


# ---------------------------------------------------------------------------
# 4. E2E Prefix+Suffix Dense MLA + merge_attn_states Cross-Consistency & Runtime Hygiene
# ---------------------------------------------------------------------------


def test_dense_mla_plus_merge_cross_consistency() -> None:
    torch.manual_seed(2113)
    dev = torch.device("cuda")
    block_size = 64
    num_blocks = 40
    kv_cache = _make_dense_kv_cache(num_blocks, block_size, KVCacheFormat.FP8_E4M3, dev, k_scale=0.4)
    k_scale = torch.tensor([0.4], dtype=torch.float32, device=dev)

    # Full 2048-token non-causal attention vs Prefix(1024) + Suffix(1024) merged via merge_attn_states!
    q = torch.randn((1, 6, 96, 576), dtype=torch.bfloat16, device=dev) * 0.4
    bt_full = torch.arange(1, 33, dtype=torch.int32, device=dev).unsqueeze(0)
    sl_full = torch.tensor([2048], dtype=torch.int32, device=dev)

    full_o, full_lse = dense_mla_fwd(
        q, kv_cache, bt_full, sl_full, kv_format=KVCacheFormat.FP8_E4M3, k_scale=k_scale,
        causal=False, return_lse=True,
    )

    bt_pre = bt_full[:, :16].contiguous()
    bt_suf = bt_full[:, 16:].contiguous()
    sl_half = torch.tensor([1024], dtype=torch.int32, device=dev)
    pre_o, pre_lse = dense_mla_fwd(
        q, kv_cache, bt_pre, sl_half, kv_format=KVCacheFormat.FP8_E4M3, k_scale=k_scale,
        causal=False, return_lse=True,
    )
    suf_o, suf_lse = dense_mla_fwd(
        q, kv_cache, bt_suf, sl_half, kv_format=KVCacheFormat.FP8_E4M3, k_scale=k_scale,
        causal=False, return_lse=True,
    )
    merged_o, merged_lse = merge_attn_states(
        pre_o.view(-1, 96, 512),
        pre_lse.view(-1, 96),
        suf_o.view(-1, 96, 512),
        suf_lse.view(-1, 96),
        return_lse=True,
    )
    assert _cos_sim(merged_o, full_o.view(-1, 96, 512)) > 0.9998
    assert _max_abs(merged_o, full_o.view(-1, 96, 512)) < 1.5e-2
    _assert_lse_close(merged_lse, full_lse.view(-1, 96), 1.5e-2, "dense+merge cross-consistency")

    # Verify zero cutlass runtime import
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime!"
    print("[PASS] test_dense_mla_plus_merge_cross_consistency")


def test_dense_and_ds_mla_varlen_all_neg1_and_aux_contention() -> None:
    """Extreme mixed varlen, prime/non-div shapes, all-(-1) dense chunks (Bug 1), and aux_stream contention."""
    torch.manual_seed(2114)
    dev = torch.device("cuda")
    block_size = 64
    varlen = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    b_v = len(varlen)
    max_blks = (max(varlen) + block_size - 1) // block_size
    num_blks = 1 + sum((s + block_size - 1) // block_size for s in varlen) + 4
    bt_v = torch.full((b_v, max_blks), -1, dtype=torch.int32, device=dev)
    cur = 1
    for bi, s in enumerate(varlen):
        nb = (s + block_size - 1) // block_size
        for lb in range(nb):
            bt_v[bi, lb] = cur
            cur += 1
    sl_v = torch.tensor(varlen, dtype=torch.int32, device=dev)

    # 1. Extreme mixed varlen + prime H/Q across all 3 dense_mla kernels
    for fmt, q_dt, q_len, h, causal in (
        (KVCacheFormat.FP8_E4M3, torch.float8_e4m3fn, 3, 13, True),
        (KVCacheFormat.FP8_E4M3, torch.bfloat16, 5, 37, False),
        (KVCacheFormat.BF16, torch.bfloat16, 3, 13, True),
        (KVCacheFormat.FP8_E4M3, torch.bfloat16, 1, 96, False),
    ):
        kv = _make_dense_kv_cache(num_blks, block_size, fmt, dev, k_scale=0.5)
        q_raw = torch.randn((b_v, q_len, h, 576), dtype=torch.bfloat16, device=dev) * 0.4
        if q_dt == torch.float8_e4m3fn:
            q_in = torch.clamp(q_raw.float() / 0.25, -448.0, 448.0).to(torch.float8_e4m3fn)
            q_sc = torch.tensor([0.25], dtype=torch.float32, device=dev)
        else:
            q_in = q_raw
            q_sc = None
        k_sc = torch.tensor([0.5], dtype=torch.float32, device=dev) if fmt == KVCacheFormat.FP8_E4M3 else None
        out, lse = dense_mla_fwd(
            q_in, kv, bt_v, sl_v, kv_format=fmt, sm_scale=192.0**-0.5,
            q_scale=q_sc, k_scale=k_sc, causal=causal, return_lse=True,
        )
        ref_o, ref_l = dense_mla_fwd_ref(
            q_in, kv, bt_v, sl_v, kv_format=fmt, sm_scale=192.0**-0.5,
            q_scale=q_sc, k_scale=k_sc, causal=causal, return_lse=True,
        )
        tag = f"dense_varlen {fmt.value}/{q_dt}/Q={q_len}/H={h}"
        assert _cos_sim(out, ref_o) > 0.9995 and _max_abs(out, ref_o) < 2.0e-2, tag
        _assert_lse_close(lse, ref_l, 1.5e-2, tag)

    # 2. Bug 1 regression: dense_mla_bf16q_fp8kv_kernel with all-(-1) 64-token chunks!
    kv_neg = _make_dense_kv_cache(32, block_size, KVCacheFormat.FP8_E4M3, dev, k_scale=0.5)
    ks_neg = torch.tensor([0.5], dtype=torch.float32, device=dev)
    b_neg, q_neg, h_neg = 4, 2, 96
    # Req 0: alternating valid and all-(-1) chunks; Req 1: all-(-1); Req 2: leading -1 then valid; Req 3: valid then -1
    bt_neg = torch.tensor([
        [1, -1, 2, -1, 3, -1, 4, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, 5, 6, -1, 7, -1, 8],
        [9, 10, -1, -1, -1, -1, 11, -1],
    ], dtype=torch.int32, device=dev)
    sl_neg = torch.tensor([512, 256, 512, 480], dtype=torch.int32, device=dev)
    q_neg_t = torch.randn((b_neg, q_neg, h_neg, 576), dtype=torch.bfloat16, device=dev) * 0.4
    # Build exact physical_topk equivalent for sparse_mla_fwd_ref
    max_k_neg = 512
    ptopk_neg = torch.full((b_neg * q_neg, max_k_neg), -1, dtype=torch.int32, device=dev)
    for bi in range(b_neg):
        sl_i = int(sl_neg[bi].item())
        for qi in range(q_neg):
            for pos in range(sl_i):
                blk_id = int(bt_neg[bi, pos // block_size].item())
                if blk_id >= 0:
                    ptopk_neg[bi * q_neg + qi, pos] = blk_id * block_size + (pos % block_size)
    ref_neg_o, ref_neg_l = sparse_mla_fwd_ref(
        q_neg_t.reshape(b_neg * q_neg, h_neg, 576),
        kv_neg,
        ptopk_neg,
        sm_scale=192.0**-0.5,
        k_scale=ks_neg,
        kv_format=KVCacheFormat.FP8_E4M3,
        block_size=block_size,
        return_lse=True,
    )
    for _ in range(20):
        got_neg_o, got_neg_l = dense_mla_fwd(
            q_neg_t, kv_neg, bt_neg, sl_neg, kv_format=KVCacheFormat.FP8_E4M3,
            sm_scale=192.0**-0.5, k_scale=ks_neg, causal=False, return_lse=True,
        )
    torch.cuda.synchronize(dev)
    assert _cos_sim(got_neg_o.reshape(-1, h_neg, 512), ref_neg_o) > 0.9995
    assert _max_abs(got_neg_o.reshape(-1, h_neg, 512), ref_neg_o) < 2.0e-2
    _assert_lse_close(got_neg_l.reshape(-1, h_neg), ref_neg_l, 1.5e-2, "dense_mla all-(-1) chunks")
    assert (got_neg_o[1] == 0).all() and torch.isneginf(got_neg_l[1]).all()

    # 3. Extreme mixed-length varlen & prime H for sparse_mla_fwd_fp8_ds
    kv_ds = _make_fp8_ds_cache(48, block_size, dev)
    vc_ds = torch.tensor(varlen, dtype=torch.int32, device=dev)
    for h_ds in (13, 37, 96):
        q_ds = torch.randn((b_v, h_ds, 576), dtype=torch.bfloat16, device=dev) * 0.4
        ptopk_ds = torch.randint(block_size, 48 * block_size, (b_v, 2049), dtype=torch.int32, device=dev)
        ptopk_ds[2, :128] = -1  # all-(-1) first chunk
        o_ds, l_ds = sparse_mla_fwd_fp8_ds(q_ds, kv_ds, ptopk_ds, valid_counts=vc_ds, return_lse=True)
        ro_ds, rl_ds = sparse_mla_fwd_fp8_ds_ref(q_ds, kv_ds, ptopk_ds, valid_counts=vc_ds, return_lse=True)
        assert _cos_sim(o_ds, ro_ds) > 0.9995 and _max_abs(o_ds, ro_ds) < 2.0e-2
        _assert_lse_close(l_ds, rl_ds, 1.5e-2, f"sparse_ds varlen H={h_ds}")

    # 4. High-priority aux_stream (priority=-1) concurrent SM-contention hang stress
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    main_stream = torch.cuda.current_stream(dev)
    ma = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    mb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    kv_bf_c = _make_dense_kv_cache(num_blks, block_size, KVCacheFormat.BF16, dev)
    kv_f8_c = _make_dense_kv_cache(num_blks, block_size, KVCacheFormat.FP8_E4M3, dev, k_scale=0.5)
    q_bf_c = torch.randn((b_v, 2, 96, 576), dtype=torch.bfloat16, device=dev) * 0.4
    q_f8_c = torch.clamp(q_bf_c.float() / 0.25, -448.0, 448.0).to(torch.float8_e4m3fn)
    qs_c = torch.tensor([0.25], dtype=torch.float32, device=dev)
    q_ds_c = torch.randn((b_v, 96, 576), dtype=torch.bfloat16, device=dev) * 0.4
    ptopk_c = torch.randint(block_size, 48 * block_size, (b_v, 2049), dtype=torch.int32, device=dev)
    for _ in range(15):
        with torch.cuda.stream(aux_stream):
            _ = torch.mm(ma, mb)
            _ = torch.mm(ma, mb)
        with torch.cuda.stream(main_stream):
            dense_mla_fwd(q_f8_c, kv_f8_c, bt_v, sl_v, kv_format=KVCacheFormat.FP8_E4M3, q_scale=qs_c, k_scale=ks_neg, causal=False)
            dense_mla_fwd(q_bf_c, kv_f8_c, bt_v, sl_v, kv_format=KVCacheFormat.FP8_E4M3, k_scale=ks_neg, causal=False)
            dense_mla_fwd(q_neg_t, kv_neg, bt_neg, sl_neg, kv_format=KVCacheFormat.FP8_E4M3, k_scale=ks_neg, causal=False)
            dense_mla_fwd(q_bf_c, kv_bf_c, bt_v, sl_v, kv_format=KVCacheFormat.BF16, causal=True)
            sparse_mla_fwd_fp8_ds(q_ds_c, kv_ds, ptopk_c, valid_counts=vc_ds, return_lse=True)
    torch.cuda.synchronize(dev)
    print("[PASS] test_dense_and_ds_mla_varlen_all_neg1_and_aux_contention")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for test_dense_and_ds_mla.py")
    test_sparse_mla_fwd_fp8_ds()
    test_dense_mla_fwd()
    test_merge_attn_states()
    test_dense_mla_plus_merge_cross_consistency()
    test_dense_and_ds_mla_varlen_all_neg1_and_aux_contention()
    print("ALL DENSE/DS-MLA & MERGE TESTS PASSED!")


if __name__ == "__main__":
    main()
