"""GPU E2E verification suite for Phase 2 MLA helper AOT operators (P2-09 & P2-10).

Covers all 4 operators:
1. `mla_kv_cache_insert` (BF16, FP8_E4M3, FP8_DS_MLA; single-layer & grouped multi-layer;
   int32/int64 slot_mapping; -1 skip & 0 sink; row-strided inputs; custom block_stride_bytes)
2. `mla_kv_gather_upconvert` (BF16, FP8_E4M3, FP8_DS_MLA; variable-length multi-req batches;
   custom block_stride_bytes; padded N_out; dynamic kv_dim & rope_dim)
3. `mla_q_concat_quant` (BF16 & static FP8; contiguous & `(H, T, D).transpose(0, 1)` strided
   bmm views; dynamic T, H, kv_dim, rope_dim)
4. `mla_value_gate` (`w_uv_transposed=False/True`; K-contiguous absorbed view & V-contiguous;
   `gate=None`, 2D `[T, H*V]` & 3D `[T, H, V]`; unified Tensor Core MMA + Split-K across T=1..512; H=12, 96)

Plus:
- T=0 empty batches & Fail-Fast contract checks
- Full CUDA Graph capture + mutated replay across all 4 operators
- Strict zero-`cutlass` runtime import check
"""

from __future__ import annotations

import sys

import torch

from laoyao_ops import (
    KVCacheFormat,
    mla_kv_cache_insert,
    mla_kv_gather_upconvert,
    mla_q_concat_quant,
    mla_value_gate,
)
from laoyao_ops.kernels.ref import (
    mla_kv_cache_insert_ref,
    mla_kv_gather_upconvert_ref,
    mla_q_concat_quant_ref,
    mla_value_gate_ref,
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


def _entry_bytes(fmt: KVCacheFormat, kv_dim: int, rope_dim: int) -> int:
    if fmt == KVCacheFormat.BF16:
        return (kv_dim + rope_dim) * 2
    if fmt == KVCacheFormat.FP8_E4M3:
        return kv_dim + rope_dim
    return kv_dim + (kv_dim // 128) * 4 + rope_dim * 2


def _make_packed_pool(
    num_blocks: int,
    block_size: int,
    entry_bytes: int,
    extra_block_bytes: int,
    dev: torch.device,
    *,
    num_layers: int = 0,
    dtype: torch.dtype = torch.uint8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a packed `[MLA | Indexer]` pool and return `(raw_pool_u8, mla_strided_view)`."""
    block_bytes = block_size * entry_bytes + extra_block_bytes
    elem_bytes = 2 if dtype == torch.bfloat16 else 1
    assert block_bytes % elem_bytes == 0 and entry_bytes % elem_bytes == 0
    if num_layers > 0:
        pool = torch.randint(0, 256, (num_layers, num_blocks, block_bytes), dtype=torch.uint8, device=dev)
        if dtype == torch.bfloat16:
            pool_typed = pool.view(torch.bfloat16)
            view = pool_typed.as_strided(
                (num_layers, num_blocks, block_size, entry_bytes // 2),
                (num_blocks * (block_bytes // 2), block_bytes // 2, entry_bytes // 2, 1),
            )
        elif dtype == torch.float8_e4m3fn:
            pool_typed = pool.view(torch.float8_e4m3fn)
            view = pool_typed.as_strided(
                (num_layers, num_blocks, block_size, entry_bytes),
                (num_blocks * block_bytes, block_bytes, entry_bytes, 1),
            )
        else:
            view = pool.as_strided(
                (num_layers, num_blocks, block_size, entry_bytes),
                (num_blocks * block_bytes, block_bytes, entry_bytes, 1),
            )
    else:
        pool = torch.randint(0, 256, (num_blocks, block_bytes), dtype=torch.uint8, device=dev)
        if dtype == torch.bfloat16:
            pool_typed = pool.view(torch.bfloat16)
            view = pool_typed.as_strided(
                (num_blocks, block_size, entry_bytes // 2),
                (block_bytes // 2, entry_bytes // 2, 1),
            )
        elif dtype == torch.float8_e4m3fn:
            pool_typed = pool.view(torch.float8_e4m3fn)
            view = pool_typed.as_strided(
                (num_blocks, block_size, entry_bytes),
                (block_bytes, entry_bytes, 1),
            )
        else:
            view = pool.as_strided(
                (num_blocks, block_size, entry_bytes),
                (block_bytes, entry_bytes, 1),
            )
    return pool, view


# ---------------------------------------------------------------------------
# 1. mla_kv_cache_insert
# ---------------------------------------------------------------------------


def test_mla_kv_cache_insert() -> None:
    torch.manual_seed(2091)
    dev = torch.device("cuda")

    # Single-layer across all 3 formats, custom block_stride_bytes, row-strided kv_c/k_pe,
    # int32 & int64 slot_mapping, -1 skips, slot 0 padding sink, dynamic dims.
    cases = [
        (KVCacheFormat.BF16, 512, 64, 16, 33, torch.bfloat16, torch.int32, False, 2048),
        (KVCacheFormat.BF16, 256, 32, 8, 17, torch.uint8, torch.int64, False, 1024),
        (KVCacheFormat.FP8_E4M3, 512, 64, 16, 33, torch.float8_e4m3fn, torch.int32, True, 2112),
        (KVCacheFormat.FP8_E4M3, 512, 64, 64, 128, torch.uint8, torch.int64, False, 0),
        (KVCacheFormat.FP8_DS_MLA, 512, 64, 16, 33, torch.uint8, torch.int32, False, 2112),
        (KVCacheFormat.FP8_DS_MLA, 128, 64, 16, 19, torch.uint8, torch.int64, False, 512),
        (KVCacheFormat.FP8_DS_MLA, 512, 0, 16, 13, torch.uint8, torch.int32, False, 256),
    ]

    for fmt, kv_dim, rope_dim, block_size, t, cache_dtype, slot_dtype, use_scale, extra_blk in cases:
        num_blocks = 12
        eb = _entry_bytes(fmt, kv_dim, rope_dim)
        pool, cache = _make_packed_pool(num_blocks, block_size, eb, extra_blk, dev, dtype=cache_dtype)
        pool_ref = pool.clone()
        cache_ref = pool_ref.view(cache_dtype).as_strided(cache.shape, cache.stride())

        # Row-strided slice mimicking fused kv_a_proj_with_mqa output [T, kv_dim + rope_dim + 128]
        fused_in = torch.randn((t, kv_dim + rope_dim + 128), dtype=torch.bfloat16, device=dev) * 2.5
        kv_c = fused_in[:, :kv_dim]
        k_pe = fused_in[:, kv_dim : kv_dim + rope_dim]

        # Mix slot 0 (padding sink), -1 (skip), and unique scattered slots
        slots_list = [0 if i == 0 else (-1 if i % 5 == 0 else (i * 7) % (num_blocks * block_size - 1) + 1) for i in range(t)]
        # Deduplicate positive slots to avoid nondeterministic write order
        seen: set[int] = set()
        for i, s in enumerate(slots_list):
            if s >= 0:
                while s in seen:
                    s = (s + 1) % (num_blocks * block_size)
                seen.add(s)
                slots_list[i] = s
        slot_mapping = torch.tensor(slots_list, dtype=slot_dtype, device=dev)
        k_scale = torch.tensor([0.37], dtype=torch.float32, device=dev) if use_scale else None

        mla_kv_cache_insert(kv_c, k_pe, cache, slot_mapping, kv_format=fmt, k_scale=k_scale)
        mla_kv_cache_insert_ref(kv_c, k_pe, cache_ref, slot_mapping, kv_format=fmt, k_scale=k_scale)

        assert torch.equal(pool, pool_ref), (
            f"mla_kv_cache_insert mismatch for fmt={fmt.value}, kv_dim={kv_dim}, "
            f"rope_dim={rope_dim}, slot={slot_dtype}, extra_blk={extra_blk}"
        )

    # Grouped multi-layer insert (DSpark-5: L=5) across all 3 formats, 2D/broadcast/1D slots & [L] k_scale
    for fmt, cache_dtype in (
        (KVCacheFormat.BF16, torch.bfloat16),
        (KVCacheFormat.FP8_E4M3, torch.float8_e4m3fn),
        (KVCacheFormat.FP8_DS_MLA, torch.uint8),
    ):
        num_layers, t, kv_dim, rope_dim, num_blocks, block_size = 5, 29, 512, 64, 8, 16
        eb = _entry_bytes(fmt, kv_dim, rope_dim)
        pool, cache = _make_packed_pool(
            num_blocks, block_size, eb, 1024, dev, num_layers=num_layers, dtype=cache_dtype
        )
        pool_ref = pool.clone()
        cache_ref = pool_ref.view(cache_dtype).as_strided(cache.shape, cache.stride())

        kv_c = torch.randn((num_layers, t, kv_dim), dtype=torch.bfloat16, device=dev) * 3.0
        k_pe = torch.randn((num_layers, t, rope_dim), dtype=torch.bfloat16, device=dev) * 2.0

        # Test 2D distinct per-layer slot_mapping
        slot_2d = torch.stack(
            [
                torch.tensor(
                    [-1 if (j % 7 == l) else (j * 3 + l) % (num_blocks * block_size) for j in range(t)],
                    dtype=torch.int64,
                    device=dev,
                )
                for l in range(num_layers)
            ],
            dim=0,
        )
        # Ensure unique positive slots per layer
        for l in range(num_layers):
            used: set[int] = set()
            row_l = slot_2d[l].cpu().tolist()
            for j, s in enumerate(row_l):
                if s >= 0:
                    while s in used:
                        s = (s + 1) % (num_blocks * block_size)
                    used.add(s)
                    row_l[j] = s
            slot_2d[l].copy_(torch.tensor(row_l, dtype=torch.int64, device=dev))

        k_scale = (
            torch.tensor([0.25, 0.5, 0.75, 1.0, 1.5], dtype=torch.float32, device=dev)
            if fmt == KVCacheFormat.FP8_E4M3
            else None
        )
        mla_kv_cache_insert(kv_c, k_pe, cache, slot_2d, kv_format=fmt, k_scale=k_scale)
        mla_kv_cache_insert_ref(kv_c, k_pe, cache_ref, slot_2d, kv_format=fmt, k_scale=k_scale)
        assert torch.equal(pool, pool_ref), f"grouped 2D insert mismatch for {fmt.value}"

        # Also test broadcast expanded slot_mapping (stride(0)==0) and 1D slot_mapping
        slot_1d = slot_2d[0].to(torch.int32).contiguous()
        slot_bcast = slot_1d.unsqueeze(0).expand(num_layers, -1)
        mla_kv_cache_insert(kv_c, k_pe, cache, slot_bcast, kv_format=fmt, k_scale=k_scale)
        mla_kv_cache_insert_ref(kv_c, k_pe, cache_ref, slot_bcast, kv_format=fmt, k_scale=k_scale)
        assert torch.equal(pool, pool_ref), f"grouped broadcast insert mismatch for {fmt.value}"

        mla_kv_cache_insert(kv_c, k_pe, cache, slot_1d, kv_format=fmt, k_scale=k_scale)
        mla_kv_cache_insert_ref(kv_c, k_pe, cache_ref, slot_1d, kv_format=fmt, k_scale=k_scale)
        assert torch.equal(pool, pool_ref), f"grouped 1D insert mismatch for {fmt.value}"

    # T == 0 empty batch
    cache0 = torch.zeros((2, 16, 656), dtype=torch.uint8, device=dev)
    mla_kv_cache_insert(
        torch.empty((0, 512), dtype=torch.bfloat16, device=dev),
        torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
        cache0,
        torch.empty((0,), dtype=torch.int32, device=dev),
        kv_format=KVCacheFormat.FP8_DS_MLA,
    )

    # Fail-fast contracts
    _assert_raises(
        ValueError,
        lambda: mla_kv_cache_insert(
            torch.empty((1, 512), dtype=torch.bfloat16, device=dev),
            torch.empty((1, 64), dtype=torch.bfloat16, device=dev),
            cache0,
            torch.zeros((1,), dtype=torch.int32, device=dev),
            kv_format=KVCacheFormat.MXFP4,
        ),
        "unsupported MXFP4 format",
    )
    _assert_raises(
        ValueError,
        lambda: mla_kv_cache_insert(
            torch.empty((1, 512), dtype=torch.bfloat16, device=dev),
            torch.empty((1, 64), dtype=torch.bfloat16, device=dev),
            torch.zeros((2, 16, 600), dtype=torch.uint8, device=dev),
            torch.zeros((1,), dtype=torch.int32, device=dev),
            kv_format=KVCacheFormat.FP8_DS_MLA,
        ),
        "insufficient row bytes for FP8_DS_MLA",
    )


# ---------------------------------------------------------------------------
# 2. mla_kv_gather_upconvert
# ---------------------------------------------------------------------------


def test_mla_kv_gather_upconvert() -> None:
    torch.manual_seed(2092)
    dev = torch.device("cuda")

    configs = [
        (KVCacheFormat.BF16, 512, 64, 16, torch.bfloat16, False, 2048),
        (KVCacheFormat.FP8_E4M3, 512, 64, 16, torch.float8_e4m3fn, True, 2112),
        (KVCacheFormat.FP8_E4M3, 256, 64, 32, torch.uint8, False, 0),
        (KVCacheFormat.FP8_DS_MLA, 512, 64, 16, torch.uint8, False, 2112),
        (KVCacheFormat.FP8_DS_MLA, 256, 64, 16, torch.uint8, False, 512),
        (KVCacheFormat.FP8_DS_MLA, 512, 0, 16, torch.uint8, False, 256),
    ]

    for fmt, kv_dim, rope_dim, block_size, cache_dtype, use_scale, extra_blk in configs:
        seq_lens = [0, 1, 15, 16, 17, 37]
        num_reqs = len(seq_lens)
        max_blocks = max((s + block_size - 1) // block_size for s in seq_lens)
        num_blocks = 1 + sum((s + block_size - 1) // block_size for s in seq_lens) + 4

        eb = _entry_bytes(fmt, kv_dim, rope_dim)
        _, cache = _make_packed_pool(num_blocks, block_size, eb, extra_blk, dev, dtype=cache_dtype)

        # Build non-contiguous physical block assignments (starting at block 1, leaving 0 as sink)
        perm = torch.randperm(num_blocks - 1).tolist()
        cursor = 0
        bt_rows: list[list[int]] = []
        slots: list[int] = []
        cu_list = [0]
        t2s_list: list[int] = []
        for req_id, slen in enumerate(seq_lens):
            n_blks = (slen + block_size - 1) // block_size
            row = [0] * max_blocks
            for lb in range(n_blks):
                pb = perm[cursor] + 1
                cursor += 1
                row[lb] = pb
            bt_rows.append(row)
            for pos in range(slen):
                lb, off = divmod(pos, block_size)
                slots.append(row[lb] * block_size + off)
                t2s_list.append(req_id)
            cu_list.append(cu_list[-1] + slen)

        n_active = cu_list[-1]
        kv_c = torch.randn((n_active, kv_dim), dtype=torch.bfloat16, device=dev) * 2.0
        k_pe = torch.randn((n_active, rope_dim), dtype=torch.bfloat16, device=dev) * 2.0
        slot_mapping = torch.tensor(slots, dtype=torch.int32, device=dev)
        k_scale = torch.tensor([0.42], dtype=torch.float32, device=dev) if use_scale else None

        # Insert into paged cache, then gather & upconvert
        mla_kv_cache_insert(kv_c, k_pe, cache, slot_mapping, kv_format=fmt, k_scale=k_scale)

        # Add padded tail tokens (simulating static CUDA Graph N_out > total_active)
        n_pad = 5
        block_table = torch.tensor(bt_rows, dtype=torch.int32, device=dev)
        cu_seq_lens = torch.tensor(cu_list, dtype=torch.int32, device=dev)
        token_to_seq = torch.tensor(t2s_list + [-1] * n_pad, dtype=torch.int32, device=dev)

        sentinel = torch.full((n_active + n_pad, kv_dim + rope_dim), 7.5, dtype=torch.bfloat16, device=dev)
        out = sentinel.clone()
        out_ref = sentinel.clone()

        got = mla_kv_gather_upconvert(
            cache,
            block_table,
            cu_seq_lens,
            token_to_seq,
            kv_format=fmt,
            k_scale=k_scale,
            kv_dim=kv_dim,
            rope_dim=rope_dim,
            out=out,
        )
        exp = mla_kv_gather_upconvert_ref(
            cache,
            block_table,
            cu_seq_lens,
            token_to_seq,
            kv_format=fmt,
            k_scale=k_scale,
            kv_dim=kv_dim,
            rope_dim=rope_dim,
            out=out_ref,
        )
        assert got.data_ptr() == out.data_ptr()
        assert torch.equal(got, exp), (
            f"mla_kv_gather_upconvert mismatch for fmt={fmt.value}, kv_dim={kv_dim}, rope_dim={rope_dim}"
        )
        assert torch.equal(got[n_active:], sentinel[n_active:]), "padded tail rows were overwritten"

    # Empty N_out == 0
    cache0 = torch.zeros((2, 16, 656), dtype=torch.uint8, device=dev)
    empty_out = mla_kv_gather_upconvert(
        cache0,
        torch.zeros((1, 1), dtype=torch.int32, device=dev),
        torch.zeros((2,), dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev),
        kv_format=KVCacheFormat.FP8_DS_MLA,
    )
    assert empty_out.shape == (0, 576) and empty_out.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 3. mla_q_concat_quant
# ---------------------------------------------------------------------------


def test_mla_q_concat_quant() -> None:
    torch.manual_seed(2101)
    dev = torch.device("cuda")

    for t in (0, 1, 4, 6, 33, 128):
        for h in (12, 96):
            for kv_dim, rope_dim in ((512, 64), (256, 64), (128, 0)):
                # Strided q_nope from (H, T, kv_dim).transpose(0, 1) (zero-copy bmm output!)
                bmm_buf = torch.randn((h, t, kv_dim), dtype=torch.bfloat16, device=dev) * 2.0
                q_nope_t = bmm_buf.transpose(0, 1)
                # Strided q_pe sliced from [T, H, 128 + rope_dim]
                q_full = torch.randn((t, h, 128 + rope_dim), dtype=torch.bfloat16, device=dev) * 2.0
                q_pe_s = q_full[:, :, 128:]

                # BF16 path
                got_bf16 = mla_q_concat_quant(q_nope_t, q_pe_s)
                exp_bf16 = mla_q_concat_quant_ref(q_nope_t, q_pe_s)
                assert got_bf16.dtype == torch.bfloat16
                assert torch.equal(got_bf16, exp_bf16), f"q_concat BF16 mismatch T={t} H={h} D=({kv_dim},{rope_dim})"

                # Static FP8 path (both 0D and 1D scale)
                q_scale = torch.tensor(0.35 if (t % 2 == 0) else [0.35], dtype=torch.float32, device=dev)
                got_fp8 = mla_q_concat_quant(q_nope_t, q_pe_s, q_scale=q_scale)
                exp_fp8 = mla_q_concat_quant_ref(q_nope_t, q_pe_s, q_scale=q_scale)
                assert got_fp8.dtype == torch.float8_e4m3fn
                assert torch.equal(got_fp8.view(torch.uint8), exp_fp8.view(torch.uint8)), (
                    f"q_concat FP8 mismatch T={t} H={h} D=({kv_dim},{rope_dim})"
                )

    # Unaligned custom-stride stress test (verifies scalar path handles arbitrary strides)
    raw_nope = torch.randn((7, 4, 130), dtype=torch.bfloat16, device=dev)
    raw_pe = torch.randn((7, 4, 66), dtype=torch.bfloat16, device=dev)
    q_nope_u = raw_nope[:, :, 1:129]
    q_pe_u = raw_pe[:, :, 1:65]
    scale_u = torch.tensor([0.5], dtype=torch.float32, device=dev)
    assert torch.equal(mla_q_concat_quant(q_nope_u, q_pe_u), mla_q_concat_quant_ref(q_nope_u, q_pe_u))
    assert torch.equal(
        mla_q_concat_quant(q_nope_u, q_pe_u, q_scale=scale_u).view(torch.uint8),
        mla_q_concat_quant_ref(q_nope_u, q_pe_u, q_scale=scale_u).view(torch.uint8),
    )

    # Fail-fast contracts
    _assert_raises(
        ValueError,
        lambda: mla_q_concat_quant(
            torch.randn((2, 4, 510), dtype=torch.bfloat16, device=dev),
            torch.randn((2, 4, 64), dtype=torch.bfloat16, device=dev),
        ),
        "kv_dim not divisible by 8",
    )


# ---------------------------------------------------------------------------
# 4. mla_value_gate
# ---------------------------------------------------------------------------


def test_mla_value_gate() -> None:
    torch.manual_seed(2102)
    dev = torch.device("cuda")

    for t in (0, 1, 2, 3, 4, 6, 15, 16, 17, 33, 64, 128, 256):
        for h in (12, 96):
            kv_dim, v_dim = 512, 128
            latent = torch.randn((t, h, kv_dim), dtype=torch.bfloat16, device=dev) * 0.4
            gate_3d = torch.randn((t, h, v_dim), dtype=torch.bfloat16, device=dev) * 1.5
            gate_2d = gate_3d.reshape(t, h * v_dim)

            # 1) Contiguous V-contiguous w_uv [H, K, V] (w_uv_transposed=False)
            w_vcontig = torch.randn((h, kv_dim, v_dim), dtype=torch.bfloat16, device=dev) * 0.1
            # 2) Absorbed kv_b_proj K-contiguous view [H, K, V] (w_uv_transposed=False, stride=(256*512, 1, 512))
            kv_b_w = torch.randn((h * 256, kv_dim), dtype=torch.bfloat16, device=dev) * 0.1
            w_absorbed = kv_b_w.view(h, 256, kv_dim)[:, 128:, :].transpose(1, 2)
            # 3) Contiguous K-contiguous w_uv [H, V, K] (w_uv_transposed=True)
            w_trans_k = w_vcontig.transpose(1, 2).contiguous()
            # 4) Transposed V-contiguous w_uv [H, V, K] (w_uv_transposed=True)
            w_trans_v = w_vcontig.transpose(1, 2)

            variants = [
                ("vcontig_gate3d", w_vcontig, False, gate_3d),
                ("absorbed_gate2d", w_absorbed, False, gate_2d),
                ("trans_k_nogate", w_trans_k, True, None),
                ("trans_v_gate3d", w_trans_v, True, gate_3d),
            ]
            for label, w_arg, is_trans, g_arg in variants:
                got = mla_value_gate(latent, w_arg, g_arg, w_uv_transposed=is_trans)
                exp = mla_value_gate_ref(latent, w_arg, g_arg, w_uv_transposed=is_trans)
                assert got.shape == (t, h, v_dim) and got.dtype == torch.bfloat16
                if t > 0:
                    rl2 = _rel_l2(got, exp)
                    cs = _cos_sim(got, exp)
                    assert rl2 < 1e-2 and cs > 0.9999, (
                        f"mla_value_gate {label} T={t} H={h}: rel_l2={rl2:.5f}, cos={cs:.6f}, "
                        f"max_abs={_max_abs(got, exp):.5f}"
                    )

    # Dynamic non-standard & non-div-8 shapes (zero shape whitelists!)
    for t, h, kv_dim, v_dim in ((2, 4, 256, 64), (7, 6, 128, 96), (5, 3, 100, 35), (1, 3, 100, 35)):
        latent = torch.randn((t, h, kv_dim), dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn((h, kv_dim, v_dim), dtype=torch.bfloat16, device=dev) * 0.1
        g = torch.randn((t, h, v_dim), dtype=torch.bfloat16, device=dev)
        got = mla_value_gate(latent, w, g, w_uv_transposed=False)
        exp = mla_value_gate_ref(latent, w, g, w_uv_transposed=False)
        assert _rel_l2(got, exp) < 1e-2, f"dynamic shape {(t, h, kv_dim, v_dim)} rel_l2={_rel_l2(got, exp)}"

    # Strided latent_out from (H, T, K).transpose(0, 1) and strided out/gate (exercises Split-K scalar reduce too)
    latent_ht = torch.randn((12, 9, 512), dtype=torch.bfloat16, device=dev) * 0.4
    w_s = torch.randn((12, 128, 512), dtype=torch.bfloat16, device=dev) * 0.1
    g_s_big = torch.randn((9, 12, 160), dtype=torch.bfloat16, device=dev)
    g_s = g_s_big[:, :, :128]
    out_big = torch.empty((9, 12, 160), dtype=torch.bfloat16, device=dev)
    out_s = out_big[:, :, :128]
    got_s = mla_value_gate(latent_ht.transpose(0, 1), w_s, g_s, w_uv_transposed=True, out=out_s)
    exp_s = mla_value_gate_ref(latent_ht.transpose(0, 1), w_s, g_s, w_uv_transposed=True)
    assert got_s.data_ptr() == out_s.data_ptr()
    assert _rel_l2(got_s, exp_s) < 1e-2

    # Odd V with K-contiguous W_UV (exercises Split-K + non-div-4 reduce path)
    latent_odd = torch.randn((3, 8, 512), dtype=torch.bfloat16, device=dev) * 0.4
    w_odd = torch.randn((8, 77, 512), dtype=torch.bfloat16, device=dev) * 0.1
    g_odd = torch.randn((3, 8, 77), dtype=torch.bfloat16, device=dev)
    got_odd = mla_value_gate(latent_odd, w_odd, g_odd, w_uv_transposed=True)
    exp_odd = mla_value_gate_ref(latent_odd, w_odd, g_odd, w_uv_transposed=True)
    assert _rel_l2(got_odd, exp_odd) < 1e-2


# ---------------------------------------------------------------------------
# 5. CUDA Graph Capture + Mutated Replay Across All 4 Operators
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_replay() -> None:
    torch.manual_seed(2103)
    dev = torch.device("cuda")

    t, h, kv_dim, rope_dim, v_dim = 6, 12, 512, 64, 128
    num_blocks, block_size = 8, 16

    kv_c = torch.randn((t, kv_dim), dtype=torch.bfloat16, device=dev)
    k_pe = torch.randn((t, rope_dim), dtype=torch.bfloat16, device=dev)
    _, kv_cache = _make_packed_pool(num_blocks, block_size, 656, 2112, dev, dtype=torch.uint8)
    slot_mapping = torch.tensor([16, 17, 18, 32, 33, -1], dtype=torch.int32, device=dev)

    block_table = torch.tensor([[1, 2], [2, 0]], dtype=torch.int32, device=dev)
    cu_seq_lens = torch.tensor([0, 3, 5], dtype=torch.int32, device=dev)
    token_to_seq = torch.tensor([0, 0, 0, 1, 1, -1], dtype=torch.int32, device=dev)
    gathered_out = torch.zeros((t, kv_dim + rope_dim), dtype=torch.bfloat16, device=dev)

    q_nope_bmm = torch.randn((h, t, kv_dim), dtype=torch.bfloat16, device=dev)
    q_nope = q_nope_bmm.transpose(0, 1)
    q_pe = torch.randn((t, h, rope_dim), dtype=torch.bfloat16, device=dev)
    q_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)
    q_out = torch.empty((t, h, kv_dim + rope_dim), dtype=torch.float8_e4m3fn, device=dev)

    latent = torch.randn((t, h, kv_dim), dtype=torch.bfloat16, device=dev) * 0.4
    w_uv = torch.randn((h, v_dim, kv_dim), dtype=torch.bfloat16, device=dev) * 0.1
    gate = torch.randn((t, h, v_dim), dtype=torch.bfloat16, device=dev)
    val_out = torch.empty((t, h, v_dim), dtype=torch.bfloat16, device=dev)

    # Also include non-Split-K path (H=96, T=1) inside CUDA Graph capture
    latent96 = torch.randn((1, 96, kv_dim), dtype=torch.bfloat16, device=dev) * 0.4
    w_uv96 = torch.randn((96, kv_dim, v_dim), dtype=torch.bfloat16, device=dev) * 0.1
    gate96 = torch.randn((1, 96, v_dim), dtype=torch.bfloat16, device=dev)
    val_out96 = torch.empty((1, 96, v_dim), dtype=torch.bfloat16, device=dev)

    # Warmup outside capture
    mla_kv_cache_insert(kv_c, k_pe, kv_cache, slot_mapping, kv_format=KVCacheFormat.FP8_DS_MLA)
    mla_kv_gather_upconvert(
        kv_cache, block_table, cu_seq_lens, token_to_seq, kv_format=KVCacheFormat.FP8_DS_MLA, out=gathered_out
    )
    mla_q_concat_quant(q_nope, q_pe, q_scale=q_scale, out=q_out)
    mla_value_gate(latent, w_uv, gate, w_uv_transposed=True, out=val_out)
    mla_value_gate(latent96, w_uv96, gate96, w_uv_transposed=False, out=val_out96)
    torch.cuda.synchronize()

    # Capture graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mla_kv_cache_insert(kv_c, k_pe, kv_cache, slot_mapping, kv_format=KVCacheFormat.FP8_DS_MLA)
        mla_kv_gather_upconvert(
            kv_cache, block_table, cu_seq_lens, token_to_seq, kv_format=KVCacheFormat.FP8_DS_MLA, out=gathered_out
        )
        mla_q_concat_quant(q_nope, q_pe, q_scale=q_scale, out=q_out)
        mla_value_gate(latent, w_uv, gate, w_uv_transposed=True, out=val_out)
        mla_value_gate(latent96, w_uv96, gate96, w_uv_transposed=False, out=val_out96)

    # Mutate all inputs in-place and replay
    kv_c.copy_(torch.randn_like(kv_c) * 1.7)
    k_pe.copy_(torch.randn_like(k_pe) * 1.3)
    q_nope_bmm.copy_(torch.randn_like(q_nope_bmm) * 2.1)
    q_pe.copy_(torch.randn_like(q_pe) * 1.9)
    q_scale.fill_(0.29)
    latent.copy_(torch.randn_like(latent) * 0.35)
    gate.copy_(torch.randn_like(gate) * 1.2)
    latent96.copy_(torch.randn_like(latent96) * 0.35)
    gate96.copy_(torch.randn_like(gate96) * 1.2)
    gathered_out.zero_()
    cache_ref = kv_cache.clone()

    g.replay()
    torch.cuda.synchronize()

    # Verify against references using the pre-replay cache snapshot
    mla_kv_cache_insert_ref(kv_c, k_pe, cache_ref, slot_mapping, kv_format=KVCacheFormat.FP8_DS_MLA)
    assert torch.equal(kv_cache, cache_ref), "CUDA Graph replay kv_cache mismatch"

    exp_gather = torch.zeros_like(gathered_out)
    mla_kv_gather_upconvert_ref(
        cache_ref, block_table, cu_seq_lens, token_to_seq, kv_format=KVCacheFormat.FP8_DS_MLA, out=exp_gather
    )
    assert torch.equal(gathered_out, exp_gather), "CUDA Graph replay gather_upconvert mismatch"

    exp_q = mla_q_concat_quant_ref(q_nope, q_pe, q_scale=q_scale)
    assert torch.equal(q_out.view(torch.uint8), exp_q.view(torch.uint8)), "CUDA Graph replay q_concat mismatch"

    exp_val = mla_value_gate_ref(latent, w_uv, gate, w_uv_transposed=True)
    assert _rel_l2(val_out, exp_val) < 1e-2, f"CUDA Graph replay value_gate (Split-K) rel_l2={_rel_l2(val_out, exp_val)}"

    exp_val96 = mla_value_gate_ref(latent96, w_uv96, gate96, w_uv_transposed=False)
    assert _rel_l2(val_out96, exp_val96) < 1e-2, f"CUDA Graph replay value_gate (H=96) rel_l2={_rel_l2(val_out96, exp_val96)}"


def test_zero_cutlass_runtime_import() -> None:
    assert "cutlass" not in sys.modules, "cutlass must not be imported at runtime by _mla_helpers"


def main() -> None:
    test_zero_cutlass_runtime_import()
    test_mla_kv_cache_insert()
    test_mla_kv_gather_upconvert()
    test_mla_q_concat_quant()
    test_mla_value_gate()
    test_cuda_graph_capture_replay()
    print("ALL Phase 2 MLA helper tests (P2-09 & P2-10) PASSED!")


if __name__ == "__main__":
    main()
