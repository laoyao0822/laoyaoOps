"""GPU E2E verification suite for Blackwell SM103 AOT `dsa_indexer_mqa_logits_paged`.

Covers:
1. Decode `Q=1` and Verify `Q in {2, 3, 4, 5, 6, 8, 10}` for BOTH `KVCacheFormat.MXFP4` (68B)
   and `KVCacheFormat.FP8_E4M3` (132B, `mx_scale=True` and `mx_scale=False`).
2. Custom `block_stride_bytes`: HiSparse `4608`B MXFP4 stride and packed `[MLA | Indexer]`
   pool strides (`41216`B MXFP4, `50432`B FP8) with poisoned MLA/block-0 regions.
3. Variable `context_lens` across batch (`0, 1, 63, 64, 65, 127, 128, 129, 2049, 4096`),
   `FP32` & `BF16` outputs, `FP32` & `BF16` weights, `out_tops` (8-key order-preserving max),
   `clean_logits=True/False`, `causal_verify=True/False`, `per_token_seq_lens`, and
   `skip_short_threshold` short-context bypass.
4. General path (zero shape whitelists): `block_size in {16, 32, 128}`, `H in {16, 48, 64}`,
   strided `q`/`q_scales` (4 KiB Kimi-K3 packed query view), macro-batched `B = 1100 > 1024`,
   empty batch `B = 0`, and `max_seqlen_k = 0`.
5. CUDA Graph capture & mutated replay (both FP8 and MXFP4, decode `Q=1` and verify `Q=6`).
6. Fail-fast contract validation, AOT spec verification, and zero-`cutlass` runtime check.
"""

from __future__ import annotations

import sys

import torch

from laoyao_ops import KVCacheFormat, dsa_indexer_mqa_logits_paged
from laoyao_ops.kernels.ref import dsa_indexer_mqa_logits_paged_ref
from laoyao_ops.kernels.sm100.mla_dsa.indexer.mqa_logits_paged import (
    get_dsa_mqa_logits_paged_aot_specs,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _make_mxfp4_q(
    b: int,
    q: int,
    h: int,
    dev: torch.device,
    *,
    strided_4k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic MXFP4 packed E2M1 query `[B, Q, H, 64]` uint8 and UE8M0x4 `[B, Q, H]` int32."""
    # Random E2M1 nibbles (0..15) packed 2 per byte
    q_u8 = torch.randint(0, 256, (b, q, h, 64), dtype=torch.uint8, device=dev)
    # Realistic UE8M0 exponents in [122, 130] (2^-5 .. 2^3) across the 4 groups of 32
    sc_bytes = torch.randint(122, 131, (b, q, h, 4), dtype=torch.uint8, device=dev)
    q_sc = sc_bytes.view(torch.int32).squeeze(-1).contiguous()
    if not strided_4k:
        return q_u8, q_sc

    # Mimic Kimi-K3 fp4_query_views: 4096B row pitch = [32*64B E2M1 | 32*4B scales | pad]
    assert h == 32
    rows = b * q
    raw = torch.zeros((rows, 4096), dtype=torch.uint8, device=dev)
    raw[:, : 32 * 64].copy_(q_u8.reshape(rows, 32 * 64))
    raw[:, 32 * 64 : 32 * 64 + 32 * 4].copy_(q_sc.reshape(rows, 32).view(torch.uint8))
    q_strided = torch.as_strided(raw, (rows, 32, 64), (4096, 64, 1))
    words = raw.view(torch.int32)
    qsc_strided = torch.as_strided(
        words, (rows, 32), (4096 // 4, 1), storage_offset=words.storage_offset() + (32 * 64) // 4
    )
    return q_strided, qsc_strided


def _make_fp8_q(b: int, q: int, h: int, dev: torch.device) -> torch.Tensor:
    return (torch.randn((b, q, h, 128), dtype=torch.float32, device=dev) * 0.75).to(torch.float8_e4m3fn)


def _make_kv_cache_and_table(
    context_lens: list[int],
    *,
    fmt: KVCacheFormat,
    block_size: int = 64,
    block_stride_bytes: int | None = None,
    mx_scale: bool = True,
    poison_block0: bool = True,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Allocate a block-planar paged KV cache (optionally inside a wider strided pool) + block_table.

    Block 0 is reserved as a padding sink (poisoned with 0xFF when `poison_block0=True`).
    Active pages are assigned in shuffled physical order >= 1.
    """
    is_fp4 = fmt == KVCacheFormat.MXFP4
    row_bytes = 64 if is_fp4 else 128
    entry_bytes = row_bytes + 4
    used_bytes = block_size * entry_bytes
    stride_bytes = used_bytes if block_stride_bytes is None else block_stride_bytes
    assert stride_bytes >= used_bytes

    b = len(context_lens)
    pages_per_req = [(max(0, L) + block_size - 1) // block_size for L in context_lens]
    max_num_blocks = max(pages_per_req, default=0)
    total_active_blocks = sum(pages_per_req)
    num_blocks = max(1, total_active_blocks + 2)  # +1 for block 0 sink, +1 spare

    # Allocate underlying pool so extra stride bytes (e.g. MLA section or 4608B pad) can be verified untouched.
    pool = torch.randint(0, 256, (num_blocks, stride_bytes), dtype=torch.uint8, device=dev)
    if poison_block0:
        pool[0].fill_(0xFF)  # FP8 NaN + UE8M0 255 (NaN)

    # Populate all physical blocks >= 1 with clean finite quantized keys & scales.
    n_fill = num_blocks - 1
    if n_fill > 0:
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
                exp = torch.randint(123, 130, (n_fill, block_size, 1), dtype=torch.uint8, device=dev)
                k_sc = exp.expand(n_fill, block_size, 4).contiguous().reshape(n_fill, block_size * 4)
            else:
                f_sc = (torch.rand((n_fill, block_size), dtype=torch.float32, device=dev) * 1.5 + 0.25)
                k_sc = f_sc.view(torch.uint8).reshape(n_fill, block_size * 4)
        pool[1:, :data_bytes].copy_(k_data)
        pool[1:, data_bytes : data_bytes + block_size * 4].copy_(k_sc)

    # View as [num_blocks, block_size, entry_bytes] with stride(0) == stride_bytes.
    kv_cache = torch.as_strided(
        pool,
        (num_blocks, block_size, entry_bytes),
        (stride_bytes, entry_bytes, 1),
        storage_offset=pool.storage_offset(),
    )

    # Build shuffled block_table (unused entries set to -1 or 0 to exercise padding-sink clamping).
    perm = torch.randperm(total_active_blocks, device="cpu").tolist() if total_active_blocks > 0 else []
    bt_host = torch.full((b, max_num_blocks), -1, dtype=torch.int32)
    cursor = 0
    for req_i, n_pg in enumerate(pages_per_req):
        for col in range(n_pg):
            bt_host[req_i, col] = 1 + perm[cursor]
            cursor += 1
        if n_pg < max_num_blocks:
            bt_host[req_i, n_pg] = 0  # explicit block-0 sink next to last valid page
    block_table = bt_host.to(dev)
    return kv_cache, block_table, pool


def _assert_logits_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    valid_lens: list[int],
    clean_logits: bool,
    out_dtype: torch.dtype,
    label: str,
    got_tops: torch.Tensor | None = None,
    ref_tops: torch.Tensor | None = None,
) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype == out_dtype, (
        f"{label}: shape/dtype mismatch got=({got.shape}, {got.dtype}) ref=({ref.shape}, {ref.dtype})"
    )
    rows, width = got.shape
    assert len(valid_lens) == rows
    for r, vlen in enumerate(valid_lens):
        v = max(0, min(vlen, width))
        if v > 0:
            g = got[r, :v].float()
            e = ref[r, :v].float()
            assert torch.isfinite(g).all(), f"{label} row={r}: non-finite values in valid region!"
            max_abs = (g - e).abs().max().item()
            denom = max(e.abs().max().item(), 1.0)
            rel_err = max_abs / denom
            if out_dtype == torch.float32:
                assert max_abs < 1e-3 or rel_err < 1e-4, (
                    f"{label} row={r} (fp32): max_abs={max_abs:.6g}, rel={rel_err:.6g}"
                )
            else:
                # BF16 has 7 mantissa bits (~0.78% ULP)
                assert max_abs < 2e-2 or rel_err < 1.6e-2, (
                    f"{label} row={r} (bf16): max_abs={max_abs:.6g}, rel={rel_err:.6g}"
                )
        if clean_logits and v < width:
            tail = got[r, v:]
            assert torch.isneginf(tail).all(), f"{label} row={r}: expected -inf for cols [{v}, {width})"

    if got_tops is not None and ref_tops is not None:
        assert got_tops.shape == ref_tops.shape and got_tops.dtype == torch.uint16
        tops_cols = got_tops.shape[1]
        for r, vlen in enumerate(valid_lens):
            v = max(0, min(vlen, width))
            n_valid_groups = (v + 7) // 8
            if n_valid_groups > 0:
                gt = got_tops[r, :n_valid_groups].to(torch.int32)
                rt = ref_tops[r, :n_valid_groups].to(torch.int32)
                diff = (gt - rt).abs().max().item()
                assert diff <= 1, f"{label} row={r}: out_tops ULP diff={diff} > 1"
            if clean_logits and n_valid_groups < tops_cols:
                assert (got_tops[r, n_valid_groups:] == 0).all(), (
                    f"{label} row={r}: expected 0 in masked out_tops tail"
                )


def _compute_valid_lens(
    ctx_lens: list[int], q_len: int, causal_verify: bool = True
) -> list[int]:
    out = []
    for L in ctx_lens:
        for qi in range(q_len):
            v = max(L - q_len + 1 + qi, 0) if causal_verify else max(L, 0)
            out.append(v)
    return out


def test_decode_and_verify_q_matrix() -> None:
    """Test Q in {1, 2, 3, 4, 5, 6, 8, 10} for MXFP4 and FP8 (mx_scale=True & False), FP32 & BF16."""
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    ctx_list = [0, 1, 63, 64, 65, 127, 128, 129, 2049]
    b = len(ctx_list)
    h = 32
    max_seqlen_k = 2053  # deliberately non-multiple of 8 and 128

    for fmt, mx_scale in (
        (KVCacheFormat.MXFP4, True),
        (KVCacheFormat.FP8_E4M3, True),
        (KVCacheFormat.FP8_E4M3, False),
    ):
        kv_cache, block_table, _ = _make_kv_cache_and_table(
            ctx_list, fmt=fmt, block_size=64, mx_scale=mx_scale, dev=dev
        )
        ctx_t = torch.tensor(ctx_list, dtype=torch.int32, device=dev)

        for q_len in (1, 2, 3, 4, 5, 6, 7, 8, 10):
            out_dtype = torch.bfloat16 if (q_len in (2, 5, 8)) else torch.float32
            w_dtype = torch.bfloat16 if (q_len in (3, 6)) else torch.float32
            weights = torch.randn((b, q_len, h), dtype=w_dtype, device=dev) * 0.5
            if fmt == KVCacheFormat.MXFP4:
                q_t, q_sc = _make_mxfp4_q(b, q_len, h, dev)
            else:
                q_t, q_sc = _make_fp8_q(b, q_len, h, dev), None

            # Exercise 3D flattened [B*Q, H, D] + next_n=Q on odd Q values.
            use_flat = (q_len in (1, 3, 5))
            q_in = q_t.reshape(b * q_len, h, -1) if use_flat else q_t
            w_in = weights.reshape(b * q_len, h) if use_flat else weights
            qsc_in = q_sc.reshape(b * q_len, h) if (use_flat and q_sc is not None) else q_sc

            tops_cols = (max_seqlen_k + 7) // 8
            got_tops = torch.full((b * q_len, tops_cols), 0xBEEF, dtype=torch.uint16, device=dev)
            ref_tops = torch.full_like(got_tops, 0xBEEF)

            got = dsa_indexer_mqa_logits_paged(
                q_in,
                kv_cache,
                w_in,
                ctx_t,
                block_table,
                q_scales=qsc_in,
                kv_format=fmt,
                next_n=q_len if use_flat else None,
                max_seqlen_k=max_seqlen_k,
                mx_scale=mx_scale,
                causal_verify=True,
                clean_logits=True,
                out_dtype=out_dtype,
                out_tops=got_tops,
            )
            ref = dsa_indexer_mqa_logits_paged_ref(
                q_t,
                kv_cache,
                weights,
                ctx_t,
                block_table,
                q_scales=q_sc,
                kv_format=fmt,
                max_seqlen_k=max_seqlen_k,
                mx_scale=mx_scale,
                causal_verify=True,
                clean_logits=True,
                out_dtype=out_dtype,
                out_tops=ref_tops,
            )
            _assert_logits_close(
                got,
                ref,
                valid_lens=_compute_valid_lens(ctx_list, q_len, causal_verify=True),
                clean_logits=True,
                out_dtype=out_dtype,
                label=f"{fmt.value}(mx={mx_scale}) Q={q_len} out={out_dtype}",
                got_tops=got_tops,
                ref_tops=ref_tops,
            )
    print("[PASS] test_decode_and_verify_q_matrix")


def test_custom_block_stride_and_packed_pools() -> None:
    """Test custom block_stride_bytes: HiSparse 4608B MXFP4 & packed [MLA | Indexer] pools."""
    torch.manual_seed(2027)
    dev = torch.device("cuda")
    ctx_list = [0, 64, 129, 4096]
    b, q_len, h = len(ctx_list), 6, 32
    max_seqlen_k = 4096
    ctx_t = torch.tensor(ctx_list, dtype=torch.int32, device=dev)

    cases = [
        # (name, fmt, block_stride_bytes, mx_scale, strided_q_4k)
        ("hisparse_mxfp4_4608", KVCacheFormat.MXFP4, 4608, True, True),
        ("packed_mla_mxfp4_41216", KVCacheFormat.MXFP4, 64 * 576 + 64 * 68, True, False),
        ("packed_mla_fp8_50432", KVCacheFormat.FP8_E4M3, 64 * 656 + 64 * 132, True, False),
        ("packed_mla_fp8_f32sc_45312", KVCacheFormat.FP8_E4M3, 64 * 576 + 64 * 132, False, False),
    ]

    for name, fmt, stride_b, mx_scale, strided_q_4k in cases:
        kv_cache, block_table, pool = _make_kv_cache_and_table(
            ctx_list,
            fmt=fmt,
            block_size=64,
            block_stride_bytes=stride_b,
            mx_scale=mx_scale,
            poison_block0=True,
            dev=dev,
        )
        assert kv_cache.stride(0) == stride_b
        assert pool is not None
        pool_snap = pool.clone()

        weights = torch.randn((b, q_len, h), dtype=torch.float32, device=dev) * 0.4
        if fmt == KVCacheFormat.MXFP4:
            q_t, q_sc = _make_mxfp4_q(b, q_len, h, dev, strided_4k=strided_q_4k)
        else:
            q_t, q_sc = _make_fp8_q(b, q_len, h, dev), None

        # Also test 4D DeepGEMM-style view [num_blocks, 64, 1, entry_bytes].
        kv_arg = kv_cache.unsqueeze(2) if (stride_b == 4608) else kv_cache

        got_tops = torch.empty((b * q_len, max_seqlen_k // 8), dtype=torch.uint16, device=dev)
        ref_tops = torch.empty_like(got_tops)
        got = dsa_indexer_mqa_logits_paged(
            q_t,
            kv_arg,
            weights,
            ctx_t,
            block_table,
            q_scales=q_sc,
            kv_format=fmt,
            next_n=q_len if strided_q_4k else None,
            max_seqlen_k=max_seqlen_k,
            mx_scale=mx_scale,
            out_dtype=torch.float32,
            out_tops=got_tops,
        )
        ref = dsa_indexer_mqa_logits_paged_ref(
            q_t,
            kv_arg,
            weights,
            ctx_t,
            block_table,
            q_scales=q_sc,
            kv_format=fmt,
            next_n=q_len if strided_q_4k else None,
            max_seqlen_k=max_seqlen_k,
            mx_scale=mx_scale,
            out_dtype=torch.float32,
            out_tops=ref_tops,
        )
        assert torch.equal(pool, pool_snap), f"{name}: kv_cache pool was unexpectedly mutated!"
        _assert_logits_close(
            got,
            ref,
            valid_lens=_compute_valid_lens(ctx_list, q_len, causal_verify=True),
            clean_logits=True,
            out_dtype=torch.float32,
            label=name,
            got_tops=got_tops,
            ref_tops=ref_tops,
        )
    print("[PASS] test_custom_block_stride_and_packed_pools")


def test_masking_modes_and_short_bypass() -> None:
    """Test causal_verify=False, per_token_seq_lens, clean_logits=False, and skip_short_threshold."""
    torch.manual_seed(2028)
    dev = torch.device("cuda")
    ctx_list = [10, 64, 250, 2100]
    b, q_len, h = len(ctx_list), 4, 32
    max_seqlen_k = 2176

    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        kv_cache, block_table, _ = _make_kv_cache_and_table(ctx_list, fmt=fmt, dev=dev)
        ctx_t = torch.tensor(ctx_list, dtype=torch.int32, device=dev)
        weights = torch.randn((b, q_len, h), dtype=torch.float32, device=dev) * 0.5
        if fmt == KVCacheFormat.MXFP4:
            q_t, q_sc = _make_mxfp4_q(b, q_len, h, dev)
        else:
            q_t, q_sc = _make_fp8_q(b, q_len, h, dev), None

        # 1. causal_verify=False
        got = dsa_indexer_mqa_logits_paged(
            q_t, kv_cache, weights, ctx_t, block_table,
            q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k, causal_verify=False,
        )
        ref = dsa_indexer_mqa_logits_paged_ref(
            q_t, kv_cache, weights, ctx_t, block_table,
            q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k, causal_verify=False,
        )
        _assert_logits_close(
            got, ref,
            valid_lens=_compute_valid_lens(ctx_list, q_len, causal_verify=False),
            clean_logits=True, out_dtype=torch.float32, label=f"{fmt.value} non-causal",
        )

        # 2. Explicit non-monotonic per_token_seq_lens (also via 2D context_lens)
        ptl = torch.tensor(
            [
                [0, 10, 5, 10],
                [64, 63, 1, 64],
                [129, 250, 200, 0],
                [2100, 2048, 2099, 1999],
            ],
            dtype=torch.int32,
            device=dev,
        )
        got2 = dsa_indexer_mqa_logits_paged(
            q_t, kv_cache, weights, ctx_t, block_table,
            q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k,
            per_token_seq_lens=ptl,
        )
        ref2 = dsa_indexer_mqa_logits_paged_ref(
            q_t, kv_cache, weights, ctx_t, block_table,
            q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k,
            per_token_seq_lens=ptl,
        )
        _assert_logits_close(
            got2, ref2,
            valid_lens=ptl.reshape(-1).tolist(),
            clean_logits=True, out_dtype=torch.float32, label=f"{fmt.value} per_token_seq_lens",
        )

        # 2D context_lens shorthand
        got2b = dsa_indexer_mqa_logits_paged(
            q_t, kv_cache, weights, ptl, block_table,
            q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k,
        )
        assert torch.equal(got2, got2b), f"{fmt.value}: 2D context_lens differed from per_token_seq_lens"

        # 3. clean_logits=False (valid cols match, untouched tail keeps sentinel)
        sentinel = 12345.0
        out_dirty = torch.full((b * q_len, max_seqlen_k), sentinel, dtype=torch.float32, device=dev)
        dsa_indexer_mqa_logits_paged(
            q_t, kv_cache, weights, ctx_t, block_table,
            q_scales=q_sc, kv_format=fmt, causal_verify=False, clean_logits=False, out=out_dirty,
        )
        _assert_logits_close(
            out_dirty, ref,
            valid_lens=_compute_valid_lens(ctx_list, q_len, causal_verify=False),
            clean_logits=False, out_dtype=torch.float32, label=f"{fmt.value} clean_logits=False",
        )
        # Request 0 has ctx=10 (scored_tiles=1 -> cols >= 128 untouched)
        assert (out_dirty[0:q_len, 128:] == sentinel).all(), f"{fmt.value}: clean_logits=False touched tail!"

        # 4. skip_short_threshold=512: reqs 0, 1, 2 (L <= 512) skipped completely; req 3 (L=2100) scored
        out_skip = torch.full((b * q_len, max_seqlen_k), sentinel, dtype=torch.float32, device=dev)
        tops_skip = torch.full((b * q_len, max_seqlen_k // 8), 0x5555, dtype=torch.uint16, device=dev)
        dsa_indexer_mqa_logits_paged(
            q_t, kv_cache, weights, ctx_t, block_table,
            q_scales=q_sc, kv_format=fmt, skip_short_threshold=512,
            out=out_skip, out_tops=tops_skip,
        )
        assert (out_skip[: 3 * q_len] == sentinel).all(), f"{fmt.value}: bypassed short reqs were mutated!"
        assert (tops_skip[: 3 * q_len] == 0x5555).all(), f"{fmt.value}: bypassed short reqs out_tops mutated!"
        ref_req3 = dsa_indexer_mqa_logits_paged_ref(
            q_t[3:4], kv_cache, weights[3:4], ctx_t[3:4], block_table[3:4],
            q_scales=q_sc[3:4] if q_sc is not None else None,
            kv_format=fmt, max_seqlen_k=max_seqlen_k,
        )
        _assert_logits_close(
            out_skip[3 * q_len :], ref_req3,
            valid_lens=_compute_valid_lens([ctx_list[3]], q_len, causal_verify=True),
            clean_logits=True, out_dtype=torch.float32, label=f"{fmt.value} skip_short req3",
        )
    print("[PASS] test_masking_modes_and_short_bypass")


def test_general_shapes_and_large_batch() -> None:
    """Zero shape whitelists: block_size != 64, H != 32, B > 1024 macro-batch, B=0, max_seqlen_k=0."""
    torch.manual_seed(2029)
    dev = torch.device("cuda")

    # 1. General block_size and H (both FP8 & MXFP4)
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        for block_size, h, q_len in ((32, 32, 3), (16, 48, 2), (128, 64, 4), (64, 16, 1)):
            ctx_list = [0, 1, block_size - 1, block_size, block_size + 5, 195]
            b = len(ctx_list)
            kv_cache, block_table, _ = _make_kv_cache_and_table(
                ctx_list, fmt=fmt, block_size=block_size, dev=dev
            )
            ctx_t = torch.tensor(ctx_list, dtype=torch.int32, device=dev)
            weights = torch.randn((b, q_len, h), dtype=torch.float32, device=dev) * 0.5
            if fmt == KVCacheFormat.MXFP4:
                q_t, q_sc = _make_mxfp4_q(b, q_len, h, dev)
            else:
                q_t, q_sc = _make_fp8_q(b, q_len, h, dev), None

            max_seqlen_k = 205
            got_tops = torch.empty((b * q_len, (max_seqlen_k + 7) // 8), dtype=torch.uint16, device=dev)
            ref_tops = torch.empty_like(got_tops)
            got = dsa_indexer_mqa_logits_paged(
                q_t, kv_cache, weights, ctx_t, block_table,
                q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k, out_tops=got_tops,
            )
            ref = dsa_indexer_mqa_logits_paged_ref(
                q_t, kv_cache, weights, ctx_t, block_table,
                q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k, out_tops=ref_tops,
            )
            _assert_logits_close(
                got, ref,
                valid_lens=_compute_valid_lens(ctx_list, q_len, causal_verify=True),
                clean_logits=True, out_dtype=torch.float32,
                label=f"general {fmt.value} bs={block_size} H={h} Q={q_len}",
                got_tops=got_tops, ref_tops=ref_tops,
            )

    # 2. Large batch B = 1100 > 1024 (exercises macro-batching across SMEM prefix-sum chunks)
    b_large = 1100
    ctx_large = [0 if (i % 17 == 0) else (1 + (i * 37) % 192) for i in range(b_large)]
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        kv_cache, block_table, _ = _make_kv_cache_and_table(ctx_large, fmt=fmt, block_size=64, dev=dev)
        ctx_t = torch.tensor(ctx_large, dtype=torch.int32, device=dev)
        weights = torch.randn((b_large, 1, 32), dtype=torch.float32, device=dev) * 0.5
        if fmt == KVCacheFormat.MXFP4:
            q_t, q_sc = _make_mxfp4_q(b_large, 1, 32, dev)
        else:
            q_t, q_sc = _make_fp8_q(b_large, 1, 32, dev), None

        got = dsa_indexer_mqa_logits_paged(
            q_t, kv_cache, weights, ctx_t, block_table,
            q_scales=q_sc, kv_format=fmt, max_seqlen_k=256,
        )
        # Spot-check start, across 1024 boundary, and end
        for idx in (0, 1, 1023, 1024, 1025, b_large - 1):
            ref_i = dsa_indexer_mqa_logits_paged_ref(
                q_t[idx : idx + 1], kv_cache, weights[idx : idx + 1],
                ctx_t[idx : idx + 1], block_table[idx : idx + 1],
                q_scales=q_sc[idx : idx + 1] if q_sc is not None else None,
                kv_format=fmt, max_seqlen_k=256,
            )
            _assert_logits_close(
                got[idx : idx + 1], ref_i,
                valid_lens=[ctx_large[idx]],
                clean_logits=True, out_dtype=torch.float32,
                label=f"macro_batch {fmt.value} req={idx}",
            )

    # 3. Empty batch B == 0 and max_seqlen_k == 0
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        is_fp4 = fmt == KVCacheFormat.MXFP4
        rb = 64 if is_fp4 else 128
        kv0 = torch.zeros((1, 64, rb + 4), dtype=torch.uint8, device=dev)
        q0 = torch.empty((0, 4, 32, rb), dtype=torch.uint8 if is_fp4 else torch.float8_e4m3fn, device=dev)
        qsc0 = torch.empty((0, 4, 32), dtype=torch.int32, device=dev) if is_fp4 else None
        w0 = torch.empty((0, 4, 32), dtype=torch.float32, device=dev)
        ctx0 = torch.empty((0,), dtype=torch.int32, device=dev)
        bt0 = torch.empty((0, 4), dtype=torch.int32, device=dev)
        tops0 = torch.empty((0, 16), dtype=torch.uint16, device=dev)
        out0 = dsa_indexer_mqa_logits_paged(
            q0, kv0, w0, ctx0, bt0,
            q_scales=qsc0, kv_format=fmt, max_seqlen_k=128, out_tops=tops0,
        )
        assert out0.shape == (0, 128) and out0.dtype == torch.float32

        q1 = torch.zeros((2, 1, 32, rb), dtype=torch.uint8 if is_fp4 else torch.float8_e4m3fn, device=dev)
        qsc1 = torch.zeros((2, 1, 32), dtype=torch.int32, device=dev) if is_fp4 else None
        w1 = torch.zeros((2, 1, 32), dtype=torch.float32, device=dev)
        ctx1 = torch.zeros((2,), dtype=torch.int32, device=dev)
        bt1 = torch.zeros((2, 0), dtype=torch.int32, device=dev)
        out_k0 = dsa_indexer_mqa_logits_paged(
            q1, kv0, w1, ctx1, bt1, q_scales=qsc1, kv_format=fmt, max_seqlen_k=0
        )
        assert out_k0.shape == (2, 0)

    print("[PASS] test_general_shapes_and_large_batch")


def test_cuda_graph_capture_and_replay() -> None:
    """Full CUDA Graph capture + mutated replay across FP8 & MXFP4, Decode Q=1 & Verify Q=6."""
    torch.manual_seed(2030)
    dev = torch.device("cuda")
    b, h, max_seqlen_k = 8, 32, 1024
    ctx_a = [0, 1, 64, 129, 256, 513, 768, 1024]
    ctx_b = [1024, 512, 0, 65, 900, 128, 33, 640]

    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        for q_len, out_dtype in ((1, torch.float32), (6, torch.bfloat16)):
            kv_cache, bt_a, _ = _make_kv_cache_and_table(
                ctx_a, fmt=fmt, block_stride_bytes=4608 if fmt == KVCacheFormat.MXFP4 else None, dev=dev
            )
            num_blocks = kv_cache.shape[0]
            max_nb = bt_a.shape[1]
            # Build a second valid block_table for ctx_b using physical blocks in [1, num_blocks)
            bt_b_host = torch.full((b, max_nb), -1, dtype=torch.int32)
            for ri, L in enumerate(ctx_b):
                n_pg = (L + 63) // 64
                for col in range(n_pg):
                    bt_b_host[ri, col] = 1 + ((ri * 17 + col * 7) % (num_blocks - 1))
                if n_pg < max_nb:
                    bt_b_host[ri, n_pg] = 0
            bt_b = bt_b_host.to(dev)
            ctx_buf = torch.tensor(ctx_a, dtype=torch.int32, device=dev)
            bt_buf = bt_a.clone()

            if fmt == KVCacheFormat.MXFP4:
                q_buf, qsc_buf = _make_mxfp4_q(b, q_len, h, dev)
                q_new, qsc_new = _make_mxfp4_q(b, q_len, h, dev)
            else:
                q_buf, qsc_buf = _make_fp8_q(b, q_len, h, dev), None
                q_new, qsc_new = _make_fp8_q(b, q_len, h, dev), None

            w_buf = torch.randn((b, q_len, h), dtype=torch.float32, device=dev) * 0.5
            w_new = torch.randn((b, q_len, h), dtype=torch.float32, device=dev) * 0.5
            out_buf = torch.empty((b * q_len, max_seqlen_k), dtype=out_dtype, device=dev)
            tops_buf = torch.empty((b * q_len, max_seqlen_k // 8), dtype=torch.uint16, device=dev)

            # Warmup outside capture
            dsa_indexer_mqa_logits_paged(
                q_buf, kv_cache, w_buf, ctx_buf, bt_buf,
                q_scales=qsc_buf, kv_format=fmt, out_dtype=out_dtype, out=out_buf, out_tops=tops_buf,
            )
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                dsa_indexer_mqa_logits_paged(
                    q_buf, kv_cache, w_buf, ctx_buf, bt_buf,
                    q_scales=qsc_buf, kv_format=fmt, out_dtype=out_dtype, out=out_buf, out_tops=tops_buf,
                )

            # Replay 1 (original inputs)
            g.replay()
            torch.cuda.synchronize()
            ref_tops_a = torch.empty_like(tops_buf)
            ref_a = dsa_indexer_mqa_logits_paged_ref(
                q_buf, kv_cache, w_buf, ctx_buf, bt_buf,
                q_scales=qsc_buf, kv_format=fmt, max_seqlen_k=max_seqlen_k,
                out_dtype=out_dtype, out_tops=ref_tops_a,
            )
            _assert_logits_close(
                out_buf, ref_a,
                valid_lens=_compute_valid_lens(ctx_a, q_len, causal_verify=True),
                clean_logits=True, out_dtype=out_dtype,
                label=f"cudagraph replay1 {fmt.value} Q={q_len}",
                got_tops=tops_buf, ref_tops=ref_tops_a,
            )

            # Replay 2 (mutated inputs in-place — verifies zero host-baked lengths/pointers!)
            q_buf.copy_(q_new)
            if qsc_buf is not None and qsc_new is not None:
                qsc_buf.copy_(qsc_new)
            w_buf.copy_(w_new)
            ctx_buf.copy_(torch.tensor(ctx_b, dtype=torch.int32, device=dev))
            bt_buf.copy_(bt_b)
            g.replay()
            torch.cuda.synchronize()

            ref_tops_b = torch.empty_like(tops_buf)
            ref_b = dsa_indexer_mqa_logits_paged_ref(
                q_buf, kv_cache, w_buf, ctx_buf, bt_buf,
                q_scales=qsc_buf, kv_format=fmt, max_seqlen_k=max_seqlen_k,
                out_dtype=out_dtype, out_tops=ref_tops_b,
            )
            _assert_logits_close(
                out_buf, ref_b,
                valid_lens=_compute_valid_lens(ctx_b, q_len, causal_verify=True),
                clean_logits=True, out_dtype=out_dtype,
                label=f"cudagraph replay2 {fmt.value} Q={q_len}",
                got_tops=tops_buf, ref_tops=ref_tops_b,
            )
    print("[PASS] test_cuda_graph_capture_and_replay")


def test_contracts_and_aot_specs() -> None:
    """Verify AOT specs, zero-cutlass runtime import, and fail-fast contract checks."""
    specs = get_dsa_mqa_logits_paged_aot_specs()
    assert len(specs) == 2
    keys = {s.manifest_key for s in specs}
    assert keys == {
        "dsa_indexer_mqa_logits_paged[kv_format=fp8_e4m3]",
        "dsa_indexer_mqa_logits_paged[kv_format=mxfp4]",
    }, f"unexpected AOT manifest keys: {keys}"
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime by API!"

    dev = torch.device("cuda")
    kv_fp4 = torch.zeros((2, 64, 68), dtype=torch.uint8, device=dev)
    kv_fp8 = torch.zeros((2, 64, 132), dtype=torch.uint8, device=dev)
    q_fp4 = torch.zeros((2, 1, 32, 64), dtype=torch.uint8, device=dev)
    qsc = torch.zeros((2, 1, 32), dtype=torch.int32, device=dev)
    q_fp8 = torch.zeros((2, 1, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
    w = torch.zeros((2, 1, 32), dtype=torch.float32, device=dev)
    ctx = torch.tensor([16, 16], dtype=torch.int32, device=dev)
    bt = torch.tensor([[1], [1]], dtype=torch.int32, device=dev)

    # Missing q_scales for MXFP4
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_paged(q_fp4, kv_fp4, w, ctx, bt, kv_format=KVCacheFormat.MXFP4),
        "mxfp4 missing q_scales",
    )
    # Unexpected q_scales for FP8
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_paged(
            q_fp8, kv_fp8, w, ctx, bt, q_scales=qsc, kv_format=KVCacheFormat.FP8_E4M3
        ),
        "fp8 unexpected q_scales",
    )
    # Mismatched kv_format vs entry_bytes
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_paged(
            q_fp4, kv_fp8, w, ctx, bt, q_scales=qsc, kv_format=KVCacheFormat.MXFP4
        ),
        "mxfp4 with 132B cache",
    )
    # Unsupported out_dtype
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_paged(
            q_fp8, kv_fp8, w, ctx, bt, kv_format=KVCacheFormat.FP8_E4M3, out_dtype=torch.float16
        ),
        "fp16 out_dtype",
    )
    # Bad out_tops shape
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_paged(
            q_fp8, kv_fp8, w, ctx, bt, kv_format=KVCacheFormat.FP8_E4M3,
            max_seqlen_k=64, out_tops=torch.empty((2, 7), dtype=torch.uint16, device=dev),
        ),
        "bad out_tops cols",
    )
    print("[PASS] test_contracts_and_aot_specs")


def test_prime_varlen_and_aux_stream_contention() -> None:
    """Prime/non-divisible shapes, extreme mixed varlen, and high-priority aux_stream SM-contention stress."""
    torch.manual_seed(2031)
    dev = torch.device("cuda")
    varlen = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    b = len(varlen)
    ctx_t = torch.tensor(varlen, dtype=torch.int32, device=dev)
    max_seqlen_k = 2053

    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        # Fast path (H=32, bs=64) + General path (prime H in {1, 3, 7, 13, 31, 33})
        for h, q_len, bs in ((32, 3, 64), (32, 7, 64), (1, 2, 64), (3, 3, 48), (13, 2, 32), (33, 2, 16)):
            kv, bt, _ = _make_kv_cache_and_table(varlen, fmt=fmt, block_size=bs, dev=dev)
            w = torch.randn((b, q_len, h), dtype=torch.float32, device=dev) * 0.5
            if fmt == KVCacheFormat.MXFP4:
                q_t, q_sc = _make_mxfp4_q(b, q_len, h, dev)
            else:
                q_t, q_sc = _make_fp8_q(b, q_len, h, dev), None
            got = dsa_indexer_mqa_logits_paged(
                q_t, kv, w, ctx_t, bt, q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k,
            )
            ref = dsa_indexer_mqa_logits_paged_ref(
                q_t, kv, w, ctx_t, bt, q_scales=q_sc, kv_format=fmt, max_seqlen_k=max_seqlen_k,
            )
            _assert_logits_close(
                got, ref, valid_lens=_compute_valid_lens(varlen, q_len, causal_verify=True),
                clean_logits=True, out_dtype=torch.float32,
                label=f"prime_varlen {fmt.value} H={h} Q={q_len} bs={bs}",
            )

    # High-priority aux_stream (priority=-1) concurrent SM-contention hang stress
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    main_stream = torch.cuda.current_stream(dev)
    ma = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    mb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    stress_items = []
    for fmt in (KVCacheFormat.MXFP4, KVCacheFormat.FP8_E4M3):
        kv, bt, _ = _make_kv_cache_and_table(varlen, fmt=fmt, block_size=64, dev=dev)
        w32 = torch.randn((b, 6, 32), dtype=torch.float32, device=dev) * 0.5
        w13 = torch.randn((b, 2, 13), dtype=torch.float32, device=dev) * 0.5
        if fmt == KVCacheFormat.MXFP4:
            q32, qs32 = _make_mxfp4_q(b, 6, 32, dev)
            q13, qs13 = _make_mxfp4_q(b, 2, 13, dev)
        else:
            q32, qs32 = _make_fp8_q(b, 6, 32, dev), None
            q13, qs13 = _make_fp8_q(b, 2, 13, dev), None
        stress_items.append((fmt, kv, bt, q32, qs32, w32, q13, qs13, w13))

    for _ in range(15):
        with torch.cuda.stream(aux_stream):
            _ = torch.mm(ma, mb)
            _ = torch.mm(ma, mb)
        with torch.cuda.stream(main_stream):
            for fmt, kv, bt, q32, qs32, w32, q13, qs13, w13 in stress_items:
                dsa_indexer_mqa_logits_paged(q32, kv, w32, ctx_t, bt, q_scales=qs32, kv_format=fmt, max_seqlen_k=max_seqlen_k)
                dsa_indexer_mqa_logits_paged(q13, kv, w13, ctx_t, bt, q_scales=qs13, kv_format=fmt, max_seqlen_k=max_seqlen_k)
    torch.cuda.synchronize(dev)
    print("[PASS] test_prime_varlen_and_aux_stream_contention")


def main() -> None:
    test_contracts_and_aot_specs()
    test_decode_and_verify_q_matrix()
    test_custom_block_stride_and_packed_pools()
    test_masking_modes_and_short_bypass()
    test_general_shapes_and_large_batch()
    test_cuda_graph_capture_and_replay()
    test_prime_varlen_and_aux_stream_contention()
    print("\nALL dsa_indexer_mqa_logits_paged TESTS PASSED!")


if __name__ == "__main__":
    main()
