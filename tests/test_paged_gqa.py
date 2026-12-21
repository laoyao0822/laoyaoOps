"""GPU E2E verification suite for `paged_gqa_fwd` (Standard Paged GQA & Sliding-Window Attention).

Covers:
1. All 4 AOT specializations (`head_dim in {64, 128}` x `BF16` / `FP8 E4M3` KV, BF16 Q/Out, FP32 LSE).
2. Hot K3.1p-DSpark shapes (`H_q=96, H_kv=16, gqa=6` and TP=8 `H_q=12, H_kv=2, gqa=6`, `Q=7`,
   `W=2048`, `page_size in {16, 64}`) plus arbitrary MHA/GQA ratios (`gqa in {1, 2, 4, 6, 8, 16}`).
3. Query layouts: 4D `[B, Q, H_q, D]`, 3D uniform `[B*Q, H_q, D]`, 3D varlen `[T, H_q, D]`
   with `cu_seqlens_q` (`max_q_len=None` and explicit `max_q_len`), plus strided Q/Out/LSE views.
4. KV cache layouts: unified `kv_cache [num_blocks, 2, P, H_kv, D]` and separated
   `k_cache`/`v_cache [num_blocks, P, H_kv, D]`, explicit `block_stride` (with NaN-poisoned
   inter-block padding), and arbitrary `page_size` (`1, 7, 12, 16, 64`).
5. Masking semantics: Full Causal, Full Non-Causal, SWA Causal `[q_pos - W + 1, q_pos]`,
   and SWA Non-Causal symmetric `[q_pos - W + 1, q_pos + W - 1]` (matching vLLM `_maybe_symmetrize_window`),
   plus `sliding_window <= 0` -> Full Attention, and `seq_len >> W` window-only isolation.
6. Edge cases: `seq_lens == 0`, block-0 NaN-poisoned padding sink, `kv_len < q_len` (mixed empty & valid
   rows inside same request), negative `block_table` entries (`-1`), `B == 0`, `T == 0`, `Q == 0`,
   empty varlen requests (`q_len == 0`), large logit-jump online-softmax rescaling, Split-KV (`B=1`).
7. CUDA Graph capture & replay with mutated `seq_lens` (including `0, 1, 63, 64, 129, 2048`) and
   `clear_workspaces()` in both uniform and varlen modes.
8. Fail-fast contract validation and zero-`cutlass` runtime import check.
"""

from __future__ import annotations

import sys

import pytest
import torch

from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.api._paged_gqa import paged_gqa_fwd
from laoyao_ops.api._paged_kv_cache import paged_kv_cache_insert
from laoyao_ops.kernels.ref.paged_gqa import paged_gqa_fwd_ref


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


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-12)


# Native FP8 E4M3 Q/P `tcgen05.mma.kind::f8f6f4` tolerances against FP32 reference
_FP8_TOL: dict[str, float] = {
    "cos_tol": 0.999,
    "rel_tol": 3.5e-2,
    "abs_tol": 6.0e-2,
    "lse_tol": 2.5e-2,
}


def _assert_close(
    got_out: torch.Tensor,
    ref_out: torch.Tensor,
    got_lse: torch.Tensor | None,
    ref_lse: torch.Tensor | None,
    label: str,
    *,
    cos_tol: float = 0.9995,
    rel_tol: float | None = None,
    abs_tol: float = 2.0e-2,
    lse_tol: float = 1.5e-2,
) -> None:
    assert got_out.shape == ref_out.shape and got_out.dtype == torch.bfloat16, f"{label}: out shape/dtype mismatch"
    assert not torch.isnan(got_out).any(), f"{label}: NaN in output"
    assert not torch.isinf(got_out).any(), f"{label}: Inf in output"
    cos = _cos_sim(got_out, ref_out)
    err = _max_abs(got_out, ref_out)
    assert cos > cos_tol, f"{label}: cos={cos:.6f} <= {cos_tol}"
    if rel_tol is not None and got_out.numel() > 0:
        rel = _rel_l2(got_out, ref_out)
        assert rel < rel_tol, f"{label}: rel_l2={rel:.6f} >= {rel_tol}"
    assert err < abs_tol, f"{label}: max_abs={err:.6f} >= {abs_tol}"

    if got_lse is not None and ref_lse is not None:
        assert got_lse.shape == ref_lse.shape and got_lse.dtype == torch.float32, f"{label}: LSE shape/dtype"
        assert not torch.isnan(got_lse).any(), f"{label}: NaN in LSE"
        exp_inf = torch.isneginf(ref_lse)
        got_inf = torch.isneginf(got_lse)
        assert torch.equal(got_inf, exp_inf), (
            f"{label}: -inf LSE mask mismatch (got {got_inf.sum().item()} vs exp {exp_inf.sum().item()})"
        )
        fin = ~exp_inf
        if fin.any():
            assert torch.isfinite(got_lse[fin]).all(), f"{label}: non-finite LSE where finite expected"
            lse_err = (got_lse[fin] - ref_lse[fin]).abs().max().item()
            assert lse_err < lse_tol, f"{label}: LSE max_abs={lse_err:.6f} >= {lse_tol}"


def _make_unified_kv_cache(
    num_blocks: int,
    page_size: int,
    h_kv: int,
    head_dim: int,
    dev: torch.device,
    *,
    block_stride: int | None = None,
) -> torch.Tensor:
    """Create unified `[num_blocks, 2, page_size, H_kv, D]` BF16 cache with NaN-poisoned block 0 and padding."""
    compact = 2 * page_size * h_kv * head_dim
    stride_e = compact if block_stride is None else block_stride
    assert stride_e >= compact and (stride_e % 8) == 0

    data = torch.randn((num_blocks, 2, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    pool = torch.full((num_blocks, stride_e), float("nan"), dtype=torch.bfloat16, device=dev)
    pool[:, :compact].copy_(data.reshape(num_blocks, compact))
    if num_blocks > 0:
        pool[0].fill_(float("nan"))  # Block 0 padding sink poisoned with NaN!
    return pool[:, :compact].view(num_blocks, 2, page_size, h_kv, head_dim)


def _make_split_kv_cache(
    num_blocks: int,
    page_size: int,
    h_kv: int,
    head_dim: int,
    dev: torch.device,
    *,
    block_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create separated `(k_cache, v_cache)` `[num_blocks, page_size, H_kv, D]` with poisoned block 0 & padding."""
    compact = page_size * h_kv * head_dim
    stride_e = compact if block_stride is None else block_stride
    assert stride_e >= compact and (stride_e % 8) == 0

    k_data = torch.randn((num_blocks, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    v_data = torch.randn((num_blocks, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    k_pool = torch.full((num_blocks, stride_e), float("nan"), dtype=torch.bfloat16, device=dev)
    v_pool = torch.full((num_blocks, stride_e), float("nan"), dtype=torch.bfloat16, device=dev)
    k_pool[:, :compact].copy_(k_data.reshape(num_blocks, compact))
    v_pool[:, :compact].copy_(v_data.reshape(num_blocks, compact))
    if num_blocks > 0:
        k_pool[0].fill_(float("nan"))
        v_pool[0].fill_(float("nan"))
    return (
        k_pool[:, :compact].view(num_blocks, page_size, h_kv, head_dim),
        v_pool[:, :compact].view(num_blocks, page_size, h_kv, head_dim),
    )


def _make_block_table(
    seq_lens: list[int],
    page_size: int,
    dev: torch.device,
    *,
    extra_blocks: int = 2,
) -> tuple[torch.Tensor, int]:
    """Build distinct non-zero block table (unused slots = 0 pointing to poisoned block 0)."""
    b_size = len(seq_lens)
    max_seq = max(seq_lens) if seq_lens else 0
    max_blocks = max(1, (max_seq + page_size - 1) // page_size + extra_blocks)
    bt = torch.zeros((b_size, max_blocks), dtype=torch.int32, device=dev)
    next_blk = 1
    for b, sl in enumerate(seq_lens):
        nb = (max(0, sl) + page_size - 1) // page_size
        for lb in range(nb):
            bt[b, lb] = next_blk
            next_blk += 1
    return bt, next_blk


@pytest.mark.parametrize("head_dim", [64, 128])
def test_uniform_decode_and_dspark_hot_shapes(head_dim: int) -> None:
    """Test uniform 4D & 3D decode/draft across K3.1p-DSpark & general GQA shapes, unified & split KV."""
    torch.manual_seed(3000 + head_dim)
    dev = torch.device("cuda")

    # (h_q, h_kv, q_len, page_size, seq_lens, sliding_window, causal, use_4d, use_unified)
    cases = [
        # Hot K3.1p-DSpark TP=8 (H_q=12, H_kv=2, gqa=6, Q=7, W=2048, page_size=16 & 64)
        (12, 2, 7, 16, [0, 1, 7, 63, 64, 129, 2500], 2048, True, True, True),
        (12, 2, 7, 64, [0, 5, 64, 128, 3000], 2048, False, False, True),
        # Hot K3.1p-DSpark full (H_q=96, H_kv=16, gqa=6, Q=7, W=2048)
        (96, 16, 7, 64, [0, 1, 65, 2200], 2048, True, True, False),
        # Single-token decode & Split-KV (B=1, large seq_len -> many splits!)
        (12, 2, 1, 16, [4096], 2048, True, True, True),
        (12, 2, 1, 64, [4096], None, True, False, False),
        # General MHA/GQA ratios: 1, 2, 4, 8, 16 + Q spanning BM=64 and BM=128
        (4, 4, 1, 16, [0, 1, 15, 16, 17, 200], None, True, True, True),
        (8, 4, 4, 64, [2, 4, 63, 195], 64, True, False, False),
        (16, 4, 16, 16, [0, 8, 16, 130], 32, False, True, True),
        (16, 2, 9, 16, [3, 64, 257], 63, True, True, False),   # Q*gqa = 72 -> BM=128!
        (16, 1, 5, 64, [1, 64, 192], 128, False, False, True), # gqa=16, Q*gqa=80 -> BM=128!
        # Non-power-of-2 page sizes (1, 7, 12) + sliding_window <= 0 -> Full Attention
        (12, 2, 3, 1, [0, 1, 5, 70], 0, True, True, True),
        (12, 2, 4, 7, [0, 2, 13, 140], -1, False, False, False),
        (6, 2, 2, 12, [0, 11, 12, 13, 150], 25, True, True, True),
    ]

    for h_q, h_kv, q_len, ps, sl_list, sw, causal, use_4d, use_unified in cases:
        bt, num_blocks = _make_block_table(sl_list, ps, dev)
        sl_t = torch.tensor(sl_list, dtype=torch.int32, device=dev)
        b_size = len(sl_list)
        q_4d = torch.randn((b_size, q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        q_in = q_4d if use_4d else q_4d.reshape(b_size * q_len, h_q, head_dim)

        if use_unified:
            kv = _make_unified_kv_cache(num_blocks, ps, h_kv, head_dim, dev)
            out, lse = paged_gqa_fwd(
                q_in, kv, block_table=bt, seq_lens=sl_t,
                sliding_window=sw, causal=causal, return_lse=True,
            )
            ref_out, ref_lse = paged_gqa_fwd_ref(
                q_in, kv, block_table=bt, seq_lens=sl_t,
                sliding_window=sw, causal=causal, return_lse=True,
            )
        else:
            kc, vc = _make_split_kv_cache(num_blocks, ps, h_kv, head_dim, dev)
            out, lse = paged_gqa_fwd(
                q_in, k_cache=kc, v_cache=vc, block_table=bt, seq_lens=sl_t,
                sliding_window=sw, causal=causal, return_lse=True,
            )
            ref_out, ref_lse = paged_gqa_fwd_ref(
                q_in, k_cache=kc, v_cache=vc, block_table=bt, seq_lens=sl_t,
                sliding_window=sw, causal=causal, return_lse=True,
            )

        tag = f"D={head_dim} H={h_q}/{h_kv} Q={q_len} P={ps} W={sw} causal={causal} 4D={use_4d} uni={use_unified}"
        _assert_close(out, ref_out, lse, ref_lse, tag)

        # Verify seq_lens == 0 rows produce exact 0 and -inf LSE
        o4 = out.view(b_size, q_len, h_q, head_dim)
        l3 = lse.view(b_size, q_len, h_q)
        for bi, sl in enumerate(sl_list):
            if sl == 0:
                assert (o4[bi] == 0).all(), f"{tag}: seq_len=0 must output 0"
                assert torch.isneginf(l3[bi]).all(), f"{tag}: seq_len=0 must output -inf LSE"


@pytest.mark.parametrize("head_dim", [64, 128])
def test_swa_exact_symmetry_and_window_isolation(head_dim: int) -> None:
    """Verify causal SWA `[q_pos-W+1, q_pos]`, non-causal symmetric `[q_pos-W+1, q_pos+W-1]`,
    and that out-of-window blocks (poisoned with NaN!) are NEVER accessed when `seq_len >> W`."""
    torch.manual_seed(3100 + head_dim)
    dev = torch.device("cuda")
    h_q, h_kv, ps = 12, 2, 16

    # 1. Exact symmetric vs causal window checks across W in {1, 2, 5, 64, 65}
    for w in (1, 2, 5, 64, 65):
        sl_list = [1, 3, 10, 70, 140]
        bt, num_blocks = _make_block_table(sl_list, ps, dev)
        sl_t = torch.tensor(sl_list, dtype=torch.int32, device=dev)
        kv = _make_unified_kv_cache(num_blocks, ps, h_kv, head_dim, dev)
        q = torch.randn((len(sl_list), 9, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        for causal in (True, False):
            out, lse = paged_gqa_fwd(
                q, kv, block_table=bt, seq_lens=sl_t, sliding_window=w, causal=causal, return_lse=True,
            )
            ref_out, ref_lse = paged_gqa_fwd_ref(
                q, kv, block_table=bt, seq_lens=sl_t, sliding_window=w, causal=causal, return_lse=True,
            )
            _assert_close(out, ref_out, lse, ref_lse, f"SWA D={head_dim} W={w} causal={causal}")

    # 2. Window isolation proof: seq_len = 8192, W = 128, Q = 7, causal = True ->
    #    Only keys in [8192-7-128+1, 8192) = [8058, 8192) are in window (blocks >= 503).
    #    Point ALL earlier blocks 0..502 in block_table to poisoned block 0 (NaN)!
    #    If the kernel ever touched out-of-window keys, output would become NaN!
    seq_len = 8192
    w_small = 128
    q_len = 7
    max_blocks = seq_len // ps  # 512
    first_active_blk = (seq_len - q_len - w_small + 1) // ps  # 503
    num_active_blks = max_blocks - first_active_blk
    kv_iso = _make_unified_kv_cache(1 + num_active_blks, ps, h_kv, head_dim, dev)
    bt_iso = torch.zeros((1, max_blocks), dtype=torch.int32, device=dev)
    bt_iso[0, first_active_blk:] = torch.arange(1, 1 + num_active_blks, dtype=torch.int32, device=dev)
    sl_iso = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    q_iso = torch.randn((1, q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4

    out_iso, lse_iso = paged_gqa_fwd(
        q_iso, kv_iso, block_table=bt_iso, seq_lens=sl_iso,
        sliding_window=w_small, causal=True, return_lse=True,
    )
    ref_out_iso, ref_lse_iso = paged_gqa_fwd_ref(
        q_iso, kv_iso, block_table=bt_iso, seq_lens=sl_iso,
        sliding_window=w_small, causal=True, return_lse=True,
    )
    _assert_close(out_iso, ref_out_iso, lse_iso, ref_lse_iso, f"SWA isolation D={head_dim}")


@pytest.mark.parametrize("head_dim", [64, 128])
def test_varlen_prefill_chunked_and_mixed(head_dim: int) -> None:
    """Test varlen prefill, chunked prefill, mixed decode+prefill, q_len==0, kv_len<q_len, max_q_len=None/int."""
    torch.manual_seed(3200 + head_dim)
    dev = torch.device("cuda")
    h_q, h_kv, ps = 12, 2, 16

    # Mixed batch: decode(q=1), empty(q=0), kv<q(q=5,kv=2), seq_len=0(q=3,kv=0), chunked prefill(q=130,kv=500),
    # full prefill(q=512,kv=512), non-aligned prefill(q=67,kv=200)
    q_lens = [1, 0, 5, 3, 130, 512, 67]
    kv_lens = [300, 100, 2, 0, 500, 512, 200]
    cu_q_list = [0]
    for ql in q_lens:
        cu_q_list.append(cu_q_list[-1] + ql)
    t_total = cu_q_list[-1]
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device=dev)
    sl_t = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
    bt, num_blocks = _make_block_table(kv_lens, ps, dev)
    kv = _make_unified_kv_cache(num_blocks, ps, h_kv, head_dim, dev)
    q = torch.randn((t_total, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4

    for sw, causal, mql in (
        (None, True, None),
        (None, False, max(q_lens)),
        (128, True, None),
        (64, False, max(q_lens)),
    ):
        out, lse = paged_gqa_fwd(
            q, kv, block_table=bt, seq_lens=sl_t, cu_seqlens_q=cu_q,
            max_q_len=mql, sliding_window=sw, causal=causal, return_lse=True,
        )
        ref_out, ref_lse = paged_gqa_fwd_ref(
            q, kv, block_table=bt, seq_lens=sl_t, cu_seqlens_q=cu_q,
            max_q_len=mql, sliding_window=sw, causal=causal, return_lse=True,
        )
        _assert_close(out, ref_out, lse, ref_lse, f"varlen mixed D={head_dim} W={sw} causal={causal} mql={mql}")

    # Single-request long prefill (exercises B==1 fast path in build_varlen_tiles_kernel & BM=128)
    sl_long = [1536]
    bt_l, nb_l = _make_block_table(sl_long, 64, dev)
    kv_l = _make_unified_kv_cache(nb_l, 64, h_kv, head_dim, dev)
    q_l = torch.randn((1536, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    cu_l = torch.tensor([0, 1536], dtype=torch.int32, device=dev)
    sl_lt = torch.tensor(sl_long, dtype=torch.int32, device=dev)
    out_l, lse_l = paged_gqa_fwd(
        q_l, kv_l, block_table=bt_l, seq_lens=sl_lt, cu_seqlens_q=cu_l,
        sliding_window=512, causal=True, return_lse=True,
    )
    ref_out_l, ref_lse_l = paged_gqa_fwd_ref(
        q_l, kv_l, block_table=bt_l, seq_lens=sl_lt, cu_seqlens_q=cu_l,
        sliding_window=512, causal=True, return_lse=True,
    )
    _assert_close(out_l, ref_out_l, lse_l, ref_lse_l, f"varlen long B=1 D={head_dim}")

    # Varlen Split-KV (B=1, q_len=1, seq_len=2048 -> triggers num_splits > 1 in varlen mode!)
    bt_s, nb_s = _make_block_table([2048], 64, dev)
    kv_s = _make_unified_kv_cache(nb_s, 64, h_kv, head_dim, dev)
    q_s = torch.randn((1, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    cu_s = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    sl_st = torch.tensor([2048], dtype=torch.int32, device=dev)
    out_s, lse_s = paged_gqa_fwd(
        q_s, kv_s, block_table=bt_s, seq_lens=sl_st, cu_seqlens_q=cu_s,
        max_q_len=1, return_lse=True,
    )
    ref_out_s, ref_lse_s = paged_gqa_fwd_ref(
        q_s, kv_s, block_table=bt_s, seq_lens=sl_st, cu_seqlens_q=cu_s,
        max_q_len=1, return_lse=True,
    )
    _assert_close(out_s, ref_out_s, lse_s, ref_lse_s, f"varlen Split-KV B=1 D={head_dim}")


@pytest.mark.parametrize("head_dim", [64, 128])
def test_strided_views_custom_block_stride_and_edge_cases(head_dim: int) -> None:
    """Test strided Q/Out/LSE (fused QKV slice), custom block_stride, -1 block_table, logit jump, empty shapes."""
    torch.manual_seed(3300 + head_dim)
    dev = torch.device("cuda")
    b_size, q_len, h_q, h_kv, ps = 4, 5, 12, 2, 16
    sl_list = [0, 3, 67, 250]
    bt, num_blocks = _make_block_table(sl_list, ps, dev)
    # Inject a -1 invalid block slot inside request 3 to verify safe masking
    bt[3, 2] = -1
    sl_t = torch.tensor(sl_list, dtype=torch.int32, device=dev)

    # Custom padded block_stride (extra +1024 BF16 elements of NaN padding between every block!)
    compact_uni = 2 * ps * h_kv * head_dim
    custom_stride_uni = compact_uni + 1024
    kv_pad = _make_unified_kv_cache(num_blocks, ps, h_kv, head_dim, dev, block_stride=custom_stride_uni)

    # Strided Q sliced from a fused QKV tensor [B, Q, H_q + 2*H_kv, D]
    qkv_4d = torch.randn((b_size, q_len, h_q + 2 * h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    q_strided = qkv_4d[:, :, :h_q, :]
    assert not q_strided.is_contiguous()

    # Preallocated strided out & transposed lse
    out_buf = torch.full((b_size, q_len, h_q + 4, head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    out_view = out_buf[:, :, :h_q, :]
    lse_buf = torch.full((h_q, b_size, q_len), float("nan"), dtype=torch.float32, device=dev)
    lse_view = lse_buf.permute(1, 2, 0)

    out, lse = paged_gqa_fwd(
        q_strided, kv_pad, block_table=bt, seq_lens=sl_t,
        block_stride=custom_stride_uni, page_size=ps, sm_scale=0.125,
        sliding_window=100, causal=True, return_lse=True,
        out=out_view, out_lse=lse_view,
    )
    assert out is out_view and lse is lse_view
    ref_out, ref_lse = paged_gqa_fwd_ref(
        q_strided, kv_pad, block_table=bt, seq_lens=sl_t,
        block_stride=custom_stride_uni, page_size=ps, sm_scale=0.125,
        sliding_window=100, causal=True, return_lse=True,
    )
    _assert_close(out, ref_out, lse, ref_lse, f"strided+custom_stride D={head_dim}")

    # Separated k_cache / v_cache with explicit block_stride
    compact_sep = ps * h_kv * head_dim
    custom_stride_sep = compact_sep + 512
    kc_pad, vc_pad = _make_split_kv_cache(num_blocks, ps, h_kv, head_dim, dev, block_stride=custom_stride_sep)
    out_sep = paged_gqa_fwd(
        q_strided, k_cache=kc_pad, v_cache=vc_pad, block_table=bt, seq_lens=sl_t,
        block_stride=custom_stride_sep, causal=False, return_lse=False,
    )
    ref_sep = paged_gqa_fwd_ref(
        q_strided, k_cache=kc_pad, v_cache=vc_pad, block_table=bt, seq_lens=sl_t,
        block_stride=custom_stride_sep, causal=False, return_lse=False,
    )
    _assert_close(out_sep, ref_sep, None, None, f"split+custom_stride D={head_dim}")

    # Online-softmax large logit jump across KV tiles (tests alpha rescaling in registers!)
    bt_j, nb_j = _make_block_table([320], 64, dev)
    kv_j = _make_unified_kv_cache(nb_j, 64, h_kv, head_dim, dev)
    kv_j[1:4, 0].mul_(0.1)    # small logits in early tiles
    kv_j[4:, 0].fill_(3.0)    # huge logit spike in later tiles!
    q_j = torch.ones((1, 4, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    sl_j = torch.tensor([320], dtype=torch.int32, device=dev)
    oj, lj = paged_gqa_fwd(q_j, kv_j, block_table=bt_j, seq_lens=sl_j, sm_scale=0.25, causal=False, return_lse=True)
    roj, rlj = paged_gqa_fwd_ref(q_j, kv_j, block_table=bt_j, seq_lens=sl_j, sm_scale=0.25, causal=False, return_lse=True)
    _assert_close(oj, roj, lj, rlj, f"logit-jump rescale D={head_dim}")

    # Empty batch (B=0), empty Q (Q=0), empty varlen (T=0), zero max_blocks with seq_lens==0
    q0 = torch.empty((0, 4, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    bt0 = torch.empty((0, 4), dtype=torch.int32, device=dev)
    sl0 = torch.empty((0,), dtype=torch.int32, device=dev)
    o0, l0 = paged_gqa_fwd(q0, kv_pad, block_table=bt0, seq_lens=sl0, return_lse=True)
    assert o0.shape == (0, 4, h_q, head_dim) and l0.shape == (0, 4, h_q)

    q_empty_q = torch.empty((2, 0, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    o_eq = paged_gqa_fwd(q_empty_q, kv_pad, block_table=bt[:2], seq_lens=sl_t[:2])
    assert o_eq.shape == (2, 0, h_q, head_dim)

    q_empty_t = torch.empty((0, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    cu_zero = torch.zeros((3,), dtype=torch.int32, device=dev)
    o_et, l_et = paged_gqa_fwd(
        q_empty_t, kv_pad, block_table=bt[:2], seq_lens=sl_t[:2], cu_seqlens_q=cu_zero, return_lse=True,
    )
    assert o_et.shape == (0, h_q, head_dim) and l_et.shape == (0, h_q)

    # Zero max_blocks & zero num_blocks when all seq_lens == 0 (must NEVER dereference block_table/kv!)
    bt_z = torch.empty((2, 0), dtype=torch.int32, device=dev)
    kv_z = torch.empty((0, 2, ps, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
    sl_z = torch.zeros((2,), dtype=torch.int32, device=dev)
    q_z = torch.randn((2, 3, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    oz, lz = paged_gqa_fwd(q_z, kv_z, block_table=bt_z, seq_lens=sl_z, return_lse=True)
    assert (oz == 0).all() and torch.isneginf(lz).all()


@pytest.mark.parametrize("head_dim", [64, 128])
def test_cuda_graph_capture_and_replay(head_dim: int) -> None:
    """Verify 100% CUDA Graph compatibility with dynamic seq_lens mutation & clear_workspaces()."""
    torch.manual_seed(3400 + head_dim)
    dev = torch.device("cuda")
    h_q, h_kv, ps = 12, 2, 64
    max_seq = 2560
    max_blocks = max_seq // ps
    kv = _make_unified_kv_cache(1 + max_blocks, ps, h_kv, head_dim, dev)
    bt = torch.arange(1, 1 + max_blocks, dtype=torch.int32, device=dev).unsqueeze(0)

    # 1. Uniform DSpark multi-token decode (B=1, Q=7, W=2048 -> exercises Split-KV + PDL under CUDA Graph)
    g_q = torch.randn((1, 7, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    g_sl = torch.tensor([max_seq], dtype=torch.int32, device=dev)
    g_out = torch.empty((1, 7, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    g_lse = torch.empty((1, 7, h_q), dtype=torch.float32, device=dev)

    # Warmup
    paged_gqa_fwd(
        g_q, kv, block_table=bt, seq_lens=g_sl, sliding_window=2048, causal=True,
        return_lse=True, out=g_out, out_lse=g_lse,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paged_gqa_fwd(
            g_q, kv, block_table=bt, seq_lens=g_sl, sliding_window=2048, causal=True,
            return_lse=True, out=g_out, out_lse=g_lse,
        )
    clear_workspaces()  # Ensure captured graph does not dangle on global workspace cache

    for new_len in (0, 1, 5, 63, 64, 129, 2048, 2560):
        g_q.copy_(torch.randn_like(g_q) * 0.4)
        g_sl.fill_(new_len)
        graph.replay()
        torch.cuda.synchronize()
        eo, el = paged_gqa_fwd_ref(
            g_q, kv, block_table=bt, seq_lens=g_sl, sliding_window=2048, causal=True, return_lse=True,
        )
        _assert_close(g_out, eo, g_lse, el, f"CUDAGraph uniform D={head_dim} seq_len={new_len}")

    # 2. Varlen mode under CUDA Graph (dynamic cu_seqlens_q + seq_lens mutation!)
    g_qv = torch.randn((32, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    g_cuv = torch.tensor([0, 32], dtype=torch.int32, device=dev)
    g_slv = torch.tensor([512], dtype=torch.int32, device=dev)
    g_outv = torch.empty((32, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    g_lsev = torch.empty((32, h_q), dtype=torch.float32, device=dev)

    paged_gqa_fwd(
        g_qv, kv, block_table=bt, seq_lens=g_slv, cu_seqlens_q=g_cuv,
        sliding_window=128, causal=True, return_lse=True, out=g_outv, out_lse=g_lsev,
    )
    torch.cuda.synchronize()

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        paged_gqa_fwd(
            g_qv, kv, block_table=bt, seq_lens=g_slv, cu_seqlens_q=g_cuv,
            sliding_window=128, causal=True, return_lse=True, out=g_outv, out_lse=g_lsev,
        )
    clear_workspaces()

    for q_active, new_len in ((32, 0), (16, 16), (32, 200), (7, 1024)):
        g_qv.copy_(torch.randn_like(g_qv) * 0.4)
        g_cuv[0] = 0
        g_cuv[1] = q_active
        g_slv.fill_(new_len)
        g2.replay()
        torch.cuda.synchronize()
        eo, el = paged_gqa_fwd_ref(
            g_qv[:q_active], kv, block_table=bt, seq_lens=g_slv,
            cu_seqlens_q=g_cuv, sliding_window=128, causal=True, return_lse=True,
        )
        _assert_close(g_outv[:q_active], eo, g_lsev[:q_active], el, f"CUDAGraph varlen D={head_dim} q={q_active} kv={new_len}")


@pytest.mark.parametrize("head_dim", [64, 128])
def test_bm64_persistent_multiwave_and_edge_paths(head_dim: int) -> None:
    """Exercise multi-wave persistent BM=64 cross-item parity, boundary/neg-bt/non-direct TMA & cp.async."""
    torch.manual_seed(4500 + head_dim)
    dev = torch.device("cuda")
    # Exceed single-wave persistent cap (592 for D=64, 296 for D=128) so CTAs loop >= 2 items
    b_size = 64
    h_kv = 16 if head_dim == 64 else 8
    h_q = h_kv * 6
    q_len = 7

    # 1. Heterogeneous multi-wave persistent loop: mixes seq_len=0, partial/odd tiles, and full tiles
    pattern = [0, 1, 17, 64, 65, 130, 256, 321]
    seq_list = [pattern[i % len(pattern)] for i in range(b_size)]
    sl = torch.tensor(seq_list, dtype=torch.int32, device=dev)
    max_seq = max(seq_list)

    for ps in (64, 16):
        max_blocks = (max_seq + ps - 1) // ps
        num_blocks = 1 + b_size * max_blocks
        kv = _make_unified_kv_cache(num_blocks, ps, h_kv, head_dim, dev)
        # Poison block 0 with NaNs; valid requests only reference blocks [1..num_blocks-1]
        perm = torch.randperm(num_blocks - 1, dtype=torch.int32, device=dev) + 1
        bt = perm.view(b_size, max_blocks).contiguous()
        q = torch.randn((b_size, q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4

        out, lse = paged_gqa_fwd(q, kv, block_table=bt, seq_lens=sl, causal=True, return_lse=True)
        # Validate representative subset covering every seq_len bucket (including 0, 1, 17, 64, 65, 130, 256, 321)
        idx_check = list(range(len(pattern))) + [b_size - 1 - k for k in range(len(pattern))]
        q_sub = q[idx_check]
        bt_sub = bt[idx_check]
        sl_sub = sl[idx_check]
        eo, el = paged_gqa_fwd_ref(q_sub, kv, block_table=bt_sub, seq_lens=sl_sub, causal=True, return_lse=True)
        _assert_close(out[idx_check], eo, lse[idx_check], el, f"BM64 persistent D={head_dim} P={ps}")

    # 2. Negative block_table entry + sm_scale=0.0 + non-direct TMA (P=128 > tma_rows=64) + cp.async (P=7)
    for ps in (16, 128, 7):
        b_small, q_small = 4, 5
        sl_s = torch.tensor([0, ps + 3, 2 * ps + 5, 130], dtype=torch.int32, device=dev)
        mb_s = (int(sl_s.max().item()) + ps - 1) // ps
        kv_s = _make_unified_kv_cache(1 + b_small * mb_s, ps, 2, head_dim, dev)
        bt_s = (torch.arange(b_small * mb_s, dtype=torch.int32, device=dev) + 1).view(b_small, mb_s).contiguous()
        if ps == 16 and mb_s >= 3:
            bt_s[3, 1] = -1  # negative entry inside active span -> exercises slow TMA path
        q_s = torch.randn((b_small, q_small, 12, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        scale = 0.0 if ps == 16 else None
        out_s, lse_s = paged_gqa_fwd(
            q_s, kv_s, block_table=bt_s, seq_lens=sl_s, sm_scale=scale, causal=True, return_lse=True,
        )
        eo_s, el_s = paged_gqa_fwd_ref(
            q_s, kv_s, block_table=bt_s, seq_lens=sl_s, sm_scale=scale, causal=True, return_lse=True,
        )
        _assert_close(out_s, eo_s, lse_s, el_s, f"BM64 edge D={head_dim} P={ps} scale={scale}")


def test_fail_fast_contracts_and_no_cutlass_import() -> None:
    """Verify strict Fail-Fast ValueErrors on invalid contracts and zero cutlass runtime import."""
    dev = torch.device("cuda")
    q = torch.randn((2, 4, 12, 64), dtype=torch.bfloat16, device=dev)
    kv = torch.randn((4, 2, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    kc = torch.randn((4, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    vc = torch.randn((4, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    bt = torch.ones((2, 2), dtype=torch.int32, device=dev)
    sl = torch.tensor([16, 16], dtype=torch.int32, device=dev)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=dev)
    lse = torch.empty((2, 4, 12), dtype=torch.float32, device=dev)

    # Unsupported head_dim
    with pytest.raises(ValueError):
        paged_gqa_fwd(
            torch.randn((2, 4, 12, 96), dtype=torch.bfloat16, device=dev),
            torch.randn((4, 2, 16, 2, 96), dtype=torch.bfloat16, device=dev),
            block_table=bt, seq_lens=sl,
        )

    # Wrong dtype (fp16)
    with pytest.raises(ValueError):
        paged_gqa_fwd(q.half(), kv.half(), block_table=bt, seq_lens=sl)

    # Both kv_cache and k_cache/v_cache passed
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, kv, k_cache=kc, v_cache=vc, block_table=bt, seq_lens=sl)

    # Neither kv_cache nor k_cache/v_cache passed
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, block_table=bt, seq_lens=sl)

    # 4D q with cu_seqlens_q
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, kv, block_table=bt, seq_lens=sl, cu_seqlens_q=cu)

    # H_q not divisible by H_kv
    with pytest.raises(ValueError):
        paged_gqa_fwd(
            torch.randn((2, 4, 5, 64), dtype=torch.bfloat16, device=dev),
            kv, block_table=bt, seq_lens=sl,
        )

    # out_lse when return_lse=False
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, kv, block_table=bt, seq_lens=sl, return_lse=False, out_lse=lse)

    # Unaligned block_stride (not multiple of 8 elements / 16B)
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, kv, block_table=bt, seq_lens=sl, block_stride=kv.stride(0) + 4)

    # Non-divisible 3D uniform q
    with pytest.raises(ValueError):
        paged_gqa_fwd(
            torch.randn((7, 12, 64), dtype=torch.bfloat16, device=dev),
            kv, block_table=bt, seq_lens=sl,
        )

    # FP8 fail-fast contracts: scales forbidden on BF16, dtype mismatch, unaligned FP8 block_stride, bad scale tensor
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, kv, block_table=bt, seq_lens=sl, k_scale=1.0)
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, kv, block_table=bt, seq_lens=sl, v_scale=0.5)
    kv_fp8 = kv.to(torch.float8_e4m3fn)
    kc_fp8 = kc.to(torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, k_cache=kc_fp8, v_cache=vc, block_table=bt, seq_lens=sl)
    with pytest.raises(ValueError):
        paged_gqa_fwd(q, kv_fp8, block_table=bt, seq_lens=sl, block_stride=kv_fp8.stride(0) + 8)
    with pytest.raises(ValueError):
        paged_gqa_fwd(
            q, kv_fp8, block_table=bt, seq_lens=sl,
            k_scale=torch.ones((2,), dtype=torch.float32, device=dev),
        )
    with pytest.raises(ValueError):
        paged_gqa_fwd(
            q, kv_fp8, block_table=bt, seq_lens=sl,
            v_scale=torch.ones((), dtype=torch.bfloat16, device=dev),
        )

    # Runtime zero-cutlass check
    assert "cutlass" not in sys.modules, "Runtime paged_gqa_fwd must never import cutlass"


def _make_unified_kv_cache_fp8(
    num_blocks: int,
    page_size: int,
    h_kv: int,
    head_dim: int,
    dev: torch.device,
    *,
    block_stride: int | None = None,
    as_uint8: bool = False,
) -> torch.Tensor:
    """Create unified `[num_blocks, 2, page_size, H_kv, D]` FP8 E4M3 cache with NaN-poisoned (0x7F) block 0 & padding."""
    compact = 2 * page_size * h_kv * head_dim
    stride_e = compact if block_stride is None else block_stride
    assert stride_e >= compact and (stride_e % 16) == 0

    data = (torch.randn((num_blocks, 2, page_size, h_kv, head_dim), dtype=torch.float32, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    pool = torch.full((num_blocks, stride_e), 0x7F, dtype=torch.uint8, device=dev)
    pool[:, :compact].copy_(data.view(torch.uint8).reshape(num_blocks, compact))
    if num_blocks > 0:
        pool[0].fill_(0x7F)  # FP8 E4M3 NaN in block 0 padding sink!
    out = pool[:, :compact].view(num_blocks, 2, page_size, h_kv, head_dim)
    return out if as_uint8 else out.view(torch.float8_e4m3fn)


def _make_split_kv_cache_fp8(
    num_blocks: int,
    page_size: int,
    h_kv: int,
    head_dim: int,
    dev: torch.device,
    *,
    block_stride: int | None = None,
    as_uint8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create separated `(k_cache, v_cache)` FP8 E4M3 pools with NaN-poisoned (0x7F) block 0 & padding."""
    compact = page_size * h_kv * head_dim
    stride_e = compact if block_stride is None else block_stride
    assert stride_e >= compact and (stride_e % 16) == 0

    k_data = (torch.randn((num_blocks, page_size, h_kv, head_dim), dtype=torch.float32, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    v_data = (torch.randn((num_blocks, page_size, h_kv, head_dim), dtype=torch.float32, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    k_pool = torch.full((num_blocks, stride_e), 0x7F, dtype=torch.uint8, device=dev)
    v_pool = torch.full((num_blocks, stride_e), 0x7F, dtype=torch.uint8, device=dev)
    k_pool[:, :compact].copy_(k_data.view(torch.uint8).reshape(num_blocks, compact))
    v_pool[:, :compact].copy_(v_data.view(torch.uint8).reshape(num_blocks, compact))
    if num_blocks > 0:
        k_pool[0].fill_(0x7F)
        v_pool[0].fill_(0x7F)
    kc = k_pool[:, :compact].view(num_blocks, page_size, h_kv, head_dim)
    vc = v_pool[:, :compact].view(num_blocks, page_size, h_kv, head_dim)
    return (kc, vc) if as_uint8 else (kc.view(torch.float8_e4m3fn), vc.view(torch.float8_e4m3fn))


@pytest.mark.parametrize("head_dim", [64, 128])
def test_fp8_e4m3_uniform_varlen_splitkv_and_scales(head_dim: int) -> None:
    """Verify FP8 E4M3 paged_gqa_fwd across BM=64 persistent, BM=128 prefill, varlen, Split-KV,
    non-pow2 cp.async, neg block_table, NaN window isolation, uint8 views, and float/tensor k_scale & v_scale."""
    torch.manual_seed(5100 + head_dim)
    dev = torch.device("cuda")

    # 1. Uniform & DSpark hot shapes + Split-KV + non-pow2 page_size + BM=128 + float/tensor scales + uint8 view
    cases = [
        (12, 2, 7, 16, [0, 1, 7, 63, 64, 129, 2500], 2048, True, True, True, False, 1.35, 0.72),
        (12, 2, 7, 64, [0, 5, 64, 128, 3000], 2048, False, False, True, True, None, None),
        (96, 16, 7, 64, [0, 1, 65, 2200], 2048, True, True, False, False, 0.85, 1.4),
        # Split-KV (B=1, large seq_len) with CUDA scalar tensor scales
        (12, 2, 1, 16, [4096], 2048, True, True, True, False, "tensor_0d", "tensor_1d"),
        (12, 2, 1, 64, [4096], None, True, False, False, True, "tensor_1d", "tensor_0d"),
        # BM=128 (Q*gqa > 64) + non-direct TMA (P=128) + cp.async (P=1, 7, 12)
        (16, 2, 9, 16, [3, 64, 257], 63, True, True, False, False, 0.6, 1.8),
        (12, 2, 4, 128, [0, 130, 260], 200, True, True, True, False, 1.1, 0.9),
        (12, 2, 3, 1, [0, 1, 5, 70], 0, True, True, True, False, 0.5, 2.0),
        (12, 2, 4, 7, [0, 2, 13, 140], -1, False, False, False, False, 1.25, 0.75),
        (6, 2, 2, 12, [0, 11, 12, 13, 150], 25, True, True, True, True, "tensor_0d", 1.15),
        # Q=6 (M=36, kHasHi=false on Warp 2) with B=1 Split-KV & W=2048 disjoint partial tail
        (96, 16, 6, 16, [4096], 2048, True, True, True, False, 1.0, 1.0),
        (96, 16, 6, 64, [4096], 2048, True, True, True, False, 0.9, 1.1),
    ]
    for h_q, h_kv, q_len, ps, sl_list, sw, causal, use_4d, use_uni, as_u8, ks_spec, vs_spec in cases:
        bt, num_blocks = _make_block_table(sl_list, ps, dev)
        sl_t = torch.tensor(sl_list, dtype=torch.int32, device=dev)
        b_size = len(sl_list)
        q_4d = torch.randn((b_size, q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        q_in = q_4d if use_4d else q_4d.reshape(b_size * q_len, h_q, head_dim)

        def _make_sc(spec, val):
            if spec == "tensor_0d":
                return torch.tensor(val, dtype=torch.float32, device=dev)
            if spec == "tensor_1d":
                return torch.tensor([val], dtype=torch.float32, device=dev)
            return spec

        ks = _make_sc(ks_spec, 1.15)
        vs = _make_sc(vs_spec, 0.82)
        if use_uni:
            kv = _make_unified_kv_cache_fp8(num_blocks, ps, h_kv, head_dim, dev, as_uint8=as_u8)
            out, lse = paged_gqa_fwd(
                q_in, kv, block_table=bt, seq_lens=sl_t, k_scale=ks, v_scale=vs,
                sliding_window=sw, causal=causal, return_lse=True,
            )
            eo, el = paged_gqa_fwd_ref(
                q_in, kv, block_table=bt, seq_lens=sl_t, k_scale=ks, v_scale=vs,
                sliding_window=sw, causal=causal, return_lse=True,
            )
        else:
            kc, vc = _make_split_kv_cache_fp8(num_blocks, ps, h_kv, head_dim, dev, as_uint8=as_u8)
            out, lse = paged_gqa_fwd(
                q_in, k_cache=kc, v_cache=vc, block_table=bt, seq_lens=sl_t, k_scale=ks, v_scale=vs,
                sliding_window=sw, causal=causal, return_lse=True,
            )
            eo, el = paged_gqa_fwd_ref(
                q_in, k_cache=kc, v_cache=vc, block_table=bt, seq_lens=sl_t, k_scale=ks, v_scale=vs,
                sliding_window=sw, causal=causal, return_lse=True,
            )
        tag = f"FP8 D={head_dim} H={h_q}/{h_kv} Q={q_len} P={ps} W={sw} causal={causal} u8={as_u8}"
        _assert_close(out, eo, lse, el, tag, **_FP8_TOL)

    # 2. Multi-wave persistent BM=64 (B=64 > wave cap) + explicit block_stride padding + negative block_table
    b_mw, h_kv_mw = 64, (16 if head_dim == 64 else 8)
    h_q_mw, q_mw, ps_mw = h_kv_mw * 6, 7, 16
    pat = [0, 1, 17, 64, 65, 130, 256, 321]
    sl_mw = torch.tensor([pat[i % len(pat)] for i in range(b_mw)], dtype=torch.int32, device=dev)
    mb_mw = (max(pat) + ps_mw - 1) // ps_mw
    nb_mw = 1 + b_mw * mb_mw
    extra_stride = 2 * ps_mw * h_kv_mw * head_dim + 64
    kv_mw = _make_unified_kv_cache_fp8(nb_mw, ps_mw, h_kv_mw, head_dim, dev, block_stride=extra_stride)
    bt_mw = (torch.randperm(nb_mw - 1, dtype=torch.int32, device=dev) + 1).view(b_mw, mb_mw).contiguous()
    bt_mw[7, 2] = -1  # negative entry inside active span
    q_mw_t = torch.randn((b_mw, q_mw, h_q_mw, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    out_mw, lse_mw = paged_gqa_fwd(
        q_mw_t, kv_mw, block_table=bt_mw, seq_lens=sl_mw, k_scale=0.9, v_scale=1.2,
        block_stride=extra_stride, causal=True, return_lse=True,
    )
    idx_chk = list(range(len(pat))) + [b_mw - 1 - k for k in range(len(pat))]
    eo_mw, el_mw = paged_gqa_fwd_ref(
        q_mw_t[idx_chk], kv_mw, block_table=bt_mw[idx_chk], seq_lens=sl_mw[idx_chk],
        k_scale=0.9, v_scale=1.2, block_stride=extra_stride, causal=True, return_lse=True,
    )
    _assert_close(out_mw[idx_chk], eo_mw, lse_mw[idx_chk], el_mw, f"FP8 persistent D={head_dim}", **_FP8_TOL)

    # 3. Varlen Prefill + Mixed + out-of-window NaN isolation (seq_len=8192, W=128)
    cu_q = torch.tensor([0, 0, 7, 7 + 45, 7 + 45 + 1], dtype=torch.int32, device=dev)
    sl_v = torch.tensor([0, 128, 300, 8192], dtype=torch.int32, device=dev)
    bt_v, nb_v = _make_block_table([0, 128, 300, 8192], 16, dev)
    bt_v[3, :500] = 0  # point out-of-window blocks to NaN-poisoned block 0!
    kv_v = _make_unified_kv_cache_fp8(nb_v, 16, 2, head_dim, dev)
    q_v = torch.randn((int(cu_q[-1].item()), 12, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    out_v, lse_v = paged_gqa_fwd(
        q_v, kv_v, block_table=bt_v, seq_lens=sl_v, cu_seqlens_q=cu_q,
        k_scale=1.1, v_scale=0.95, sliding_window=128, causal=True, return_lse=True,
    )
    eo_v, el_v = paged_gqa_fwd_ref(
        q_v, kv_v, block_table=bt_v, seq_lens=sl_v, cu_seqlens_q=cu_q,
        k_scale=1.1, v_scale=0.95, sliding_window=128, causal=True, return_lse=True,
    )
    _assert_close(out_v, eo_v, lse_v, el_v, f"FP8 varlen+SWA-NaN D={head_dim}", **_FP8_TOL)

    # 4. Exhaustive finite FP8 E4M3 bit patterns (subnormals 0x01..0x07, +-0.0, normals up to +-448.0)
    finite_bytes = torch.tensor(
        [b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8, device=dev
    )
    kv_bits = torch.zeros((2, 2, 16, 2, head_dim), dtype=torch.uint8, device=dev)
    n_elems = 16 * 2 * head_dim
    rep = finite_bytes.repeat((n_elems + finite_bytes.numel() - 1) // finite_bytes.numel())[:n_elems]
    kv_bits[1, 0].copy_(rep.view(16, 2, head_dim))
    kv_bits[1, 1].copy_(rep.flip(0).view(16, 2, head_dim))
    kv_bits[0].fill_(0x7F)
    q_bits = torch.randn((1, 4, 4, head_dim), dtype=torch.bfloat16, device=dev) * 0.01
    bt_bits = torch.tensor([[1]], dtype=torch.int32, device=dev)
    sl_bits = torch.tensor([16], dtype=torch.int32, device=dev)
    out_b, lse_b = paged_gqa_fwd(
        q_bits, kv_bits.view(torch.float8_e4m3fn), block_table=bt_bits, seq_lens=sl_bits,
        k_scale=0.01, v_scale=0.01, causal=True, return_lse=True,
    )
    eo_b, el_b = paged_gqa_fwd_ref(
        q_bits, kv_bits.view(torch.float8_e4m3fn), block_table=bt_bits, seq_lens=sl_bits,
        k_scale=0.01, v_scale=0.01, causal=True, return_lse=True,
    )
    _assert_close(out_b, eo_b, lse_b, el_b, f"FP8 all-254-finite-codes D={head_dim}", **_FP8_TOL)

    # 5. Spiky late-tile logits (exercises delta=3.0 delayed rescale & deferred alpha without E4M3 overflow)
    b_sp, q_sp, h_q_sp, h_kv_sp, ps_sp = 2, 6, 12, 2, 16
    sl_sp = torch.tensor([512, 320], dtype=torch.int32, device=dev)
    bt_sp, nb_sp = _make_block_table([512, 320], ps_sp, dev)
    kv_sp = _make_unified_kv_cache_fp8(nb_sp, ps_sp, h_kv_sp, head_dim, dev)
    q_sp_t = torch.randn((b_sp, q_sp, h_q_sp, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    # Align a late-tile key vector with q_sp_t[0, 0, 0] so the dot product jumps > +3 log2 units mid-sequence
    late_blk = int(bt_sp[0, 24].item())
    kv_sp_f = kv_sp.to(torch.float32)
    kv_sp_f[late_blk, 0, 3, 0, :] = q_sp_t[0, 0, 0].float() * 2.5
    kv_sp = kv_sp_f.to(torch.float8_e4m3fn)
    out_sp, lse_sp = paged_gqa_fwd(
        q_sp_t, kv_sp, block_table=bt_sp, seq_lens=sl_sp, causal=True, return_lse=True,
    )
    eo_sp, el_sp = paged_gqa_fwd_ref(
        q_sp_t, kv_sp, block_table=bt_sp, seq_lens=sl_sp, causal=True, return_lse=True,
    )
    _assert_close(out_sp, eo_sp, lse_sp, el_sp, f"FP8 spiky delayed-rescale D={head_dim}", **_FP8_TOL)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_fp8_e4m3_insert_then_paged_gqa_roundtrip_and_cuda_graph(head_dim: int) -> None:
    """E2E DSpark SWA FP8 roundtrip: write via paged_kv_cache_insert(copy_fp8/fused_fp8)
    and read via paged_gqa_fwd(fp8_e4m3), plus Full CUDA Graph replay mutating seq_lens & scales."""
    torch.manual_seed(5200 + head_dim)
    dev = torch.device("cuda")
    b_size, q_len, h_q, h_kv, ps = 4, 7, 12, 2, 16
    ctx_len = 80
    total_seq = ctx_len + q_len
    bt, num_blocks = _make_block_table([total_seq] * b_size, ps, dev)

    kv_cache = torch.full((num_blocks, 2, ps, h_kv, head_dim), 0x7F, dtype=torch.uint8, device=dev).view(
        torch.float8_e4m3fn
    )
    ks_t = torch.tensor(0.25, dtype=torch.float32, device=dev)
    vs_t = torch.tensor(0.35, dtype=torch.float32, device=dev)

    # Write context + query tokens via fused_fp8 (K-RMSNorm + RoPE + FP8 quantize)
    k_norm_w = torch.randn((head_dim,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    cos_sin = torch.randn((256, head_dim), dtype=torch.bfloat16, device=dev)
    cos_sin = cos_sin / (cos_sin.float().norm(dim=-1, keepdim=True).to(torch.bfloat16) + 1e-3)

    all_slots: list[int] = []
    all_pos: list[int] = []
    for b in range(b_size):
        for pos in range(total_seq):
            pb = int(bt[b, pos // ps].item())
            all_slots.append(pb * ps + (pos % ps))
            all_pos.append(pos)
    slot_t = torch.tensor(all_slots, dtype=torch.int32, device=dev)
    pos_t = torch.tensor(all_pos, dtype=torch.int32, device=dev)
    k_src = torch.randn((b_size * total_seq, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    v_src = torch.randn((b_size * total_seq, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5

    paged_kv_cache_insert(
        k_src, v_src, kv_cache, slot_t,
        k_norm_weight=k_norm_w, rms_norm_eps=1e-6, positions=pos_t, cos_sin_cache=cos_sin,
        is_neox=True, k_cache_scale=ks_t, v_cache_scale=vs_t,
    )

    q_buf = torch.randn((b_size, q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    sl_buf = torch.full((b_size,), total_seq, dtype=torch.int32, device=dev)
    out_buf = torch.empty_like(q_buf)
    lse_buf = torch.empty((b_size, q_len, h_q), dtype=torch.float32, device=dev)

    # Eager check + warmup
    paged_gqa_fwd(
        q_buf, kv_cache, block_table=bt, seq_lens=sl_buf, k_scale=ks_t, v_scale=vs_t,
        sliding_window=2048, causal=True, return_lse=True, out=out_buf, out_lse=lse_buf,
    )
    eo, el = paged_gqa_fwd_ref(
        q_buf, kv_cache, block_table=bt, seq_lens=sl_buf, k_scale=ks_t, v_scale=vs_t,
        sliding_window=2048, causal=True, return_lse=True,
    )
    _assert_close(out_buf, eo, lse_buf, el, f"FP8 insert->read eager D={head_dim}", **_FP8_TOL)
    torch.cuda.synchronize()

    # Full CUDA Graph capture & replay with in-place mutation of q, seq_lens, k_scale, and v_scale
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        paged_gqa_fwd(
            q_buf, kv_cache, block_table=bt, seq_lens=sl_buf, k_scale=ks_t, v_scale=vs_t,
            sliding_window=2048, causal=True, return_lse=True, out=out_buf, out_lse=lse_buf,
        )
    clear_workspaces()

    for new_sl, new_ks, new_vs in (([0, 7, 64, total_seq], 0.4, 0.6), ([total_seq, 1, 16, 48], 1.2, 0.25)):
        q_buf.copy_(torch.randn_like(q_buf) * 0.4)
        sl_buf.copy_(torch.tensor(new_sl, dtype=torch.int32, device=dev))
        ks_t.fill_(new_ks)
        vs_t.fill_(new_vs)
        g.replay()
        torch.cuda.synchronize()
        eo, el = paged_gqa_fwd_ref(
            q_buf, kv_cache, block_table=bt, seq_lens=sl_buf, k_scale=ks_t, v_scale=vs_t,
            sliding_window=2048, causal=True, return_lse=True,
        )
        _assert_close(out_buf, eo, lse_buf, el, f"FP8 CUDAGraph D={head_dim} sl={new_sl} ks={new_ks}", **_FP8_TOL)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
def test_d64_split_reduce_odd_rows_and_adjacent_empty_varlen(kv_dtype: str) -> None:
    """Regression for D=64 num_splits>2 warp shuffle mask:
    - Odd T*H_q (half-warp early exit at cap_rows / active_rows)
    - Even and odd H_q with seq_len==0 rows adjacent to valid rows (half-warp early exit at !isfinite)
    - Mixed-length varlen [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    """
    torch.manual_seed(6100 + (1 if kv_dtype == "fp8" else 0))
    dev = torch.device("cuda")
    head_dim = 64
    tol = _FP8_TOL if kv_dtype == "fp8" else {}

    def _make_kv(num_blocks: int, ps: int, h_kv: int) -> torch.Tensor:
        if kv_dtype == "fp8":
            return _make_unified_kv_cache_fp8(num_blocks, ps, h_kv, head_dim, dev)
        return _make_unified_kv_cache(num_blocks, ps, h_kv, head_dim, dev)

    # 1. Odd T*H_q with D=64, num_splits > 2 (uniform)
    for b_size, q_len, h_q, h_kv, sl_list in (
        (1, 1, 1, 1, [4096]),             # T*H_q = 1 (odd), num_splits=32
        (1, 3, 1, 1, [4096]),             # T*H_q = 3 (odd)
        (1, 1, 3, 1, [4096]),             # T*H_q = 3 (odd)
        (2, 1, 1, 1, [0, 4096]),          # even T*H_q=2, seq_len=0 row 0 adjacent to valid row 1 in warp 0!
        (2, 1, 3, 1, [0, 4096]),          # even T*H_q=6, seq_len=0 row 2 adjacent to valid row 3 in warp 1!
        (4, 1, 2, 1, [0, 4096, 0, 2049]), # even H_q=2, alternating seq_len=0 and valid rows
        (3, 1, 1, 1, [4096, 0, 2049]),    # odd T*H_q=3 with middle seq_len=0
    ):
        ps = 64
        bt, nb = _make_block_table(sl_list, ps, dev)
        kv = _make_kv(nb, ps, h_kv)
        sl_t = torch.tensor(sl_list, dtype=torch.int32, device=dev)
        q = torch.randn((b_size, q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        out, lse = paged_gqa_fwd(q, kv, block_table=bt, seq_lens=sl_t, causal=True, return_lse=True)
        eo, el = paged_gqa_fwd_ref(q, kv, block_table=bt, seq_lens=sl_t, causal=True, return_lse=True)
        _assert_close(out, eo, lse, el, f"D64 split-reduce {kv_dtype} B={b_size} Q={q_len} H={h_q} sl={sl_list}", **tol)

    # 2. Mixed-length varlen with seq_len=0 adjacent to valid rows & boundary lengths
    mixed_kv = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    mixed_q = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    cu_list = [0]
    for ql in mixed_q:
        cu_list.append(cu_list[-1] + ql)
    cu_q = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    sl_m = torch.tensor(mixed_kv, dtype=torch.int32, device=dev)
    ps = 64
    bt_m, nb_m = _make_block_table(mixed_kv, ps, dev)
    for h_q, h_kv in ((1, 1), (2, 1), (3, 1), (6, 2)):
        kv_m = _make_kv(nb_m, ps, h_kv)
        q_m = torch.randn((cu_list[-1], h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        out_m, lse_m = paged_gqa_fwd(
            q_m, kv_m, block_table=bt_m, seq_lens=sl_m, cu_seqlens_q=cu_q,
            max_q_len=1, causal=True, return_lse=True,
        )
        eo_m, el_m = paged_gqa_fwd_ref(
            q_m, kv_m, block_table=bt_m, seq_lens=sl_m, cu_seqlens_q=cu_q,
            max_q_len=1, causal=True, return_lse=True,
        )
        _assert_close(out_m, eo_m, lse_m, el_m, f"D64 varlen mixed {kv_dtype} H={h_q}/{h_kv}", **tol)
        # Verify seq_len=0 row 0 is exact 0 / -inf
        assert (out_m[0] == 0).all() and torch.isneginf(lse_m[0]).all()


@pytest.mark.parametrize("head_dim", [64, 128])
def test_pdl_chained_decode_and_aux_stream_stress(head_dim: int) -> None:
    """Stress back-to-back PDL-chained paged_gqa_fwd (Split-KV & varlen, BM=64 & BM=128)
    plus concurrent high-priority aux_stream contention (priority=-1)."""
    torch.manual_seed(6200 + head_dim)
    dev = torch.device("cuda")
    h_q, h_kv, ps = 12, 2, 64

    # 1. Back-to-back PDL chain: Stage 1 (Split-KV B=1, Q=6) -> Stage 2 -> next paged_gqa_fwd
    #    consuming the previous output directly as Q (exercises pdl_wait + tcgen05_dealloc -> pdl_launch_dependents)
    sl_list = [4096]
    bt, nb = _make_block_table(sl_list, ps, dev)
    kv = _make_unified_kv_cache(nb, ps, h_kv, head_dim, dev)
    sl_t = torch.tensor(sl_list, dtype=torch.int32, device=dev)
    q0 = torch.randn((1, 6, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4

    # Reference 4-step chain
    ref_cur = q0
    for _ in range(4):
        ref_cur = paged_gqa_fwd_ref(ref_cur, kv, block_table=bt, seq_lens=sl_t, sliding_window=2048, causal=True)

    # Back-to-back GPU PDL chain (both eager and under high-priority aux_stream contention)
    aux_stream = torch.cuda.Stream(priority=-1)
    main_stream = torch.cuda.Stream()
    a_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
    b_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)

    # Also test varlen BM=128 chain
    q_var = torch.randn((16, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    cu_v = torch.tensor([0, 16], dtype=torch.int32, device=dev)
    ref_var = paged_gqa_fwd_ref(
        q_var, kv, block_table=bt, seq_lens=sl_t, cu_seqlens_q=cu_v, sliding_window=2048, causal=True
    )

    main_stream.wait_stream(torch.cuda.current_stream())
    aux_stream.wait_stream(torch.cuda.current_stream())
    for _ in range(12):
        with torch.cuda.stream(aux_stream):
            _ = torch.matmul(a_aux, b_aux)
        with torch.cuda.stream(main_stream):
            cur = q0
            for _ in range(4):
                cur = paged_gqa_fwd(cur, kv, block_table=bt, seq_lens=sl_t, sliding_window=2048, causal=True)
            got_var = paged_gqa_fwd(
                q_var, kv, block_table=bt, seq_lens=sl_t, cu_seqlens_q=cu_v, sliding_window=2048, causal=True
            )
    torch.cuda.synchronize()
    _assert_close(cur, ref_cur, None, None, f"PDL chain+aux D={head_dim} BM64", abs_tol=3.0e-2)
    _assert_close(got_var, ref_var, None, None, f"PDL chain+aux D={head_dim} varlen BM128")
