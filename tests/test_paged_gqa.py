"""GPU E2E verification suite for `paged_gqa_fwd` (Standard Paged GQA & Sliding-Window Attention).

Covers:
1. Both AOT specializations (`head_dim=64` and `head_dim=128`, BF16 Q/K/V/Out, FP32 LSE).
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


def _assert_close(
    got_out: torch.Tensor,
    ref_out: torch.Tensor,
    got_lse: torch.Tensor | None,
    ref_lse: torch.Tensor | None,
    label: str,
    *,
    cos_tol: float = 0.9995,
    abs_tol: float = 2.0e-2,
    lse_tol: float = 1.5e-2,
) -> None:
    assert got_out.shape == ref_out.shape and got_out.dtype == torch.bfloat16, f"{label}: out shape/dtype mismatch"
    assert not torch.isnan(got_out).any(), f"{label}: NaN in output"
    assert not torch.isinf(got_out).any(), f"{label}: Inf in output"
    cos = _cos_sim(got_out, ref_out)
    err = _max_abs(got_out, ref_out)
    assert cos > cos_tol, f"{label}: cos={cos:.6f} <= {cos_tol}"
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

    # Runtime zero-cutlass check
    assert "cutlass" not in sys.modules, "Runtime paged_gqa_fwd must never import cutlass"
