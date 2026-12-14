"""GPU E2E verification suite for `varlen_mha_fwd` (Variable-Length Bidirectional & Causal FlashAttention).

Covers:
1. Both AOT specializations (`head_dim in {64, 128}`, BF16, FP32 accumulation) in both
   bidirectional (`is_causal=False`) and bottom-right causal (`is_causal=True`) modes.
2. Single-sequence (`B == 1` zero-PDL/zero-atomic fast path) and multi-sequence packed varlen
   (`B > 1` PDL tile builder + dynamic atomic work stealing) with `BM=256, BN=128` Dual-Q Ping-Pong.
3. Full MHA (`H_q == H_kv`) and GQA (`H_q % H_kv == 0`: `12/2`, `16/4`, `32/8`, `8/1`).
4. Direct zero-copy non-contiguous strided views:
   - `wqkv.view(T, 3, H, D).unbind(1)`
   - `[T, H, 3, D]` slices
   - `[H, T, D].transpose(0, 1)`
   - Non-contiguous preallocated `out=` views.
5. Cross-sequence NaN isolation torture tests (poisoning neighbor sequences and padded tail
   tokens with NaN, verifying zero leakage across sequence boundaries).
6. Edge cases: `T_q=0`, `B=0`, `T_k=0`, empty sequences inside batch `[0, 0, 17, 17, 130, 130]`,
   odd lengths (`1, 3, 7, 16, 63, 64, 65, 127, 128, 129, 255, 256, 257, 576, 1025`),
   cross-attention (`seqlen_q != seqlen_k`, including `seqlen_q > seqlen_k` causal with all-empty
   Q0 half!), large logit-jump online-softmax rescaling, explicit vs 0 `max_seqlen_q`/`max_seqlen_k`.
7. Full CUDA Graph capture & replay with mutated `cu_seqlens` and `clear_workspaces()`.
8. Fail-fast contract checks and zero-`cutlass` runtime import check.
"""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import torch

from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.api._varlen_mha import varlen_mha_fwd


def _varlen_mha_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None = None,
    sm_scale: float | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Exact FP32 reference for variable-length MHA/GQA with bottom-right causal mask."""
    t_q, h_q, d = q.shape
    h_kv = k.size(1)
    gqa = h_q // h_kv
    scale = (1.0 / math.sqrt(d)) if sm_scale is None else float(sm_scale)
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_q if cu_seqlens_k is None else cu_seqlens_k.tolist()
    b_size = len(cu_q) - 1

    out = torch.zeros((t_q, h_q, d), dtype=torch.float32, device=q.device)
    for b in range(b_size):
        qs, qe = cu_q[b], cu_q[b + 1]
        ks, ke = cu_k[b], cu_k[b + 1]
        sq = qe - qs
        sk = ke - ks
        if sq <= 0 or sk <= 0:
            continue
        qb = q[qs:qe].float().transpose(0, 1)  # [H_q, sq, D]
        kb = k[ks:ke].float().transpose(0, 1)  # [H_kv, sk, D]
        vb = v[ks:ke].float().transpose(0, 1)  # [H_kv, sk, D]
        if gqa > 1:
            kb = kb.repeat_interleave(gqa, dim=0)
            vb = vb.repeat_interleave(gqa, dim=0)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale  # [H_q, sq, sk]
        if is_causal:
            q_idx = torch.arange(sq, device=q.device).unsqueeze(1)
            k_idx = torch.arange(sk, device=q.device).unsqueeze(0)
            valid = k_idx <= (q_idx + (sk - sq))
            scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
            row_has_valid = valid.any(dim=1)  # [sq]
            probs = torch.softmax(scores, dim=-1)
            probs = torch.where(row_has_valid.view(1, sq, 1), probs, torch.zeros_like(probs))
        else:
            probs = torch.softmax(scores, dim=-1)
        ob = torch.matmul(probs, vb)  # [H_q, sq, D]
        out[qs:qe] = ob.transpose(0, 1)
    return out.to(torch.bfloat16)


def _assert_close(got: torch.Tensor, ref: torch.Tensor, label: str, *, abs_tol: float = 1.5e-2) -> None:
    assert got.shape == ref.shape and got.dtype == torch.bfloat16, f"{label}: shape/dtype mismatch"
    assert not torch.isnan(got).any(), f"{label}: NaN detected"
    assert not torch.isinf(got).any(), f"{label}: Inf detected"
    if got.numel() == 0:
        return
    gf, rf = got.float().flatten(), ref.float().flatten()
    max_abs = (gf - rf).abs().max().item()
    gn, rn = gf.norm().item(), rf.norm().item()
    cos = 1.0 if (gn == 0.0 and rn == 0.0) else torch.nn.functional.cosine_similarity(gf, rf, dim=0).item()
    assert max_abs <= abs_tol, f"{label}: max_abs={max_abs:.6f} > {abs_tol}"
    assert cos > 0.99999, f"{label}: cos={cos:.8f} <= 0.99999"


def _make_cu(lens: list[int], dev: torch.device) -> torch.Tensor:
    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    return torch.tensor(cu, dtype=torch.int32, device=dev)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_core_mha_and_gqa_both_paths(head_dim: int, is_causal: bool) -> None:
    """Test BM=128 small-grid and BM=256 Dual-Q Ping-Pong across MHA & GQA shapes."""
    torch.manual_seed(4000 + head_dim * 2 + int(is_causal))
    dev = torch.device("cuda")

    # (h_q, h_kv, seq_lens, max_seqlen_q_hint)
    cases = [
        # Single-image small & medium (triggers BM=128)
        (12, 12, [256], 0),
        (12, 12, [576], 576),
        (12, 12, [1024], 0),
        # Multi-image packed varlen (triggers BM=256 Dual-Q Ping-Pong)
        (12, 12, [256, 576, 1024, 1792], 0),
        (12, 12, [576] * 8, 576),
        (16, 16, [256] * 12, 0),
        # Explicit small max_seqlen_q <= 128 (forces BM=128)
        (12, 12, [64, 128, 33, 97, 127], 128),
        # GQA ratios: 6, 4, 8, 1
        (12, 2, [129, 257, 513, 777], 0),
        (16, 4, [65, 255, 512, 1025], 0),
        (32, 8, [512, 1024], 1024),
        (8, 1, [63, 193, 385], 0),
        (1, 1, [130, 260], 0),
    ]

    for h_q, h_kv, lens, max_q in cases:
        t = sum(lens)
        cu = _make_cu(lens, dev)
        q = torch.randn((t, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn((t, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn((t, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5

        out = varlen_mha_fwd(q, k, v, cu, max_seqlen_q=max_q, is_causal=is_causal)
        ref = _varlen_mha_ref(q, k, v, cu, is_causal=is_causal)
        _assert_close(out, ref, f"D={head_dim} causal={is_causal} H={h_q}/{h_kv} lens={lens}")


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_non_contiguous_strided_qkv_and_out(head_dim: int, is_causal: bool) -> None:
    """Zero-copy non-contiguous strided Q/K/V and Out views."""
    torch.manual_seed(4100 + head_dim * 2 + int(is_causal))
    dev = torch.device("cuda")

    lens = [65, 257, 576, 1024]
    t = sum(lens)
    h = 12
    cu = _make_cu(lens, dev)

    # 1. wqkv.view(T, 3, H, D).unbind(1)
    wqkv = torch.randn((t, 3, h, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    q1, k1, v1 = wqkv.unbind(1)
    assert not q1.is_contiguous() and q1.stride() == (3 * h * head_dim, head_dim, 1)
    out1 = varlen_mha_fwd(q1, k1, v1, cu, is_causal=is_causal)
    ref1 = _varlen_mha_ref(q1, k1, v1, cu, is_causal=is_causal)
    _assert_close(out1, ref1, f"wqkv_unbind D={head_dim} causal={is_causal}")

    # 2. [T, H, 3, D] slices
    qkv_th3d = torch.randn((t, h, 3, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    q2, k2, v2 = qkv_th3d[:, :, 0, :], qkv_th3d[:, :, 1, :], qkv_th3d[:, :, 2, :]
    assert not q2.is_contiguous() and q2.stride() == (3 * h * head_dim, 3 * head_dim, 1)
    out_buf2 = torch.full((t, h, 2, head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    out_view2 = out_buf2[:, :, 0, :]
    ret2 = varlen_mha_fwd(q2, k2, v2, cu, is_causal=is_causal, out=out_view2)
    assert ret2.data_ptr() == out_view2.data_ptr()
    ref2 = _varlen_mha_ref(q2, k2, v2, cu, is_causal=is_causal)
    _assert_close(out_view2, ref2, f"th3d_slice D={head_dim} causal={is_causal}")
    assert torch.isnan(out_buf2[:, :, 1, :]).all(), "sibling out slice was clobbered"

    # 3. [H, T, D].transpose(0, 1) (tok_stride < head_stride!)
    q_htd = torch.randn((h, t, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    k_htd = torch.randn((h, t, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    v_htd = torch.randn((h, t, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    q3, k3, v3 = q_htd.transpose(0, 1), k_htd.transpose(0, 1), v_htd.transpose(0, 1)
    assert q3.stride() == (head_dim, t * head_dim, 1)
    out_htd = torch.empty((h, t, head_dim), dtype=torch.bfloat16, device=dev)
    out_view3 = out_htd.transpose(0, 1)
    ret3 = varlen_mha_fwd(q3, k3, v3, cu, is_causal=is_causal, out=out_view3)
    assert ret3.data_ptr() == out_view3.data_ptr()
    ref3 = _varlen_mha_ref(q3, k3, v3, cu, is_causal=is_causal)
    _assert_close(out_view3, ref3, f"htd_transpose D={head_dim} causal={is_causal}")


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_cross_sequence_nan_isolation_torture(head_dim: int, is_causal: bool) -> None:
    """Poison neighbor sequences and padded tail tokens with NaN; verify strict isolation."""
    torch.manual_seed(4200 + head_dim * 2 + int(is_causal))
    dev = torch.device("cuda")

    # Odd lengths crossing 64/128/256 boundaries + extra padded NaN tail beyond cu[-1]
    lens = [17, 130, 63, 257, 1, 129, 3, 255]
    t_active = sum(lens)
    t_pad = t_active + 193
    h_q, h_kv = 12, 4
    cu = _make_cu(lens, dev)

    q = torch.randn((t_pad, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    k = torch.randn((t_pad, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    v = torch.randn((t_pad, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.4

    # Poison odd-indexed sequences and tail padding with NaN!
    cu_list = cu.tolist()
    for b in range(1, len(lens), 2):
        qs, qe = cu_list[b], cu_list[b + 1]
        q[qs:qe].fill_(float("nan"))
        k[qs:qe].fill_(float("nan"))
        v[qs:qe].fill_(float("nan"))
    q[t_active:].fill_(float("nan"))
    k[t_active:].fill_(float("nan"))
    v[t_active:].fill_(float("nan"))

    # Test both BM=256 (default) and BM=128 (max_seqlen_q=128)
    for hint in (0, 128):
        out = varlen_mha_fwd(q, k, v, cu, max_seqlen_q=hint, is_causal=is_causal)
        for b in range(0, len(lens), 2):
            qs, qe = cu_list[b], cu_list[b + 1]
            sub_cu = _make_cu([qe - qs], dev)
            ref_b = _varlen_mha_ref(
                q[qs:qe], k[qs:qe], v[qs:qe], sub_cu, is_causal=is_causal
            )
            _assert_close(
                out[qs:qe], ref_b,
                f"nan_iso D={head_dim} causal={is_causal} hint={hint} seq={b} len={qe - qs}",
            )


@pytest.mark.parametrize("head_dim", [64, 128])
def test_edge_cases_odd_lengths_empty_and_cross_attn(head_dim: int) -> None:
    """Test T_q=0, B=0, T_k=0, empty sequences inside batch, odd lengths, and cross-attention."""
    torch.manual_seed(4300 + head_dim)
    dev = torch.device("cuda")
    h_q, h_kv = 12, 6

    # 1. B=0, T_q=0
    q0 = torch.empty((0, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    k0 = torch.empty((0, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
    v0 = torch.empty((0, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
    cu0 = torch.tensor([0], dtype=torch.int32, device=dev)
    out0 = varlen_mha_fwd(q0, k0, v0, cu0)
    assert out0.shape == (0, h_q, head_dim) and out0.dtype == torch.bfloat16

    # 2. B=3, T_q=0 (all empty sequences)
    cu_all_empty = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=dev)
    out_ae = varlen_mha_fwd(q0, k0, v0, cu_all_empty)
    assert out_ae.shape == (0, h_q, head_dim)

    # 3. T_q > 0, T_k = 0 -> strictly 0.0
    q_nz = torch.randn((37, h_q, head_dim), dtype=torch.bfloat16, device=dev)
    cu_q_nz = torch.tensor([0, 17, 37], dtype=torch.int32, device=dev)
    cu_k_z = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
    for causal in (False, True):
        out_tk0 = varlen_mha_fwd(q_nz, k0, v0, cu_q_nz, cu_k_z, is_causal=causal)
        assert (out_tk0 == 0).all(), f"T_k=0 must output strict 0 (causal={causal})"

    # 4. Empty sequences inside batch: [0, 0, 17, 17, 130, 130] + mixed k_len=0
    cu_q_mix = torch.tensor([0, 0, 17, 17, 130, 130], dtype=torch.int32, device=dev)
    cu_k_mix = torch.tensor([0, 20, 20, 45, 200, 200], dtype=torch.int32, device=dev)
    q_m = torch.randn((130, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    k_m = torch.randn((200, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    v_m = torch.randn((200, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    # Poison unused k[0:20] and k[20:45] with NaN (those belong to seqlen_q=0 sequences!)
    k_m[0:45].fill_(float("nan"))
    v_m[0:45].fill_(float("nan"))
    for causal in (False, True):
        out_m = varlen_mha_fwd(q_m, k_m, v_m, cu_q_mix, cu_k_mix, is_causal=causal)
        ref_m = _varlen_mha_ref(q_m, k_m, v_m, cu_q_mix, cu_k_mix, is_causal=causal)
        assert (out_m[0:17] == 0).all(), "seqlen_k=0 sequence inside batch must output strict 0"
        _assert_close(out_m, ref_m, f"empty_in_batch D={head_dim} causal={causal}")

    # 5. Odd lengths across all boundary values
    odd_lens = [1, 3, 7, 16, 63, 64, 65, 127, 128, 129, 255, 256, 257, 576, 1025]
    t_odd = sum(odd_lens)
    cu_odd = _make_cu(odd_lens, dev)
    q_odd = torch.randn((t_odd, 12, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    k_odd = torch.randn((t_odd, 4, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    v_odd = torch.randn((t_odd, 4, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    for causal in (False, True):
        for hint in (0, 128):
            out_odd = varlen_mha_fwd(q_odd, k_odd, v_odd, cu_odd, max_seqlen_q=hint, is_causal=causal)
            ref_odd = _varlen_mha_ref(q_odd, k_odd, v_odd, cu_odd, is_causal=causal)
            _assert_close(out_odd, ref_odd, f"odd_lens D={head_dim} causal={causal} hint={hint}")

    # 6. Cross-attention including seqlen_q > seqlen_k causal (exercises all-empty Q0 + active Q1!)
    q_lens = [300, 64, 512, 19, 260]
    k_lens = [100, 300, 120, 5, 400]
    cu_qx = _make_cu(q_lens, dev)
    cu_kx = _make_cu(k_lens, dev)
    qx = torch.randn((sum(q_lens), 16, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    kx = torch.randn((sum(k_lens), 4, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    vx = torch.randn((sum(k_lens), 4, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    for causal in (False, True):
        for hint in (0, 128):
            out_x = varlen_mha_fwd(
                qx, kx, vx, cu_qx, cu_kx, max_seqlen_q=hint, max_seqlen_k=400, is_causal=causal
            )
            ref_x = _varlen_mha_ref(qx, kx, vx, cu_qx, cu_kx, is_causal=causal)
            _assert_close(out_x, ref_x, f"cross_attn D={head_dim} causal={causal} hint={hint}")
            if causal:
                # Sequence 0 has sq=300, sk=100 -> rows [0..199] MUST be strictly 0.0!
                assert (out_x[0:200] == 0).all(), "causal q_pos + sk - sq < 0 must output strict 0"


@pytest.mark.parametrize("head_dim", [64, 128])
def test_large_logit_jump_rescaling_and_custom_scale(head_dim: int) -> None:
    """Force repeated online-softmax rescaling (`tile_m > m_run + 8.0`) and test custom sm_scale."""
    torch.manual_seed(4400 + head_dim)
    dev = torch.device("cuda")
    t, h = 1024, 16
    cu = _make_cu([t], dev)

    q = torch.ones((t, h, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    k = torch.randn((t, h, head_dim), dtype=torch.bfloat16, device=dev) * 0.1
    # Plant progressively larger spikes at later K-tiles to force multiple O-rescales
    k[200] = 2.0
    k[450] = 4.0
    k[800] = 6.0
    v = torch.randn((t, h, head_dim), dtype=torch.bfloat16, device=dev) * 0.5

    for causal in (False, True):
        for scale in (None, 0.25, 0.0):
            out = varlen_mha_fwd(q, k, v, cu, sm_scale=scale, is_causal=causal)
            ref = _varlen_mha_ref(q, k, v, cu, sm_scale=scale, is_causal=causal)
            _assert_close(out, ref, f"rescale D={head_dim} causal={causal} scale={scale}")


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_cuda_graph_capture_and_mutated_cu_seqlens(head_dim: int, is_causal: bool) -> None:
    """Capture CUDA Graph with max_seqlen_q=0 & max_seqlen_k=0; replay with mutated cu_seqlens."""
    torch.manual_seed(4500 + head_dim * 2 + int(is_causal))
    dev = torch.device("cuda")
    t_cap, b_max, h_q, h_kv = 2048, 6, 12, 4

    q = torch.randn((t_cap, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    k = torch.randn((t_cap, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    v = torch.randn((t_cap, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
    cu_q = _make_cu([256, 256, 256, 256, 512, 512], dev)
    cu_k = cu_q.clone()
    out = torch.empty_like(q)

    # Warmup
    varlen_mha_fwd(q, k, v, cu_q, cu_k, max_seqlen_q=0, max_seqlen_k=0, is_causal=is_causal, out=out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        varlen_mha_fwd(q, k, v, cu_q, cu_k, max_seqlen_q=0, max_seqlen_k=0, is_causal=is_causal, out=out)

    # Clear global workspaces to prove graph uses its own private pool safely!
    clear_workspaces()

    replay_configs = [
        ([256, 256, 256, 256, 512, 512], [256, 256, 256, 256, 512, 512]),
        ([0, 17, 0, 576, 1025, 0], [0, 33, 10, 576, 1025, 0]),
        ([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]),
        ([1800, 0, 0, 0, 0, 0], [1800, 0, 0, 0, 0, 0]),
        ([300, 128, 256, 65, 199, 50], [100, 200, 0, 65, 300, 50]),
    ]
    for q_lens, k_lens in replay_configs:
        assert len(q_lens) == b_max and sum(q_lens) <= t_cap and sum(k_lens) <= t_cap
        cu_q.copy_(_make_cu(q_lens, dev))
        cu_k.copy_(_make_cu(k_lens, dev))
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()

        active_q = sum(q_lens)
        ref = _varlen_mha_ref(q, k, v, cu_q, cu_k, is_causal=is_causal)
        _assert_close(
            out[:active_q], ref[:active_q],
            f"cudagraph D={head_dim} causal={is_causal} q={q_lens} k={k_lens}",
        )

    # Also verify B == 1 zero-PDL fast path under CUDA Graph with mutated cu_seqlens
    cu_q1 = _make_cu([1024], dev)
    cu_k1 = _make_cu([1024], dev)
    varlen_mha_fwd(q, k, v, cu_q1, cu_k1, is_causal=is_causal, out=out)
    torch.cuda.synchronize()
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        varlen_mha_fwd(q, k, v, cu_q1, cu_k1, is_causal=is_causal, out=out)
    for sq, sk in [(2048, 2048), (576, 576), (300, 100), (1, 129), (0, 50), (130, 0)]:
        cu_q1.copy_(_make_cu([sq], dev))
        cu_k1.copy_(_make_cu([sk], dev))
        out.fill_(float("nan"))
        g1.replay()
        torch.cuda.synchronize()
        ref1 = _varlen_mha_ref(q, k, v, cu_q1, cu_k1, is_causal=is_causal)
        _assert_close(out[:sq], ref1[:sq], f"cudagraph_b1 D={head_dim} causal={is_causal} sq={sq} sk={sk}")


def test_fail_fast_validation_and_zero_cutlass_import() -> None:
    """Strict Fail-Fast contract checks and zero-cutlass runtime import verification."""
    dev = torch.device("cuda")
    q = torch.randn((32, 8, 128), dtype=torch.bfloat16, device=dev)
    k = torch.randn((32, 4, 128), dtype=torch.bfloat16, device=dev)
    v = torch.randn((32, 4, 128), dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, 32], dtype=torch.int32, device=dev)

    with pytest.raises(ValueError, match="CUDA"):
        varlen_mha_fwd(q.cpu(), k.cpu(), v.cpu(), cu.cpu())
    with pytest.raises(ValueError, match="bfloat16"):
        varlen_mha_fwd(q.float(), k, v, cu)
    with pytest.raises(ValueError, match="head_dim"):
        varlen_mha_fwd(
            torch.empty((32, 8, 96), dtype=torch.bfloat16, device=dev),
            torch.empty((32, 8, 96), dtype=torch.bfloat16, device=dev),
            torch.empty((32, 8, 96), dtype=torch.bfloat16, device=dev),
            cu,
        )
    with pytest.raises(ValueError, match="H_q % H_kv"):
        varlen_mha_fwd(q, torch.empty((32, 3, 128), dtype=torch.bfloat16, device=dev),
                       torch.empty((32, 3, 128), dtype=torch.bfloat16, device=dev), cu)
    with pytest.raises(ValueError, match="overlap"):
        varlen_mha_fwd(q, k, v, cu, out=q)
    with pytest.raises(ValueError, match="positive"):
        bad_out = torch.empty((1, 8, 128), dtype=torch.bfloat16, device=dev).expand(32, 8, 128)
        varlen_mha_fwd(q, k, v, cu, out=bad_out)
    with pytest.raises(ValueError, match="self-overlapping"):
        raw = torch.empty((32 * 8 * 128,), dtype=torch.bfloat16, device=dev)
        bad_out2 = raw.as_strided((32, 8, 128), (64, 128, 1))
        varlen_mha_fwd(q, k, v, cu, out=bad_out2)
    with pytest.raises(ValueError, match="8-element"):
        bad_q = torch.empty((32, 8, 130), dtype=torch.bfloat16, device=dev)[:, :, :128]
        varlen_mha_fwd(bad_q, k, v, cu)
    with pytest.raises(ValueError, match="sm_scale"):
        varlen_mha_fwd(q, k, v, cu, sm_scale=float("nan"))
    with pytest.raises(ValueError, match="max_seqlen_q"):
        varlen_mha_fwd(q, k, v, cu, max_seqlen_q=-1)
    with pytest.raises(ValueError, match="B=0"):
        varlen_mha_fwd(q, k, v, torch.tensor([0], dtype=torch.int32, device=dev))

    # Zero cutlass runtime import check in clean subprocess
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import laoyao_ops.api._varlen_mha; "
            "assert not any(m == 'cutlass' or m.startswith('cutlass.') for m in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
