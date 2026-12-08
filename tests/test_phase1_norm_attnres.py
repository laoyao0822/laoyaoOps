"""GPU verification suite for Phase 1 normalization & AttnRes operators.

Covers:
  - P1-01: `attn_residual` (`delta` in-place, `nvb=0`, `out_norm_w=None`, `out_norm_eps`,
           `block_write_idx`, `aux_out`, strided `bank`, Decode/Prefill/Dynamic)
  - P1-02: `rmsnorm` row-strided 2D input/output & grouped 2D-weight 3D `[L, T, H]`
  - P1-07: `fused_q_kv_rmsnorm` (row-strided `qkv_lora.split`, in-place & out-of-place,
           256b/128b single-pass & universal dynamic)
  - P1-08: `fused_mtp_input` (`int32`/`int64` positions, `pos==0` masking, H=7168 fast path,
           row-strided & dynamic H)
  - Unified CUDA Graph capture & mutated replays + zero-`cutlass` runtime verification.
"""

from __future__ import annotations

import sys

import torch

import laoyao_ops as ops
from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops.api.norm import fused_mtp_input, fused_q_kv_rmsnorm, rmsnorm
from laoyao_ops.api.residual import attn_residual
from laoyao_ops.kernels.ref.basic import rmsnorm_ref
from laoyao_ops.kernels.ref.kimi_k3 import attn_residual_ref
from laoyao_ops.kernels.ref.norm_extra import (
    fused_mtp_input_ref,
    fused_q_kv_rmsnorm_ref,
    rmsnorm_grouped_ref,
)


def _assert_close(got: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float, label: str) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
        return
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        max_abs = (got.float() - ref.float()).abs().max().item()
        raise AssertionError(f"{label} mismatch: max_abs={max_abs:.6g} (atol={atol}, rtol={rtol})")


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast, zero silent fallback)")


def test_attn_residual_phase1() -> None:
    torch.manual_seed(1100)
    dev = torch.device("cuda")

    # 1. Core matrix: delta, nvb==0, NB==0, out_norm_w=None, distinct out_norm_eps, block_write_idx, aux_out
    cases = [
        # (T, H, NB, nvb, use_delta, use_ow, bwi, use_aux, phase, eps, out_eps)
        (0, 7168, 0, 0, True, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        (0, 7168, 8, 4, True, True, 4, True, ExecPhase.PREFILL, 1e-5, 1e-3),
        (1, 7168, 0, 0, False, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-2),
        (7, 7168, 0, 0, True, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        (16, 7168, 8, 0, True, True, 0, True, ExecPhase.DECODE, 1e-5, 1e-2),
        (16, 7168, 8, 0, True, False, 3, True, ExecPhase.VERIFY, 1e-5, 0.0),
        (16, 7168, 8, 4, True, True, 4, True, ExecPhase.DECODE, 1e-5, 5e-2),
        (16, 7168, 8, 8, True, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        (65, 7168, 0, 0, True, True, -1, True, ExecPhase.PREFILL, 1e-5, 1e-2),
        (65, 7168, 8, 0, True, False, 0, False, ExecPhase.PREFILL, 1e-5, 0.0),
        (73, 7168, 8, 1, True, True, 1, True, ExecPhase.PREFILL, 1e-5, 2e-2),
        (130, 7168, 8, 5, True, True, 7, True, ExecPhase.PREFILL, 1e-5, 1e-2),
        (130, 7168, 8, 8, True, False, -1, True, ExecPhase.PREFILL, 1e-5, 0.0),
        # Overwrite valid block < nvb (routes cleanly to dynamic kernel matching ref)
        (9, 7168, 8, 4, True, True, 1, True, ExecPhase.DECODE, 1e-5, 1e-2),
        (70, 7168, 8, 4, True, False, 2, False, ExecPhase.PREFILL, 1e-5, 0.0),
        # Non-Kimi dynamic H and nvb > 8
        (5, 64, 0, 0, True, True, -1, True, None, 1e-5, 1e-2),
        (7, 256, 16, 0, True, False, 3, True, None, 1e-5, 0.0),
        (5, 256, 16, 12, True, True, 12, True, None, 1e-5, 5e-2),
        (5, 4096, 12, 9, True, False, 10, True, None, 1e-5, 0.0),
        (3, 4096, 8, 3, False, True, -1, False, None, 1e-5, 2e-2),
    ]
    for t, h, nb, nvb, use_delta, use_ow, bwi, use_aux, phase, eps, out_eps in cases:
        prefix = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        delta = torch.randn((t, h), dtype=torch.bfloat16, device=dev) if use_delta else None
        bank = torch.randn((t, nb, h), dtype=torch.bfloat16, device=dev)
        cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
        ow = (0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)) if use_ow else None
        aux_got = torch.empty_like(prefix) if use_aux else None
        aux_ref = torch.empty_like(prefix) if use_aux else None

        prefix_ref = prefix.clone()
        bank_ref = bank.clone()

        got = attn_residual(
            prefix,
            bank,
            cw,
            ow,
            nvb=nvb,
            eps=eps,
            phase=phase,
            delta=delta,
            out_norm_eps=out_eps,
            block_write_idx=bwi,
            aux_out=aux_got,
        )
        ref = attn_residual_ref(
            prefix_ref,
            bank_ref,
            cw,
            ow,
            nvb=nvb,
            eps=eps,
            delta=delta,
            out_norm_eps=out_eps,
            block_write_idx=bwi,
            aux_out=aux_ref,
        )
        label = f"attn_res {(t, h, nb, nvb, use_delta, use_ow, bwi, use_aux, phase)}"
        _assert_close(got, ref, atol=2.5e-2, rtol=2.5e-2, label=label)
        assert torch.equal(prefix, prefix_ref), f"{label}: prefix in-place update mismatch"
        assert torch.equal(bank, bank_ref), f"{label}: bank snapshot mismatch"
        if use_aux:
            assert aux_got is not None and aux_ref is not None
            assert torch.equal(aux_got, aux_ref), f"{label}: aux_out snapshot mismatch"

    # 2. Backward compatibility: write_prefix=True defaults block_write_idx=nvb; explicit overrides
    p = torch.randn((8, 7168), dtype=torch.bfloat16, device=dev)
    b = torch.randn((8, 8, 7168), dtype=torch.bfloat16, device=dev)
    cw = torch.randn((7168,), dtype=torch.bfloat16, device=dev) * 0.2
    ow = torch.ones((7168,), dtype=torch.bfloat16, device=dev)
    b_ref = b.clone()
    got_wp = attn_residual(p, b, cw, ow, nvb=3, write_prefix=True)
    ref_wp = attn_residual_ref(p.clone(), b_ref, cw, ow, nvb=3, write_prefix=True)
    _assert_close(got_wp, ref_wp, atol=2.5e-2, rtol=2.5e-2, label="attn_res compat write_prefix")
    assert torch.equal(b[:, 3, :], p)

    # Strided bank slice along dim 1
    b_wide = torch.randn((8, 12, 7168), dtype=torch.bfloat16, device=dev)
    b_sl = b_wide[:, 2:10, :]
    b_sl_ref = b_sl.clone()
    got_sb = attn_residual(p.clone(), b_sl, cw, ow, nvb=4, block_write_idx=4)
    ref_sb = attn_residual_ref(p.clone(), b_sl_ref, cw, ow, nvb=4, block_write_idx=4)
    _assert_close(got_sb, ref_sb, atol=2.5e-2, rtol=2.5e-2, label="attn_res strided bank")
    assert torch.equal(b_sl, b_sl_ref)

    # 3. Fail-fast contracts
    _assert_raises(ValueError, lambda: attn_residual(p, b, cw, ow, nvb=9), "nvb > NB")
    _assert_raises(ValueError, lambda: attn_residual(p, b, cw, ow, nvb=-1), "nvb < 0")
    _assert_raises(ValueError, lambda: attn_residual(p, b, cw, ow, nvb=2, block_write_idx=8), "bwi >= NB")
    _assert_raises(ValueError, lambda: attn_residual(p, b, cw, ow, nvb=2, block_write_idx=-2), "bwi < -1")
    _assert_raises(ValueError, lambda: attn_residual(p, b, cw, ow, nvb=2, out_norm_eps=-1e-5), "neg out_norm_eps")
    _assert_raises(ValueError, lambda: attn_residual(p, b, cw, ow, nvb=2, aux_out=p), "aux_out aliases prefix")
    print("[PASS] P1-01 attn_residual (delta, nvb=0, NB=0, out_norm_w=None, out_norm_eps, block_write_idx, aux_out)")


def test_rmsnorm_strided_and_grouped() -> None:
    torch.manual_seed(1200)
    dev = torch.device("cuda")

    # 1. Row-strided 2D x & out (both 32B-aligned fast path and 16B-only dynamic path)
    # Kimi K3 qkv_lora [T, 2112] split
    for t in (0, 1, 7, 17, 131):
        qkv = torch.randn((t, 2112), dtype=torch.bfloat16, device=dev)
        q, kv, _ = qkv.split([1536, 512, 64], dim=-1)
        wq = 0.8 + 0.4 * torch.rand((1536,), dtype=torch.bfloat16, device=dev)
        wkv = 0.8 + 0.4 * torch.rand((512,), dtype=torch.bfloat16, device=dev)

        _assert_close(rmsnorm(q, wq), rmsnorm_ref(q, wq), atol=1.5e-2, rtol=1.5e-2, label=f"strided q T={t}")
        _assert_close(rmsnorm(kv, wkv), rmsnorm_ref(kv, wkv), atol=1.5e-2, rtol=1.5e-2, label=f"strided kv T={t}")

        # Strided output slice + in-place strided slice
        out_buf = torch.empty((t, 2112), dtype=torch.bfloat16, device=dev)
        out_q_sl = out_buf[:, :1536]
        ret = rmsnorm(q, wq, out=out_q_sl)
        assert ret.data_ptr() == out_q_sl.data_ptr()
        _assert_close(out_q_sl, rmsnorm_ref(q, wq), atol=1.5e-2, rtol=1.5e-2, label=f"strided out T={t}")

        q_ip = q.clone()
        q_ip_ref = rmsnorm_ref(q_ip, wq)
        rmsnorm(q_ip, wq, out=q_ip)
        _assert_close(q_ip, q_ip_ref, atol=1.5e-2, rtol=1.5e-2, label=f"strided inplace T={t}")

    # 16B-only aligned strides (stride % 16 == 8) & non-Kimi dynamic H
    for t, h, pad in [(1, 128, 1), (9, 128, 8), (11, 512, 8), (7, 24, 16), (5, 4096, 8)]:
        parent_in = torch.randn((t, h + pad), dtype=torch.bfloat16, device=dev)
        parent_out = torch.empty((t, h + pad), dtype=torch.bfloat16, device=dev)
        xs = parent_in[:, :h]
        os_ = parent_out[:, :h]
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)
        rmsnorm(xs, w, out=os_)
        _assert_close(os_, rmsnorm_ref(xs, w), atol=1.5e-2, rtol=1.5e-2, label=f"16B strided {(t, h, pad)}")

    # 2. Grouped 2D-weight rmsnorm [L, T, H] x [L, H]
    for l, t, h in [
        (0, 8, 512),
        (5, 0, 512),
        (1, 1, 512),
        (5, 1, 512),
        (5, 7, 512),
        (5, 64, 512),
        (5, 257, 512),
        (3, 17, 8),
        (4, 19, 24),
        (4, 33, 128),
        (3, 50, 1024),
        (4, 11, 1536),
        (2, 9, 3584),
        (2, 5, 7168),
    ]:
        x = torch.randn((l, t, h), dtype=torch.bfloat16, device=dev)
        w = 0.8 + 0.4 * torch.rand((l, h), dtype=torch.bfloat16, device=dev)
        got = rmsnorm(x, w, eps=1e-5)
        ref = rmsnorm_grouped_ref(x, w, eps=1e-5)
        _assert_close(got, ref, atol=1.5e-2, rtol=1.5e-2, label=f"grouped {(l, t, h)}")

        # In-place grouped
        x_ip = x.clone()
        rmsnorm(x_ip, w, eps=1e-5, out=x_ip)
        _assert_close(x_ip, ref, atol=1.5e-2, rtol=1.5e-2, label=f"grouped inplace {(l, t, h)}")

    # Permuted + sliced 3D [T, L, 576][..., :512].permute(1, 0, 2) (zero-copy DSpark layout!)
    for t in (1, 17, 129):
        raw = torch.randn((t, 5, 576), dtype=torch.bfloat16, device=dev)
        x_perm = raw[..., :512].permute(1, 0, 2)  # [5, T, 512], strides (576, 5*576, 1)
        w_grp = 0.8 + 0.4 * torch.rand((5, 512), dtype=torch.bfloat16, device=dev)
        out_raw = torch.empty((t, 5, 576), dtype=torch.bfloat16, device=dev)
        out_perm = out_raw[..., :512].permute(1, 0, 2)
        rmsnorm(x_perm, w_grp, out=out_perm)
        _assert_close(out_perm, rmsnorm_grouped_ref(x_perm, w_grp), atol=1.5e-2, rtol=1.5e-2, label=f"dspark perm T={t}")

    # 3. Fail-fast contracts
    bad_s = torch.randn((4, 20), dtype=torch.bfloat16, device=dev)[:, :16]
    w16 = torch.ones((16,), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: rmsnorm(bad_s, w16), "stride % 8 != 0")
    bcast_o = torch.empty((1, 16), dtype=torch.bfloat16, device=dev).expand(4, 16)
    _assert_raises(ValueError, lambda: rmsnorm(torch.randn((4, 16), dtype=torch.bfloat16, device=dev), w16, out=bcast_o), "bcast out")
    x3_bad = torch.randn((5, 4, 64), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: rmsnorm(x3_bad, torch.ones((4, 64), dtype=torch.bfloat16, device=dev)), "grouped L mismatch")
    print("[PASS] P1-02 rmsnorm (row-strided 2D + grouped 2D-weight 3D + DSpark permute + fail-fast)")


def test_fused_q_kv_rmsnorm() -> None:
    torch.manual_seed(1300)
    dev = torch.device("cuda")

    # 1. Kimi K3 MLA split [1536, 512, 64] out-of-place and IN-PLACE on shared qkv_lora!
    for t in (0, 1, 7, 64, 257):
        qkv = torch.randn((t, 2112), dtype=torch.bfloat16, device=dev)
        q, kv, k_pe = qkv.split([1536, 512, 64], dim=-1)
        qw = 0.8 + 0.4 * torch.rand((1536,), dtype=torch.bfloat16, device=dev)
        kvw = 0.8 + 0.4 * torch.rand((512,), dtype=torch.bfloat16, device=dev)

        got_q, got_kv = fused_q_kv_rmsnorm(q, kv, qw, kvw, eps=1e-5)
        ref_q, ref_kv = fused_q_kv_rmsnorm_ref(q, kv, qw, kvw, eps=1e-5)
        _assert_close(got_q, ref_q, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv q T={t}")
        _assert_close(got_kv, ref_kv, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv kv T={t}")

        # In-place directly on split views of shared qkv_lora (k_pe must remain untouched!)
        k_pe_orig = k_pe.clone()
        ret_q, ret_kv = fused_q_kv_rmsnorm(q, kv, qw, kvw, eps=1e-5, out_q=q, out_kv=kv)
        assert ret_q.data_ptr() == q.data_ptr() and ret_kv.data_ptr() == kv.data_ptr()
        _assert_close(q, ref_q, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv inplace q T={t}")
        _assert_close(kv, ref_kv, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv inplace kv T={t}")
        assert torch.equal(k_pe, k_pe_orig), "k_pe slice was corrupted during in-place split!"

    # 2. Path B (16B-only / H % 16 == 8) & Path C (H > 2048) & Hq < Hkv
    for t, hq, hkv, pad in [
        (9, 24, 8, 8),
        (13, 1544, 520, 8),
        (11, 128, 1536, 16),
        (7, 3584, 512, 0),
        (5, 7168, 4096, 8),
        (1, 256, 128, 3),
    ]:
        q_par = torch.randn((t, hq + pad), dtype=torch.bfloat16, device=dev)
        kv_par = torch.randn((t, hkv + pad), dtype=torch.bfloat16, device=dev)
        q_s = q_par[:, :hq]
        kv_s = kv_par[:, :hkv]
        qw = 0.8 + 0.4 * torch.rand((hq,), dtype=torch.bfloat16, device=dev)
        kvw = 0.8 + 0.4 * torch.rand((hkv,), dtype=torch.bfloat16, device=dev)
        got_q, got_kv = fused_q_kv_rmsnorm(q_s, kv_s, qw, kvw, eps=1e-5)
        ref_q, ref_kv = fused_q_kv_rmsnorm_ref(q_s, kv_s, qw, kvw, eps=1e-5)
        _assert_close(got_q, ref_q, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv path q {(t, hq, hkv, pad)}")
        _assert_close(got_kv, ref_kv, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv path kv {(t, hq, hkv, pad)}")

        # In-place for dynamic Path C too
        if hq > 2048:
            fused_q_kv_rmsnorm(q_s, kv_s, qw, kvw, eps=1e-5, out_q=q_s, out_kv=kv_s)
            _assert_close(q_s, ref_q, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv dyn inplace q {(t, hq)}")
            _assert_close(kv_s, ref_kv, atol=1.5e-2, rtol=1.5e-2, label=f"fqkv dyn inplace kv {(t, hkv)}")

    # 3. Fail-fast contracts
    q4 = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    kv4 = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    w128 = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: fused_q_kv_rmsnorm(q4, kv4[:3], w128, w128), "T mismatch")
    _assert_raises(ValueError, lambda: fused_q_kv_rmsnorm(q4, kv4, w128, w128, out_q=kv4), "out_q aliases kv")
    _assert_raises(ValueError, lambda: fused_q_kv_rmsnorm(q4, kv4, w128, w128, out_q=q4, out_kv=q4), "out_q aliases out_kv")
    print("[PASS] P1-07 fused_q_kv_rmsnorm (K3 split in-place/out-of-place + v8/v4/dynamic + fail-fast)")


def test_fused_mtp_input() -> None:
    torch.manual_seed(1400)
    dev = torch.device("cuda")

    for pos_dt in (torch.int32, torch.int64):
        for t, h, pad in [
            (0, 7168, 0),
            (1, 7168, 0),
            (7, 7168, 0),
            (64, 7168, 0),
            (130, 7168, 0),
            (5, 7168, 8),   # 16B-only strided -> Path C
            (9, 8, 0),
            (11, 24, 8),
            (17, 128, 16),
            (13, 256, 0),
            (7, 512, 8),
            (9, 1536, 16),
            (5, 4096, 0),
            (5, 4104, 8),
            (3, 8192, 0),
        ]:
            pos = torch.randint(0, 5, (t,), dtype=pos_dt, device=dev)
            if t >= 2:
                pos[0] = 0
                pos[1] = 3
            emb_par = torch.randn((t, h + pad), dtype=torch.bfloat16, device=dev)
            prev_par = torch.randn((t, h + pad), dtype=torch.bfloat16, device=dev)
            out_par = torch.empty((t, 2 * h + pad), dtype=torch.bfloat16, device=dev)
            emb = emb_par[:, :h]
            prev = prev_par[:, :h]
            out_s = out_par[:, : 2 * h]
            ew = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)
            hw = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)

            got = fused_mtp_input(pos, emb, prev, ew, hw, eps=1e-5, out=out_s)
            ref = fused_mtp_input_ref(pos, emb, prev, ew, hw, eps=1e-5)
            assert got.data_ptr() == out_s.data_ptr()
            _assert_close(got, ref, atol=1.5e-2, rtol=1.5e-2, label=f"mtp {pos_dt} {(t, h, pad)}")
            if t > 0:
                zero_mask = pos == 0
                if zero_mask.any():
                    assert (got[zero_mask, :h] == 0).all(), f"mtp pos==0 not exact zero {(t, h)}"

        # All-zero positions, strided 1D positions[::2], and in-place split [T, 2*H]
        t, h = 10, 7168
        pos_full = torch.zeros((2 * t,), dtype=pos_dt, device=dev)
        pos_full[2::4] = 7
        pos_s = pos_full[::2]
        buf = torch.randn((t, 2 * h), dtype=torch.bfloat16, device=dev)
        ew = torch.ones((h,), dtype=torch.bfloat16, device=dev)
        hw = torch.ones((h,), dtype=torch.bfloat16, device=dev)
        ref_ip = fused_mtp_input_ref(pos_s, buf[:, :h].clone(), buf[:, h:].clone(), ew, hw, eps=1e-5)
        fused_mtp_input(pos_s, buf[:, :h], buf[:, h:], ew, hw, eps=1e-5, out=buf)
        _assert_close(buf, ref_ip, atol=1.5e-2, rtol=1.5e-2, label=f"mtp inplace strided pos {pos_dt}")

    # Fail-fast contracts
    p_f32 = torch.zeros((4,), dtype=torch.float32, device=dev)
    x4 = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    w128 = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: fused_mtp_input(p_f32, x4, x4, w128, w128), "float32 positions")
    p_i64 = torch.zeros((3,), dtype=torch.int64, device=dev)
    _assert_raises(ValueError, lambda: fused_mtp_input(p_i64, x4, x4, w128, w128), "positions length mismatch")
    print("[PASS] P1-08 fused_mtp_input (int32/int64, pos==0 zeroing, H=7168 v8 + small + dynamic + fail-fast)")


def test_phase1_cuda_graph() -> None:
    torch.manual_seed(1500)
    dev = torch.device("cuda")
    bs = 16

    # AttnRes buffers (delta + block_write_idx + aux_out + out_norm_w=None)
    ar_p = torch.randn((bs, 7168), dtype=torch.bfloat16, device=dev)
    ar_d = torch.randn((bs, 7168), dtype=torch.bfloat16, device=dev)
    ar_b = torch.randn((bs, 8, 7168), dtype=torch.bfloat16, device=dev)
    ar_cw = torch.randn((7168,), dtype=torch.bfloat16, device=dev) * 0.2
    ar_ow = torch.ones((7168,), dtype=torch.bfloat16, device=dev)
    ar_o1 = torch.empty_like(ar_p)
    ar_aux = torch.empty_like(ar_p)
    ar_o2 = torch.empty_like(ar_p)

    # Strided 2D & Grouped 2D rmsnorm
    qkv = torch.randn((bs, 2112), dtype=torch.bfloat16, device=dev)
    q_sl, kv_sl, _ = qkv.split([1536, 512, 64], dim=-1)
    qw = torch.ones((1536,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    rq_o = torch.empty((bs, 1536), dtype=torch.bfloat16, device=dev)
    rkv_o = torch.empty((bs, 512), dtype=torch.bfloat16, device=dev)
    s_o = torch.empty((bs, 1536), dtype=torch.bfloat16, device=dev)

    grp_raw = torch.randn((bs, 5, 576), dtype=torch.bfloat16, device=dev)
    grp_x = grp_raw[..., :512].permute(1, 0, 2)
    grp_w = torch.ones((5, 512), dtype=torch.bfloat16, device=dev)
    grp_o = torch.empty((5, bs, 512), dtype=torch.bfloat16, device=dev)

    # Fused MTP input (int32 & int64)
    mtp_pos32 = torch.arange(bs, dtype=torch.int32, device=dev)
    mtp_pos64 = torch.arange(bs, dtype=torch.int64, device=dev)
    mtp_emb = torch.randn((bs, 7168), dtype=torch.bfloat16, device=dev)
    mtp_prev = torch.randn((bs, 7168), dtype=torch.bfloat16, device=dev)
    mtp_ew = torch.ones((7168,), dtype=torch.bfloat16, device=dev)
    mtp_hw = torch.ones((7168,), dtype=torch.bfloat16, device=dev)
    mtp_o32 = torch.empty((bs, 14336), dtype=torch.bfloat16, device=dev)
    mtp_o64 = torch.empty((bs, 14336), dtype=torch.bfloat16, device=dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn_residual(
            ar_p, ar_b, ar_cw, ar_ow, nvb=4, eps=1e-5, out=ar_o1,
            delta=ar_d, out_norm_eps=1e-2, block_write_idx=4, aux_out=ar_aux,
        )
        attn_residual(ar_p, ar_b, ar_cw, None, nvb=5, eps=1e-5, out=ar_o2)
        rmsnorm(q_sl, qw, eps=1e-5, out=s_o)
        rmsnorm(grp_x, grp_w, eps=1e-5, out=grp_o)
        fused_q_kv_rmsnorm(q_sl, kv_sl, qw, kvw, eps=1e-5, out_q=rq_o, out_kv=rkv_o)
        fused_mtp_input(mtp_pos32, mtp_emb, mtp_prev, mtp_ew, mtp_hw, eps=1e-5, out=mtp_o32)
        fused_mtp_input(mtp_pos64, mtp_emb, mtp_prev, mtp_ew, mtp_hw, eps=1e-5, out=mtp_o64)
    torch.cuda.synchronize()

    for step in range(2):
        np_ = torch.randn_like(ar_p)
        nd_ = torch.randn_like(ar_d)
        nb_ = torch.randn_like(ar_b)
        nqkv = torch.randn_like(qkv)
        ngrp = torch.randn_like(grp_raw)
        nemb = torch.randn_like(mtp_emb)
        nprev = torch.randn_like(mtp_prev)
        npos = torch.randint(0, 3, (bs,), dtype=torch.int64, device=dev)
        npos[step] = 0

        ar_p.copy_(np_)
        ar_d.copy_(nd_)
        ar_b.copy_(nb_)
        qkv.copy_(nqkv)
        grp_raw.copy_(ngrp)
        mtp_emb.copy_(nemb)
        mtp_prev.copy_(nprev)
        mtp_pos32.copy_(npos.to(torch.int32))
        mtp_pos64.copy_(npos)

        g.replay()
        torch.cuda.synchronize()

        p_ref = np_.clone()
        b_ref = nb_.clone()
        aux_ref = torch.empty_like(np_)
        ref_o1 = attn_residual_ref(
            p_ref, b_ref, ar_cw, ar_ow, nvb=4, eps=1e-5,
            delta=nd_, out_norm_eps=1e-2, block_write_idx=4, aux_out=aux_ref,
        )
        ref_o2 = attn_residual_ref(p_ref, b_ref, ar_cw, None, nvb=5, eps=1e-5)
        assert torch.equal(ar_p, p_ref)
        assert torch.equal(ar_b, b_ref)
        assert torch.equal(ar_aux, aux_ref)
        _assert_close(ar_o1, ref_o1, atol=2.5e-2, rtol=2.5e-2, label=f"cg ar1 {step}")
        _assert_close(ar_o2, ref_o2, atol=2.5e-2, rtol=2.5e-2, label=f"cg ar2 {step}")

        rq_ref, rkv_ref = fused_q_kv_rmsnorm_ref(
            nqkv[:, :1536], nqkv[:, 1536:2048], qw, kvw, eps=1e-5
        )
        _assert_close(s_o, rmsnorm_ref(nqkv[:, :1536], qw, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"cg rms {step}")
        _assert_close(grp_o, rmsnorm_grouped_ref(ngrp[..., :512].permute(1, 0, 2), grp_w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"cg grp {step}")
        _assert_close(rq_o, rq_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg fqkv q {step}")
        _assert_close(rkv_o, rkv_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg fqkv kv {step}")

        mtp_ref = fused_mtp_input_ref(npos, nemb, nprev, mtp_ew, mtp_hw, eps=1e-5)
        _assert_close(mtp_o32, mtp_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg mtp32 {step}")
        _assert_close(mtp_o64, mtp_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg mtp64 {step}")

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print("[PASS] Phase 1 CUDA Graph capture & 2 mutated replays (zero cutlass)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    status = ops.aot_status()
    assert status["loaded"], f"Expected precompiled AOT bundle: {status}"
    assert "cutlass" not in sys.modules
    test_attn_residual_phase1()
    test_rmsnorm_strided_and_grouped()
    test_fused_q_kv_rmsnorm()
    test_fused_mtp_input()
    test_phase1_cuda_graph()
    print("ALL PHASE 1 NORM & ATTNRES TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
