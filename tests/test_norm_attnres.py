"""GPU verification suite for normalization & AttnRes operators.

Covers:
  - `attn_residual` (`delta` in-place, `nvb=0`, `out_norm_w=None`, `out_norm_eps`,
           `block_write_idx`, `aux_out`, strided `bank`, Decode/Prefill/Dynamic)
  - `rmsnorm` row-strided 2D input/output & grouped 2D-weight 3D `[L, T, H]`
  - `fused_q_kv_rmsnorm` (row-strided `qkv_lora.split`, in-place & out-of-place,
           256b/128b single-pass & universal dynamic)
  - `fused_mtp_input` (`int32`/`int64` positions, `pos==0` masking, H=7168 fast path,
           row-strided & dynamic H)
  - Unified CUDA Graph capture & mutated replays + zero-`cutlass` runtime verification.
"""

from __future__ import annotations

import sys

import torch

import laoyao_ops as ops
from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops.api.norm import fused_add_rmsnorm, fused_mtp_input, fused_q_kv_rmsnorm, rmsnorm
from laoyao_ops.api.residual import attn_residual
from laoyao_ops.kernels.ref.basic import fused_add_rmsnorm_ref, rmsnorm_ref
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


def test_attn_residual_extended() -> None:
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
    print("[PASS] attn_residual (delta, nvb=0, NB=0, out_norm_w=None, out_norm_eps, block_write_idx, aux_out)")


def _attn_res_ref_with_delta2(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w,
    nvb: int,
    *,
    eps: float = 1e-5,
    write_prefix: bool = False,
    delta: torch.Tensor,
    delta2: torch.Tensor,
    out_norm_eps=None,
    block_write_idx=None,
    aux_out=None,
) -> torch.Tensor:
    if prefix.shape[0] > 0:
        prefix.copy_((prefix.float() + delta.float() + delta2.float()).to(prefix.dtype))
    return attn_residual_ref(
        prefix,
        bank,
        cw,
        out_norm_w,
        nvb=nvb,
        eps=eps,
        write_prefix=write_prefix,
        delta=None,
        out_norm_eps=out_norm_eps,
        block_write_idx=block_write_idx,
        aux_out=aux_out,
    )


def test_attn_residual_delta2() -> None:
    torch.manual_seed(1150)
    dev = torch.device("cuda")

    # 1. Exact single-rounding FP32 proof across MODE 0, MODE 1, MODE 2
    #    BF16 1 ULP at 1.0 is 2^-7, half-ULP is 2^-8 -> bf16(1 + 2^-8 + 2^-8) == 1.0078125 != 1.0.
    half_ulp = 2.0**-8
    for t, h, nvb, bwi, phase in [
        (4, 64, 0, -1, None),
        (4, 64, 3, 1, None),
        (6, 7168, 0, -1, ExecPhase.DECODE),
        (6, 7168, 4, -1, ExecPhase.DECODE),
        (37, 7168, 8, -1, ExecPhase.DECODE),
        (48, 7168, 0, -1, ExecPhase.PREFILL),
        (192, 7168, 1, -1, ExecPhase.PREFILL),
        (212, 7168, 4, -1, ExecPhase.PREFILL),
        (212, 7168, 8, -1, ExecPhase.PREFILL),
    ]:
        p = torch.ones((t, h), dtype=torch.bfloat16, device=dev)
        d1 = torch.full((t, h), half_ulp, dtype=torch.bfloat16, device=dev)
        d2 = torch.full((t, h), half_ulp, dtype=torch.bfloat16, device=dev)
        b = torch.ones((t, max(8, nvb), h), dtype=torch.bfloat16, device=dev)
        cw = torch.zeros((h,), dtype=torch.bfloat16, device=dev)
        ow = torch.ones((h,), dtype=torch.bfloat16, device=dev)
        expected_p = (p.float() + d1.float() + d2.float()).to(torch.bfloat16)
        double_rounded = ((p.float() + d1.float()).to(torch.bfloat16).float() + d2.float()).to(torch.bfloat16)
        assert not torch.equal(expected_p, double_rounded), "sanity: single-rounding must differ from double-rounding"
        attn_residual(p, b, cw, ow, nvb=nvb, delta=d1, delta2=d2, block_write_idx=bwi, phase=phase)
        assert torch.equal(p, expected_p), f"attn_residual single-rounding mismatch {(t, h, nvb, bwi, phase)}"

    # 2. Full matrix across MODE 0/1/2, nvb=0..8 (+12), bwi/aux_out/out_norm_w=None
    cases = [
        (0, 7168, 8, 4, True, 4, True, ExecPhase.DECODE, 1e-5, 1e-3),
        (5, 64, 0, 0, True, -1, True, None, 1e-5, 1e-2),
        (5, 256, 16, 12, True, 12, True, None, 1e-5, 5e-2),
        (9, 7168, 8, 4, True, 1, True, ExecPhase.DECODE, 1e-5, 1e-2),
        (70, 7168, 8, 4, False, 2, False, ExecPhase.PREFILL, 1e-5, 0.0),
        (1, 7168, 0, 0, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-2),
        (6, 7168, 8, 0, False, 0, True, ExecPhase.DECODE, 1e-5, 0.0),
        (6, 7168, 8, 1, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (6, 7168, 8, 4, True, 4, True, ExecPhase.DECODE, 1e-5, 5e-2),
        (6, 7168, 8, 8, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        (37, 7168, 8, 4, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (65, 7168, 8, 0, True, 0, True, ExecPhase.PREFILL, 1e-5, 1e-2),
        (192, 7168, 8, 1, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (192, 7168, 8, 2, True, 2, True, ExecPhase.PREFILL, 1e-5, 1e-3),
        (212, 7168, 8, 3, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (212, 7168, 8, 4, True, 4, True, ExecPhase.PREFILL, 1e-5, 1e-2),
        (288, 7168, 8, 5, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (288, 7168, 8, 6, False, 6, True, ExecPhase.PREFILL, 1e-5, 0.0),
        (288, 7168, 8, 7, True, -1, True, ExecPhase.PREFILL, 1e-5, 1e-5),
        (288, 7168, 8, 8, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (513, 7168, 8, 4, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
    ]
    for t, h, nb, nvb, use_ow, bwi, use_aux, phase, eps, out_eps in cases:
        p = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        d1 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        d2 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        b = torch.randn((t, nb, h), dtype=torch.bfloat16, device=dev)
        cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
        ow = (0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)) if use_ow else None
        aux_got = torch.empty_like(p) if use_aux else None
        aux_ref = torch.empty_like(p) if use_aux else None
        p_ref, b_ref = p.clone(), b.clone()

        got = attn_residual(
            p, b, cw, ow, nvb=nvb, eps=eps, phase=phase,
            delta=d1, delta2=d2, out_norm_eps=out_eps, block_write_idx=bwi, aux_out=aux_got,
        )
        ref = _attn_res_ref_with_delta2(
            p_ref, b_ref, cw, ow, nvb=nvb, eps=eps,
            delta=d1, delta2=d2, out_norm_eps=out_eps, block_write_idx=bwi, aux_out=aux_ref,
        )
        lbl = f"attn_res delta2 {(t, h, nb, nvb, use_ow, bwi, use_aux, phase)}"
        _assert_close(got, ref, atol=2.5e-2, rtol=2.5e-2, label=lbl)
        assert torch.equal(p, p_ref), f"{lbl}: prefix mismatch"
        assert torch.equal(b, b_ref), f"{lbl}: bank mismatch"
        if use_aux:
            assert aux_got is not None and aux_ref is not None and torch.equal(aux_got, aux_ref)

    # 3. 16B-only aligned delta2 (vec32=False in MODE 2 nvb=0) & write_prefix=True
    t, h = 65, 7168
    d2_16b = torch.randn((t * h + 16,), dtype=torch.bfloat16, device=dev)[8 : 8 + t * h].view(t, h)
    p16 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
    d1_16 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
    b16 = torch.randn((t, 8, h), dtype=torch.bfloat16, device=dev)
    cw16 = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.2
    ow16 = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    p16_r, b16_r = p16.clone(), b16.clone()
    got16 = attn_residual(p16, b16, cw16, ow16, nvb=0, write_prefix=True, delta=d1_16, delta2=d2_16b, phase=ExecPhase.PREFILL)
    ref16 = _attn_res_ref_with_delta2(p16_r, b16_r, cw16, ow16, nvb=0, write_prefix=True, delta=d1_16, delta2=d2_16b)
    _assert_close(got16, ref16, atol=2.5e-2, rtol=2.5e-2, label="attn_res delta2 16B-only nvb0")
    assert torch.equal(p16, p16_r) and torch.equal(b16, b16_r)

    # 4. CUDA Graph capture + 2 mutated replays with delta2
    ar_p = torch.randn((16, 7168), dtype=torch.bfloat16, device=dev)
    ar_d1 = torch.randn_like(ar_p)
    ar_d2 = torch.randn_like(ar_p)
    ar_b = torch.randn((16, 8, 7168), dtype=torch.bfloat16, device=dev)
    ar_o = torch.empty_like(ar_p)
    ar_aux = torch.empty_like(ar_p)
    pr_p = torch.randn((192, 7168), dtype=torch.bfloat16, device=dev)
    pr_d1, pr_d2 = torch.randn_like(pr_p), torch.randn_like(pr_p)
    pr_b = torch.randn((192, 8, 7168), dtype=torch.bfloat16, device=dev)
    pr_o = torch.empty_like(pr_p)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn_residual(ar_p, ar_b, cw16, ow16, nvb=4, out=ar_o, delta=ar_d1, delta2=ar_d2, block_write_idx=4, aux_out=ar_aux, phase=ExecPhase.DECODE)
        attn_residual(pr_p, pr_b, cw16, ow16, nvb=1, out=pr_o, delta=pr_d1, delta2=pr_d2, phase=ExecPhase.PREFILL)
    torch.cuda.synchronize()
    for step in range(2):
        np_, nd1_, nd2_, nb_ = torch.randn_like(ar_p), torch.randn_like(ar_d1), torch.randn_like(ar_d2), torch.randn_like(ar_b)
        npp_, npd1_, npd2_, npb_ = torch.randn_like(pr_p), torch.randn_like(pr_d1), torch.randn_like(pr_d2), torch.randn_like(pr_b)
        ar_p.copy_(np_); ar_d1.copy_(nd1_); ar_d2.copy_(nd2_); ar_b.copy_(nb_)
        pr_p.copy_(npp_); pr_d1.copy_(npd1_); pr_d2.copy_(npd2_); pr_b.copy_(npb_)
        g.replay()
        torch.cuda.synchronize()
        p_r, b_r, a_r = np_.clone(), nb_.clone(), torch.empty_like(np_)
        o_r = _attn_res_ref_with_delta2(p_r, b_r, cw16, ow16, nvb=4, delta=nd1_, delta2=nd2_, block_write_idx=4, aux_out=a_r)
        assert torch.equal(ar_p, p_r) and torch.equal(ar_b, b_r) and torch.equal(ar_aux, a_r)
        _assert_close(ar_o, o_r, atol=2.5e-2, rtol=2.5e-2, label=f"cg ar delta2 dec {step}")
        pp_r, pb_r = npp_.clone(), npb_.clone()
        po_r = _attn_res_ref_with_delta2(pp_r, pb_r, cw16, ow16, nvb=1, delta=npd1_, delta2=npd2_)
        assert torch.equal(pr_p, pp_r)
        _assert_close(pr_o, po_r, atol=2.5e-2, rtol=2.5e-2, label=f"cg ar delta2 pre {step}")

    # 5. Fail-fast contracts for delta2
    p8 = torch.randn((8, 64), dtype=torch.bfloat16, device=dev)
    d8 = torch.randn((8, 64), dtype=torch.bfloat16, device=dev)
    b8 = torch.randn((8, 4, 64), dtype=torch.bfloat16, device=dev)
    cw8 = torch.randn((64,), dtype=torch.bfloat16, device=dev)
    ow8 = torch.ones((64,), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: attn_residual(p8, b8, cw8, ow8, nvb=2, delta=None, delta2=d8), "delta2 without delta")
    _assert_raises(ValueError, lambda: attn_residual(p8[:0], b8[:0], cw8, ow8, nvb=2, delta=None, delta2=d8[:0]), "T=0 delta2 without delta")
    _assert_raises(ValueError, lambda: attn_residual(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8.float()), "delta2 fp32")
    _assert_raises(ValueError, lambda: attn_residual(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8.cpu()), "delta2 cpu")
    _assert_raises(ValueError, lambda: attn_residual(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8[:7]), "delta2 wrong shape")
    _assert_raises(ValueError, lambda: attn_residual(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8.t().contiguous().t()), "delta2 non-contiguous")
    misaligned = torch.randn((8 * 64 + 16,), dtype=torch.bfloat16, device=dev)[1 : 1 + 8 * 64].view(8, 64)
    _assert_raises(ValueError, lambda: attn_residual(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=misaligned), "delta2 misaligned")
    print("[PASS] attn_residual delta2 (single-rounding FP32, MODE 0/1/2, nvb=0..12, CUDA Graphs, fail-fast)")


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

    # 2. Grouped 2D-weight rmsnorm [L, T, H] x [L, H] (including H=64 & H=128 static fast paths)
    for l, t, h in [
        (0, 8, 512),
        (5, 0, 512),
        (1, 1, 512),
        (5, 1, 512),
        (5, 7, 512),
        (5, 64, 512),
        (5, 257, 512),
        (5, 0, 64),
        (5, 2, 64),
        (5, 14, 64),
        (5, 112, 64),
        (5, 448, 64),
        (5, 1792, 64),
        (3, 17, 8),
        (4, 19, 24),
        (4, 33, 64),
        (4, 33, 128),
        (5, 600, 128),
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

    # 16B-only aligned grouped H=64 and H=128 (routes to dynamic subwarp/warp paths)
    for l, t, h, pad in [(5, 14, 64, 8), (5, 300, 64, 8), (4, 33, 128, 8)]:
        raw_in = torch.randn((l, t, h + pad), dtype=torch.bfloat16, device=dev)
        raw_out = torch.empty((l, t, h + pad), dtype=torch.bfloat16, device=dev)
        xs = raw_in[:, :, 8 : 8 + h]
        os_ = raw_out[:, :, 8 : 8 + h]
        w = 0.8 + 0.4 * torch.rand((l, h), dtype=torch.bfloat16, device=dev)
        rmsnorm(xs, w, eps=1e-5, out=os_)
        _assert_close(os_, rmsnorm_grouped_ref(xs, w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"grouped 16B {(l, t, h)}")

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
    print("[PASS] rmsnorm (row-strided 2D + grouped 2D-weight 3D + DSpark permute + fail-fast)")


def test_rmsnorm_h64_and_strided_3d() -> None:
    torch.manual_seed(1250)
    dev = torch.device("cuda")

    # 1. H=64 static fast path for contiguous rmsnorm & fused_add_rmsnorm (Decode & Prefill)
    w64 = 0.8 + 0.4 * torch.rand((64,), dtype=torch.bfloat16, device=dev)
    for t in (0, 1, 7, 56, 224, 448, 896, 2049):
        x = torch.randn((t, 64), dtype=torch.bfloat16, device=dev)
        got = rmsnorm(x, w64, eps=1e-5)
        ref = rmsnorm_ref(x, w64, eps=1e-5)
        _assert_close(got, ref, atol=1.5e-2, rtol=1.5e-2, label=f"rmsnorm H=64 T={t}")

        x_ip = x.clone()
        rmsnorm(x_ip, w64, eps=1e-5, out=x_ip)
        _assert_close(x_ip, ref, atol=1.5e-2, rtol=1.5e-2, label=f"rmsnorm H=64 inplace T={t}")

        # FusedAddRMSNorm H=64 (out-of-place and out=x alias)
        res = torch.randn((t, 64), dtype=torch.bfloat16, device=dev)
        ref_n, ref_r = fused_add_rmsnorm_ref(x, res, w64, eps=1e-5)
        res_got = res.clone()
        got_n, got_r = fused_add_rmsnorm(x, res_got, w64, eps=1e-5)
        assert got_r.data_ptr() == res_got.data_ptr()
        _assert_close(got_n, ref_n, atol=1.5e-2, rtol=1.5e-2, label=f"fused_add H=64 normed T={t}")
        assert torch.equal(got_r, ref_r), f"fused_add H=64 residual bit-exact mismatch T={t}"

        x_alias = x.clone()
        res_alias = res.clone()
        got_n2, got_r2 = fused_add_rmsnorm(x_alias, res_alias, w64, eps=1e-5, out=x_alias)
        assert got_n2.data_ptr() == x_alias.data_ptr()
        _assert_close(got_n2, ref_n, atol=1.5e-2, rtol=1.5e-2, label=f"fused_add H=64 alias T={t}")
        assert torch.equal(got_r2, ref_r), f"fused_add H=64 alias residual mismatch T={t}"

    # 2. DSpark qkv_proj.split strided 3D: q_3d [T, 12, 64], k_3d [T, 2, 64], v_3d [T, 2, 64]
    qw = 0.8 + 0.4 * torch.rand((64,), dtype=torch.bfloat16, device=dev)
    kw = 0.8 + 0.4 * torch.rand((64,), dtype=torch.bfloat16, device=dev)
    for t in (0, 1, 7, 56, 224, 448, 896):
        qkv = torch.randn((t, 16 * 64), dtype=torch.bfloat16, device=dev)
        q, k, v = qkv.split([12 * 64, 2 * 64, 2 * 64], dim=-1)
        q_3d = q.view(t, 12, 64)
        k_3d = k.view(t, 2, 64)
        v_3d = v.view(t, 2, 64)

        ref_q = rmsnorm_ref(q_3d, qw, eps=1e-5)
        ref_k = rmsnorm_ref(k_3d, kw, eps=1e-5)

        # Allocated contiguous out
        got_q = rmsnorm(q_3d, qw, eps=1e-5)
        got_k = rmsnorm(k_3d, kw, eps=1e-5)
        assert got_q.is_contiguous() and got_k.is_contiguous()
        _assert_close(got_q, ref_q, atol=1.5e-2, rtol=1.5e-2, label=f"3d q_norm T={t}")
        _assert_close(got_k, ref_k, atol=1.5e-2, rtol=1.5e-2, label=f"3d k_norm T={t}")

        # Disjoint strided out inside the SAME qkv buffer (k_3d -> v_3d, q[:6] -> q[6:])
        q_orig = q_3d.clone()
        ret_kv = rmsnorm(k_3d, kw, eps=1e-5, out=v_3d)
        assert ret_kv.data_ptr() == v_3d.data_ptr()
        _assert_close(v_3d, ref_k, atol=1.5e-2, rtol=1.5e-2, label=f"3d disjoint k->v T={t}")
        assert torch.equal(q_3d, q_orig), f"disjoint k->v corrupted q_3d T={t}"

        qa = qkv[:, : 6 * 64].view(t, 6, 64)
        qb = qkv[:, 6 * 64 : 12 * 64].view(t, 6, 64)
        ref_qa = rmsnorm_ref(qa, qw, eps=1e-5)
        rmsnorm(qa, qw, eps=1e-5, out=qb)
        _assert_close(qb, ref_qa, atol=1.5e-2, rtol=1.5e-2, label=f"3d disjoint qa->qb T={t}")

        # In-place directly inside qkv buffer (must not touch v_3d!)
        qkv_ip = torch.randn((t, 16 * 64), dtype=torch.bfloat16, device=dev)
        q2, k2, v2 = qkv_ip.split([12 * 64, 2 * 64, 2 * 64], dim=-1)
        q2_3d, k2_3d, v2_3d = q2.view(t, 12, 64), k2.view(t, 2, 64), v2.view(t, 2, 64)
        ref_q2 = rmsnorm_ref(q2_3d, qw, eps=1e-5)
        ref_k2 = rmsnorm_ref(k2_3d, kw, eps=1e-5)
        v2_orig = v2_3d.clone()
        ret_q2 = rmsnorm(q2_3d, qw, eps=1e-5, out=q2_3d)
        ret_k2 = rmsnorm(k2_3d, kw, eps=1e-5, out=k2_3d)
        assert ret_q2.data_ptr() == q2_3d.data_ptr() and ret_k2.data_ptr() == k2_3d.data_ptr()
        _assert_close(q2_3d, ref_q2, atol=1.5e-2, rtol=1.5e-2, label=f"3d inplace q T={t}")
        _assert_close(k2_3d, ref_k2, atol=1.5e-2, rtol=1.5e-2, label=f"3d inplace k T={t}")
        assert torch.equal(v2_3d, v2_orig), f"in-place q/k corrupted v T={t}"

    # 3. General strided 3D: D=128 static, 16B-only D=64/128, dynamic D in {8, 24, 256, 1536},
    #    permuted [H, T, D], interleaved [:, 0::2, :] -> [:, 1::2, :], and broadcast dim 0
    for d0, d1, d, pad_d1, pad_d, off_d in [
        (9, 8, 128, 4, 0, 0),      # static H=128 decode
        (160, 8, 128, 4, 0, 0),    # static H=128 prefill
        (11, 6, 64, 2, 8, 8),      # 16B-only H=64 -> dynamic subwarp
        (300, 6, 64, 2, 8, 8),     # 16B-only H=64 prefill -> dynamic subwarp
        (9, 4, 128, 2, 8, 8),      # 16B-only H=128 -> dynamic warp
        (7, 5, 8, 3, 8, 0),        # dynamic subwarp H=8
        (13, 7, 24, 1, 8, 8),      # dynamic subwarp H=24
        (11, 5, 256, 3, 16, 0),    # dynamic warp H=256
        (5, 4, 1536, 2, 8, 0),     # dynamic block H=1536
    ]:
        buf = torch.randn((d0, d1 + pad_d1, d + pad_d), dtype=torch.bfloat16, device=dev)
        xs = buf[:, :d1, off_d : off_d + d]
        w = 0.8 + 0.4 * torch.rand((d,), dtype=torch.bfloat16, device=dev)
        ref = rmsnorm_ref(xs, w, eps=1e-5)
        got = rmsnorm(xs, w, eps=1e-5)
        _assert_close(got, ref, atol=1.5e-2, rtol=1.5e-2, label=f"3d gen {(d0, d1, d, off_d)}")

        # In-place strided 3D
        rmsnorm(xs, w, eps=1e-5, out=xs)
        _assert_close(xs, ref, atol=1.5e-2, rtol=1.5e-2, label=f"3d gen inplace {(d0, d1, d, off_d)}")

    # Interleaved disjoint views along dim 1 + permuted [H, T, D] + broadcast dim 0
    buf_i = torch.randn((17, 12, 64), dtype=torch.bfloat16, device=dev)
    even, odd = buf_i[:, 0::2, :], buf_i[:, 1::2, :]
    ref_even = rmsnorm_ref(even, qw, eps=1e-5)
    rmsnorm(even, qw, eps=1e-5, out=odd)
    _assert_close(odd, ref_even, atol=1.5e-2, rtol=1.5e-2, label="3d interleaved even->odd")

    buf_p = torch.randn((19, 16, 64), dtype=torch.bfloat16, device=dev)
    kp = buf_p[:, 12:14, :].permute(1, 0, 2)
    vp = buf_p[:, 14:16, :].permute(1, 0, 2)
    ref_kp = rmsnorm_ref(kp, kw, eps=1e-5)
    rmsnorm(kp, kw, eps=1e-5, out=vp)
    _assert_close(vp, ref_kp, atol=1.5e-2, rtol=1.5e-2, label="3d permuted disjoint kp->vp")

    bcast_x = torch.randn((1, 12, 64), dtype=torch.bfloat16, device=dev).expand(7, 12, 64)
    got_bc = rmsnorm(bcast_x, qw, eps=1e-5)
    _assert_close(got_bc, rmsnorm_ref(bcast_x, qw, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label="3d bcast x")

    # 4. Fail-fast contracts for 3D strided layouts
    qkv_f = torch.randn((8, 16 * 64), dtype=torch.bfloat16, device=dev)
    q_full = qkv_f[:, : 12 * 64].view(8, 12, 64)
    bcast_o3 = torch.empty((1, 12, 64), dtype=torch.bfloat16, device=dev).expand(8, 12, 64)
    _assert_raises(ValueError, lambda: rmsnorm(q_full, qw, out=bcast_o3), "3d self-overlapping out")

    bad_inner = torch.randn((4, 64, 12), dtype=torch.bfloat16, device=dev).transpose(1, 2)
    _assert_raises(ValueError, lambda: rmsnorm(bad_inner, qw), "3d stride(2) != 1")

    bad_s0 = torch.randn((4, 12 * 64 + 4), dtype=torch.bfloat16, device=dev)[:, : 12 * 64].view(4, 12, 64)
    _assert_raises(ValueError, lambda: rmsnorm(bad_s0, qw), "3d stride(0) % 8 != 0")

    bad_s1 = torch.randn((4, 12, 68), dtype=torch.bfloat16, device=dev)[:, :, :64]
    _assert_raises(ValueError, lambda: rmsnorm(bad_s1, qw), "3d stride(1) % 8 != 0")

    bad_4d = torch.randn((2, 3, 4, 128), dtype=torch.bfloat16, device=dev)[..., :64]
    _assert_raises(ValueError, lambda: rmsnorm(bad_4d, qw), "4d non-contiguous")
    print("[PASS] rmsnorm H=64 + fused_add H=64 + strided 3D (qkv.split, disjoint, in-place, dynamic, fail-fast)")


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
    print("[PASS] fused_q_kv_rmsnorm (K3 split in-place/out-of-place + v8/v4/dynamic + fail-fast)")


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
    print("[PASS] fused_mtp_input (int32/int64, pos==0 zeroing, H=7168 v8 + small + dynamic + fail-fast)")


def test_norm_attnres_cuda_graph() -> None:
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

    # H=64 contiguous, fused_add_rmsnorm, DSpark strided 3D q_3d/k_3d, and grouped k_norm [5, bs*2, 64]
    h64_x = torch.randn((bs, 64), dtype=torch.bfloat16, device=dev)
    h64_res = torch.randn((bs, 64), dtype=torch.bfloat16, device=dev)
    h64_w = 0.8 + 0.4 * torch.rand((64,), dtype=torch.bfloat16, device=dev)
    h64_o = torch.empty_like(h64_x)
    h64_fa_o = torch.empty_like(h64_x)

    ds_qkv = torch.randn((bs, 16 * 64), dtype=torch.bfloat16, device=dev)
    ds_q, ds_k, _ = ds_qkv.split([12 * 64, 2 * 64, 2 * 64], dim=-1)
    ds_q3 = ds_q.view(bs, 12, 64)
    ds_k3 = ds_k.view(bs, 2, 64)
    ds_ko = torch.empty((bs, 2, 64), dtype=torch.bfloat16, device=dev)

    grp64_x = torch.randn((5, bs * 2, 64), dtype=torch.bfloat16, device=dev)
    grp64_w = 0.8 + 0.4 * torch.rand((5, 64), dtype=torch.bfloat16, device=dev)
    grp64_o = torch.empty_like(grp64_x)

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
        rmsnorm(h64_x, h64_w, eps=1e-5, out=h64_o)
        fused_add_rmsnorm(h64_x, h64_res, h64_w, eps=1e-5, out=h64_fa_o)
        rmsnorm(ds_q3, h64_w, eps=1e-5, out=ds_q3)
        rmsnorm(ds_k3, h64_w, eps=1e-5, out=ds_ko)
        rmsnorm(grp64_x, grp64_w, eps=1e-5, out=grp64_o)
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
        nh64_x = torch.randn_like(h64_x)
        nh64_r = torch.randn_like(h64_res)
        nds_qkv = torch.randn_like(ds_qkv)
        ngrp64 = torch.randn_like(grp64_x)
        nemb = torch.randn_like(mtp_emb)
        nprev = torch.randn_like(mtp_prev)
        npos = torch.randint(0, 3, (bs,), dtype=torch.int64, device=dev)
        npos[step] = 0

        ar_p.copy_(np_)
        ar_d.copy_(nd_)
        ar_b.copy_(nb_)
        qkv.copy_(nqkv)
        grp_raw.copy_(ngrp)
        h64_x.copy_(nh64_x)
        h64_res.copy_(nh64_r)
        ds_qkv.copy_(nds_qkv)
        grp64_x.copy_(ngrp64)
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
        _assert_close(h64_o, rmsnorm_ref(nh64_x, h64_w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"cg h64 {step}")
        ref_fa_n, ref_fa_r = fused_add_rmsnorm_ref(nh64_x, nh64_r, h64_w, eps=1e-5)
        _assert_close(h64_fa_o, ref_fa_n, atol=1.5e-2, rtol=1.5e-2, label=f"cg h64 fa {step}")
        assert torch.equal(h64_res, ref_fa_r)
        _assert_close(ds_q3, rmsnorm_ref(nds_qkv[:, : 12 * 64].view(bs, 12, 64), h64_w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"cg ds q3 {step}")
        _assert_close(ds_ko, rmsnorm_ref(nds_qkv[:, 12 * 64 : 14 * 64].view(bs, 2, 64), h64_w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"cg ds k3 {step}")
        _assert_close(grp64_o, rmsnorm_grouped_ref(ngrp64, grp64_w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"cg grp64 {step}")
        _assert_close(rq_o, rq_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg fqkv q {step}")
        _assert_close(rkv_o, rkv_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg fqkv kv {step}")

        mtp_ref = fused_mtp_input_ref(npos, nemb, nprev, mtp_ew, mtp_hw, eps=1e-5)
        _assert_close(mtp_o32, mtp_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg mtp32 {step}")
        _assert_close(mtp_o64, mtp_ref, atol=1.5e-2, rtol=1.5e-2, label=f"cg mtp64 {step}")

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print("[PASS] Norm/AttnRes CUDA Graph capture & 2 mutated replays (zero cutlass)")


def test_attn_residual_pdl_chain_and_tmem_stress() -> None:
    """Test non-divisible T, CUDA-Graph PDL bank chains, and high-priority aux_stream TMEM SM contention."""
    torch.manual_seed(1190)
    dev = torch.device("cuda")
    cw = torch.randn((7168,), dtype=torch.bfloat16, device=dev) * 0.25
    ow = 0.8 + 0.4 * torch.rand((7168,), dtype=torch.bfloat16, device=dev)

    # 1. Non-divisible T across Decode & Prefill
    for t in (1, 3, 7, 13, 31, 63, 65, 127, 193, 257):
        phase = ExecPhase.DECODE if t <= 31 else ExecPhase.PREFILL
        for nvb in (0, 1, 4, 8):
            p = torch.randn((t, 7168), dtype=torch.bfloat16, device=dev)
            d = torch.randn((t, 7168), dtype=torch.bfloat16, device=dev)
            b = torch.randn((t, 8, 7168), dtype=torch.bfloat16, device=dev)
            p_ref, b_ref = p.clone(), b.clone()
            got = attn_residual(p, b, cw, ow, nvb=nvb, delta=d, phase=phase)
            ref = attn_residual_ref(p_ref, b_ref, cw, ow, nvb=nvb, delta=d)
            _assert_close(got, ref, atol=2.5e-2, rtol=2.5e-2, label=f"attn_res non-div T={t} nvb={nvb}")

    # 2. CUDA-Graph PDL chain: kda_fused_decode / kda_recoverssm_verify -> attn_residual MODE 1 (writing bank[:, 0, :])
    t_ar, h_ar = 16, 56  # 56 * 128 == 7168
    d_proj, dim3 = h_ar * 128, 3 * h_ar * 128
    qkv_d = torch.randn((t_ar, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    rg_d = torch.randn((t_ar, d_proj), dtype=torch.bfloat16, device=dev) * 0.3
    og_d = torch.randn((t_ar, h_ar, 128), dtype=torch.bfloat16, device=dev) * 0.4
    rb_d = torch.randn((t_ar, h_ar), dtype=torch.bfloat16, device=dev) * 0.5
    wc_d = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    al_d = torch.randn((h_ar,), dtype=torch.float32, device=dev) * 0.4 - 1.0
    db_d = torch.randn((h_ar, 128), dtype=torch.float32, device=dev) * 0.2
    nw_d = torch.ones((128,), dtype=torch.float32, device=dev)
    oidx_d = torch.arange(1, t_ar + 1, dtype=torch.int32, device=dev)
    pref0 = torch.randn((t_ar, 7168), dtype=torch.bfloat16, device=dev)
    delt_ar = torch.randn((t_ar, 7168), dtype=torch.bfloat16, device=dev)
    bank0 = torch.full((t_ar, 8, 7168), 5.0, dtype=torch.bfloat16, device=dev)
    cs_d0 = torch.randn((t_ar + 4, 4, dim3), dtype=torch.bfloat16, device=dev) * 0.3
    ss_d0 = torch.randn((t_ar + 4, h_ar, 128, 128), dtype=torch.float32, device=dev) * 0.1

    bank_s = bank0.clone()
    ops.kda_fused_decode(
        qkv_d, rb_d, og_d, wc_d, al_d, db_d, nw_d, cs_d0.clone(), ss_d0.clone(), oidx_d,
        raw_g=rg_d, out=bank_s[:, 0, :].view(t_ar, h_ar, 128),
    )
    torch.cuda.synchronize()
    out_ar_sync = attn_residual(pref0.clone(), bank_s, cw, ow, nvb=4, delta=delt_ar, phase=ExecPhase.DECODE)
    torch.cuda.synchronize()

    s = torch.cuda.Stream(device=dev)
    cs_dw, ss_dw, bank_w, pref_w = cs_d0.clone(), ss_d0.clone(), bank0.clone(), pref0.clone()
    out_ar_w = torch.empty_like(pref_w)
    with torch.cuda.stream(s):
        ops.kda_fused_decode(
            qkv_d, rb_d, og_d, wc_d, al_d, db_d, nw_d, cs_dw, ss_dw, oidx_d,
            raw_g=rg_d, out=bank_w[:, 0, :].view(t_ar, h_ar, 128),
        )
        attn_residual(pref_w, bank_w, cw, ow, nvb=4, delta=delt_ar, phase=ExecPhase.DECODE, out=out_ar_w)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        ops.kda_fused_decode(
            qkv_d, rb_d, og_d, wc_d, al_d, db_d, nw_d, cs_dw, ss_dw, oidx_d,
            raw_g=rg_d, out=bank_w[:, 0, :].view(t_ar, h_ar, 128),
        )
        attn_residual(pref_w, bank_w, cw, ow, nvb=4, delta=delt_ar, phase=ExecPhase.DECODE, out=out_ar_w)
    for _ in range(25):
        cs_dw.copy_(cs_d0)
        ss_dw.copy_(ss_d0)
        bank_w.copy_(bank0)
        pref_w.copy_(pref0)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        _assert_close(out_ar_w, out_ar_sync, atol=1e-3, rtol=1e-3, label="PDL chain FusedDecode->AttnRes(MODE1)")

    # 3. High-priority aux_stream (priority=-1) concurrent TMEM SM-contention stress test
    #    Covers RELEASE_TMEM=False prefill shapes (nvb in {1, 2, 4, 8}, T=512) concurrent with high-priority TMEM kernels!
    lo_stream = torch.cuda.Stream(device=dev, priority=0)
    hi_stream = torch.cuda.Stream(device=dev, priority=-1)
    p_hi0 = torch.randn((192, 7168), dtype=torch.bfloat16, device=dev)
    d_hi = torch.randn((192, 7168), dtype=torch.bfloat16, device=dev)
    b_hi = torch.randn((192, 8, 7168), dtype=torch.bfloat16, device=dev)
    ref_hi = attn_residual_ref(p_hi0.clone(), b_hi.clone(), cw, ow, nvb=4, delta=d_hi)
    for nvb in (1, 2, 4, 8):
        p_lo0 = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
        d_lo = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
        b_lo = torch.randn((512, 8, 7168), dtype=torch.bfloat16, device=dev)
        ref_lo = attn_residual_ref(p_lo0.clone(), b_lo.clone(), cw, ow, nvb=nvb, delta=d_lo)
        out_lo = torch.empty_like(p_lo0)
        out_hi = torch.empty_like(p_hi0)
        for _ in range(10):
            p_lo = p_lo0.clone()
            p_hi = p_hi0.clone()
            torch.cuda.synchronize()
            with torch.cuda.stream(lo_stream):
                attn_residual(p_lo, b_lo, cw, ow, nvb=nvb, delta=d_lo, phase=ExecPhase.PREFILL, out=out_lo)
            with torch.cuda.stream(hi_stream):
                attn_residual(p_hi, b_hi, cw, ow, nvb=4, delta=d_hi, phase=ExecPhase.PREFILL, out=out_hi)
            torch.cuda.synchronize()
        _assert_close(out_lo, ref_lo, atol=2.5e-2, rtol=2.5e-2, label=f"TMEM stress lo nvb={nvb}")
        _assert_close(out_hi, ref_hi, atol=2.5e-2, rtol=2.5e-2, label=f"TMEM stress hi nvb={nvb}")

    print("[PASS] test_attn_residual_pdl_chain_and_tmem_stress")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    status = ops.aot_status()
    assert status["loaded"], f"Expected precompiled AOT bundle: {status}"
    assert "cutlass" not in sys.modules
    test_attn_residual_extended()
    test_attn_residual_delta2()
    test_rmsnorm_strided_and_grouped()
    test_rmsnorm_h64_and_strided_3d()
    test_fused_q_kv_rmsnorm()
    test_fused_mtp_input()
    test_norm_attnres_cuda_graph()
    test_attn_residual_pdl_chain_and_tmem_stress()
    print("ALL NORM & ATTNRES TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
