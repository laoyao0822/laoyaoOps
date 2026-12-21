"""GPU E2E verification suite for Blackwell SM103 AOT KDA + RecoverSSM operators.

Covers all 6 public KDA operators through `laoyao_ops`:
1. `kda_causal_conv1d_prefill` (BF16/FP32 conv_state, SD/DS, bias/silu, COW, slot-0 sink, strided in_proj)
2. `kda_chunk_prefill` (FP32/BF16 ssm_state, bounded/unbounded gate, COW, slot-0 sink, 16-tok checkpoints)
3. `kda_fused_decode` (all 3 dynamic regimes, raw_g & fused f_b_proj, FP32/BF16 state, SD/DS conv, COW)
4. `kda_recoverssm_verify` (Standard & Deferred Fused, FP32 & BF16 tcgen05, varlen/uniform, f_b_proj, o_norm)
5. `kda_recoverssm_commit` (multi-layer L=1..69, FP32/BF16 state, align boundary dual-write, max_q > 8, table)
6. `kda_state_copy` (multi-layer 138-buffer 1-launch copy, mixed dtypes/layouts, padded stride(0), table)

Plus:
- Full Kimi K3.1 Pro KDA layer 5-way cross-consistency on shared weights:
  Prefill <-> Fused Decode <-> RecoverSSM Standard <-> RecoverSSM Deferred Fused <-> Prefix-Cache COW Resume.
- Full CUDA Graph capture + mutated replay across all 6 operators (including `clear_workspaces()` UAF check).
- Strict zero-`cutlass` runtime import check and 93-kernel AOT manifest verification.
"""

from __future__ import annotations

import sys
import warnings

import torch

import laoyao_ops as ops
from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.kernels.ref import (
    kda_causal_conv1d_prefill_ref,
    kda_chunk_prefill_ref,
    kda_fused_decode_ref,
    kda_recoverssm_commit_ref,
    kda_recoverssm_verify_ref,
    kda_state_copy_ref,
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


def _make_conv_state(
    num_slots: int, state_len: int, dim3: int, dtype: torch.dtype, layout: str, dev: torch.device
) -> torch.Tensor:
    if layout == "SD":
        t = torch.randn((num_slots, state_len, dim3), dtype=dtype, device=dev) * 0.3
    else:
        t = torch.randn((num_slots, dim3, state_len), dtype=dtype, device=dev) * 0.3
    t[0].fill_(float("nan"))
    return t


def _make_ssm_state(num_slots: int, h: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    t = torch.randn((num_slots, h, 128, 128), dtype=dtype, device=dev) * 0.05
    t[0].fill_(float("nan"))
    return t


def _assert_slot0_nan_untouched(buf: torch.Tensor, label: str) -> None:
    assert torch.isnan(buf[0]).all(), f"{label}: slot 0 was mutated!"


def test_kda_causal_conv1d_prefill() -> None:
    torch.manual_seed(900)
    dev = torch.device("cuda")

    seqlens = [0, 1, 2, 3, 4, 17, 63, 64, 65, 130]
    cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], dtype=torch.int32, device=dev)
    t_total = int(cu[-1].item())

    for cs_dtype in (torch.bfloat16, torch.float32):
        for layout in ("SD", "DS"):
            for has_bias, act in ((False, "silu"), (True, "none")):
                h = 12 if layout == "SD" else 6
                d_proj = h * 128
                dim3 = 3 * d_proj
                # Row-strided in_proj slice mimicking fused qkv + g + beta projection
                in_proj = torch.randn((t_total, dim3 + d_proj + h + 16), dtype=torch.bfloat16, device=dev) * 0.5
                qkv = in_proj[:, :dim3]
                w = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
                w_arg = w.unsqueeze(1) if has_bias else w
                bias = torch.randn((dim3,), dtype=torch.float32, device=dev) * 0.1 if has_bias else None

                cs = _make_conv_state(24, 5, dim3, cs_dtype, layout, dev)
                cs_ref = cs.clone()

                # Mix: slot-0 sink, cold-start (in=0), has_init=False on valid slot, COW (in!=out), in-place
                in_idx = torch.tensor([1, 0, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.int32, device=dev)
                out_idx = torch.tensor([1, 10, 11, 0, 12, 5, 13, 14, 15, 0], dtype=torch.int32, device=dev)
                has_init = torch.tensor([True, True, False, True, True, True, True, False, True, True], device=dev)
                cow_src_snap = cs[4].clone()

                q, k, v = ops.kda_causal_conv1d_prefill(
                    qkv, w_arg, cs, cu, out_idx,
                    in_state_indices=in_idx,
                    has_initial_state=has_init,
                    bias=bias,
                    activation=act,
                    conv_layout=layout,
                )
                rq, rk, rv = kda_causal_conv1d_prefill_ref(
                    qkv, w, cs_ref, cu, out_idx,
                    in_state_indices=in_idx,
                    has_initial_state=has_init,
                    bias=bias,
                    activation=act,
                    conv_layout=layout,
                )
                for name, got, exp in (("q", q, rq), ("k", k, rk), ("v", v, rv)):
                    assert _max_abs(got, exp) < 1e-2, f"conv1d {cs_dtype}/{layout}/{act} {name}: {_max_abs(got, exp)}"
                assert torch.equal(cs[4], cow_src_snap), "conv1d mutated read-only COW source slot"
                _assert_slot0_nan_untouched(cs, f"conv1d {cs_dtype}/{layout}")
                assert torch.equal(cs[1:], cs_ref[1:]), f"conv1d {cs_dtype}/{layout} conv_state mismatch"

    # T == 0 empty batch
    qkv0 = torch.empty((0, 384), dtype=torch.bfloat16, device=dev)
    w0 = torch.randn((384, 4), dtype=torch.float32, device=dev)
    cs0 = _make_conv_state(4, 3, 384, torch.bfloat16, "SD", dev)
    cu0 = torch.zeros((3,), dtype=torch.int32, device=dev)
    idx0 = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    q0, k0, v0 = ops.kda_causal_conv1d_prefill(qkv0, w0, cs0, cu0, idx0)
    assert q0.shape == (0, 128) and k0.shape == (0, 128) and v0.shape == (0, 128)

    # Fail-fast contracts
    _assert_raises(ValueError, lambda: ops.kda_causal_conv1d_prefill(qkv0, w0, cs0, cu0, idx0, activation="relu"), "bad act")
    _assert_raises(ValueError, lambda: ops.kda_causal_conv1d_prefill(qkv0, w0, cs0, cu0, idx0, conv_layout="XX"), "bad layout")
    _assert_raises(ValueError, lambda: ops.kda_causal_conv1d_prefill(qkv0, w0, cs0[:, :2, :], cu0, idx0), "state_len<3")
    _assert_raises(
        ValueError,
        lambda: ops.kda_causal_conv1d_prefill(
            torch.randn((4, 384), dtype=torch.bfloat16, device=dev),
            w0,
            cs0,
            torch.zeros((1,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
        ),
        "num_seqs==0 with T>0",
    )
    print("[PASS] test_kda_causal_conv1d_prefill")


def test_kda_chunk_prefill() -> None:
    torch.manual_seed(901)
    dev = torch.device("cuda")

    seqlens = [0, 1, 15, 16, 17, 63, 64, 65, 130]
    cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], dtype=torch.int32, device=dev)
    t_total = int(cu[-1].item())
    h = 12

    for state_dtype in (torch.float32, torch.bfloat16):
        for lb in (-5.0, None):
            q = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
            k = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
            v = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
            raw_g = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.7
            beta_buf = torch.randn((t_total, h + 4), dtype=torch.bfloat16, device=dev)
            raw_beta = beta_buf[:, :h]  # strided
            a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
            dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
            dt_arg = dt_bias.reshape(-1) if lb is None else dt_bias

            ssm = _make_ssm_state(30, h, state_dtype, dev)
            ssm_ref = ssm.clone()

            in_idx = torch.tensor([1, 0, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32, device=dev)
            out_idx = torch.tensor([9, 10, 11, 0, 12, 5, 13, 14, 15], dtype=torch.int32, device=dev)
            has_init = torch.tensor([True, True, False, True, True, True, False, True, True], device=dev)
            # Test 16-tok aligned mid-chunk (16, 32, 48, 80) + chunk-boundary (64, 128) checkpoints
            ckpt_off = torch.tensor([0, 0, 0, 16, 16, 48, 64, 64, 80], dtype=torch.int32, device=dev)
            ckpt_idx = torch.tensor([0, 0, 0, 20, 21, 22, 23, 24, 25], dtype=torch.int32, device=dev)
            cow_snap = ssm[4].clone()

            out = ops.kda_chunk_prefill(
                q, k, v, raw_g, raw_beta, a_log, dt_arg, ssm, cu, out_idx,
                in_state_indices=in_idx,
                has_initial_state=has_init,
                lower_bound=lb,
                checkpoint_offsets=ckpt_off,
                checkpoint_state_indices=ckpt_idx,
            )
            ref = kda_chunk_prefill_ref(
                q, k, v, raw_g, raw_beta, a_log, dt_bias, ssm_ref, cu, out_idx,
                in_state_indices=in_idx,
                has_initial_state=has_init,
                lower_bound=lb,
                checkpoint_offsets=ckpt_off,
                checkpoint_state_indices=ckpt_idx,
            )
            tol = 1.5e-2 if state_dtype == torch.float32 else 3.0e-2
            assert _cos_sim(out, ref) > 0.9995, f"chunk_prefill {state_dtype}/{lb} out cos={_cos_sim(out, ref)}"
            assert _rel_l2(out, ref) < tol, f"chunk_prefill {state_dtype}/{lb} out rel_l2={_rel_l2(out, ref)}"
            assert torch.equal(ssm[4], cow_snap), "chunk_prefill mutated read-only COW source"
            _assert_slot0_nan_untouched(ssm, f"chunk_prefill {state_dtype}/{lb}")
            for slot in (9, 10, 11, 12, 5, 13, 14, 15, 20, 21, 22, 23, 24, 25):
                err = _rel_l2(ssm[slot], ssm_ref[slot])
                assert err < tol, f"chunk_prefill {state_dtype}/{lb} slot {slot} rel_l2={err}"

            # Fused on-chip f_b_proj mode (raw_g=None, f_a + f_b_weight) vs unfused & ref
            f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
            f_b_w = torch.randn((h * 128, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
            raw_g_fb = torch.nn.functional.linear(f_a, f_b_w).view(t_total, h, 128).contiguous()
            ssm_fb = _make_ssm_state(30, h, state_dtype, dev)
            ssm_fb_unfused = ssm_fb.clone()
            ssm_fb_ref = ssm_fb.clone()
            cow_snap_fb = ssm_fb[4].clone()

            out_fb = ops.kda_chunk_prefill(
                q, k, v, None, raw_beta, a_log, dt_arg, ssm_fb, cu, out_idx,
                f_a=f_a,
                f_b_weight=f_b_w,
                in_state_indices=in_idx,
                has_initial_state=has_init,
                lower_bound=lb,
                checkpoint_offsets=ckpt_off,
                checkpoint_state_indices=ckpt_idx,
            )
            out_fb_unfused = ops.kda_chunk_prefill(
                q, k, v, raw_g_fb, raw_beta, a_log, dt_arg, ssm_fb_unfused, cu, out_idx,
                in_state_indices=in_idx,
                has_initial_state=has_init,
                lower_bound=lb,
                checkpoint_offsets=ckpt_off,
                checkpoint_state_indices=ckpt_idx,
            )
            ref_fb = kda_chunk_prefill_ref(
                q, k, v, None, raw_beta, a_log, dt_bias, ssm_fb_ref, cu, out_idx,
                f_a=f_a,
                f_b_weight=f_b_w,
                in_state_indices=in_idx,
                has_initial_state=has_init,
                lower_bound=lb,
                checkpoint_offsets=ckpt_off,
                checkpoint_state_indices=ckpt_idx,
            )
            assert _cos_sim(out_fb, out_fb_unfused) > 0.9998, f"fused vs unfused {state_dtype}/{lb} cos={_cos_sim(out_fb, out_fb_unfused)}"
            assert _rel_l2(out_fb, out_fb_unfused) < 8e-3, f"fused vs unfused {state_dtype}/{lb} rel_l2={_rel_l2(out_fb, out_fb_unfused)}"
            assert _cos_sim(out_fb, ref_fb) > 0.9995, f"fused vs ref {state_dtype}/{lb} cos={_cos_sim(out_fb, ref_fb)}"
            assert _rel_l2(out_fb, ref_fb) < tol, f"fused vs ref {state_dtype}/{lb} rel_l2={_rel_l2(out_fb, ref_fb)}"
            assert torch.equal(ssm_fb[4], cow_snap_fb), "fused chunk_prefill mutated read-only COW source"
            _assert_slot0_nan_untouched(ssm_fb, f"fused chunk_prefill {state_dtype}/{lb}")
            for slot in (9, 10, 11, 12, 5, 13, 14, 15, 20, 21, 22, 23, 24, 25):
                assert _rel_l2(ssm_fb[slot], ssm_fb_unfused[slot]) < 5e-3
                assert _rel_l2(ssm_fb[slot], ssm_fb_ref[slot]) < tol

    # T == 0 zero-length COW & cold-start state maintenance (both raw_g & fused f_b_proj)
    ssm0 = _make_ssm_state(8, 4, torch.float32, dev)
    ssm0_ref = ssm0.clone()
    ssm0_fb = ssm0.clone()
    q0 = torch.empty((0, 4, 128), dtype=torch.bfloat16, device=dev)
    b0 = torch.empty((0, 4), dtype=torch.bfloat16, device=dev)
    fa0 = torch.empty((0, 128), dtype=torch.bfloat16, device=dev)
    fbw0 = torch.randn((4 * 128, 128), dtype=torch.bfloat16, device=dev)
    cu0 = torch.zeros((4,), dtype=torch.int32, device=dev)
    in0 = torch.tensor([1, 2, 0], dtype=torch.int32, device=dev)
    out0 = torch.tensor([3, 0, 4], dtype=torch.int32, device=dev)
    has0 = torch.tensor([True, True, False], device=dev)
    o0 = ops.kda_chunk_prefill(
        q0, q0, q0, q0, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
        ssm0, cu0, out0, in_state_indices=in0, has_initial_state=has0,
    )
    o0_fb = ops.kda_chunk_prefill(
        q0, q0, q0, None, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
        ssm0_fb, cu0, out0, f_a=fa0, f_b_weight=fbw0, in_state_indices=in0, has_initial_state=has0,
    )
    assert o0.shape == (0, 4, 128) and o0_fb.shape == (0, 4, 128)
    assert torch.equal(ssm0[3], ssm0_ref[1]) and torch.equal(ssm0_fb[3], ssm0_ref[1])
    assert (ssm0[4] == 0).all() and (ssm0_fb[4] == 0).all()
    _assert_slot0_nan_untouched(ssm0, "chunk_prefill T=0")
    _assert_slot0_nan_untouched(ssm0_fb, "chunk_prefill T=0 fused")

    # H == 1 with padded dim-1 stride on ssm_state (regression for P1-1): check exact FP32 reference!
    ssm_h1_full = torch.zeros((4, 2, 128, 128), dtype=torch.float32, device=dev)
    ssm_h1 = ssm_h1_full[:, :1, :, :]
    ssm_h1_ref = ssm_h1.clone()
    q_h1 = torch.randn((16, 1, 128), dtype=torch.bfloat16, device=dev) * 0.4
    k_h1 = torch.randn((16, 1, 128), dtype=torch.bfloat16, device=dev) * 0.4
    v_h1 = torch.randn((16, 1, 128), dtype=torch.bfloat16, device=dev) * 0.4
    g_h1 = torch.randn((16, 1, 128), dtype=torch.bfloat16, device=dev) * 0.4
    b_h1 = torch.randn((16, 1), dtype=torch.bfloat16, device=dev)
    al_h1 = torch.zeros((1,), device=dev)
    dt_h1 = torch.zeros((1, 128), device=dev)
    cu_h1 = torch.tensor([0, 16], dtype=torch.int32, device=dev)
    out_h1_idx = torch.tensor([1], dtype=torch.int32, device=dev)
    in_h1_idx = torch.tensor([0], dtype=torch.int32, device=dev)
    o_h1 = ops.kda_chunk_prefill(
        q_h1, k_h1, v_h1, g_h1, b_h1, al_h1, dt_h1,
        ssm_h1, cu_h1, out_h1_idx, in_state_indices=in_h1_idx,
    )
    o_h1_ref = kda_chunk_prefill_ref(
        q_h1, k_h1, v_h1, g_h1, b_h1, al_h1, dt_h1,
        ssm_h1_ref, cu_h1, out_h1_idx, in_state_indices=in_h1_idx,
    )
    assert o_h1.shape == (16, 1, 128) and torch.isfinite(o_h1).all()
    assert _cos_sim(o_h1, o_h1_ref) > 0.9995, f"H==1 padded stride cos={_cos_sim(o_h1, o_h1_ref)}"
    assert _rel_l2(o_h1, o_h1_ref) < 2e-2, f"H==1 padded stride rel_l2={_rel_l2(o_h1, o_h1_ref)}"
    assert _rel_l2(ssm_h1[1], ssm_h1_ref[1]) < 2e-2, f"H==1 padded stride state rel_l2={_rel_l2(ssm_h1[1], ssm_h1_ref[1])}"
    assert (ssm_h1_full[:, 1:, :, :] == 0).all(), "H==1 padded stride mutated adjacent head slice"

    # Fail-fast checks
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, q0, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, checkpoint_offsets=in0,
        ),
        "half checkpoint args",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, q0, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, lower_bound=1.0,
        ),
        "positive lower_bound",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, q0, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, f_a=fa0, f_b_weight=fbw0,
        ),
        "both raw_g and (f_a, f_b_weight)",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, None, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0,
        ),
        "neither raw_g nor (f_a, f_b_weight)",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, None, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, f_a=fa0,
        ),
        "only f_a without f_b_weight",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, None, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, f_b_weight=fbw0,
        ),
        "only f_b_weight without f_a",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, None, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, f_a=torch.empty((0, 64), dtype=torch.bfloat16, device=dev), f_b_weight=fbw0,
        ),
        "mismatched f_a shape",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, None, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, f_a=fa0, f_b_weight=torch.randn((2 * 128, 128), dtype=torch.bfloat16, device=dev),
        ),
        "mismatched f_b_weight shape",
    )
    _assert_raises(
        ValueError,
        lambda: ops.kda_chunk_prefill(
            q0, q0, q0, None, b0, torch.zeros((4,), device=dev), torch.zeros((4, 128), device=dev),
            ssm0, cu0, out0, f_a=fa0.float(), f_b_weight=fbw0,
        ),
        "wrong f_a dtype",
    )
    print("[PASS] test_kda_chunk_prefill")


def test_kda_fused_decode() -> None:
    torch.manual_seed(902)
    dev = torch.device("cuda")

    # Cover all 5 dynamic regimes on 148-SM B300: Cluster-Split 8 (B=1), Cluster-Split 4 (B=6),
    # Cluster-Split 2 (B=16), Chunked Wide (B=24), Persistent WS (B=64), plus B=0 empty batch
    configs = [
        (1, 12, torch.float32, torch.bfloat16, "SD", torch.bfloat16, False, -5.0),
        (6, 12, torch.bfloat16, torch.float32, "DS", torch.float32, True, -5.0),
        (16, 12, torch.float32, torch.bfloat16, "SD", torch.bfloat16, True, None),
        (24, 12, torch.float32, torch.bfloat16, "SD", torch.bfloat16, True, -5.0),
        (64, 12, torch.bfloat16, torch.bfloat16, "SD", torch.float32, False, -5.0),
        (0, 12, torch.float32, torch.bfloat16, "SD", torch.bfloat16, True, -5.0),
    ]
    for b_size, h, s_dtype, c_dtype, layout, nw_dtype, fuse_fb, lb in configs:
        d_proj = h * 128
        dim3 = 3 * d_proj
        in_proj = torch.randn((b_size, dim3 + d_proj + d_proj + h + 16), dtype=torch.bfloat16, device=dev) * 0.4
        qkv = in_proj[:, :dim3]
        raw_g = in_proj[:, dim3 : dim3 + d_proj]
        o_gate = in_proj[:, dim3 + d_proj : dim3 + 2 * d_proj].view(b_size, h, 128)
        raw_beta = in_proj[:, dim3 + 2 * d_proj : dim3 + 2 * d_proj + h]
        f_a = torch.randn((b_size, 128), dtype=torch.bfloat16, device=dev) * 0.4
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)

        w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        nw = (torch.randn((128,), dtype=nw_dtype, device=dev) * 0.3 + 1.0).contiguous()

        num_slots = max(b_size * 2 + 4, 8)
        cs = _make_conv_state(num_slots, 5, dim3, c_dtype, layout, dev)
        ss = _make_ssm_state(num_slots, h, s_dtype, dev)
        cs_ref, ss_ref = cs.clone(), ss.clone()

        out_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        in_idx = out_idx.clone()
        has_init = torch.ones((b_size,), dtype=torch.bool, device=dev)
        if b_size >= 4:
            out_idx[0] = 0            # slot-0 sink -> out[0] == 0.0 exact
            in_idx[1] = 0             # cold start
            has_init[2] = False       # cold start via mask
            in_idx[3] = b_size + 2    # COW from separate read-only slot
            cow_c_snap = cs[b_size + 2].clone()
            cow_s_snap = ss[b_size + 2].clone()

        kwargs = dict(
            in_state_indices=in_idx,
            has_initial_state=has_init,
            lower_bound=lb,
            norm_eps=1e-5,
            conv_layout=layout,
        )
        if fuse_fb:
            kwargs["f_a"] = f_a
            kwargs["f_b_weight"] = f_b_w
        else:
            kwargs["raw_g"] = raw_g

        out = ops.kda_fused_decode(
            qkv, raw_beta, o_gate, w_conv, a_log, dt_bias, nw, cs, ss, out_idx, **kwargs
        )
        ref = kda_fused_decode_ref(
            qkv, raw_beta, o_gate, w_conv, a_log, dt_bias, nw, cs_ref, ss_ref, out_idx, **kwargs
        )
        if b_size == 0:
            assert out.shape == (0, h, 128)
            continue

        assert _cos_sim(out, ref) > 0.9998, f"decode B={b_size} out cos={_cos_sim(out, ref)}"
        assert _max_abs(out, ref) < 1e-2, f"decode B={b_size} out max_abs={_max_abs(out, ref)}"
        assert _max_abs(ss[1:], ss_ref[1:]) < (1e-3 if s_dtype == torch.float32 else 5e-3)
        assert _max_abs(cs[1:], cs_ref[1:]) < 1e-3
        _assert_slot0_nan_untouched(cs, f"decode B={b_size} cs")
        _assert_slot0_nan_untouched(ss, f"decode B={b_size} ss")
        if b_size >= 4:
            assert (out[0] == 0).all(), "decode slot-0 sink did not zero out[0]"
            assert torch.equal(cs[b_size + 2], cow_c_snap), "decode mutated COW conv source"
            assert torch.equal(ss[b_size + 2], cow_s_snap), "decode mutated COW ssm source"

    # Fail-fast: passing both raw_g and f_a
    _assert_raises(
        ValueError,
        lambda: ops.kda_fused_decode(
            qkv, raw_beta, o_gate, w_conv, a_log, dt_bias, nw, cs, ss, out_idx,
            raw_g=raw_g, f_a=f_a, f_b_weight=f_b_w,
        ),
        "both raw_g and f_a",
    )
    print("[PASS] test_kda_fused_decode")


def test_kda_recoverssm_verify_and_commit() -> None:
    torch.manual_seed(903)
    dev = torch.device("cuda")
    h = 12
    d_proj = h * 128
    dim3 = 3 * d_proj

    # --- 1. RecoverSSM Verify (Standard + Deferred, FP32 & BF16, all optimized hot paths) ---
    verify_cases = [
        (4, None, 5, torch.float32, torch.bfloat16, "SD", False, False, False, -5.0),
        (6, [0, 1, 2, 5, 3, 4], 5, torch.bfloat16, torch.bfloat16, "SD", True, True, True, -5.0),
        (32, None, 5, torch.float32, torch.float32, "DS", True, True, True, None),
        (32, None, 5, torch.float32, torch.bfloat16, "SD", True, True, True, -5.0),     # FP32 WS kFusedFull SD
        (32, None, 5, torch.float32, torch.float32, "DS", True, True, True, -5.0),      # FP32 WS kFusedFull DS
        (32, None, 5, torch.bfloat16, torch.bfloat16, "DS", False, False, False, -5.0), # BF16 5-warp DS WS
        (32, None, 5, torch.bfloat16, torch.bfloat16, "SD", False, False, False, -5.0), # BF16 4-warp SD kStdFast
        (32, None, 4, torch.bfloat16, torch.bfloat16, "DS", False, True, False, -5.0),  # BF16 General + o_norm
    ]
    for b_size, qlens, max_q, s_dtype, c_dtype, layout, fuse_fb, fuse_onorm, use_def, lb in verify_cases:
        if qlens is None:
            t_total = b_size * max_q
            qsl = None
        else:
            cu_list = [0]
            for qlen in qlens:
                cu_list.append(cu_list[-1] + qlen)
            t_total = cu_list[-1]
            qsl = torch.tensor(cu_list, dtype=torch.int32, device=dev)

        qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.4
        raw_g = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5
        f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
        raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev)
        o_gate = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev)
        w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.3 + 1.0

        num_slots = b_size + 4
        cs = _make_conv_state(num_slots, max_q + 3, dim3, c_dtype, layout, dev)
        ss = _make_ssm_state(num_slots, h, s_dtype, dev)
        cs_ref, ss_ref = cs.clone(), ss.clone()

        state_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        state_idx[0] = 0  # slot-0 sink
        rec_rows = torch.arange(b_size, dtype=torch.int32, device=dev)
        rec_rows[1] = -1  # scratch-only row

        corr = torch.randn((b_size, h, max_q, 128), dtype=torch.float32, device=dev) * 0.1
        kg = torch.randn((b_size, h, max_q, 256), dtype=torch.bfloat16, device=dev) * 0.3
        corr_ref, kg_ref = corr.clone(), kg.clone()

        pend = None
        if use_def:
            pend = torch.randint(0, max_q + 1, (b_size,), dtype=torch.int32, device=dev)
            pend[0] = 2

        kwargs = dict(
            query_start_loc=qsl,
            pending_accepted=pend,
            lower_bound=lb,
            norm_eps=1e-5,
            conv_layout=layout,
        )
        if fuse_fb:
            kwargs["f_a"] = f_a
            kwargs["f_b_weight"] = f_b_w
        else:
            kwargs["raw_g"] = raw_g
        if fuse_onorm:
            kwargs["o_gate"] = o_gate
            kwargs["norm_weight"] = nw

        out = ops.kda_recoverssm_verify(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs, ss, state_idx, rec_rows, corr, kg, **kwargs
        )
        ref = kda_recoverssm_verify_ref(
            qkv, raw_beta, w_conv, a_log, dt_bias, cs_ref, ss_ref, state_idx, rec_rows, corr_ref, kg_ref, **kwargs
        )

        assert _cos_sim(out, ref) > 0.9995, f"verify cos={_cos_sim(out, ref)}"
        assert _max_abs(out, ref) < (5e-3 if s_dtype == torch.float32 else 2.5e-2)
        assert _max_abs(ss[1:], ss_ref[1:]) < (1e-3 if s_dtype == torch.float32 else 3e-3)
        assert _max_abs(cs[1:], cs_ref[1:]) < 1e-3
        assert _max_abs(corr, corr_ref) < (1e-3 if s_dtype == torch.float32 else 5e-3)
        assert _max_abs(kg, kg_ref) < 1e-2
        _assert_slot0_nan_untouched(cs, "verify cs")
        _assert_slot0_nan_untouched(ss, "verify ss")
        if not use_def:
            assert torch.equal(ss[1:], ss_ref[1:]), "standard verify must not mutate ssm_state"

    # Fail-fast: conv_state_len < max_Q + 2 (regression for P0-4)
    _assert_raises(
        ValueError,
        lambda: ops.kda_recoverssm_verify(
            qkv, raw_beta, w_conv, a_log, dt_bias,
            _make_conv_state(num_slots, max_q + 1, dim3, torch.bfloat16, "SD", dev),
            ss, state_idx, rec_rows, corr, kg, query_start_loc=qsl, raw_g=raw_g,
        ),
        "verify conv_state_len < max_Q + 2",
    )

    # --- 2. RecoverSSM Multi-Layer Commit (fast max_q=5 & general max_q=10, align boundary, table) ---
    for state_dtype, layout, max_q, num_layers, use_table in (
        (torch.float32, "SD", 5, 4, False),
        (torch.bfloat16, "SD", 5, 69, True),
        (torch.float32, "DS", 10, 2, True),  # general arbitrary-Q > 8 path + align boundary
    ):
        b_size = 6
        num_slots = 16
        c_dtype = torch.bfloat16 if layout == "SD" else torch.float32
        conv_states = [_make_conv_state(num_slots, max_q + 3, dim3, c_dtype, layout, dev) for _ in range(num_layers)]
        ssm_states = [_make_ssm_state(num_slots, h, state_dtype, dev) for _ in range(num_layers)]
        corr_caches = [torch.randn((b_size, h, max_q, 128), dtype=torch.float32, device=dev) * 0.1 for _ in range(num_layers)]
        kg_caches = [torch.randn((b_size, h, max_q, 256), dtype=torch.bfloat16, device=dev) * 0.3 for _ in range(num_layers)]
        a_logs = [torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0 for _ in range(num_layers)]
        dt_biases = [torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2 for _ in range(num_layers)]

        cs_refs = [t.clone() for t in conv_states]
        ss_refs = [t.clone() for t in ssm_states]

        src_idx = torch.tensor([1, 2, 3, 4, 0, 5], dtype=torch.int32, device=dev)
        dst_idx = torch.tensor([1, 7, 0, 8, 9, 5], dtype=torch.int32, device=dev)
        rec_rows = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int32, device=dev)
        commit_lens = torch.tensor([max_q, 3, 2, 0, 2, 3], dtype=torch.int32, device=dev)
        bnd_idx = torch.tensor([10, 7, 11, 12, 13, 14], dtype=torch.int32, device=dev)
        bnd_lens = torch.tensor([max_q - 2, 1, 2, 0, 1, 2], dtype=torch.int32, device=dev)

        if use_table:
            tbl = ops.pack_kda_recoverssm_commit_table(
                conv_states, ssm_states, corr_caches, kg_caches, a_logs, dt_biases, conv_layout=layout
            )
            ops.kda_recoverssm_commit(
                src_idx, dst_idx, rec_rows, commit_lens,
                table=tbl,
                boundary_state_indices=bnd_idx,
                boundary_recovery_lens=bnd_lens,
                lower_bound=-5.0,
            )
        else:
            ops.kda_recoverssm_commit(
                src_idx, dst_idx, rec_rows, commit_lens,
                conv_states=conv_states,
                ssm_states=ssm_states,
                correction_caches=corr_caches,
                key_gate_caches=kg_caches,
                a_logs=a_logs,
                dt_biases=dt_biases,
                boundary_state_indices=bnd_idx,
                boundary_recovery_lens=bnd_lens,
                lower_bound=-5.0,
                conv_layout=layout,
            )

        kda_recoverssm_commit_ref(
            cs_refs, ss_refs, corr_caches, kg_caches, a_logs, dt_biases,
            src_idx, dst_idx, rec_rows, commit_lens,
            boundary_state_indices=bnd_idx,
            boundary_recovery_lens=bnd_lens,
            lower_bound=-5.0,
            conv_layout=layout,
        )
        for l_idx in (0, num_layers - 1):
            assert torch.equal(conv_states[l_idx][1:], cs_refs[l_idx][1:]), f"commit layer {l_idx} conv mismatch"
            err = _max_abs(ssm_states[l_idx][1:], ss_refs[l_idx][1:])
            assert err < (1e-4 if state_dtype == torch.float32 else 5e-3), f"commit layer {l_idx} ssm err={err}"
            _assert_slot0_nan_untouched(conv_states[l_idx], f"commit cs L={l_idx}")
            _assert_slot0_nan_untouched(ssm_states[l_idx], f"commit ss L={l_idx}")

    print("[PASS] test_kda_recoverssm_verify_and_commit")


def test_kda_recoverssm_commit_ds() -> None:
    """Comprehensive DS conv_state compaction & fused commit verification."""
    torch.manual_seed(907)
    dev = torch.device("cuda")

    # (state_dtype, conv_dtype, H, max_q, conv_width, num_layers, align, lower_bound, unaligned_slot)
    cases = [
        # Fused DS fast path (`max_q <= 8`, `3 <= W <= 10`) across widths {3, 4, 9, 10}, BF16 & FP32
        (torch.bfloat16, torch.bfloat16, 12, 1, 3, 2, False, -5.0, False),
        (torch.bfloat16, torch.bfloat16, 12, 1, 3, 2, True, -5.0, False),
        (torch.bfloat16, torch.float32, 7, 2, 4, 2, False, None, False),
        (torch.float32, torch.bfloat16, 7, 7, 9, 2, True, -5.0, False),
        (torch.bfloat16, torch.bfloat16, 12, 8, 10, 4, False, -5.0, False),
        (torch.bfloat16, torch.bfloat16, 12, 8, 10, 4, True, -5.0, False),
        (torch.bfloat16, torch.float32, 12, 8, 10, 2, True, None, False),
        (torch.float32, torch.float32, 1, 8, 10, 2, True, -5.0, False),
        # Unaligned DS pointer / padded slot stride in fused DS path (exercises scalar fallback)
        (torch.bfloat16, torch.bfloat16, 3, 6, 9, 2, True, -5.0, True),
        (torch.float32, torch.float32, 3, 6, 9, 2, False, -5.0, True),
        # Standalone TMA DS path (`max_q > 8` or `11 <= W <= 21`) & unaligned standalone DS
        (torch.bfloat16, torch.bfloat16, 4, 10, 13, 2, True, -5.0, False),
        (torch.float32, torch.float32, 4, 10, 13, 2, False, None, False),
        (torch.bfloat16, torch.bfloat16, 3, 10, 13, 2, True, -5.0, True),
        # Wide DS (`W > 21`) -> general strided compaction + fast SSM fold
        (torch.bfloat16, torch.bfloat16, 4, 8, 24, 2, True, -5.0, False),
        (torch.float32, torch.float32, 4, 8, 24, 2, False, -5.0, False),
    ]

    for s_dtype, c_dtype, h, max_q, conv_width, num_layers, align, lb, unaligned_slot in cases:
        dim3 = 3 * h * 128
        b_size = 10
        num_slots = 24
        if unaligned_slot:
            # Slice off 1 element in dim 0 after padding slot stride so slot pointers are NOT 16B aligned
            raw_slots = [
                torch.randn((num_slots, dim3 * conv_width + 3), dtype=c_dtype, device=dev) * 0.3
                for _ in range(num_layers)
            ]
            conv_states = []
            for r in raw_slots:
                r[0].fill_(float("nan"))
                # Offset start by +1 element (2B or 4B -> guaranteed misaligned for 16B TMA!)
                cs = r[:, 1 : 1 + dim3 * conv_width].view(num_slots, dim3, conv_width)
                conv_states.append(cs)
        else:
            conv_states = [
                _make_conv_state(num_slots, conv_width, dim3, c_dtype, "DS", dev)
                for _ in range(num_layers)
            ]
        ssm_states = [_make_ssm_state(num_slots, h, s_dtype, dev) for _ in range(num_layers)]
        corr_caches = [
            torch.randn((b_size, h, max_q, 128), dtype=torch.float32, device=dev) * 0.1
            for _ in range(num_layers)
        ]
        kg_caches = [
            torch.randn((b_size, h, max_q, 256), dtype=torch.bfloat16, device=dev) * 0.3
            for _ in range(num_layers)
        ]
        a_logs = [torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0 for _ in range(num_layers)]
        dt_biases = [torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2 for _ in range(num_layers)]

        cs_refs = [t.clone() for t in conv_states]
        ss_refs = [t.clone() for t in ssm_states]

        # Exercise every aliasing & edge combination in one batch:
        # 0: in-place (dst==src), clen=max_q, distinct bnd
        # 1: in-place (dst==src), clen=1 (no-op main), distinct bnd (must still write bnd!)
        # 2: in-place (dst==src), clen=1 (no-op main), no bnd
        # 3: out-of-place COW (dst!=src), preserve src and dst[:, 3:]
        # 4: bnd==src while dst!=src (bnd mutates src, dst must still read ORIGINAL src!)
        # 5: bnd==dst (final overwrites boundary cleanly)
        # 6: dst==0 with active bnd (boundary-only write)
        # 7: clen==0 (inactive)
        # 8: src==0 (slot-0 sink inactive)
        # 9: rec==-1 (inactive)
        src_idx = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 0, 9], dtype=torch.int32, device=dev)
        dst_idx = torch.tensor([1, 2, 3, 11, 12, 13, 0, 14, 15, 9], dtype=torch.int32, device=dev)
        rec_rows = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, -1], dtype=torch.int32, device=dev)
        c_mid = max(1, min(3, max_q))
        c_hi = max(1, max_q - 1)
        commit_lens = torch.tensor([max_q, 1, 1, c_mid, max_q, c_hi, c_mid, 0, c_mid, c_mid], dtype=torch.int32, device=dev)
        bnd_idx = (
            torch.tensor([16, 17, 0, 18, 5, 13, 19, 20, 21, 22], dtype=torch.int32, device=dev)
            if align
            else None
        )
        bnd_lens = (
            torch.tensor([max(1, max_q - 2), 1, 0, 1, max(1, c_mid - 1), 1, 1, 0, 1, 1], dtype=torch.int32, device=dev)
            if align
            else None
        )

        tbl = ops.pack_kda_recoverssm_commit_table(
            conv_states, ssm_states, corr_caches, kg_caches, a_logs, dt_biases, conv_layout="DS"
        )
        ops.kda_recoverssm_commit(
            src_idx,
            dst_idx,
            rec_rows,
            commit_lens,
            table=tbl,
            boundary_state_indices=bnd_idx,
            boundary_recovery_lens=bnd_lens,
            lower_bound=lb,
        )
        kda_recoverssm_commit_ref(
            cs_refs,
            ss_refs,
            corr_caches,
            kg_caches,
            a_logs,
            dt_biases,
            src_idx,
            dst_idx,
            rec_rows,
            commit_lens,
            boundary_state_indices=bnd_idx,
            boundary_recovery_lens=bnd_lens,
            lower_bound=lb,
            conv_layout="DS",
        )
        tag = f"DS {s_dtype}/{c_dtype} H={h} Q={max_q} W={conv_width} align={align} lb={lb} unal={unaligned_slot}"
        for l_idx in range(num_layers):
            assert torch.equal(conv_states[l_idx][1:], cs_refs[l_idx][1:]), f"{tag} L={l_idx} conv mismatch"
            err = _max_abs(ssm_states[l_idx][1:], ss_refs[l_idx][1:])
            assert err < (1e-4 if s_dtype == torch.float32 else 5e-3), f"{tag} L={l_idx} ssm err={err}"
            _assert_slot0_nan_untouched(conv_states[l_idx], f"{tag} cs L={l_idx}")
            _assert_slot0_nan_untouched(ssm_states[l_idx], f"{tag} ss L={l_idx}")

    # Back-to-back stream ordering check (verifies TMA bulk_store visibility to immediate consumer on same stream)
    h = 12
    dim3 = 3 * h * 128
    cs_seq = [_make_conv_state(12, 10, dim3, torch.bfloat16, "DS", dev) for _ in range(4)]
    ss_seq = [_make_ssm_state(12, h, torch.bfloat16, dev) for _ in range(4)]
    uc_seq = [torch.randn((8, h, 8, 128), dtype=torch.float32, device=dev) * 0.1 for _ in range(4)]
    kg_seq = [torch.randn((8, h, 8, 256), dtype=torch.bfloat16, device=dev) * 0.3 for _ in range(4)]
    al_seq = [torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0 for _ in range(4)]
    db_seq = [torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2 for _ in range(4)]
    cs_seq_ref = [t.clone() for t in cs_seq]
    ss_seq_ref = [t.clone() for t in ss_seq]
    tbl_seq = ops.pack_kda_recoverssm_commit_table(cs_seq, ss_seq, uc_seq, kg_seq, al_seq, db_seq, conv_layout="DS")
    s_idx = torch.arange(1, 9, dtype=torch.int32, device=dev)
    r_idx = torch.arange(8, dtype=torch.int32, device=dev)
    for step_clen in (3, 2, 4, 2):
        cl = torch.full((8,), step_clen, dtype=torch.int32, device=dev)
        ops.kda_recoverssm_commit(s_idx, s_idx, r_idx, cl, table=tbl_seq)
        kda_recoverssm_commit_ref(cs_seq_ref, ss_seq_ref, uc_seq, kg_seq, al_seq, db_seq, s_idx, s_idx, r_idx, cl, conv_layout="DS")
    for l_idx in range(4):
        assert torch.equal(cs_seq[l_idx][1:], cs_seq_ref[l_idx][1:]), f"DS back-to-back L={l_idx} conv mismatch"

    print("[PASS] test_kda_recoverssm_commit_ds")


def test_kda_state_copy() -> None:
    torch.manual_seed(904)
    dev = torch.device("cuda")
    h = 12
    dim3 = 3 * h * 128

    # 69-layer realistic mix: BF16 SD conv_states + FP32 ssm_states (138 buffers in 1 GPU launch)
    num_layers = 69
    num_slots = 12
    conv_states = [_make_conv_state(num_slots, 4, dim3, torch.bfloat16, "SD", dev) for _ in range(num_layers)]
    # Give layer 0 a padded slot stride to verify non-compact dim-0 stride support
    padded_pool = torch.randn((num_slots, h + 1, 128, 128), dtype=torch.float32, device=dev)
    padded_pool[0].fill_(float("nan"))
    ssm_states = [padded_pool[:, :h, :, :]] + [
        _make_ssm_state(num_slots, h, torch.float32 if i % 2 == 0 else torch.bfloat16, dev)
        for i in range(1, num_layers)
    ]

    cs_refs = [t.clone() for t in conv_states]
    ss_refs = [t.clone() for t in ssm_states]

    src_idx = torch.tensor([1, 2, 0, 3, -1, 4], dtype=torch.int32, device=dev)
    dst_idx = torch.tensor([6, 2, 7, 0, 8, 9], dtype=torch.int32, device=dev)

    tbl = ops.pack_kda_state_copy_table([*conv_states, *ssm_states])
    ops.kda_state_copy(src_idx, dst_idx, table=tbl)
    kda_state_copy_ref(cs_refs, ss_refs, src_idx, dst_idx)

    for l_idx in (0, 1, 34, 68):
        assert torch.equal(conv_states[l_idx][1:], cs_refs[l_idx][1:]), f"state_copy conv L={l_idx}"
        assert torch.equal(ssm_states[l_idx][1:], ss_refs[l_idx][1:]), f"state_copy ssm L={l_idx}"
        _assert_slot0_nan_untouched(conv_states[l_idx], f"state_copy cs L={l_idx}")
        _assert_slot0_nan_untouched(ssm_states[l_idx], f"state_copy ss L={l_idx}")

    # Direct eager list convenience + empty pairs no-op
    ops.kda_state_copy(
        torch.empty((0,), dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev),
        conv_states=conv_states[:2],
        ssm_states=ssm_states[:2],
    )

    # Fail-fast on non-contiguous per-slot view (transposed conv_state)
    _assert_raises(
        ValueError,
        lambda: ops.pack_kda_state_copy_table([conv_states[0].transpose(1, 2)]),
        "non-contiguous slot0",
    )
    print("[PASS] test_kda_state_copy")


def test_full_kimi_k31p_kda_layer_cross_consistency() -> None:
    """5-way E2E equivalence on shared Kimi K3.1 Pro weights:
    Prefill <-> Fused Decode <-> RecoverSSM Standard <-> RecoverSSM Deferred Fused <-> Prefix-Cache COW.
    """
    torch.manual_seed(905)
    dev = torch.device("cuda")
    h = 12
    d_proj = h * 128
    dim3 = 3 * d_proj
    t_prefix = 64
    t_tail = 10
    t_total = t_prefix + t_tail

    # Shared layer weights
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.5
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.2 + 1.0

    # Shared sequence activations
    qkv_all = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    f_a_all = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
    raw_g_all = (f_a_all.float() @ f_b_w.float().t()).to(torch.bfloat16).view(t_total, h, 128)
    raw_beta_all = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev) * 0.5
    o_gate_all = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.5

    for state_dtype in (torch.float32, torch.bfloat16):
        # --- Path A: Full 74-token Prefill (with prefix checkpoint at token 64) ---
        cs_a = torch.zeros((4, 8, dim3), dtype=torch.bfloat16, device=dev)
        ss_a = torch.zeros((4, h, 128, 128), dtype=state_dtype, device=dev)
        cu_all = torch.tensor([0, t_total], dtype=torch.int32, device=dev)
        slot1 = torch.tensor([1], dtype=torch.int32, device=dev)
        zero_in = torch.tensor([0], dtype=torch.int32, device=dev)
        q_a, k_a, v_a = ops.kda_causal_conv1d_prefill(
            qkv_all, w_conv, cs_a, cu_all, slot1, in_state_indices=zero_in
        )
        o_a_raw = ops.kda_chunk_prefill(
            q_a.view(t_total, h, 128),
            k_a.view(t_total, h, 128),
            v_a.view(t_total, h, 128),
            raw_g_all,
            raw_beta_all,
            a_log,
            dt_bias,
            ss_a,
            cu_all,
            slot1,
            in_state_indices=zero_in,
            lower_bound=-5.0,
            checkpoint_offsets=torch.tensor([t_prefix], dtype=torch.int32, device=dev),
            checkpoint_state_indices=torch.tensor([2], dtype=torch.int32, device=dev),
        )
        y_a = ops.fused_rmsnorm_gated(
            o_a_raw,
            o_gate_all,
            nw,
            eps=1e-5,
            activation="sigmoid",
        )

        # Prepare prefix-64 base state via Prefill(64) for Paths B, C, D, E
        cs_pre = torch.zeros((6, 8, dim3), dtype=torch.bfloat16, device=dev)
        ss_pre = torch.zeros((6, h, 128, 128), dtype=state_dtype, device=dev)
        cu_pre = torch.tensor([0, t_prefix], dtype=torch.int32, device=dev)
        qp, kp, vp = ops.kda_causal_conv1d_prefill(
            qkv_all[:t_prefix], w_conv, cs_pre, cu_pre, slot1, in_state_indices=zero_in
        )
        ops.kda_chunk_prefill(
            qp.view(t_prefix, h, 128),
            kp.view(t_prefix, h, 128),
            vp.view(t_prefix, h, 128),
            raw_g_all[:t_prefix],
            raw_beta_all[:t_prefix],
            a_log,
            dt_bias,
            ss_pre,
            cu_pre,
            slot1,
            in_state_indices=zero_in,
            lower_bound=-5.0,
        )
        # Verify checkpoint slot 2 from Path A matches Prefill(64) state
        assert _rel_l2(ss_a[2], ss_pre[1]) < 1e-4, f"{state_dtype}: ckpt@64 != Prefill(64)"

        # --- Path B: Prefill(64) + 10x kda_fused_decode (with fused f_b_proj) ---
        cs_b, ss_b = cs_pre.clone(), ss_pre.clone()
        outs_b = []
        for t in range(t_prefix, t_total):
            y_t = ops.kda_fused_decode(
                qkv_all[t : t + 1],
                raw_beta_all[t : t + 1],
                o_gate_all[t : t + 1],
                w_conv,
                a_log,
                dt_bias,
                nw,
                cs_b,
                ss_b,
                slot1,
                f_a=f_a_all[t : t + 1],
                f_b_weight=f_b_w,
                lower_bound=-5.0,
                norm_eps=1e-5,
            )
            outs_b.append(y_t[0])
        y_b_tail = torch.stack(outs_b, dim=0)

        # --- Path C: Prefill(64) + RecoverSSM Standard (verify -> commit x 3 steps: accept 3, 4, 3) ---
        cs_c, ss_c = cs_pre.clone(), ss_pre.clone()
        max_q = 5
        corr_c = torch.zeros((1, h, max_q, 128), dtype=torch.float32, device=dev)
        kg_c = torch.zeros((1, h, max_q, 256), dtype=torch.bfloat16, device=dev)
        rec0 = torch.tensor([0], dtype=torch.int32, device=dev)
        commit_tbl_c = ops.pack_kda_recoverssm_commit_table(
            [cs_c], [ss_c], [corr_c], [kg_c], [a_log], [dt_bias], conv_layout="SD"
        )
        outs_c = []
        pos = t_prefix
        for qlen, acc in ((5, 3), (5, 4), (4, 3)):
            # Append speculative rejected garbage tokens after `pos + acc` to prove rollback exactness!
            qkv_step = qkv_all[pos : pos + acc]
            fa_step = f_a_all[pos : pos + acc]
            beta_step = raw_beta_all[pos : pos + acc]
            og_step = o_gate_all[pos : pos + acc]
            if qlen > acc:
                pad = qlen - acc
                qkv_step = torch.cat([qkv_step, torch.randn((pad, dim3), dtype=torch.bfloat16, device=dev)], dim=0)
                fa_step = torch.cat([fa_step, torch.randn((pad, 128), dtype=torch.bfloat16, device=dev)], dim=0)
                beta_step = torch.cat([beta_step, torch.randn((pad, h), dtype=torch.bfloat16, device=dev)], dim=0)
                og_step = torch.cat([og_step, torch.randn((pad, h, 128), dtype=torch.bfloat16, device=dev)], dim=0)
            y_step = ops.kda_recoverssm_verify(
                qkv_step, beta_step, w_conv, a_log, dt_bias, cs_c, ss_c,
                slot1, rec0, corr_c, kg_c,
                f_a=fa_step, f_b_weight=f_b_w, o_gate=og_step, norm_weight=nw,
                lower_bound=-5.0, norm_eps=1e-5,
            )
            outs_c.append(y_step[:acc])
            ops.kda_recoverssm_commit(
                slot1, slot1, rec0, torch.tensor([acc], dtype=torch.int32, device=dev),
                table=commit_tbl_c, lower_bound=-5.0,
            )
            pos += acc
        y_c_tail = torch.cat(outs_c, dim=0)

        # --- Path D: Prefill(64) + RecoverSSM Deferred Fused (verify(pend=0)->verify(pend=3)->verify(pend=4)->commit(3)) ---
        cs_d, ss_d = cs_pre.clone(), ss_pre.clone()
        corr_d = torch.zeros((1, h, max_q, 128), dtype=torch.float32, device=dev)
        kg_d = torch.zeros((1, h, max_q, 256), dtype=torch.bfloat16, device=dev)
        commit_tbl_d = ops.pack_kda_recoverssm_commit_table(
            [cs_d], [ss_d], [corr_d], [kg_d], [a_log], [dt_bias], conv_layout="SD"
        )
        outs_d = []
        pos = t_prefix
        prev_acc = 0
        for qlen, acc in ((5, 3), (5, 4), (4, 3)):
            qkv_step = qkv_all[pos : pos + acc]
            fa_step = f_a_all[pos : pos + acc]
            beta_step = raw_beta_all[pos : pos + acc]
            og_step = o_gate_all[pos : pos + acc]
            if qlen > acc:
                pad = qlen - acc
                qkv_step = torch.cat([qkv_step, torch.randn((pad, dim3), dtype=torch.bfloat16, device=dev)], dim=0)
                fa_step = torch.cat([fa_step, torch.randn((pad, 128), dtype=torch.bfloat16, device=dev)], dim=0)
                beta_step = torch.cat([beta_step, torch.randn((pad, h), dtype=torch.bfloat16, device=dev)], dim=0)
                og_step = torch.cat([og_step, torch.randn((pad, h, 128), dtype=torch.bfloat16, device=dev)], dim=0)
            y_step = ops.kda_recoverssm_verify(
                qkv_step, beta_step, w_conv, a_log, dt_bias, cs_d, ss_d,
                slot1, rec0, corr_d, kg_d,
                f_a=fa_step, f_b_weight=f_b_w, o_gate=og_step, norm_weight=nw,
                pending_accepted=torch.tensor([prev_acc], dtype=torch.int32, device=dev),
                lower_bound=-5.0, norm_eps=1e-5,
            )
            outs_d.append(y_step[:acc])
            prev_acc = acc
            pos += acc
        # Final flush of last 3 accepted tokens
        ops.kda_recoverssm_commit(
            slot1, slot1, rec0, torch.tensor([prev_acc], dtype=torch.int32, device=dev),
            table=commit_tbl_d, lower_bound=-5.0,
        )
        y_d_tail = torch.cat(outs_d, dim=0)

        # --- Path E: Prefix-Cache kda_state_copy (slot 1 -> slot 3) + COW Continuation Prefill(10) into slot 4 ---
        cs_e, ss_e = cs_pre.clone(), ss_pre.clone()
        ops.kda_state_copy(
            torch.tensor([1], dtype=torch.int32, device=dev),
            torch.tensor([3], dtype=torch.int32, device=dev),
            conv_states=[cs_e],
            ssm_states=[ss_e],
        )
        snap_c3, snap_s3 = cs_e[3].clone(), ss_e[3].clone()
        cu_tail = torch.tensor([0, t_tail], dtype=torch.int32, device=dev)
        slot3 = torch.tensor([3], dtype=torch.int32, device=dev)
        slot4 = torch.tensor([4], dtype=torch.int32, device=dev)
        qt, kt, vt = ops.kda_causal_conv1d_prefill(
            qkv_all[t_prefix:], w_conv, cs_e, cu_tail, slot4, in_state_indices=slot3
        )
        o_e_raw = ops.kda_chunk_prefill(
            qt.view(t_tail, h, 128),
            kt.view(t_tail, h, 128),
            vt.view(t_tail, h, 128),
            raw_g_all[t_prefix:],
            raw_beta_all[t_prefix:],
            a_log,
            dt_bias,
            ss_e,
            cu_tail,
            slot4,
            in_state_indices=slot3,
            lower_bound=-5.0,
        )
        y_e_tail = ops.fused_rmsnorm_gated(
            o_e_raw,
            o_gate_all[t_prefix:],
            nw,
            eps=1e-5,
            activation="sigmoid",
        )
        assert torch.equal(cs_e[3], snap_c3) and torch.equal(ss_e[3], snap_s3), "COW prefix slot mutated!"

        # Cross-compare all 5 paths (A, B, C, D, E)
        y_a_tail = y_a[t_prefix:]
        tol_out = 2.0e-2 if state_dtype == torch.float32 else 4.0e-2
        tol_ssm = 1.5e-2 if state_dtype == torch.float32 else 3.5e-2
        for label, y_got, cs_got, ss_got in (
            ("B:Decode", y_b_tail, cs_b[1, :3], ss_b[1]),
            ("C:RecoverStd", y_c_tail, cs_c[1, :3], ss_c[1]),
            ("D:RecoverDef", y_d_tail, cs_d[1, :3], ss_d[1]),
            ("E:COWResume", y_e_tail, cs_e[4, :3], ss_e[4]),
        ):
            assert _cos_sim(y_got, y_a_tail) > 0.999, f"{state_dtype} {label} out cos={_cos_sim(y_got, y_a_tail)}"
            assert _rel_l2(y_got, y_a_tail) < tol_out, f"{state_dtype} {label} out rel_l2={_rel_l2(y_got, y_a_tail)}"
            assert torch.equal(cs_got, cs_a[1, :3]), f"{state_dtype} {label} final conv_state mismatch"
            assert _rel_l2(ss_got, ss_a[1]) < tol_ssm, f"{state_dtype} {label} ssm rel_l2={_rel_l2(ss_got, ss_a[1])}"

    print("[PASS] test_full_kimi_k31p_kda_layer_cross_consistency")


def test_kda_cuda_graphs() -> None:
    torch.manual_seed(906)
    dev = torch.device("cuda")
    h = 12
    d_proj = h * 128
    dim3 = 3 * d_proj

    # Shared buffers for CUDA Graph capture across all 6 ops
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5 - 1.0
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    nw = torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

    # --- Graph 1: Prefill (conv1d + chunk_prefill) + workspace growth & clear_workspaces UAF test ---
    t_pre = 128
    qkv_p = torch.randn((t_pre, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    rg_p = torch.randn((t_pre, h, 128), dtype=torch.bfloat16, device=dev) * 0.4
    rb_p = torch.randn((t_pre, h), dtype=torch.bfloat16, device=dev) * 0.4
    cu_p = torch.tensor([0, 48, 128], dtype=torch.int32, device=dev)
    in_p = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    out_p = torch.tensor([3, 4], dtype=torch.int32, device=dev)
    cs_p = _make_conv_state(8, 8, dim3, torch.bfloat16, "SD", dev)
    ss_p = _make_ssm_state(8, h, torch.float32, dev)
    oq_p = torch.empty((t_pre, d_proj), dtype=torch.bfloat16, device=dev)
    ok_p = torch.empty((t_pre, d_proj), dtype=torch.bfloat16, device=dev)
    ov_p = torch.empty((t_pre, d_proj), dtype=torch.bfloat16, device=dev)
    out_pre = torch.empty((t_pre, h, 128), dtype=torch.bfloat16, device=dev)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ops.kda_causal_conv1d_prefill(qkv_p, w_conv, cs_p, cu_p, out_p, in_state_indices=in_p, out_q=oq_p, out_k=ok_p, out_v=ov_p)
        ops.kda_chunk_prefill(oq_p.view(t_pre, h, 128), ok_p.view(t_pre, h, 128), ov_p.view(t_pre, h, 128), rg_p, rb_p, a_log, dt_bias, ss_p, cu_p, out_p, in_state_indices=in_p, out=out_pre)
    torch.cuda.current_stream().wait_stream(s)

    g_pre = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pre, stream=s):
        ops.kda_causal_conv1d_prefill(qkv_p, w_conv, cs_p, cu_p, out_p, in_state_indices=in_p, out_q=oq_p, out_k=ok_p, out_v=ov_p)
        ops.kda_chunk_prefill(oq_p.view(t_pre, h, 128), ok_p.view(t_pre, h, 128), ov_p.view(t_pre, h, 128), rg_p, rb_p, a_log, dt_bias, ss_p, cu_p, out_p, in_state_indices=in_p, out=out_pre)

    # Clear workspaces + empty_cache to ensure graph's private workspace has zero UAF
    clear_workspaces()
    torch.cuda.empty_cache()

    qkv_p.copy_(torch.randn_like(qkv_p) * 0.4)
    rg_p.copy_(torch.randn_like(rg_p) * 0.4)
    cs_ref, ss_ref = cs_p.clone(), ss_p.clone()
    g_pre.replay()
    torch.cuda.synchronize()
    eq, ek, ev = ops.kda_causal_conv1d_prefill(qkv_p, w_conv, cs_ref, cu_p, out_p, in_state_indices=in_p)
    e_pre = ops.kda_chunk_prefill(eq.view(t_pre, h, 128), ek.view(t_pre, h, 128), ev.view(t_pre, h, 128), rg_p, rb_p, a_log, dt_bias, ss_ref, cu_p, out_p, in_state_indices=in_p)
    assert torch.equal(out_pre, e_pre) and torch.equal(ss_p[3:5], ss_ref[3:5])

    # --- Graph 1b: Fused f_b_proj Prefill CUDA Graph capture + mutated replay ---
    fa_p = torch.randn((t_pre, 128), dtype=torch.bfloat16, device=dev) * 0.4
    out_pre_fb = torch.empty((t_pre, h, 128), dtype=torch.bfloat16, device=dev)
    with torch.cuda.stream(s):
        ops.kda_causal_conv1d_prefill(qkv_p, w_conv, cs_p, cu_p, out_p, in_state_indices=in_p, out_q=oq_p, out_k=ok_p, out_v=ov_p)
        ops.kda_chunk_prefill(oq_p.view(t_pre, h, 128), ok_p.view(t_pre, h, 128), ov_p.view(t_pre, h, 128), None, rb_p, a_log, dt_bias, ss_p, cu_p, out_p, f_a=fa_p, f_b_weight=f_b_w, in_state_indices=in_p, out=out_pre_fb)
    torch.cuda.current_stream().wait_stream(s)

    g_pre_fb = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pre_fb, stream=s):
        ops.kda_causal_conv1d_prefill(qkv_p, w_conv, cs_p, cu_p, out_p, in_state_indices=in_p, out_q=oq_p, out_k=ok_p, out_v=ov_p)
        ops.kda_chunk_prefill(oq_p.view(t_pre, h, 128), ok_p.view(t_pre, h, 128), ov_p.view(t_pre, h, 128), None, rb_p, a_log, dt_bias, ss_p, cu_p, out_p, f_a=fa_p, f_b_weight=f_b_w, in_state_indices=in_p, out=out_pre_fb)

    clear_workspaces()
    torch.cuda.empty_cache()
    qkv_p.copy_(torch.randn_like(qkv_p) * 0.4)
    fa_p.copy_(torch.randn_like(fa_p) * 0.4)
    cs_ref_fb, ss_ref_fb = cs_p.clone(), ss_p.clone()
    g_pre_fb.replay()
    torch.cuda.synchronize()
    eq_fb, ek_fb, ev_fb = ops.kda_causal_conv1d_prefill(qkv_p, w_conv, cs_ref_fb, cu_p, out_p, in_state_indices=in_p)
    e_pre_fb = ops.kda_chunk_prefill(eq_fb.view(t_pre, h, 128), ek_fb.view(t_pre, h, 128), ev_fb.view(t_pre, h, 128), None, rb_p, a_log, dt_bias, ss_ref_fb, cu_p, out_p, f_a=fa_p, f_b_weight=f_b_w, in_state_indices=in_p)
    assert torch.equal(out_pre_fb, e_pre_fb) and torch.equal(ss_p[3:5], ss_ref_fb[3:5])

    # --- Graph 2: Decode + RecoverSSM Verify (Deferred) + Commit(table) + StateCopy(table) ---
    b_g = 4
    q_u = 5
    qkv_d = torch.randn((b_g, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    fa_d = torch.randn((b_g, 128), dtype=torch.bfloat16, device=dev) * 0.4
    rb_d = torch.randn((b_g, h), dtype=torch.bfloat16, device=dev)
    og_d = torch.randn((b_g, h, 128), dtype=torch.bfloat16, device=dev)
    out_d = torch.empty((b_g, h, 128), dtype=torch.bfloat16, device=dev)
    idx_d = torch.tensor([1, 2, 0, 3], dtype=torch.int32, device=dev)

    qkv_v = torch.randn((b_g * q_u, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    fa_v = torch.randn((b_g * q_u, 128), dtype=torch.bfloat16, device=dev) * 0.4
    rb_v = torch.randn((b_g * q_u, h), dtype=torch.bfloat16, device=dev)
    og_v = torch.randn((b_g * q_u, h, 128), dtype=torch.bfloat16, device=dev)
    out_v = torch.empty((b_g * q_u, h, 128), dtype=torch.bfloat16, device=dev)
    qsl_v = torch.arange(0, b_g * q_u + 1, q_u, dtype=torch.int32, device=dev)
    rec_v = torch.arange(b_g, dtype=torch.int32, device=dev)
    pend_v = torch.tensor([2, 0, 1, 3], dtype=torch.int32, device=dev)
    clen_v = torch.tensor([2, 3, 1, 4], dtype=torch.int32, device=dev)
    corr_v = torch.randn((b_g, h, q_u, 128), dtype=torch.float32, device=dev) * 0.1
    kg_v = torch.randn((b_g, h, q_u, 256), dtype=torch.bfloat16, device=dev) * 0.3

    cs_g = _make_conv_state(10, 8, dim3, torch.bfloat16, "SD", dev)
    ss_g = _make_ssm_state(10, h, torch.bfloat16, dev)
    commit_tbl = ops.pack_kda_recoverssm_commit_table([cs_g], [ss_g], [corr_v], [kg_v], [a_log], [dt_bias])
    copy_tbl = ops.pack_kda_state_copy_table([cs_g, ss_g])
    copy_src = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    copy_dst = torch.tensor([6, 7], dtype=torch.int32, device=dev)

    # Verify fail-fast when calling commit/state_copy WITHOUT table inside capture
    bad_g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        ops.kda_fused_decode(qkv_d, rb_d, og_d, w_conv, a_log, dt_bias, nw, cs_g, ss_g, idx_d, f_a=fa_d, f_b_weight=f_b_w, out=out_d)
        ops.kda_recoverssm_verify(qkv_v, rb_v, w_conv, a_log, dt_bias, cs_g, ss_g, idx_d, rec_v, corr_v, kg_v, query_start_loc=qsl_v, f_a=fa_v, f_b_weight=f_b_w, o_gate=og_v, norm_weight=nw, pending_accepted=pend_v, out=out_v)
        ops.kda_recoverssm_commit(idx_d, idx_d, rec_v, clen_v, table=commit_tbl)
        ops.kda_state_copy(copy_src, copy_dst, table=copy_tbl)
    torch.cuda.current_stream().wait_stream(s)

    def _try_capture_copy_without_table():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with torch.cuda.graph(bad_g, stream=s):
                ops.kda_state_copy(copy_src, copy_dst, conv_states=[cs_g], ssm_states=[ss_g])

    def _try_capture_commit_without_table():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=s):
                ops.kda_recoverssm_commit(
                    idx_d, idx_d, rec_v, clen_v,
                    conv_states=[cs_g], ssm_states=[ss_g],
                    correction_caches=[corr_v], key_gate_caches=[kg_v],
                    a_logs=[a_log], dt_biases=[dt_bias],
                )

    _assert_raises(RuntimeError, _try_capture_copy_without_table, "state_copy without table in graph")
    _assert_raises(RuntimeError, _try_capture_commit_without_table, "commit without table in graph")

    # Clean capture of all 4 decode/spec/state ops
    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec, stream=s):
        ops.kda_fused_decode(qkv_d, rb_d, og_d, w_conv, a_log, dt_bias, nw, cs_g, ss_g, idx_d, f_a=fa_d, f_b_weight=f_b_w, out=out_d)
        ops.kda_recoverssm_verify(qkv_v, rb_v, w_conv, a_log, dt_bias, cs_g, ss_g, idx_d, rec_v, corr_v, kg_v, query_start_loc=qsl_v, f_a=fa_v, f_b_weight=f_b_w, o_gate=og_v, norm_weight=nw, pending_accepted=pend_v, out=out_v)
        ops.kda_recoverssm_commit(idx_d, idx_d, rec_v, clen_v, table=commit_tbl)
        ops.kda_state_copy(copy_src, copy_dst, table=copy_tbl)

    # Snapshot state, replay graph, compare against eager execution on identical initial state
    cs_e = cs_g.clone()
    ss_e = ss_g.clone()
    corr_e = corr_v.clone()
    kg_e = kg_v.clone()
    qkv_d.copy_(torch.randn_like(qkv_d) * 0.4)
    qkv_v.copy_(torch.randn_like(qkv_v) * 0.4)
    g_dec.replay()
    torch.cuda.synchronize()

    ed = ops.kda_fused_decode(qkv_d, rb_d, og_d, w_conv, a_log, dt_bias, nw, cs_e, ss_e, idx_d, f_a=fa_d, f_b_weight=f_b_w)
    ev = ops.kda_recoverssm_verify(qkv_v, rb_v, w_conv, a_log, dt_bias, cs_e, ss_e, idx_d, rec_v, corr_e, kg_e, query_start_loc=qsl_v, f_a=fa_v, f_b_weight=f_b_w, o_gate=og_v, norm_weight=nw, pending_accepted=pend_v)
    ops.kda_recoverssm_commit(idx_d, idx_d, rec_v, clen_v, conv_states=[cs_e], ssm_states=[ss_e], correction_caches=[corr_e], key_gate_caches=[kg_e], a_logs=[a_log], dt_biases=[dt_bias])
    ops.kda_state_copy(copy_src, copy_dst, conv_states=[cs_e], ssm_states=[ss_e])
    assert torch.equal(out_d, ed)
    assert torch.equal(out_v, ev)
    assert torch.equal(cs_g[1:], cs_e[1:])
    assert torch.equal(ss_g[1:], ss_e[1:])
    _assert_slot0_nan_untouched(cs_g, "graph cs")
    _assert_slot0_nan_untouched(ss_g, "graph ss")

    # --- Graph 3: DS conv_state RecoverSSM Commit (BF16 & FP32 conv, align=False & align=True) ---
    for c_dtype, align in ((torch.bfloat16, False), (torch.bfloat16, True), (torch.float32, True)):
        cs_ds = _make_conv_state(12, 10, dim3, c_dtype, "DS", dev)
        ss_ds = _make_ssm_state(12, h, torch.bfloat16, dev)
        corr_ds = torch.randn((b_g, h, 8, 128), dtype=torch.float32, device=dev) * 0.1
        kg_ds = torch.randn((b_g, h, 8, 256), dtype=torch.bfloat16, device=dev) * 0.3
        clen_ds = torch.tensor([8, 3, 1, 5], dtype=torch.int32, device=dev)
        bnd_ds = torch.tensor([6, 7, 0, 8], dtype=torch.int32, device=dev) if align else None
        blen_ds = torch.tensor([4, 2, 0, 3], dtype=torch.int32, device=dev) if align else None
        tbl_ds = ops.pack_kda_recoverssm_commit_table(
            [cs_ds], [ss_ds], [corr_ds], [kg_ds], [a_log], [dt_bias], conv_layout="DS"
        )
        with torch.cuda.stream(s):
            ops.kda_recoverssm_commit(
                idx_d, idx_d, rec_v, clen_ds, table=tbl_ds,
                boundary_state_indices=bnd_ds, boundary_recovery_lens=blen_ds,
            )
        torch.cuda.current_stream().wait_stream(s)
        g_ds = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ds, stream=s):
            ops.kda_recoverssm_commit(
                idx_d, idx_d, rec_v, clen_ds, table=tbl_ds,
                boundary_state_indices=bnd_ds, boundary_recovery_lens=blen_ds,
            )
        # Mutate state & lengths (respecting 0 <= bnd_len <= commit_len), replay graph, compare bit-exact
        cs_ds[1:].copy_(torch.randn_like(cs_ds[1:]) * 0.3)
        ss_ds[1:].copy_(torch.randn_like(ss_ds[1:]) * 0.05)
        clen_ds.copy_(torch.tensor([6, 1, 2, 7], dtype=torch.int32, device=dev))
        if blen_ds is not None:
            blen_ds.copy_(torch.tensor([3, 1, 0, 4], dtype=torch.int32, device=dev))
        cs_ds_ref, ss_ds_ref = cs_ds.clone(), ss_ds.clone()
        g_ds.replay()
        torch.cuda.synchronize()
        ops.kda_recoverssm_commit(
            idx_d, idx_d, rec_v, clen_ds,
            conv_states=[cs_ds_ref], ssm_states=[ss_ds_ref],
            correction_caches=[corr_ds], key_gate_caches=[kg_ds],
            a_logs=[a_log], dt_biases=[dt_bias],
            boundary_state_indices=bnd_ds, boundary_recovery_lens=blen_ds,
            conv_layout="DS",
        )
        assert torch.equal(cs_ds[1:], cs_ds_ref[1:]), f"DS graph {c_dtype}/align={align} conv mismatch"
        assert torch.equal(ss_ds[1:], ss_ds_ref[1:]), f"DS graph {c_dtype}/align={align} ssm mismatch"
        _assert_slot0_nan_untouched(cs_ds, f"DS graph {c_dtype}/align={align} cs")
        _assert_slot0_nan_untouched(ss_ds, f"DS graph {c_dtype}/align={align} ss")

    print("[PASS] test_kda_cuda_graphs")


def test_kda_deferred_jit_commit_verify() -> None:
    """Multi-step Deferred JIT Commit + Verify vs Verify+Commit parity & CUDA Graph replay.

    Covers BF16 & FP32 ssm_state, DS & SD conv_state with exact `conv_state_len == max_Q + 2`,
    `token_indx` (None, int32, int64), mixed `n_pend in [0..max_Q]`, `B_pad > B_active`
    padding slots (`slot=0, rec=-1`), and mutated CUDA Graph replay.
    """
    torch.manual_seed(911)
    dev = torch.device("cuda")
    h = 12
    d_proj = h * 128
    dim3 = 3 * d_proj

    cases = [
        # (state_dtype, layout, max_q, b_pad, b_act, tok_dtype)
        (torch.bfloat16, "DS", 6, 48, 32, torch.int32),
        (torch.bfloat16, "DS", 8, 36, 24, torch.int64),
        (torch.bfloat16, "SD", 6, 24, 16, torch.int32),
        (torch.float32, "DS", 6, 48, 32, torch.int32),
        (torch.float32, "DS", 8, 36, 24, torch.int64),
        (torch.float32, "SD", 6, 24, 16, None),
    ]
    for s_dtype, layout, max_q, b_pad, b_act, tok_dtype in cases:
        t_real = b_pad * max_q
        t_total = t_real + (12 if tok_dtype is not None else 0)
        num_slots = b_act + 4

        w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.25 + 1.0

        # Exact conv_state_len == max_Q + 2 exercises `first_tap == max_Q - 1` boundary.
        cs_def = _make_conv_state(num_slots, max_q + 2, dim3, torch.bfloat16, layout, dev)
        ss_def = _make_ssm_state(num_slots, h, s_dtype, dev)
        cs_sep, ss_sep = cs_def.clone(), ss_def.clone()

        corr_def = torch.zeros((b_pad, h, max_q, 128), dtype=torch.float32, device=dev)
        kg_def = torch.zeros((b_pad, h, max_q, 256), dtype=torch.bfloat16, device=dev)
        corr_sep, kg_sep = corr_def.clone(), kg_def.clone()

        state_idx = torch.zeros((b_pad,), dtype=torch.int32, device=dev)
        state_idx[:b_act] = torch.arange(1, b_act + 1, dtype=torch.int32, device=dev)
        rec_rows = torch.full((b_pad,), -1, dtype=torch.int32, device=dev)
        rec_rows[:b_act] = torch.arange(b_act, dtype=torch.int32, device=dev)
        qsl = torch.arange(0, t_real + 1, max_q, dtype=torch.int32, device=dev)
        tok = torch.randperm(t_total, dtype=tok_dtype, device=dev) if tok_dtype is not None else None

        # Step 0: pending_accepted = 0 (fresh prefill / already committed); Steps 1..2: mixed 0..max_Q
        pend_steps = [
            torch.zeros((b_act,), dtype=torch.int32, device=dev),
            torch.tensor([i % (max_q + 1) for i in range(b_act)], dtype=torch.int32, device=dev),
            torch.tensor([max_q if (i % 3 == 0) else (0 if i % 3 == 1 else 1) for i in range(b_act)], dtype=torch.int32, device=dev),
        ]
        for step_i, pend_act in enumerate(pend_steps):
            qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.35
            f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.35
            raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev)
            o_gate = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev)

            if step_i > 0:
                clen = torch.zeros((b_pad,), dtype=torch.int32, device=dev)
                clen[:b_act] = pend_act
                ops.kda_recoverssm_commit(
                    state_idx, state_idx, rec_rows, clen,
                    conv_states=[cs_sep], ssm_states=[ss_sep],
                    correction_caches=[corr_sep], key_gate_caches=[kg_sep],
                    a_logs=[a_log], dt_biases=[dt_bias],
                    lower_bound=-5.0, conv_layout=layout,
                )

            out_sep = ops.kda_recoverssm_verify(
                qkv, raw_beta, w_conv, a_log, dt_bias, cs_sep, ss_sep, state_idx, rec_rows, corr_sep, kg_sep,
                query_start_loc=qsl, f_a=f_a, f_b_weight=f_b_w, o_gate=o_gate, norm_weight=nw,
                token_indx=tok, lower_bound=-5.0, conv_layout=layout,
            )
            out_def = ops.kda_recoverssm_verify(
                qkv, raw_beta, w_conv, a_log, dt_bias, cs_def, ss_def, state_idx, rec_rows, corr_def, kg_def,
                query_start_loc=qsl, f_a=f_a, f_b_weight=f_b_w, o_gate=o_gate, norm_weight=nw,
                pending_accepted=pend_act, token_indx=tok, lower_bound=-5.0, conv_layout=layout,
            )

            out_tol = 4e-3 if s_dtype == torch.float32 else 2.5e-2
            ss_tol = 5e-4 if s_dtype == torch.float32 else 5e-3
            assert _cos_sim(out_def, out_sep) > 0.9998, f"step={step_i} {s_dtype}/{layout}/Q={max_q} cos"
            assert _max_abs(out_def, out_sep) < out_tol, (
                f"step={step_i} {s_dtype}/{layout}/Q={max_q} out err={_max_abs(out_def, out_sep)}"
            )
            assert _max_abs(ss_def[1:], ss_sep[1:]) < ss_tol, (
                f"step={step_i} {s_dtype}/{layout}/Q={max_q} ss err={_max_abs(ss_def[1:], ss_sep[1:])}"
            )
            assert _max_abs(cs_def[1:], cs_sep[1:]) < 1e-3
            assert _max_abs(corr_def[:b_act], corr_sep[:b_act]) < (1e-3 if s_dtype == torch.float32 else 5e-3)
            assert _max_abs(kg_def[:b_act], kg_sep[:b_act]) < 1e-2
            _assert_slot0_nan_untouched(cs_def, f"def cs {s_dtype}/{layout}")
            _assert_slot0_nan_untouched(ss_def, f"def ss {s_dtype}/{layout}")

            # Padding requests & trailing token_indx rows must be zeroed.
            if tok is not None:
                pad_rows = tok[b_act * max_q :].to(torch.int64)
                assert torch.equal(out_def[pad_rows], torch.zeros_like(out_def[pad_rows]))
            else:
                assert torch.equal(out_def[b_act * max_q :], torch.zeros_like(out_def[b_act * max_q :]))

    # CUDA Graph capture + mutated replay (mutating pending_accepted across 0..max_Q) for BF16 & FP32 DS
    s = torch.cuda.Stream()
    for s_dtype in (torch.bfloat16, torch.float32):
        b_pad, b_act, max_q = 48, 32, 6
        t_total = b_pad * max_q
        qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.35
        raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev)
        o_gate = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev)
        w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128 ** -0.5)
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.25 + 1.0
        cs_g = _make_conv_state(b_act + 4, max_q + 2, dim3, torch.bfloat16, "DS", dev)
        ss_g = _make_ssm_state(b_act + 4, h, s_dtype, dev)
        corr_g = torch.randn((b_pad, h, max_q, 128), dtype=torch.float32, device=dev) * 0.1
        kg_g = torch.randn((b_pad, h, max_q, 256), dtype=torch.bfloat16, device=dev) * 0.3
        state_idx = torch.zeros((b_pad,), dtype=torch.int32, device=dev)
        state_idx[:b_act] = torch.arange(1, b_act + 1, dtype=torch.int32, device=dev)
        rec_rows = torch.full((b_pad,), -1, dtype=torch.int32, device=dev)
        rec_rows[:b_act] = torch.arange(b_act, dtype=torch.int32, device=dev)
        qsl = torch.arange(0, t_total + 1, max_q, dtype=torch.int32, device=dev)
        tok = torch.randperm(t_total, dtype=torch.int32, device=dev)
        pend = torch.full((b_pad,), 4, dtype=torch.int32, device=dev)
        out_g = torch.empty((t_total, h, 128), dtype=torch.bfloat16, device=dev)

        with torch.cuda.stream(s):
            ops.kda_recoverssm_verify(
                qkv, raw_beta, w_conv, a_log, dt_bias, cs_g, ss_g, state_idx, rec_rows, corr_g, kg_g,
                query_start_loc=qsl, f_a=f_a, f_b_weight=f_b_w, o_gate=o_gate, norm_weight=nw,
                pending_accepted=pend, token_indx=tok, lower_bound=-5.0, conv_layout="DS", out=out_g,
            )
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ops.kda_recoverssm_verify(
                qkv, raw_beta, w_conv, a_log, dt_bias, cs_g, ss_g, state_idx, rec_rows, corr_g, kg_g,
                query_start_loc=qsl, f_a=f_a, f_b_weight=f_b_w, o_gate=o_gate, norm_weight=nw,
                pending_accepted=pend, token_indx=tok, lower_bound=-5.0, conv_layout="DS", out=out_g,
            )

        for new_pend in ([0] * b_pad, [i % (max_q + 1) for i in range(b_pad)], [max_q] * b_pad):
            pend.copy_(torch.tensor(new_pend, dtype=torch.int32, device=dev))
            qkv.copy_(torch.randn_like(qkv) * 0.35)
            cs_e, ss_e, corr_e, kg_e = cs_g.clone(), ss_g.clone(), corr_g.clone(), kg_g.clone()
            g.replay()
            torch.cuda.synchronize()
            out_e = ops.kda_recoverssm_verify(
                qkv, raw_beta, w_conv, a_log, dt_bias, cs_e, ss_e, state_idx, rec_rows, corr_e, kg_e,
                query_start_loc=qsl, f_a=f_a, f_b_weight=f_b_w, o_gate=o_gate, norm_weight=nw,
                pending_accepted=pend, token_indx=tok, lower_bound=-5.0, conv_layout="DS",
            )
            assert torch.equal(out_g, out_e), f"Deferred graph {s_dtype} out mismatch"
            assert torch.equal(cs_g[1:], cs_e[1:]), f"Deferred graph {s_dtype} cs mismatch"
            assert torch.equal(ss_g[1:], ss_e[1:]), f"Deferred graph {s_dtype} ss mismatch"
            assert torch.equal(corr_g, corr_e), f"Deferred graph {s_dtype} corr mismatch"
            assert torch.equal(kg_g, kg_e), f"Deferred graph {s_dtype} kg mismatch"
            _assert_slot0_nan_untouched(cs_g, f"Deferred graph {s_dtype} cs")
            _assert_slot0_nan_untouched(ss_g, f"Deferred graph {s_dtype} ss")

    print("[PASS] test_kda_deferred_jit_commit_verify")


def test_kda_non_divisible_and_extreme_varlen() -> None:
    """Non-divisible T/B/Q sizes, extreme mixed-length varlen cu_seqlens, and multi-stream QSL cache safety."""
    torch.manual_seed(915)
    dev = torch.device("cuda")
    h = 4
    d_proj = h * 128
    dim3 = 3 * d_proj

    # 1. Extreme mixed-length varlen cu_seqlens on kda_chunk_prefill
    cu_list = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023]
    cu = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    t_total = cu_list[-1]
    n_seqs = len(cu_list) - 1
    q = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
    k = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
    v = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
    raw_g = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
    raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev)
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    in_idx = torch.arange(1, n_seqs + 1, dtype=torch.int32, device=dev)
    out_idx = torch.arange(n_seqs + 1, 2 * n_seqs + 1, dtype=torch.int32, device=dev)

    for s_dtype in (torch.float32, torch.bfloat16):
        ssm = _make_ssm_state(2 * n_seqs + 4, h, s_dtype, dev)
        ssm_ref = ssm.clone()
        out = ops.kda_chunk_prefill(
            q, k, v, raw_g, raw_beta, a_log, dt_bias, ssm, cu, out_idx, in_state_indices=in_idx,
        )
        ref = kda_chunk_prefill_ref(
            q, k, v, raw_g, raw_beta, a_log, dt_bias, ssm_ref, cu, out_idx, in_state_indices=in_idx,
        )
        tol = 3.5e-2 if s_dtype == torch.bfloat16 else 2.5e-2
        assert _cos_sim(out, ref) > 0.999, f"extreme varlen {s_dtype} cos={_cos_sim(out, ref)}"
        assert _rel_l2(out, ref) < tol, f"extreme varlen {s_dtype} rel_l2={_rel_l2(out, ref)}"
        for slot in range(n_seqs + 1, 2 * n_seqs + 1):
            assert _rel_l2(ssm[slot], ssm_ref[slot]) < tol, f"extreme varlen {s_dtype} slot {slot}"
        _assert_slot0_nan_untouched(ssm, f"extreme varlen {s_dtype}")

    # 2. Non-divisible B on kda_fused_decode
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.25 + 1.0
    for b_size in (1, 3, 7, 13, 31, 63, 65, 127, 193, 257):
        s_dtype = torch.bfloat16 if (b_size % 3 == 0) else torch.float32
        qkv = torch.randn((b_size, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        rg = torch.randn((b_size, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
        og = torch.randn((b_size, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
        rb = torch.randn((b_size, h), dtype=torch.bfloat16, device=dev)
        cs = _make_conv_state(b_size + 2, 4, dim3, torch.bfloat16, "DS", dev)
        ss = _make_ssm_state(b_size + 2, h, s_dtype, dev)
        cs_ref, ss_ref = cs.clone(), ss.clone()
        oidx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        out = ops.kda_fused_decode(
            qkv, rb, og, w_conv, a_log, dt_bias, nw, cs, ss, oidx, raw_g=rg, conv_layout="DS",
        )
        ref = kda_fused_decode_ref(
            qkv, rb, og, w_conv, a_log, dt_bias, nw, cs_ref, ss_ref, oidx, raw_g=rg, conv_layout="DS",
        )
        tol = 3e-2 if s_dtype == torch.bfloat16 else 2e-2
        assert _cos_sim(out, ref) > 0.999, f"decode B={b_size} cos={_cos_sim(out, ref)}"
        assert _rel_l2(out, ref) < tol, f"decode B={b_size} rel_l2={_rel_l2(out, ref)}"

    # 3. Non-divisible B & Q on kda_recoverssm_verify + cross-stream _UNIFORM_QSL_CACHE isolation
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    for b_size, q_val in ((1, 1), (3, 3), (7, 5), (13, 7), (31, 3), (63, 5), (65, 1)):
        t_tot = b_size * q_val
        qkv = torch.randn((t_tot, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        rg = torch.randn((t_tot, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
        rb = torch.randn((t_tot, h), dtype=torch.bfloat16, device=dev)
        cs = _make_conv_state(b_size + 2, 3 + q_val, dim3, torch.bfloat16, "DS", dev)
        ss = _make_ssm_state(b_size + 2, h, torch.bfloat16, dev)
        cs_ref, ss_ref = cs.clone(), ss.clone()
        sidx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        ridx = torch.arange(b_size, dtype=torch.int32, device=dev)
        corr = torch.zeros((b_size, h, q_val, 128), dtype=torch.float32, device=dev)
        kg = torch.zeros((b_size, h, q_val, 256), dtype=torch.bfloat16, device=dev)
        corr_ref, kg_ref = corr.clone(), kg.clone()
        stream = s1 if (b_size & 1) else s2
        with torch.cuda.stream(stream):
            out = ops.kda_recoverssm_verify(
                qkv, rb, w_conv, a_log, dt_bias, cs, ss, sidx, ridx, corr, kg,
                raw_g=rg, conv_layout="DS",
            )
        stream.synchronize()
        ref = kda_recoverssm_verify_ref(
            qkv, rb, w_conv, a_log, dt_bias, cs_ref, ss_ref, sidx, ridx, corr_ref, kg_ref,
            raw_g=rg, conv_layout="DS",
        )
        assert _cos_sim(out, ref) > 0.9985, f"verify B={b_size} Q={q_val} cos={_cos_sim(out, ref)}"
        assert _rel_l2(out, ref) < 3.5e-2, f"verify B={b_size} Q={q_val} rel_l2={_rel_l2(out, ref)}"

    print("[PASS] test_kda_non_divisible_and_extreme_varlen")


def test_kda_pdl_chain_and_persistent_indexed_bf16() -> None:
    """Verify persistent Variant 1A kIndexed=True BF16 output and back-to-back CUDA-Graph PDL chains."""
    torch.manual_seed(916)
    dev = torch.device("cuda")
    h = 12
    d_proj = h * 128
    dim3 = 3 * d_proj

    # 1. Persistent Variant 1A (BF16 ssm_state, SD conv_layout, kIndexed=True, BF16 output, B*H > gridDim.x)
    b_size, q_val = 128, 4  # 128 * 12 = 1536 items > 148 * 5 = 740 CTAs -> multi-item persistent loop
    t_tot = b_size * q_val
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.25 + 1.0
    sidx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
    ridx = torch.arange(b_size, dtype=torch.int32, device=dev)

    for fuse_onorm in (False, True):
        perm = torch.randperm(t_tot, dtype=torch.int32, device=dev)
        qkv = torch.randn((t_tot, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        rg = torch.randn((t_tot, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
        rb = torch.randn((t_tot, h), dtype=torch.bfloat16, device=dev)
        og = torch.randn((t_tot, h, 128), dtype=torch.bfloat16, device=dev) * 0.35 if fuse_onorm else None
        cs0 = _make_conv_state(b_size + 2, 3 + q_val, dim3, torch.bfloat16, "SD", dev)
        ss0 = _make_ssm_state(b_size + 2, h, torch.bfloat16, dev)

        qkv_g = qkv.index_select(0, perm.long())
        rg_g = rg.index_select(0, perm.long())
        rb_g = rb.index_select(0, perm.long())
        og_g = og.index_select(0, perm.long()) if og is not None else None
        corr_r = torch.zeros((b_size, h, q_val, 128), dtype=torch.float32, device=dev)
        kg_r = torch.zeros((b_size, h, q_val, 256), dtype=torch.bfloat16, device=dev)
        out_g = ops.kda_recoverssm_verify(
            qkv_g, rb_g, w_conv, a_log, dt_bias, cs0.clone(), ss0, sidx, ridx, corr_r, kg_r,
            raw_g=rg_g, o_gate=og_g, norm_weight=(nw if fuse_onorm else None), conv_layout="SD",
        )
        ref = torch.empty_like(out_g)
        ref.index_copy_(0, perm.long(), out_g)
        torch.cuda.synchronize()

        for _ in range(10):
            cs = cs0.clone()
            corr = torch.zeros_like(corr_r)
            kg = torch.zeros_like(kg_r)
            l2_flush.zero_()
            out = ops.kda_recoverssm_verify(
                qkv, rb, w_conv, a_log, dt_bias, cs, ss0, sidx, ridx, corr, kg,
                raw_g=rg, o_gate=og, norm_weight=(nw if fuse_onorm else None),
                token_indx=perm, conv_layout="SD",
            )
            max_abs = (out.float() - ref.float()).abs().max().item()
            assert max_abs < 2e-2, f"Variant 1A persistent indexed fuse_onorm={fuse_onorm} max_abs={max_abs}"
            assert torch.equal(corr, corr_r), f"Variant 1A persistent indexed corr mismatch"

    # 2. Back-to-back CUDA-Graph PDL chain: verify(1B & 2B) -> commit -> verify
    s = torch.cuda.Stream(device=dev)
    for s_dtype in (torch.bfloat16, torch.float32):
        bc, qc = 32, 4
        tc = bc * qc
        qkv1 = torch.randn((tc, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        qkv2 = torch.randn((tc, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        rg_c = torch.randn((tc, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
        rb_c = torch.randn((tc, h), dtype=torch.bfloat16, device=dev)
        si_c = torch.arange(1, bc + 1, dtype=torch.int32, device=dev)
        ri_c = torch.arange(bc, dtype=torch.int32, device=dev)
        cl_c = torch.full((bc,), qc, dtype=torch.int32, device=dev)
        cs0 = _make_conv_state(bc + 4, 3 + qc, dim3, torch.bfloat16, "DS", dev)
        ss0 = _make_ssm_state(bc + 4, h, s_dtype, dev)

        # Synchronized ground truth
        cs_s, ss_s = cs0.clone(), ss0.clone()
        corr_s = torch.zeros((bc, h, qc, 128), dtype=torch.float32, device=dev)
        kg_s = torch.zeros((bc, h, qc, 256), dtype=torch.bfloat16, device=dev)
        tbl_s = ops.pack_kda_recoverssm_commit_table([cs_s], [ss_s], [corr_s], [kg_s], [a_log], [dt_bias], conv_layout="DS")
        ops.kda_recoverssm_verify(qkv1, rb_c, w_conv, a_log, dt_bias, cs_s, ss_s, si_c, ri_c, corr_s, kg_s, raw_g=rg_c, conv_layout="DS")
        torch.cuda.synchronize()
        ops.kda_recoverssm_commit(si_c, si_c, ri_c, cl_c, table=tbl_s)
        torch.cuda.synchronize()
        out_sync = ops.kda_recoverssm_verify(qkv2, rb_c, w_conv, a_log, dt_bias, cs_s, ss_s, si_c, ri_c, corr_s, kg_s, raw_g=rg_c, conv_layout="DS")
        torch.cuda.synchronize()

        # CUDA-Graph chained (zero CPU gap -> full hardware PDL chain!)
        cs_w, ss_w = cs0.clone(), ss0.clone()
        corr_w = torch.zeros_like(corr_s)
        kg_w = torch.zeros_like(kg_s)
        out1_w = torch.empty((tc, h, 128), dtype=torch.bfloat16, device=dev)
        out2_w = torch.empty((tc, h, 128), dtype=torch.bfloat16, device=dev)
        tbl_w = ops.pack_kda_recoverssm_commit_table([cs_w], [ss_w], [corr_w], [kg_w], [a_log], [dt_bias], conv_layout="DS")
        with torch.cuda.stream(s):
            ops.kda_recoverssm_verify(qkv1, rb_c, w_conv, a_log, dt_bias, cs_w, ss_w, si_c, ri_c, corr_w, kg_w, raw_g=rg_c, conv_layout="DS", out=out1_w)
            ops.kda_recoverssm_commit(si_c, si_c, ri_c, cl_c, table=tbl_w)
            ops.kda_recoverssm_verify(qkv2, rb_c, w_conv, a_log, dt_bias, cs_w, ss_w, si_c, ri_c, corr_w, kg_w, raw_g=rg_c, conv_layout="DS", out=out2_w)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ops.kda_recoverssm_verify(qkv1, rb_c, w_conv, a_log, dt_bias, cs_w, ss_w, si_c, ri_c, corr_w, kg_w, raw_g=rg_c, conv_layout="DS", out=out1_w)
            ops.kda_recoverssm_commit(si_c, si_c, ri_c, cl_c, table=tbl_w)
            ops.kda_recoverssm_verify(qkv2, rb_c, w_conv, a_log, dt_bias, cs_w, ss_w, si_c, ri_c, corr_w, kg_w, raw_g=rg_c, conv_layout="DS", out=out2_w)
        for _ in range(15):
            cs_w.copy_(cs0)
            ss_w.copy_(ss0)
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out2_w, out_sync), f"PDL chain {s_dtype} verify->commit->verify out mismatch"
            assert torch.equal(cs_w[1:], cs_s[1:]), f"PDL chain {s_dtype} verify->commit->verify cs mismatch"
            assert torch.equal(ss_w[1:], ss_s[1:]), f"PDL chain {s_dtype} verify->commit->verify ss mismatch"

    # 3. Back-to-back CUDA-Graph PDL chain: chunk_prefill (segmented scan T=1400) -> fused_decode
    t_pf = 1400
    qp = torch.randn((t_pf, h, 128), dtype=torch.bfloat16, device=dev) * 0.3
    kp = torch.randn((t_pf, h, 128), dtype=torch.bfloat16, device=dev) * 0.3
    vp = torch.randn((t_pf, h, 128), dtype=torch.bfloat16, device=dev) * 0.3
    gp = torch.randn((t_pf, h, 128), dtype=torch.bfloat16, device=dev) * 0.3
    bp = torch.randn((t_pf, h), dtype=torch.bfloat16, device=dev)
    cu_p = torch.tensor([0, t_pf], dtype=torch.int32, device=dev)
    idx_p = torch.tensor([1], dtype=torch.int32, device=dev)
    qkv_d = torch.randn((1, dim3), dtype=torch.bfloat16, device=dev) * 0.3
    rg_d = torch.randn((1, d_proj), dtype=torch.bfloat16, device=dev) * 0.3
    og_d = torch.randn((1, h, 128), dtype=torch.bfloat16, device=dev) * 0.3
    rb_d = torch.randn((1, h), dtype=torch.bfloat16, device=dev)
    cs_p0 = _make_conv_state(4, 4, dim3, torch.bfloat16, "SD", dev)
    ss_p0 = _make_ssm_state(4, h, torch.float32, dev)

    cs_ps, ss_ps = cs_p0.clone(), ss_p0.clone()
    ops.kda_chunk_prefill(qp, kp, vp, gp, bp, a_log, dt_bias, ss_ps, cu_p, idx_p)
    torch.cuda.synchronize()
    out_ds = ops.kda_fused_decode(qkv_d, rb_d, og_d, w_conv, a_log, dt_bias, nw, cs_ps, ss_ps, idx_p, raw_g=rg_d)
    torch.cuda.synchronize()

    cs_pw, ss_pw = cs_p0.clone(), ss_p0.clone()
    out_pfw = torch.empty((t_pf, h, 128), dtype=torch.bfloat16, device=dev)
    out_dw = torch.empty((1, h, 128), dtype=torch.bfloat16, device=dev)
    with torch.cuda.stream(s):
        ops.kda_chunk_prefill(qp, kp, vp, gp, bp, a_log, dt_bias, ss_pw, cu_p, idx_p, out=out_pfw)
        ops.kda_fused_decode(qkv_d, rb_d, og_d, w_conv, a_log, dt_bias, nw, cs_pw, ss_pw, idx_p, raw_g=rg_d, out=out_dw)
    torch.cuda.synchronize()
    gp_cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gp_cg, stream=s):
        ops.kda_chunk_prefill(qp, kp, vp, gp, bp, a_log, dt_bias, ss_pw, cu_p, idx_p, out=out_pfw)
        ops.kda_fused_decode(qkv_d, rb_d, og_d, w_conv, a_log, dt_bias, nw, cs_pw, ss_pw, idx_p, raw_g=rg_d, out=out_dw)
    for _ in range(10):
        cs_pw.copy_(cs_p0)
        ss_pw.copy_(ss_p0)
        torch.cuda.synchronize()
        gp_cg.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_dw, out_ds), "PDL chain chunk_prefill(seg)->fused_decode out mismatch"

    print("[PASS] test_kda_pdl_chain_and_persistent_indexed_bf16")


def main() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    status = ops.aot_status()
    expected_kda = {
        "kda_causal_conv1d_prefill[conv_state_dtype=bf16]",
        "kda_causal_conv1d_prefill[conv_state_dtype=fp32]",
        "kda_chunk_prefill[state_dtype=fp32]",
        "kda_chunk_prefill[state_dtype=bf16]",
        "kda_fused_decode[state_dtype=fp32]",
        "kda_fused_decode[state_dtype=bf16]",
        "kda_recoverssm_verify[state_dtype=fp32]",
        "kda_recoverssm_verify[state_dtype=bf16]",
        "kda_recoverssm_commit[state_dtype=fp32]",
        "kda_recoverssm_commit[state_dtype=bf16]",
        "kda_state_copy[mode=multi_layer]",
    }
    assert status["loaded"] and expected_kda.issubset(set(status["kernels"])), (
        f"Missing KDA AOT kernels: {expected_kda - set(status['kernels'])}"
    )
    test_kda_causal_conv1d_prefill()
    test_kda_chunk_prefill()
    test_kda_fused_decode()
    test_kda_recoverssm_verify_and_commit()
    test_kda_recoverssm_commit_ds()
    test_kda_state_copy()
    test_full_kimi_k31p_kda_layer_cross_consistency()
    test_kda_cuda_graphs()
    test_kda_deferred_jit_commit_verify()
    test_kda_non_divisible_and_extreme_varlen()
    test_kda_pdl_chain_and_persistent_indexed_bf16()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL KDA + RECOVERSSM E2E TESTS PASSED!")


if __name__ == "__main__":
    main()
