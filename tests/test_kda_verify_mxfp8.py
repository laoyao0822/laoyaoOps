"""Comprehensive GPU test & B300 benchmark suite for direct MXFP8 output in KDA Verify & Fused Decode.

Covers direct OCP MXFP8 (`1x32 E4M3FN + UE8M0 RCEIL`, Blackwell `SWIZZLE_32_4_4` and linear)
output fusion for:
  1. `kda_recoverssm_verify(..., out_mxfp8=True)` across ALL regimes:
     - FP32 & BF16 `ssm_state`, DS & SD `conv_layout`, BF16 & FP32 `conv_state`
     - Standard & Deferred JIT (`pending_accepted`) modes
     - `fuse_onorm=True/False`, `fuse_fb=True/False`, `lower_bound=-5.0/None`
     - `token_indx` (`int32` & `int64`, trailing padding rows, `N_idx < T`, `B == 0`)
     - `state_indices <= 0` slot-0 sink, `record_rows < 0` scratch safety
     - `B = 0 / 1 / 4 / 16 / 32 / 64 / 128 / 256 / 384`, `Q = 1..8` (uniform & varlen)
     - Cluster-Split (`kSplit=8/4/2/1`), Persistent FP32 WS, BF16 tcgen05 (`std_fast` & general), BF16 DS WS
  2. `kda_fused_decode(..., out_mxfp8=True)` across ALL regimes:
     - FP32 & BF16 `ssm_state`, DS & SD `conv_layout`, `raw_g` & fused `f_b_proj`
     - Cluster-Split (8/4/2), Chunked Wide, Persistent WS
     - Dual-slot COW, `has_initial_state`, `out_state_indices <= 0`, `B = 0..384`
  3. End-to-end `torch._scaled_mm` GEMM accuracy on `SWIZZLE_32_4_4` output.
  4. Full CUDA Graph capture & mutated replay + strict Fail-Fast contract checks.
  5. Cold-L2 (256 MiB flush) B300 microbenchmarks (`--bench`) for 69L Kimi-K3.1-Pro TP8.

Run unit tests:
    pytest -v tests/test_kda_verify_mxfp8.py

Run B300 cold-L2 benchmarks:
    python tests/test_kda_verify_mxfp8.py --bench
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import pytest
import torch
import torch.nn.functional as F

import laoyao_ops as ops
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape
from laoyao_ops.kernels.ref.basic import _mxfp8_quant_f32_2d_ref, mxfp8_quant_ref
from laoyao_ops.kernels.ref.kda import (
    KDA_HEAD_DIM,
    _conv_read_3,
    _conv_write_window,
    _l2norm_fp32,
    kda_gate_ref,
)


# ---------------------------------------------------------------------------
# Exact FP32 Reference Helpers (matching fused FP32 post-norm -> MXFP8)
# ---------------------------------------------------------------------------


def _kda_fused_decode_f32_ref(
    qkv: torch.Tensor,
    raw_beta: torch.Tensor,
    o_gate: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_state_indices: torch.Tensor,
    *,
    raw_g: Optional[torch.Tensor] = None,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    in_state_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    norm_eps: float = 1e-5,
    conv_layout: str = "SD",
) -> torch.Tensor:
    """Exact FP32 1-step KDA decode returning `[B, H*128]` FP32 (before MXFP8 quant)."""
    b_size = qkv.shape[0]
    h = a_log.numel()
    d = KDA_HEAD_DIM
    d_proj = h * d
    sc = (d**-0.5) if scale is None else float(scale)

    if raw_g is None:
        assert f_a is not None and f_b_weight is not None
        g_in = (f_a.float() @ f_b_weight.float().t()).to(torch.bfloat16).view(b_size, h, d)
    else:
        g_in = raw_g.reshape(b_size, h, d)

    w_conv = conv_weight.reshape(3 * d_proj, 4).float()
    nw = norm_weight.float().view(1, d)
    og_3d = o_gate.reshape(b_size, h, d)
    g_all = kda_gate_ref(g_in, a_log, dt_bias, lower_bound=lower_bound)
    beta_all = torch.sigmoid(raw_beta.float())
    out_f32 = torch.zeros((b_size, h, d), dtype=torch.float32, device=qkv.device)

    for b in range(b_size):
        out_slot = int(out_state_indices[b].item())
        if out_slot <= 0:
            continue
        in_slot = int(in_state_indices[b].item()) if in_state_indices is not None else out_slot
        use_init = (in_slot > 0) and (
            True if has_initial_state is None else bool(has_initial_state[b].item())
        )
        if use_init:
            hist = _conv_read_3(conv_state, in_slot, 0, conv_layout)
        else:
            hist = torch.zeros((3, 3 * d_proj), dtype=torch.float32, device=qkv.device)
        x_cur = qkv[b].float()
        conv_y = (
            hist[0] * w_conv[:, 0]
            + hist[1] * w_conv[:, 1]
            + hist[2] * w_conv[:, 2]
            + x_cur * w_conv[:, 3]
        )
        conv_y = F.silu(conv_y)
        _conv_write_window(conv_state, out_slot, torch.stack([hist[1], hist[2], x_cur], dim=0), conv_layout)

        q_b, k_b, v_b = conv_y.view(3, h, d).unbind(0)
        q_b = _l2norm_fp32(q_b) * sc
        k_b = _l2norm_fp32(k_b)

        if use_init:
            state = ssm_state[in_slot].float().clone()
        else:
            state = torch.zeros((h, d, d), dtype=torch.float32, device=qkv.device)
        decay_b = torch.exp(g_all[b])
        state = state * decay_b.unsqueeze(1)
        pred = torch.einsum("hvk,hk->hv", state, k_b)
        u_b = (v_b - pred) * beta_all[b].unsqueeze(-1)
        state = state + torch.einsum("hv,hk->hvk", u_b, k_b)
        ssm_state[out_slot].copy_(state.to(ssm_state.dtype))
        o_b = torch.einsum("hvk,hk->hv", state, q_b)

        rstd = torch.rsqrt((o_b * o_b).mean(dim=-1, keepdim=True) + float(norm_eps))
        out_f32[b] = (o_b * rstd * nw) * torch.sigmoid(og_3d[b].float())

    return out_f32.reshape(b_size, d_proj)


def _kda_recoverssm_verify_f32_ref(
    qkv: torch.Tensor,
    raw_beta: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    record_rows: torch.Tensor,
    correction_cache: torch.Tensor,
    key_gate_cache: torch.Tensor,
    *,
    query_start_loc: Optional[torch.Tensor] = None,
    raw_g: Optional[torch.Tensor] = None,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    o_gate: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    pending_accepted: Optional[torch.Tensor] = None,
    token_indx: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = -5.0,
    scale: Optional[float] = None,
    norm_eps: float = 1e-5,
    conv_layout: str = "SD",
) -> torch.Tensor:
    """Exact FP32 RecoverSSM verify returning `[T, H*128]` FP32 (before MXFP8 quant)."""
    t_total = qkv.shape[0]
    h = a_log.numel()
    d = KDA_HEAD_DIM
    d_proj = h * d
    b_size = state_indices.numel()
    sc = (d**-0.5) if scale is None else float(scale)
    n_logical = token_indx.numel() if token_indx is not None else t_total

    if query_start_loc is None:
        if b_size == 0:
            qsl = torch.zeros((1,), dtype=torch.int32, device=qkv.device)
        else:
            q_uniform = n_logical // b_size
            qsl = (
                torch.zeros((b_size + 1,), dtype=torch.int32, device=qkv.device)
                if q_uniform == 0
                else torch.arange(0, n_logical + 1, q_uniform, dtype=torch.int32, device=qkv.device)
            )
    else:
        qsl = query_start_loc

    if raw_g is None:
        assert f_a is not None and f_b_weight is not None
        g_in = (f_a.float() @ f_b_weight.float().t()).to(torch.bfloat16).view(t_total, h, d)
    else:
        g_in = raw_g.reshape(t_total, h, d)
    og_3d = o_gate.reshape(t_total, h, d) if o_gate is not None else None

    w_conv = conv_weight.reshape(3 * d_proj, 4).float()
    g_all = kda_gate_ref(g_in, a_log, dt_bias, lower_bound=lower_bound)
    beta_all = torch.sigmoid(raw_beta.float())
    out_f32 = torch.zeros((t_total, h, d), dtype=torch.float32, device=qkv.device)

    def _tok_row(logical: int) -> int:
        return int(token_indx[logical].item()) if token_indx is not None else logical

    for b in range(b_size):
        bos = int(qsl[b].item())
        eos = int(qsl[b + 1].item())
        qlen = eos - bos
        slot = int(state_indices[b].item())
        rec = int(record_rows[b].item())
        if qlen <= 0 or slot <= 0:
            continue

        state = ssm_state[slot].float().clone()
        first_tap = 0
        if pending_accepted is not None and rec >= 0:
            n_pend = min(int(pending_accepted[rec].item()), correction_cache.size(2))
            if n_pend > 0:
                first_tap = n_pend - 1
                old_u = correction_cache[rec, :, :n_pend, :].float()
                old_kg = key_gate_cache[rec, :, :n_pend, :].float()
                old_k = _l2norm_fp32(old_kg[:, :, :d])
                old_g = kda_gate_ref(
                    old_kg[:, :, d:].transpose(0, 1), a_log, dt_bias, lower_bound=lower_bound
                ).transpose(0, 1)
                for step in range(n_pend):
                    state = state * torch.exp(old_g[:, step, :]).unsqueeze(1)
                    state = state + torch.einsum("hv,hk->hvk", old_u[:, step, :], old_k[:, step, :])
                ssm_state[slot].copy_(state.to(ssm_state.dtype))

        hist = _conv_read_3(conv_state, slot, first_tap, conv_layout)
        rows = [_tok_row(bos + step) for step in range(qlen)]
        x_seq = qkv[rows].float()
        padded = torch.cat([hist, x_seq], dim=0)
        conv_y = (
            padded[0:qlen] * w_conv[:, 0]
            + padded[1 : qlen + 1] * w_conv[:, 1]
            + padded[2 : qlen + 2] * w_conv[:, 2]
            + padded[3 : qlen + 3] * w_conv[:, 3]
        )
        conv_y = F.silu(conv_y)
        _conv_write_window(conv_state, slot, padded[1 : qlen + 3], conv_layout)

        q_seq, k_seq, v_seq = conv_y.view(qlen, 3, h, d).unbind(1)
        nw = norm_weight.float().view(1, d) if norm_weight is not None else None
        for step in range(qlen):
            row = rows[step]
            q_t = _l2norm_fp32(q_seq[step]) * sc
            k_t = _l2norm_fp32(k_seq[step])
            v_t = v_seq[step]
            decay_t = torch.exp(g_all[row])
            beta_t = beta_all[row].unsqueeze(-1)
            state = state * decay_t.unsqueeze(1)
            pred = torch.einsum("hvk,hk->hv", state, k_t)
            u_t = (v_t - pred) * beta_t
            state = state + torch.einsum("hv,hk->hvk", u_t, k_t)
            o_t = torch.einsum("hvk,hk->hv", state, q_t)
            if rec >= 0:
                correction_cache[rec, :, step, :].copy_(u_t)
                key_gate_cache[rec, :, step, :d].copy_(k_seq[step].to(torch.bfloat16))
                key_gate_cache[rec, :, step, d:].copy_(g_in[row])
            if og_3d is not None and nw is not None:
                rstd = torch.rsqrt((o_t * o_t).mean(dim=-1, keepdim=True) + float(norm_eps))
                o_t = (o_t * rstd * nw) * torch.sigmoid(og_3d[row].float())
            out_f32[row] = o_t

    return out_f32.reshape(t_total, d_proj)


def _dequant_mxfp8(q: torch.Tensor, scale: torch.Tensor, *, swizzled: bool) -> torch.Tensor:
    m, k = q.shape
    g = k // 32
    if m == 0:
        return torch.empty((0, k), dtype=torch.float32, device=q.device)
    s_u8 = scale.view(torch.uint8)
    if swizzled:
        pm, pg = mxfp8_swizzled_scale_shape(m, k)
        n_col_blocks = pg // 4
        r = torch.arange(m, device=q.device, dtype=torch.int64)[:, None]
        c = torch.arange(g, device=q.device, dtype=torch.int64)[None, :]
        off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
        s_lin = s_u8.view(-1)[off]
    else:
        s_lin = s_u8.reshape(m, g)
    s_i32 = s_lin.to(torch.int32)
    s_bits = torch.where(s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23)
    s_f32 = s_bits.view(torch.float32)
    return (q.float().view(m, g, 32) * s_f32.unsqueeze(-1)).reshape(m, k)


def _unswizzle_scales(scale: torch.Tensor, m: int, k: int) -> torch.Tensor:
    g = k // 32
    if m == 0:
        return torch.empty((0, g), dtype=torch.uint8, device=scale.device)
    pm, pg = mxfp8_swizzled_scale_shape(m, k)
    n_col_blocks = pg // 4
    r = torch.arange(m, device=scale.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=scale.device, dtype=torch.int64)[None, :]
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    return scale.view(torch.uint8).view(-1)[off]


def _assert_swizzled_padding_zero(scale: torch.Tensor, m: int, k: int, label: str) -> None:
    pm, pg = mxfp8_swizzled_scale_shape(m, k)
    s_u8 = scale.view(torch.uint8)
    assert s_u8.numel() == pm * pg, f"{label}: expected {pm * pg} scale bytes, got {s_u8.numel()}"
    if m == 0:
        return
    g = k // 32
    n_col_blocks = pg // 4
    valid = torch.zeros((pm * pg,), dtype=torch.bool, device=scale.device)
    r = torch.arange(m, device=scale.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=scale.device, dtype=torch.int64)[None, :]
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    valid[off] = True
    pad_vals = s_u8.view(-1)[~valid]
    assert (pad_vals == 0).all(), f"{label}: {(pad_vals != 0).sum().item()} non-zero swizzle pad bytes"


def _assert_rows_zero_mxfp8(
    out_q: torch.Tensor, out_sf: torch.Tensor, zero_rows: list[int], swizzled: bool, label: str
) -> None:
    if not zero_rows:
        return
    m, k = out_q.shape
    q_u8 = out_q.view(torch.uint8)
    s_lin = _unswizzle_scales(out_sf, m, k) if swizzled else out_sf.view(torch.uint8)
    for r in zero_rows:
        assert (q_u8[r] == 0).all(), f"{label}: out_q row {r} not zeroed"
        assert (s_lin[r] == 0).all(), f"{label}: out_sf row {r} not zeroed"


def _assert_mxfp8_parity(
    got_q: torch.Tensor,
    got_sf: torch.Tensor,
    ref_q: torch.Tensor,
    ref_sf: torch.Tensor,
    *,
    swizzled: bool,
    label: str,
    min_cos: float = 0.9985,
    max_rel_l2: float = 0.06,
    max_scale_diff: int = 1,
    strict_all_scales: bool = False,
) -> None:
    assert got_q.dtype == torch.float8_e4m3fn
    assert got_q.shape == ref_q.shape, f"{label}: q shape {got_q.shape} != {ref_q.shape}"
    got_sf_u8 = got_sf.view(torch.uint8)
    ref_sf_u8 = ref_sf.view(torch.uint8)
    assert got_sf_u8.numel() == ref_sf_u8.numel(), f"{label}: sf numel mismatch"
    if got_q.numel() == 0:
        return
    if swizzled:
        _assert_swizzled_padding_zero(got_sf, got_q.shape[0], got_q.shape[1], label)
    sf_diff = (got_sf_u8.view(-1).to(torch.int16) - ref_sf_u8.view(-1).to(torch.int16)).abs()
    if strict_all_scales:
        s_diff = sf_diff.max().item()
        assert s_diff <= max_scale_diff, f"{label}: max UE8M0 scale diff {s_diff} > {max_scale_diff}"
    else:
        # Check exact zero groups and all non-tiny groups (UE8M0 >= 112 -> amax > ~0.014,
        # above BF16 Conv1D/UMMA intermediate rounding floor ~5e-4).
        ref_flat = ref_sf_u8.view(-1)
        zero_mask = ref_flat == 0
        if zero_mask.any():
            assert (got_sf_u8.view(-1)[zero_mask] == 0).all(), f"{label}: zero-group scale became non-zero"
        sig_mask = ref_flat >= 112
        if sig_mask.any():
            s_diff = sf_diff[sig_mask].max().item()
            assert s_diff <= max_scale_diff, f"{label}: max UE8M0 scale diff {s_diff} > {max_scale_diff}"
    dq_got = _dequant_mxfp8(got_q, got_sf, swizzled=swizzled)
    dq_ref = _dequant_mxfp8(ref_q, ref_sf, swizzled=swizzled)
    ref_norm = dq_ref.norm().item()
    if ref_norm > 1e-4:
        rel_l2 = (dq_got - dq_ref).norm().item() / ref_norm
        cos = F.cosine_similarity(dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)).item()
        assert cos >= min_cos, f"{label}: cos={cos:.6f} < {min_cos} (rel_l2={rel_l2:.5f})"
        assert rel_l2 <= max_rel_l2, f"{label}: rel_l2={rel_l2:.5f} > {max_rel_l2} (cos={cos:.6f})"
    else:
        assert (dq_got - dq_ref).abs().max().item() < 1e-3, f"{label}: near-zero mismatch"


def _make_conv_state(
    num_slots: int, state_len: int, dim3: int, dtype: torch.dtype, layout: str, dev: torch.device
) -> torch.Tensor:
    shape = (num_slots, state_len, dim3) if layout == "SD" else (num_slots, dim3, state_len)
    t = torch.randn(shape, dtype=dtype, device=dev) * 0.3
    t[0].fill_(float("nan"))
    return t


def _make_ssm_state(num_slots: int, h: int, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    t = torch.randn((num_slots, h, 128, 128), dtype=dtype, device=dev) * 0.05
    t[0].fill_(float("nan"))
    return t


# ---------------------------------------------------------------------------
# 1. kda_recoverssm_verify(..., out_mxfp8=True): Standard Mode Across Regimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize("swizzled", [True, False])
def test_kda_recoverssm_verify_mxfp8_standard_regimes(
    state_dtype: torch.dtype, conv_layout: str, swizzled: bool
) -> None:
    torch.manual_seed(1100)
    dev = torch.device("cuda")

    # Covers kSplit=8/4/2/1, fp32_ws, bf16_tcgen05 (std_fast + general), bf16_ds_ws,
    # non-multiple-of-128 T, varlen Q=1..8, fuse_onorm=True/False, fuse_fb=True/False,
    # lower_bound=-5.0/None, BF16/FP32 conv_state & norm_weight, slot-0 sink, rec<0.
    configs = [
        # (B, H, max_Q, varlen, fuse_fb, fuse_onorm, lb, conv_dtype, nw_dtype)
        (1, 12, 6, False, True, True, -5.0, torch.bfloat16, torch.bfloat16),
        (4, 12, 4, True, False, False, -5.0, torch.bfloat16, torch.bfloat16),
        (16, 12, 5, True, True, True, None, torch.float32, torch.float32),
        (32, 12, 6, False, True, True, -5.0, torch.bfloat16, torch.bfloat16),
        (64, 12, 2, False, False, True, -5.0, torch.bfloat16, torch.float32),
        (128, 12, 6, False, True, True, -5.0, torch.bfloat16, torch.bfloat16),
        (256, 12, 1, False, True, False, -5.0, torch.bfloat16, torch.bfloat16),
        (384, 12, 6, False, True, True, -5.0, torch.bfloat16, torch.bfloat16),
        (7, 4, 8, True, True, True, -5.0, torch.bfloat16, torch.bfloat16),
    ]

    for b_size, h, max_q, varlen, fuse_fb, fuse_onorm, lb, cs_dtype, nw_dtype in configs:
        # Keep runtime fast while testing EVERY regime for both dtypes/layouts
        if conv_layout == "SD" and b_size in (64, 256):
            continue
        if not swizzled and b_size in (64, 256, 384):
            continue

        d_proj = h * 128
        dim3 = 3 * d_proj
        if varlen:
            qlens = [(i % (max_q + 1)) for i in range(b_size)]
            qlens[0] = max_q
            if b_size > 1:
                qlens[-1] = 0
            qsl = torch.tensor([0] + [sum(qlens[: i + 1]) for i in range(b_size)], dtype=torch.int32, device=dev)
            t_total = int(qsl[-1].item())
        else:
            qsl = None
            t_total = b_size * max_q

        num_slots = b_size + 4
        max_reqs = b_size + 2
        qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.4
        raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev) * 0.5
        conv_w = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2

        if fuse_fb:
            raw_g = None
            f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
            f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)
        else:
            raw_g = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.6
            f_a = None
            f_b_w = None

        if fuse_onorm:
            o_gate = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 1.2
            norm_w = (torch.randn((128,), dtype=nw_dtype, device=dev) * 0.3 + 1.0).contiguous()
        else:
            o_gate = None
            norm_w = None

        state_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        rec_rows = torch.arange(0, b_size, dtype=torch.int32, device=dev)
        zero_rows: list[int] = []
        if b_size >= 4:
            state_idx[2] = 0
            rec_rows[1] = -1
            if qsl is None:
                zero_rows.extend(range(2 * max_q, 3 * max_q))
            else:
                zero_rows.extend(range(int(qsl[2].item()), int(qsl[3].item())))

        cs = _make_conv_state(num_slots, max_q + 2, dim3, cs_dtype, conv_layout, dev)
        ssm = _make_ssm_state(num_slots, h, state_dtype, dev)
        corr = torch.zeros((max_reqs, h, max_q, 128), dtype=torch.float32, device=dev)
        kg = torch.zeros((max_reqs, h, max_q, 256), dtype=torch.bfloat16, device=dev)

        cs_ref, ssm_ref, corr_ref, kg_ref = cs.clone(), ssm.clone(), corr.clone(), kg.clone()
        check_unfused = b_size in (32, 384)
        if check_unfused:
            cs_u, ssm_u, corr_u, kg_u = cs.clone(), ssm.clone(), corr.clone(), kg.clone()

        sf_buf = None
        if swizzled:
            pm, pg = mxfp8_swizzled_scale_shape(t_total, d_proj)
            sf_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)

        got_q, got_sf = ops.kda_recoverssm_verify(
            qkv,
            raw_beta,
            conv_w,
            a_log,
            dt_bias,
            cs,
            ssm,
            state_idx,
            rec_rows,
            corr,
            kg,
            query_start_loc=qsl,
            raw_g=raw_g,
            f_a=f_a,
            f_b_weight=f_b_w,
            o_gate=o_gate,
            norm_weight=norm_w,
            lower_bound=lb,
            conv_layout=conv_layout,
            out_mxfp8=True,
            swizzled=swizzled,
            out_sf=sf_buf,
        )
        ref_f32 = _kda_recoverssm_verify_f32_ref(
            qkv,
            raw_beta,
            conv_w,
            a_log,
            dt_bias,
            cs_ref,
            ssm_ref,
            state_idx,
            rec_rows,
            corr_ref,
            kg_ref,
            query_start_loc=qsl,
            raw_g=raw_g,
            f_a=f_a,
            f_b_weight=f_b_w,
            o_gate=o_gate,
            norm_weight=norm_w,
            lower_bound=lb,
            conv_layout=conv_layout,
        )
        ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=swizzled)

        lbl = f"verify_std({state_dtype},{conv_layout},sw={swizzled},B={b_size},Q={max_q},fb={fuse_fb},on={fuse_onorm})"
        _assert_mxfp8_parity(got_q, got_sf, ref_q, ref_sf, swizzled=swizzled, label=lbl)
        if check_unfused:
            bf16_out = ops.kda_recoverssm_verify(
                qkv,
                raw_beta,
                conv_w,
                a_log,
                dt_bias,
                cs_u,
                ssm_u,
                state_idx,
                rec_rows,
                corr_u,
                kg_u,
                query_start_loc=qsl,
                raw_g=raw_g,
                f_a=f_a,
                f_b_weight=f_b_w,
                o_gate=o_gate,
                norm_weight=norm_w,
                lower_bound=lb,
                conv_layout=conv_layout,
                out_mxfp8=False,
            )
            unf_q, unf_sf = ops.mxfp8_quant(bf16_out.reshape(t_total, d_proj), swizzled=swizzled)
            _assert_mxfp8_parity(
                got_q,
                got_sf,
                unf_q,
                unf_sf,
                swizzled=swizzled,
                label=f"{lbl}_vs_unfused",
                strict_all_scales=True,
            )
        _assert_rows_zero_mxfp8(got_q, got_sf, zero_rows, swizzled, lbl)
        assert torch.isnan(cs[0]).all() and torch.isnan(ssm[0]).all(), f"{lbl}: slot 0 mutated"
        assert torch.equal(cs[1:], cs_ref[1:]), f"{lbl}: conv_state mismatch"
        assert torch.equal(ssm[1:], ssm_ref[1:]), f"{lbl}: ssm_state mutated in standard verify"


# ---------------------------------------------------------------------------
# 2. kda_recoverssm_verify(..., out_mxfp8=True): Deferred JIT Mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize("swizzled", [True, False])
def test_kda_recoverssm_verify_mxfp8_deferred_mode(
    state_dtype: torch.dtype, conv_layout: str, swizzled: bool
) -> None:
    torch.manual_seed(1200)
    dev = torch.device("cuda")

    for b_size, h, max_q, fuse_fb, fuse_onorm in [
        (2, 12, 6, True, True),     # kSplit=8 (fp32) / bf16_ds_ws / tcgen05
        (8, 12, 6, False, False),   # kSplit=2 (fp32)
        (32, 12, 6, True, True),    # fp32_ws / bf16_ds_ws / tcgen05 (T=192, non-mult-128!)
        (131, 12, 6, True, True),   # large persistent (T=786, non-mult-128!)
    ]:
        if conv_layout == "SD" and b_size == 131:
            continue
        if not swizzled and b_size in (8, 131):
            continue

        d_proj = h * 128
        dim3 = 3 * d_proj
        t_total = b_size * max_q
        num_slots = b_size + 4
        max_reqs = b_size + 2

        qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.4
        raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev) * 0.5
        conv_w = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        raw_g = None if fuse_fb else torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 0.6
        f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4 if fuse_fb else None
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5) if fuse_fb else None
        o_gate = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 1.1 if fuse_onorm else None
        norm_w = (torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0) if fuse_onorm else None

        state_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        rec_rows = torch.arange(0, b_size, dtype=torch.int32, device=dev)
        pend = torch.tensor([(i % (max_q + 1)) for i in range(max_reqs)], dtype=torch.int32, device=dev)
        pend[0] = max_q  # exercise full fold including term 6 (kQ=6 rem term!)
        zero_rows: list[int] = []
        if b_size >= 4:
            state_idx[3] = 0
            rec_rows[2] = -1
            zero_rows = list(range(3 * max_q, 4 * max_q))

        cs = _make_conv_state(num_slots, max_q + 2, dim3, torch.bfloat16, conv_layout, dev)
        ssm = _make_ssm_state(num_slots, h, state_dtype, dev)
        corr = torch.randn((max_reqs, h, max_q, 128), dtype=torch.float32, device=dev) * 0.1
        kg = torch.randn((max_reqs, h, max_q, 256), dtype=torch.bfloat16, device=dev) * 0.3
        cs_ref, ssm_ref, corr_ref, kg_ref = cs.clone(), ssm.clone(), corr.clone(), kg.clone()

        sf_buf = None
        if swizzled:
            pm, pg = mxfp8_swizzled_scale_shape(t_total, d_proj)
            sf_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)

        got_q, got_sf = ops.kda_recoverssm_verify(
            qkv,
            raw_beta,
            conv_w,
            a_log,
            dt_bias,
            cs,
            ssm,
            state_idx,
            rec_rows,
            corr,
            kg,
            raw_g=raw_g,
            f_a=f_a,
            f_b_weight=f_b_w,
            o_gate=o_gate,
            norm_weight=norm_w,
            pending_accepted=pend,
            conv_layout=conv_layout,
            out_mxfp8=True,
            swizzled=swizzled,
            out_sf=sf_buf,
        )
        ref_f32 = _kda_recoverssm_verify_f32_ref(
            qkv,
            raw_beta,
            conv_w,
            a_log,
            dt_bias,
            cs_ref,
            ssm_ref,
            state_idx,
            rec_rows,
            corr_ref,
            kg_ref,
            raw_g=raw_g,
            f_a=f_a,
            f_b_weight=f_b_w,
            o_gate=o_gate,
            norm_weight=norm_w,
            pending_accepted=pend,
            conv_layout=conv_layout,
        )
        ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=swizzled)

        lbl = f"verify_def({state_dtype},{conv_layout},sw={swizzled},B={b_size},fb={fuse_fb},on={fuse_onorm})"
        _assert_mxfp8_parity(got_q, got_sf, ref_q, ref_sf, swizzled=swizzled, label=lbl, max_rel_l2=0.08)
        _assert_rows_zero_mxfp8(got_q, got_sf, zero_rows, swizzled, lbl)
        assert torch.isnan(cs[0]).all() and torch.isnan(ssm[0]).all(), f"{lbl}: slot 0 mutated"
        assert torch.equal(cs[1:], cs_ref[1:]), f"{lbl}: conv_state mismatch"
        ssm_rel = (ssm[1:].float() - ssm_ref[1:].float()).norm().item() / max(ssm_ref[1:].float().norm().item(), 1e-6)
        assert ssm_rel < (1e-2 if state_dtype == torch.float32 else 2.5e-2), f"{lbl}: ssm_state rel={ssm_rel}"


# ---------------------------------------------------------------------------
# 3. kda_recoverssm_verify(..., out_mxfp8=True): token_indx (int32 & int64, trailing pad, B=0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("swizzled", [True, False])
def test_kda_recoverssm_verify_mxfp8_token_indx(
    state_dtype: torch.dtype, idx_dtype: torch.dtype, swizzled: bool
) -> None:
    torch.manual_seed(1300)
    dev = torch.device("cuda")
    h, max_q = 12, 6
    d_proj, dim3 = h * 128, 3 * h * 128

    for b_size, n_pad_tail, n_unreferenced, conv_layout, deferred in [
        (3, 5, 0, "DS", False),     # kSplit=4/8 + bf16_ds_ws, T=23 (non-mult-128)
        (24, 11, 0, "DS", True),    # fp32_ws + bf16_ds_ws deferred, T=155 (non-mult-128)
        (6, 4, 7, "SD", False),     # N_idx < T_total (both default zero-init & prealloc untouched check)
        (0, 9, 0, "DS", False),     # B == 0 with trailing padding rows + swizzle pad!
    ]:
        real_tokens = b_size * max_q
        n_idx = real_tokens + n_pad_tail
        t_total = n_idx + n_unreferenced
        perm = torch.randperm(t_total, device=dev)
        tok_idx = perm[:n_idx].to(idx_dtype).contiguous()
        unreferenced_rows = perm[n_idx:].tolist()
        trailing_rows = tok_idx[real_tokens:].tolist()

        qsl = torch.arange(0, real_tokens + 1, max_q, dtype=torch.int32, device=dev)
        qkv = torch.randn((t_total, dim3), dtype=torch.bfloat16, device=dev) * 0.4
        raw_beta = torch.randn((t_total, h), dtype=torch.bfloat16, device=dev) * 0.5
        conv_w = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        f_a = torch.randn((t_total, 128), dtype=torch.bfloat16, device=dev) * 0.4
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)
        o_gate = torch.randn((t_total, h, 128), dtype=torch.bfloat16, device=dev) * 1.0
        norm_w = torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0

        state_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        rec_rows = torch.arange(0, b_size, dtype=torch.int32, device=dev)
        zero_req_rows: list[int] = []
        if b_size >= 3:
            state_idx[1] = 0
            zero_req_rows = tok_idx[max_q : 2 * max_q].tolist()

        num_slots = max(b_size + 2, 4)
        max_reqs = max(b_size + 2, 4)
        cs = _make_conv_state(num_slots, max_q + 2, dim3, torch.bfloat16, conv_layout, dev)
        ssm = _make_ssm_state(num_slots, h, state_dtype, dev)
        corr = torch.randn((max_reqs, h, max_q, 128), dtype=torch.float32, device=dev) * 0.1
        kg = torch.randn((max_reqs, h, max_q, 256), dtype=torch.bfloat16, device=dev) * 0.3
        pend = torch.full((max_reqs,), 3, dtype=torch.int32, device=dev) if deferred else None
        cs_ref, ssm_ref, corr_ref, kg_ref = cs.clone(), ssm.clone(), corr.clone(), kg.clone()

        # Pre-poison output buffers when n_unreferenced == 0 to verify in-kernel zeroing of trailing & swizzle pad
        out_q_pre = None
        out_sf_pre = None
        if n_unreferenced == 0:
            out_q_pre = torch.full((t_total, d_proj), 0x3C, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            if swizzled:
                pm, pg = mxfp8_swizzled_scale_shape(t_total, d_proj)
                out_sf_pre = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)
            else:
                out_sf_pre = torch.full((t_total, h * 4), 0xAB, dtype=torch.uint8, device=dev)

        got_q, got_sf = ops.kda_recoverssm_verify(
            qkv,
            raw_beta,
            conv_w,
            a_log,
            dt_bias,
            cs,
            ssm,
            state_idx,
            rec_rows,
            corr,
            kg,
            query_start_loc=qsl,
            f_a=f_a,
            f_b_weight=f_b_w,
            o_gate=o_gate,
            norm_weight=norm_w,
            pending_accepted=pend,
            token_indx=tok_idx,
            conv_layout=conv_layout,
            out_mxfp8=True,
            swizzled=swizzled,
            out_q=out_q_pre,
            out_sf=out_sf_pre,
        )
        ref_f32 = _kda_recoverssm_verify_f32_ref(
            qkv,
            raw_beta,
            conv_w,
            a_log,
            dt_bias,
            cs_ref,
            ssm_ref,
            state_idx,
            rec_rows,
            corr_ref,
            kg_ref,
            query_start_loc=qsl,
            f_a=f_a,
            f_b_weight=f_b_w,
            o_gate=o_gate,
            norm_weight=norm_w,
            pending_accepted=pend,
            token_indx=tok_idx,
            conv_layout=conv_layout,
        )
        ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=swizzled)

        lbl = f"verify_idx({state_dtype},{idx_dtype},sw={swizzled},B={b_size},tail={n_pad_tail},unref={n_unreferenced})"
        _assert_mxfp8_parity(got_q, got_sf, ref_q, ref_sf, swizzled=swizzled, label=lbl, max_rel_l2=0.08)
        _assert_rows_zero_mxfp8(got_q, got_sf, trailing_rows + zero_req_rows + unreferenced_rows, swizzled, lbl)

        # Also check preallocated out_q/out_sf leaves unreferenced rows untouched when N_idx < T_total
        if n_unreferenced > 0:
            sentinel_q = torch.full((t_total, d_proj), 0x38, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            if swizzled:
                pm, pg = mxfp8_swizzled_scale_shape(t_total, d_proj)
                sentinel_sf = torch.full((pm, pg), 0x7F, dtype=torch.uint8, device=dev)
            else:
                sentinel_sf = torch.full((t_total, h * 4), 0x7F, dtype=torch.uint8, device=dev)
            got_q2, got_sf2 = ops.kda_recoverssm_verify(
                qkv,
                raw_beta,
                conv_w,
                a_log,
                dt_bias,
                cs_ref.clone(),
                ssm_ref.clone(),
                state_idx,
                rec_rows,
                corr_ref.clone(),
                kg_ref.clone(),
                query_start_loc=qsl,
                f_a=f_a,
                f_b_weight=f_b_w,
                o_gate=o_gate,
                norm_weight=norm_w,
                token_indx=tok_idx,
                conv_layout=conv_layout,
                out_mxfp8=True,
                swizzled=swizzled,
                out_q=sentinel_q,
                out_sf=sentinel_sf,
            )
            if swizzled:
                _assert_swizzled_padding_zero(got_sf2, t_total, d_proj, lbl + " prealloc")
            _assert_rows_zero_mxfp8(got_q2, got_sf2, trailing_rows + zero_req_rows, swizzled, lbl + " prealloc")
            s_lin2 = _unswizzle_scales(got_sf2, t_total, d_proj) if swizzled else got_sf2
            for r in unreferenced_rows:
                assert (got_q2.view(torch.uint8)[r] == 0x38).all(), f"{lbl}: unref out_q row {r} modified"
                assert (s_lin2[r] == 0x7F).all(), f"{lbl}: unref out_sf row {r} modified"


# ---------------------------------------------------------------------------
# 4. kda_fused_decode(..., out_mxfp8=True): All 5 Dynamic Regimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize("swizzled", [True, False])
def test_kda_fused_decode_mxfp8_all_regimes(
    state_dtype: torch.dtype, conv_layout: str, swizzled: bool
) -> None:
    torch.manual_seed(1400)
    dev = torch.device("cuda")

    # B values span ALL 5 regimes on B300 (148 SMs, H=12):
    #   B=0 (empty), B=1 (cluster=8), B=4 (cluster=4), B=16 (cluster=2),
    #   B=32 (wide), B=64/128/256/384 (persistent WS, mult & non-mult of 128!)
    cases = [
        (0, 12, True, -5.0),
        (1, 12, True, -5.0),
        (4, 12, False, None),
        (16, 12, True, -5.0),
        (32, 12, True, -5.0),
        (64, 12, False, -5.0),
        (128, 12, True, -5.0),
        (256, 12, True, -5.0),
        (384, 12, True, -5.0),
    ]

    for b_size, h, fuse_fb, lb in cases:
        if conv_layout == "SD" and b_size in (64, 256):
            continue
        if not swizzled and b_size in (64, 256, 384):
            continue

        d_proj = h * 128
        dim3 = 3 * d_proj
        qkv = torch.randn((b_size, dim3), dtype=torch.bfloat16, device=dev) * 0.4
        raw_beta = torch.randn((b_size, h), dtype=torch.bfloat16, device=dev) * 0.5
        o_gate = torch.randn((b_size, h, 128), dtype=torch.bfloat16, device=dev) * 1.2
        conv_w = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
        dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        norm_w = torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0
        raw_g = None if fuse_fb else torch.randn((b_size, h, 128), dtype=torch.bfloat16, device=dev) * 0.6
        f_a = torch.randn((b_size, 128), dtype=torch.bfloat16, device=dev) * 0.4 if fuse_fb else None
        f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5) if fuse_fb else None

        num_slots = max(2 * b_size + 4, 8)
        cs = _make_conv_state(num_slots, 4, dim3, torch.bfloat16, conv_layout, dev)
        ssm = _make_ssm_state(num_slots, h, state_dtype, dev)
        cs_ref, ssm_ref = cs.clone(), ssm.clone()

        in_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        out_idx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        has_init = torch.ones((b_size,), dtype=torch.bool, device=dev)
        zero_rows: list[int] = []
        if b_size >= 4:
            out_idx[1] = 0                 # slot-0 padding sink
            zero_rows.append(1)
            out_idx[2] = b_size + 2        # COW dual-slot write
            has_init[3] = False            # cold-start zero init
        cow_src_snap = ssm[int(in_idx[2].item())].clone() if b_size >= 4 else None

        sf_buf = None
        if swizzled:
            pm, pg = mxfp8_swizzled_scale_shape(b_size, d_proj)
            sf_buf = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)

        got_q, got_sf = ops.kda_fused_decode(
            qkv,
            raw_beta,
            o_gate,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            cs,
            ssm,
            out_idx,
            raw_g=raw_g,
            f_a=f_a,
            f_b_weight=f_b_w,
            in_state_indices=in_idx,
            has_initial_state=has_init,
            lower_bound=lb,
            conv_layout=conv_layout,
            out_mxfp8=True,
            swizzled=swizzled,
            out_sf=sf_buf,
        )
        ref_f32 = _kda_fused_decode_f32_ref(
            qkv,
            raw_beta,
            o_gate,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            cs_ref,
            ssm_ref,
            out_idx,
            raw_g=raw_g,
            f_a=f_a,
            f_b_weight=f_b_w,
            in_state_indices=in_idx,
            has_initial_state=has_init,
            lower_bound=lb,
            conv_layout=conv_layout,
        )
        ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=swizzled)

        lbl = f"decode({state_dtype},{conv_layout},sw={swizzled},B={b_size},fb={fuse_fb})"
        if b_size == 0:
            assert got_q.shape == (0, d_proj) and got_q.dtype == torch.float8_e4m3fn
            assert got_sf.shape == (0, h * 4) and got_sf.dtype == torch.uint8
            continue
        _assert_mxfp8_parity(got_q, got_sf, ref_q, ref_sf, swizzled=swizzled, label=lbl)
        _assert_rows_zero_mxfp8(got_q, got_sf, zero_rows, swizzled, lbl)
        assert torch.isnan(cs[0]).all() and torch.isnan(ssm[0]).all(), f"{lbl}: slot 0 mutated"
        if cow_src_snap is not None:
            assert torch.equal(ssm[int(in_idx[2].item())], cow_src_snap), f"{lbl}: COW source mutated"
        assert torch.equal(cs[1:], cs_ref[1:]), f"{lbl}: conv_state mismatch"
        ssm_rel = (ssm[1:].float() - ssm_ref[1:].float()).norm().item() / max(ssm_ref[1:].float().norm().item(), 1e-6)
        assert ssm_rel < (1e-2 if state_dtype == torch.float32 else 2.5e-2), f"{lbl}: ssm rel={ssm_rel}"


# ---------------------------------------------------------------------------
# 5. Preallocated out_q / out_sf (1D/2D, float8_e8m0fnu, unaligned linear, T=0)
# ---------------------------------------------------------------------------


def test_preallocated_buffers_e8m0fnu_and_empty() -> None:
    torch.manual_seed(1500)
    dev = torch.device("cuda")
    b, h, q = 5, 12, 6
    t = b * q
    d_proj, dim3 = h * 128, 3 * h * 128

    qkv = torch.randn((t, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    beta = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
    cw = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) - 1.0
    dt = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    fa = torch.randn((t, 128), dtype=torch.bfloat16, device=dev) * 0.4
    fbw = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)
    og = torch.randn((t, h, 128), dtype=torch.bfloat16, device=dev)
    nw = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    cs = _make_conv_state(b + 2, q + 2, dim3, torch.bfloat16, "DS", dev)
    ssm = _make_ssm_state(b + 2, h, torch.bfloat16, dev)
    sidx = torch.arange(1, b + 1, dtype=torch.int32, device=dev)
    rec = torch.arange(0, b, dtype=torch.int32, device=dev)
    corr = torch.zeros((b + 2, h, q, 128), dtype=torch.float32, device=dev)
    kg = torch.zeros((b + 2, h, q, 256), dtype=torch.bfloat16, device=dev)

    # 1. Preallocated 1D float8_e8m0fnu swizzled out_sf
    pm, pg = mxfp8_swizzled_scale_shape(t, d_proj)
    oq = torch.empty((t, d_proj), dtype=torch.float8_e4m3fn, device=dev)
    sf_dtype = torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
    osf_1d = torch.full((pm * pg,), 0xAB, dtype=torch.uint8, device=dev).view(sf_dtype)
    gq, gsf = ops.kda_recoverssm_verify(
        qkv, beta, cw, a_log, dt, cs.clone(), ssm.clone(), sidx, rec, corr.clone(), kg.clone(),
        f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, conv_layout="DS",
        out_mxfp8=True, swizzled=True, out_q=oq, out_sf=osf_1d,
    )
    assert gq.data_ptr() == oq.data_ptr() and gsf.data_ptr() == osf_1d.data_ptr()
    assert gsf.dtype == sf_dtype and gsf.shape == (pm * pg,)
    _assert_swizzled_padding_zero(gsf, t, d_proj, "1d e8m0fnu")

    # 2. Unaligned (non-4B aligned) linear out_sf for BOTH verify and decode
    osf_unalign = torch.empty((t * h * 4 + 3,), dtype=torch.uint8, device=dev)[1 : 1 + t * h * 4].view(t, h * 4)
    assert (osf_unalign.data_ptr() & 3) != 0
    gq_u, gsf_u = ops.kda_recoverssm_verify(
        qkv, beta, cw, a_log, dt, cs.clone(), ssm.clone(), sidx, rec, corr.clone(), kg.clone(),
        f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, conv_layout="DS",
        out_mxfp8=True, swizzled=False, out_sf=osf_unalign,
    )
    ref_f32 = _kda_recoverssm_verify_f32_ref(
        qkv, beta, cw, a_log, dt, cs.clone(), ssm.clone(), sidx, rec, corr.clone(), kg.clone(),
        f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, conv_layout="DS",
    )
    rq_u, rsf_u = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=False)
    _assert_mxfp8_parity(gq_u, gsf_u, rq_u, rsf_u, swizzled=False, label="unaligned linear verify")

    osf_dec_u = torch.empty((b * h * 4 + 3,), dtype=torch.uint8, device=dev)[1 : 1 + b * h * 4].view(b, h * 4)
    dq_u, dsf_u = ops.kda_fused_decode(
        qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs.clone(), ssm.clone(), sidx,
        f_a=fa[:b], f_b_weight=fbw, conv_layout="DS",
        out_mxfp8=True, swizzled=False, out_sf=osf_dec_u,
    )
    ref_dec_f32 = _kda_fused_decode_f32_ref(
        qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs.clone(), ssm.clone(), sidx,
        f_a=fa[:b], f_b_weight=fbw, conv_layout="DS",
    )
    drq_u, drsf_u = _mxfp8_quant_f32_2d_ref(ref_dec_f32, swizzled=False)
    _assert_mxfp8_parity(dq_u, dsf_u, drq_u, drsf_u, swizzled=False, label="unaligned linear decode")

    # 3. T == 0 empty verify
    for sw in (True, False):
        q0, sf0 = ops.kda_recoverssm_verify(
            torch.empty((0, dim3), dtype=torch.bfloat16, device=dev),
            torch.empty((0, h), dtype=torch.bfloat16, device=dev),
            cw, a_log, dt, cs, ssm,
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            corr, kg,
            f_a=torch.empty((0, 128), dtype=torch.bfloat16, device=dev),
            f_b_weight=fbw,
            o_gate=torch.empty((0, h, 128), dtype=torch.bfloat16, device=dev),
            norm_weight=nw,
            conv_layout="DS",
            out_mxfp8=True,
            swizzled=sw,
        )
        assert q0.shape == (0, d_proj) and q0.dtype == torch.float8_e4m3fn
        assert sf0.shape == (0, h * 4) and sf0.dtype == torch.uint8


# ---------------------------------------------------------------------------
# 6. End-to-End Blackwell `torch._scaled_mm` GEMM Accuracy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_scaled_mm_gemm_accuracy(state_dtype: torch.dtype) -> None:
    torch.manual_seed(1600)
    dev = torch.device("cuda")
    h, q, n_out = 12, 6, 4096
    d_proj, dim3 = h * 128, 3 * h * 128
    w_bf16 = torch.randn((n_out, d_proj), dtype=torch.bfloat16, device=dev) * (d_proj**-0.5)
    w_q, w_sf = mxfp8_quant_ref(w_bf16, swizzled=True)

    for b in (1, 32, 128, 384):
        t = b * q
        qkv = torch.randn((t, dim3), dtype=torch.bfloat16, device=dev) * 0.4
        beta = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
        cw = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.3 - 1.0
        dt = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        fa = torch.randn((t, 128), dtype=torch.bfloat16, device=dev) * 0.4
        fbw = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)
        og = torch.randn((t, h, 128), dtype=torch.bfloat16, device=dev) * 1.2
        nw = torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0
        cs = _make_conv_state(b + 2, q + 2, dim3, torch.bfloat16, "DS", dev)
        ssm = _make_ssm_state(b + 2, h, state_dtype, dev)
        sidx = torch.arange(1, b + 1, dtype=torch.int32, device=dev)
        rec = torch.arange(0, b, dtype=torch.int32, device=dev)
        corr = torch.zeros((b + 2, h, q, 128), dtype=torch.float32, device=dev)
        kg = torch.zeros((b + 2, h, q, 256), dtype=torch.bfloat16, device=dev)

        # Verify fused MXFP8 -> _scaled_mm
        a_q, a_sf = ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs.clone(), ssm.clone(), sidx, rec, corr.clone(), kg.clone(),
            f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, conv_layout="DS",
            out_mxfp8=True, swizzled=True,
        )
        gemm_fused = torch._scaled_mm(
            a_q, w_q.t(),
            scale_a=a_sf.view(torch.float8_e8m0fnu),
            scale_b=w_sf.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # Unfused Verify(BF16) + mxfp8_quant -> _scaled_mm
        bf16_out = ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs.clone(), ssm.clone(), sidx, rec, corr.clone(), kg.clone(),
            f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, conv_layout="DS",
        )
        u_q, u_sf = ops.mxfp8_quant(bf16_out.view(t, d_proj), swizzled=True)
        gemm_unfused = torch._scaled_mm(
            u_q, w_q.t(),
            scale_a=u_sf.view(torch.float8_e8m0fnu),
            scale_b=w_sf.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # Exact FP32 matmul reference
        y_ref = _kda_recoverssm_verify_f32_ref(
            qkv, beta, cw, a_log, dt, cs.clone(), ssm.clone(), sidx, rec, corr.clone(), kg.clone(),
            f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, conv_layout="DS",
        )
        gemm_fp32 = y_ref @ w_bf16.float().t()

        cos_unf = F.cosine_similarity(
            gemm_fused.float().flatten().unsqueeze(0), gemm_unfused.float().flatten().unsqueeze(0)
        ).item()
        cos_fp32 = F.cosine_similarity(
            gemm_fused.float().flatten().unsqueeze(0), gemm_fp32.flatten().unsqueeze(0)
        ).item()
        assert cos_unf > 0.999, f"verify _scaled_mm ({state_dtype}, B={b}): cos vs unfused={cos_unf}"
        assert cos_fp32 > 0.995, f"verify _scaled_mm ({state_dtype}, B={b}): cos vs fp32={cos_fp32}"

        # Fused Decode MXFP8 -> _scaled_mm
        if b in (1, 32, 384):
            dq, dsf = ops.kda_fused_decode(
                qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs.clone(), ssm.clone(), sidx,
                f_a=fa[:b], f_b_weight=fbw, conv_layout="DS",
                out_mxfp8=True, swizzled=True,
            )
            dgemm_fused = torch._scaled_mm(
                dq, w_q.t(),
                scale_a=dsf.view(torch.float8_e8m0fnu),
                scale_b=w_sf.view(torch.float8_e8m0fnu),
                out_dtype=torch.bfloat16,
            )
            dbf16 = ops.kda_fused_decode(
                qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs.clone(), ssm.clone(), sidx,
                f_a=fa[:b], f_b_weight=fbw, conv_layout="DS",
            )
            duq, dusf = ops.mxfp8_quant(dbf16.view(b, d_proj), swizzled=True)
            dgemm_unf = torch._scaled_mm(
                duq, w_q.t(),
                scale_a=dusf.view(torch.float8_e8m0fnu),
                scale_b=w_sf.view(torch.float8_e8m0fnu),
                out_dtype=torch.bfloat16,
            )
            dcos = F.cosine_similarity(
                dgemm_fused.float().flatten().unsqueeze(0), dgemm_unf.float().flatten().unsqueeze(0)
            ).item()
            assert dcos > 0.999, f"decode _scaled_mm ({state_dtype}, B={b}): cos vs unfused={dcos}"


# ---------------------------------------------------------------------------
# 7. CUDA Graph Capture & Mutated Replay
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(1700)
    dev = torch.device("cuda")
    b, h, q = 33, 12, 6  # T=198 (non-mult-128), B=33 (non-mult-128)
    t = b * q
    d_proj, dim3 = h * 128, 3 * h * 128

    qkv = torch.randn((t, dim3), dtype=torch.bfloat16, device=dev) * 0.4
    beta = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
    cw = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.3 - 1.0
    dt = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    fa = torch.randn((t, 128), dtype=torch.bfloat16, device=dev) * 0.4
    fbw = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)
    og = torch.randn((t, h, 128), dtype=torch.bfloat16, device=dev) * 1.1
    nw = torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0

    sidx = torch.arange(1, b + 1, dtype=torch.int32, device=dev)
    sidx[0] = 0
    rec = torch.arange(0, b, dtype=torch.int32, device=dev)
    pend = torch.full((b + 2,), 4, dtype=torch.int32, device=dev)

    cs_v = _make_conv_state(b + 2, q + 2, dim3, torch.bfloat16, "DS", dev)
    ssm_v = _make_ssm_state(b + 2, h, torch.bfloat16, dev)
    corr_v = torch.randn((b + 2, h, q, 128), dtype=torch.float32, device=dev) * 0.1
    kg_v = torch.randn((b + 2, h, q, 256), dtype=torch.bfloat16, device=dev) * 0.3

    cs_d = _make_conv_state(b + 2, 4, dim3, torch.bfloat16, "DS", dev)
    ssm_d = _make_ssm_state(b + 2, h, torch.bfloat16, dev)

    pm_v, pg = mxfp8_swizzled_scale_shape(t, d_proj)
    pm_d, _ = mxfp8_swizzled_scale_shape(b, d_proj)
    vq = torch.empty((t, d_proj), dtype=torch.float8_e4m3fn, device=dev)
    vsf = torch.empty((pm_v, pg), dtype=torch.uint8, device=dev)
    dq = torch.empty((b, d_proj), dtype=torch.float8_e4m3fn, device=dev)
    dsf = torch.empty((pm_d, pg), dtype=torch.uint8, device=dev)

    # Warmup
    ops.kda_recoverssm_verify(
        qkv, beta, cw, a_log, dt, cs_v, ssm_v, sidx, rec, corr_v, kg_v,
        f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, pending_accepted=pend, conv_layout="DS",
        out_mxfp8=True, swizzled=True, out_q=vq, out_sf=vsf,
    )
    ops.kda_fused_decode(
        qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs_d, ssm_d, sidx,
        f_a=fa[:b], f_b_weight=fbw, conv_layout="DS",
        out_mxfp8=True, swizzled=True, out_q=dq, out_sf=dsf,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs_v, ssm_v, sidx, rec, corr_v, kg_v,
            f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, pending_accepted=pend, conv_layout="DS",
            out_mxfp8=True, swizzled=True, out_q=vq, out_sf=vsf,
        )
        ops.kda_fused_decode(
            qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs_d, ssm_d, sidx,
            f_a=fa[:b], f_b_weight=fbw, conv_layout="DS",
            out_mxfp8=True, swizzled=True, out_q=dq, out_sf=dsf,
        )
    torch.cuda.synchronize()

    for _ in range(3):
        qkv.copy_(torch.randn_like(qkv) * 0.4)
        fa.copy_(torch.randn_like(fa) * 0.4)
        og.copy_(torch.randn_like(og) * 1.1)
        vsf.fill_(0xAB)
        dsf.fill_(0xAB)
        cs_v_ref, ssm_v_ref, corr_v_ref, kg_v_ref = cs_v.clone(), ssm_v.clone(), corr_v.clone(), kg_v.clone()
        cs_d_ref, ssm_d_ref = cs_d.clone(), ssm_d.clone()

        graph.replay()
        torch.cuda.synchronize()

        rv_f32 = _kda_recoverssm_verify_f32_ref(
            qkv, beta, cw, a_log, dt, cs_v_ref, ssm_v_ref, sidx, rec, corr_v_ref, kg_v_ref,
            f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw, pending_accepted=pend, conv_layout="DS",
        )
        rvq, rvsf = _mxfp8_quant_f32_2d_ref(rv_f32, swizzled=True)
        _assert_mxfp8_parity(vq, vsf, rvq, rvsf, swizzled=True, label="graph verify", max_rel_l2=0.08)
        _assert_rows_zero_mxfp8(vq, vsf, list(range(0, q)), True, "graph verify slot0")

        rd_f32 = _kda_fused_decode_f32_ref(
            qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs_d_ref, ssm_d_ref, sidx,
            f_a=fa[:b], f_b_weight=fbw, conv_layout="DS",
        )
        rdq, rdsf = _mxfp8_quant_f32_2d_ref(rd_f32, swizzled=True)
        _assert_mxfp8_parity(dq, dsf, rdq, rdsf, swizzled=True, label="graph decode")
        _assert_rows_zero_mxfp8(dq, dsf, [0], True, "graph decode slot0")


# ---------------------------------------------------------------------------
# 8. Strict Fail-Fast Contract Checks
# ---------------------------------------------------------------------------


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    b, h, q = 4, 4, 2
    t = b * q
    d_proj, dim3 = h * 128, 3 * h * 128

    qkv = torch.randn((t, dim3), dtype=torch.bfloat16, device=dev)
    beta = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
    rg = torch.randn((t, h, 128), dtype=torch.bfloat16, device=dev)
    og = torch.randn((t, h, 128), dtype=torch.bfloat16, device=dev)
    cw = torch.randn((dim3, 4), dtype=torch.float32, device=dev)
    a_log = torch.zeros((h,), dtype=torch.float32, device=dev)
    dt = torch.zeros((h, 128), dtype=torch.float32, device=dev)
    nw = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    cs = torch.zeros((b + 2, dim3, q + 2), dtype=torch.bfloat16, device=dev)
    ssm = torch.zeros((b + 2, h, 128, 128), dtype=torch.bfloat16, device=dev)
    sidx = torch.arange(1, b + 1, dtype=torch.int32, device=dev)
    rec = torch.arange(0, b, dtype=torch.int32, device=dev)
    corr = torch.zeros((b + 2, h, q, 128), dtype=torch.float32, device=dev)
    kg = torch.zeros((b + 2, h, q, 256), dtype=torch.bfloat16, device=dev)
    out_bf16 = torch.empty((t, h, 128), dtype=torch.bfloat16, device=dev)
    oq = torch.empty((t, d_proj), dtype=torch.float8_e4m3fn, device=dev)
    pm, pg = mxfp8_swizzled_scale_shape(t, d_proj)
    osf = torch.empty((pm, pg), dtype=torch.uint8, device=dev)

    # Verify contracts
    with pytest.raises(ValueError, match="out_mxfp8"):
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs, ssm, sidx, rec, corr, kg, raw_g=rg, conv_layout="DS",
            out_mxfp8=False, out_q=oq,
        )
    with pytest.raises(ValueError, match="out_mxfp8"):
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs, ssm, sidx, rec, corr, kg, raw_g=rg, conv_layout="DS",
            out_mxfp8=False, out_sf=osf,
        )
    with pytest.raises(ValueError, match="out must be None"):
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs, ssm, sidx, rec, corr, kg, raw_g=rg, conv_layout="DS",
            out=out_bf16, out_mxfp8=True,
        )
    with pytest.raises(ValueError, match="swizzled"):
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs, ssm, sidx, rec, corr, kg, raw_g=rg, conv_layout="DS",
            out_mxfp8=True, swizzled=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="out_q"):
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs, ssm, sidx, rec, corr, kg, raw_g=rg, conv_layout="DS",
            out_mxfp8=True, out_q=torch.empty((t, h, 128), dtype=torch.float8_e4m3fn, device=dev),
        )
    with pytest.raises(ValueError, match="out_sf"):
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs, ssm, sidx, rec, corr, kg, raw_g=rg, conv_layout="DS",
            out_mxfp8=True, swizzled=True, out_sf=torch.empty((t, h * 4), dtype=torch.uint8, device=dev),
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        unalign_sf = torch.empty((pm * pg + 4,), dtype=torch.uint8, device=dev)[1 : 1 + pm * pg]
        ops.kda_recoverssm_verify(
            qkv, beta, cw, a_log, dt, cs, ssm, sidx, rec, corr, kg, raw_g=rg, conv_layout="DS",
            out_mxfp8=True, swizzled=True, out_sf=unalign_sf,
        )

    # Decode contracts
    oq_d = torch.empty((b, d_proj), dtype=torch.float8_e4m3fn, device=dev)
    with pytest.raises(ValueError, match="out_mxfp8"):
        ops.kda_fused_decode(
            qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs, ssm, sidx, raw_g=rg[:b], conv_layout="DS",
            out_mxfp8=False, out_q=oq_d,
        )
    with pytest.raises(ValueError, match="out must be None"):
        ops.kda_fused_decode(
            qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs, ssm, sidx, raw_g=rg[:b], conv_layout="DS",
            out=out_bf16[:b], out_mxfp8=True,
        )
    with pytest.raises(ValueError, match="swizzled"):
        ops.kda_fused_decode(
            qkv[:b], beta[:b], og[:b], cw, a_log, dt, nw, cs, ssm, sidx, raw_g=rg[:b], conv_layout="DS",
            out_mxfp8=True, swizzled="yes",  # type: ignore[arg-type]
        )


def test_mxfp8_ue8m0_rceil_boundary_bit_exact() -> None:
    """Verify SM103 native cvt.rp.satfinite.ue8m0x2 + cvt.rn.bf16x2.ue8m0x2 on exact dynamic-range boundaries."""
    dev = torch.device("cuda")
    # 2 heads x 4 groups = 8 scale groups covering 0.0, subnormals, sf=0 non-zero, 200/300/600, 1e38!
    h, b, q = 2, 1, 1
    d_proj, dim3 = h * 128, 3 * h * 128
    qkv = torch.zeros((b, dim3), dtype=torch.bfloat16, device=dev)
    # q[:, h, 0] = 2048.0 -> silu(2048) = 2048 -> l2norm(q) = [1, 0, ..., 0] (kL2NormEps=1e-6 negligible in FP32)
    qkv[:, 0] = 2048.0
    qkv[:, 128] = 2048.0
    beta = torch.zeros((b, h), dtype=torch.bfloat16, device=dev)
    cw = torch.zeros((dim3, 4), dtype=torch.float32, device=dev)
    cw[:, 3] = 1.0  # pass current token straight through Conv1D
    a_log = torch.zeros((h,), dtype=torch.float32, device=dev)
    dt = torch.zeros((h, 128), dtype=torch.float32, device=dev)
    rg = torch.zeros((b, h, 128), dtype=torch.bfloat16, device=dev)
    cs = torch.zeros((2, dim3, 4), dtype=torch.bfloat16, device=dev)
    ssm = torch.zeros((2, h, 128, 128), dtype=torch.float32, device=dev)
    # Populate 8 distinct 32-element groups in ssm[1, h, :, 0] so o = ssm[1, :, :, 0] directly!
    group_amps = [
        0.0,         # exact zero -> sf = 0, q = 0x00
        1.0e-38,     # FP32 subnormal -> sf = 0, inv_scale = 2^127
        1.0e-36,     # sf = 0 with non-zero quantized output (~170)
        1.0e-20,     # tiny normal -> sf = 53
        200.0,       # < 224 -> sf = 126
        300.0,       # in (224, 448) -> sf = 127
        600.0,       # in (448, 896) -> sf = 128
        3.0e38,      # near FLT_MAX -> sf = 247 (exercises very small inv_scale = 2^-120!)
    ]
    pattern = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32, device=dev)
    pattern[0] = 1.0
    target = torch.zeros((1, d_proj), dtype=torch.float32, device=dev)
    for gi, amp in enumerate(group_amps):
        vals = torch.zeros_like(pattern) if amp == 0.0 else (pattern * amp)
        target[0, gi * 32 : (gi + 1) * 32] = vals
        ssm[1, gi // 4, (gi % 4) * 32 : ((gi % 4) + 1) * 32, 0] = vals

    sidx = torch.tensor([1], dtype=torch.int32, device=dev)
    rec = torch.tensor([-1], dtype=torch.int32, device=dev)
    corr = torch.empty((1, h, q, 128), dtype=torch.float32, device=dev)
    kg = torch.empty((1, h, q, 256), dtype=torch.bfloat16, device=dev)

    got_q, got_sf = ops.kda_recoverssm_verify(
        qkv, beta, cw, a_log, dt, cs.clone(), ssm.clone(), sidx, rec, corr, kg,
        raw_g=rg, lower_bound=0.0, scale=1.0, conv_layout="DS", out_mxfp8=True, swizzled=False,
    )
    ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(target, swizzled=False)
    assert torch.equal(got_sf, ref_sf), f"boundary sf mismatch: got={got_sf.tolist()} vs ref={ref_sf.tolist()}"
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)), "boundary q bits mismatch"

    # Also test exact sf == 254 (amax = +Inf -> inv_scale = 2^-127 = 0x00400000 subnormal!)
    # via FP32 norm_weight so +Inf enters the MXFP8 epilogue directly without inf*0 in recurrence.
    ssm_unit = torch.zeros_like(ssm)
    ssm_unit[1, :, :, 0] = 1.0  # o = [1, 1, ..., 1] -> rstd = 1.0
    og_hi = torch.full((b, h, 128), 100.0, dtype=torch.bfloat16, device=dev)  # sigmoid(100) == 1.0
    nw_inf = torch.zeros((128,), dtype=torch.float32, device=dev)
    nw_inf[0] = float("inf")
    nw_inf[1] = 2.0e38  # 2e38 * 2^-127 = 1.1755 -> E4M3FN = 1.125 (proves inv_scale=2^-127, not 0!)
    nw_inf[32] = float("nan")
    nw_inf[33] = 300.0  # NaN lane ignored by abs_f32_nan0 -> amax = 300 -> sf = 127!
    got_q_inf, got_sf_inf = ops.kda_recoverssm_verify(
        qkv, beta, cw, a_log, dt, cs.clone(), ssm_unit.clone(), sidx, rec, corr, kg,
        raw_g=rg, o_gate=og_hi, norm_weight=nw_inf, lower_bound=0.0, scale=1.0,
        conv_layout="DS", out_mxfp8=True, swizzled=False,
    )
    assert got_sf_inf[0, 0].item() == 254, f"expected sf=254 for +Inf, got {got_sf_inf[0, 0].item()}"
    assert 1.0 <= got_q_inf[0, 1].float().item() <= 1.25, (
        f"sf=254 inv_scale=2^-127 must scale 2e38 -> ~1.125, got {got_q_inf[0, 1].float().item()}"
    )
    assert got_sf_inf[0, 1].item() == 127, f"expected sf=127 for [NaN, 300], got {got_sf_inf[0, 1].item()}"

    # Same +Inf (sf=254) and NaN check on kda_fused_decode!
    dec_q_inf, dec_sf_inf = ops.kda_fused_decode(
        qkv, beta, og_hi, cw, a_log, dt, nw_inf, cs.clone(), ssm_unit.clone(), sidx,
        raw_g=rg, lower_bound=0.0, scale=1.0, conv_layout="DS", out_mxfp8=True, swizzled=False,
    )
    assert dec_sf_inf[0, 0].item() == 254, f"decode expected sf=254 for +Inf, got {dec_sf_inf[0, 0].item()}"
    assert 1.0 <= dec_q_inf[0, 1].float().item() <= 1.25, (
        f"decode sf=254 inv_scale=2^-127 must scale 2e38 -> ~1.125, got {dec_q_inf[0, 1].float().item()}"
    )
    assert dec_sf_inf[0, 1].item() == 127, f"decode expected sf=127 for [NaN, 300], got {dec_sf_inf[0, 1].item()}"


# ---------------------------------------------------------------------------
# 9. Cold-L2 B300 Benchmark Harness (--bench)
# ---------------------------------------------------------------------------


def _bench_cold_l2_graph_us(fn, *, flush_buf: torch.Tensor, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
        flush_buf.zero_()
        g.replay()
    torch.cuda.synchronize()
    times: list[float] = []
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        flush_buf.zero_()
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    lo = len(times) // 5
    hi = len(times) - lo
    return sum(times[lo:hi]) / (hi - lo)


def run_benchmarks() -> None:
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print("Timing: Cold-L2 (256 MiB flush) CUDAGraph trimmed-mean GPU latency (us); 69L Kimi-K3.1-Pro TP8 (H=12, D=128, BF16 state, DS)")
    print()

    flush_buf = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device=dev)
    h, q = 12, 6
    d_proj, dim3 = h * 128, 3 * h * 128

    print("=== kda_recoverssm_verify (Q=6, fuse_fb=True, fuse_onorm=True, swizzled=True) ===")
    print(
        f"{'Mode':>9} {'BS':>5} {'T':>6} | {'BF16 (us)':>10} {'BF16+Quant (us)':>15} "
        f"{'Fused MXFP8 (us)':>16} {'Delta (us)':>11} {'69L Save (ms)':>14}"
    )
    print("-" * 100)
    for mode, use_def in [("Standard", False), ("Deferred", True)]:
        for bs in (32, 128, 256, 384):
            t = bs * q
            qsl = torch.arange(0, t + 1, q, dtype=torch.int32, device=dev)
            qkv = torch.randn((t, dim3), dtype=torch.bfloat16, device=dev) * 0.4
            beta = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
            cw = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
            a_log = torch.randn((h,), dtype=torch.float32, device=dev) - 1.0
            dt = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
            fa = torch.randn((t, 128), dtype=torch.bfloat16, device=dev) * 0.4
            fbw = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)
            og = torch.randn((t, h, 128), dtype=torch.bfloat16, device=dev)
            nw = torch.ones((128,), dtype=torch.bfloat16, device=dev)
            cs = torch.randn((bs + 2, dim3, q + 2), dtype=torch.bfloat16, device=dev) * 0.3
            ssm = torch.randn((bs + 2, h, 128, 128), dtype=torch.bfloat16, device=dev) * 0.05
            sidx = torch.arange(1, bs + 1, dtype=torch.int32, device=dev)
            rec = torch.arange(0, bs, dtype=torch.int32, device=dev)
            corr = torch.randn((bs + 2, h, q, 128), dtype=torch.float32, device=dev) * 0.1
            kg = torch.randn((bs + 2, h, q, 256), dtype=torch.bfloat16, device=dev) * 0.3
            pend = torch.full((bs + 2,), 4, dtype=torch.int32, device=dev) if use_def else None

            out_bf16 = torch.empty((t, h, 128), dtype=torch.bfloat16, device=dev)
            pm, pg = mxfp8_swizzled_scale_shape(t, d_proj)
            out_q = torch.empty((t, d_proj), dtype=torch.float8_e4m3fn, device=dev)
            out_sf = torch.empty((pm, pg), dtype=torch.uint8, device=dev)

            cs_b, ssm_b = cs.clone(), ssm.clone()
            cs_u, ssm_u = cs.clone(), ssm.clone()
            cs_f, ssm_f = cs.clone(), ssm.clone()

            def bf16_only():
                ops.kda_recoverssm_verify(
                    qkv, beta, cw, a_log, dt, cs_b, ssm_b, sidx, rec, corr, kg,
                    query_start_loc=qsl, f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw,
                    pending_accepted=pend, conv_layout="DS", out=out_bf16,
                )

            def unfused():
                ops.kda_recoverssm_verify(
                    qkv, beta, cw, a_log, dt, cs_u, ssm_u, sidx, rec, corr, kg,
                    query_start_loc=qsl, f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw,
                    pending_accepted=pend, conv_layout="DS", out=out_bf16,
                )
                ops.mxfp8_quant(out_bf16.view(t, d_proj), swizzled=True, out_q=out_q, out_scale=out_sf)

            def fused():
                ops.kda_recoverssm_verify(
                    qkv, beta, cw, a_log, dt, cs_f, ssm_f, sidx, rec, corr, kg,
                    query_start_loc=qsl, f_a=fa, f_b_weight=fbw, o_gate=og, norm_weight=nw,
                    pending_accepted=pend, conv_layout="DS",
                    out_mxfp8=True, swizzled=True, out_q=out_q, out_sf=out_sf,
                )

            t_bf16 = _bench_cold_l2_graph_us(bf16_only, flush_buf=flush_buf)
            t_unf = _bench_cold_l2_graph_us(unfused, flush_buf=flush_buf)
            t_fus = _bench_cold_l2_graph_us(fused, flush_buf=flush_buf)
            delta = t_fus - t_unf
            save_69 = (t_unf - t_fus) * 69.0 / 1000.0
            print(
                f"{mode:>9} {bs:5d} {t:6d} | {t_bf16:10.2f} {t_unf:15.2f} {t_fus:16.2f} "
                f"{delta:+11.2f} {save_69:+13.3f}"
            )

    print()
    print("=== kda_fused_decode (Q=1, fuse_fb=True, swizzled=True) ===")
    print(
        f"{'BS':>5} | {'BF16 (us)':>10} {'BF16+Quant (us)':>15} "
        f"{'Fused MXFP8 (us)':>16} {'Delta (us)':>11} {'69L Save (ms)':>14}"
    )
    print("-" * 82)
    for bs in (1, 32, 128, 256, 384):
        qkv = torch.randn((bs, dim3), dtype=torch.bfloat16, device=dev) * 0.4
        beta = torch.randn((bs, h), dtype=torch.bfloat16, device=dev) * 0.5
        cw = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
        a_log = torch.randn((h,), dtype=torch.float32, device=dev) - 1.0
        dt = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
        fa = torch.randn((bs, 128), dtype=torch.bfloat16, device=dev) * 0.4
        fbw = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)
        og = torch.randn((bs, h, 128), dtype=torch.bfloat16, device=dev)
        nw = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        cs = torch.randn((bs + 2, dim3, 4), dtype=torch.bfloat16, device=dev) * 0.3
        ssm = torch.randn((bs + 2, h, 128, 128), dtype=torch.bfloat16, device=dev) * 0.05
        sidx = torch.arange(1, bs + 1, dtype=torch.int32, device=dev)

        out_bf16 = torch.empty((bs, h, 128), dtype=torch.bfloat16, device=dev)
        pm, pg = mxfp8_swizzled_scale_shape(bs, d_proj)
        out_q = torch.empty((bs, d_proj), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = torch.empty((pm, pg), dtype=torch.uint8, device=dev)

        cs_b, ssm_b = cs.clone(), ssm.clone()
        cs_u, ssm_u = cs.clone(), ssm.clone()
        cs_f, ssm_f = cs.clone(), ssm.clone()

        def bf16_d():
            ops.kda_fused_decode(
                qkv, beta, og, cw, a_log, dt, nw, cs_b, ssm_b, sidx,
                f_a=fa, f_b_weight=fbw, conv_layout="DS", out=out_bf16,
            )

        def unfused_d():
            ops.kda_fused_decode(
                qkv, beta, og, cw, a_log, dt, nw, cs_u, ssm_u, sidx,
                f_a=fa, f_b_weight=fbw, conv_layout="DS", out=out_bf16,
            )
            ops.mxfp8_quant(out_bf16.view(bs, d_proj), swizzled=True, out_q=out_q, out_scale=out_sf)

        def fused_d():
            ops.kda_fused_decode(
                qkv, beta, og, cw, a_log, dt, nw, cs_f, ssm_f, sidx,
                f_a=fa, f_b_weight=fbw, conv_layout="DS",
                out_mxfp8=True, swizzled=True, out_q=out_q, out_sf=out_sf,
            )

        t_bf16 = _bench_cold_l2_graph_us(bf16_d, flush_buf=flush_buf)
        t_unf = _bench_cold_l2_graph_us(unfused_d, flush_buf=flush_buf)
        t_fus = _bench_cold_l2_graph_us(fused_d, flush_buf=flush_buf)
        delta = t_fus - t_unf
        save_69 = (t_unf - t_fus) * 69.0 / 1000.0
        print(f"{bs:5d} | {t_bf16:10.2f} {t_unf:15.2f} {t_fus:16.2f} {delta:+11.2f} {save_69:+13.3f}")


def test_fused_decode_mxfp8_inplace_cluster_war_stress() -> None:
    """Stress-test in-place kda_fused_decode(..., out_mxfp8=True) across cluster-8/4/2/Wide/WS (Agent 13 P0 regression)."""
    torch.manual_seed(940)
    dev = torch.device("cuda")
    h = 8
    d_proj = h * 128
    dim3 = 3 * d_proj

    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.25 + 1.0
    f_b_w = torch.randn((d_proj, 128), dtype=torch.bfloat16, device=dev) * (128**-0.5)

    # B=1 (cluster8), B=6 (cluster4), B=16 (cluster2), B=24 (wide), B=64 (WS)
    for b_size in (1, 6, 16, 24, 64):
        for s_dtype, layout, fuse_fb in (
            (torch.float32, "SD", False),
            (torch.bfloat16, "DS", True),
        ):
            num_slots = b_size + 2
            cs_shape = (num_slots, 4, dim3) if layout == "SD" else (num_slots, dim3, 4)
            cs = torch.randn(cs_shape, dtype=torch.bfloat16, device=dev) * 0.3
            ss = torch.randn((num_slots, h, 128, 128), dtype=s_dtype, device=dev) * 0.05
            cs[0].fill_(float("nan"))
            ss[0].fill_(float("nan"))
            cs_ref, ss_ref = cs.clone(), ss.clone()
            sidx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)

            for step in range(5):
                qkv = torch.randn((b_size, dim3), dtype=torch.bfloat16, device=dev) * 0.35
                rb = torch.randn((b_size, h), dtype=torch.bfloat16, device=dev)
                og = torch.randn((b_size, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
                rg = torch.randn((b_size, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
                fa = torch.randn((b_size, 128), dtype=torch.bfloat16, device=dev) * 0.35
                kw = dict(conv_layout=layout, lower_bound=-5.0)
                if fuse_fb:
                    kw["f_a"] = fa
                    kw["f_b_weight"] = f_b_w
                else:
                    kw["raw_g"] = rg

                out_q, out_sf = ops.kda_fused_decode(
                    qkv, rb, og, w_conv, a_log, dt_bias, nw, cs, ss, sidx,
                    out_mxfp8=True, swizzled=True, **kw,
                )
                ref_f32 = _kda_fused_decode_f32_ref(
                    qkv, rb, og, w_conv, a_log, dt_bias, nw, cs_ref, ss_ref, sidx, **kw,
                )
                ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=True)
                dq_got = _dequant_mxfp8(out_q, out_sf, swizzled=True)
                dq_ref = _dequant_mxfp8(ref_q, ref_sf, swizzled=True)
                cos = F.cosine_similarity(dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)).item()
                assert cos > 0.997, f"inplace decode mxfp8 B={b_size} {s_dtype}/{layout}/fb={fuse_fb} step={step} cos={cos}"
                assert torch.equal(cs[1:], cs_ref[1:]), (
                    f"inplace decode mxfp8 conv_state WAR corruption B={b_size} {s_dtype}/{layout}/fb={fuse_fb} step={step}"
                )
                ss_rel = (ss[1:].float() - ss_ref[1:].float()).norm().item() / max(ss_ref[1:].float().norm().item(), 1e-6)
                assert ss_rel < (3.5e-2 if s_dtype == torch.bfloat16 else 2e-2), (
                    f"inplace decode mxfp8 ssm_state mismatch B={b_size} rel={ss_rel}"
                )


def test_verify_mxfp8_non_divisible_and_pdl_chain() -> None:
    """Non-divisible B/Q with out_mxfp8=True and back-to-back CUDA-Graph PDL chain verify->commit->verify."""
    torch.manual_seed(941)
    dev = torch.device("cuda")
    h = 4
    d_proj = h * 128
    dim3 = 3 * d_proj
    w_conv = torch.randn((dim3, 4), dtype=torch.float32, device=dev) * 0.25
    a_log = torch.randn((h,), dtype=torch.float32, device=dev) * 0.4 - 1.0
    dt_bias = torch.randn((h, 128), dtype=torch.float32, device=dev) * 0.2
    nw = torch.randn((128,), dtype=torch.float32, device=dev) * 0.2 + 1.0

    for b_size, q_val in ((1, 1), (3, 3), (7, 5), (13, 7), (31, 3), (63, 5)):
        t_tot = b_size * q_val
        qkv = torch.randn((t_tot, dim3), dtype=torch.bfloat16, device=dev) * 0.35
        rg = torch.randn((t_tot, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
        rb = torch.randn((t_tot, h), dtype=torch.bfloat16, device=dev)
        og = torch.randn((t_tot, h, 128), dtype=torch.bfloat16, device=dev) * 0.35
        cs = torch.randn((b_size + 2, dim3, 3 + q_val), dtype=torch.bfloat16, device=dev) * 0.25
        ss = torch.randn((b_size + 2, h, 128, 128), dtype=torch.bfloat16, device=dev) * 0.05
        cs_ref, ss_ref = cs.clone(), ss.clone()
        sidx = torch.arange(1, b_size + 1, dtype=torch.int32, device=dev)
        ridx = torch.arange(b_size, dtype=torch.int32, device=dev)
        corr = torch.zeros((b_size, h, q_val, 128), dtype=torch.float32, device=dev)
        kg = torch.zeros((b_size, h, q_val, 256), dtype=torch.bfloat16, device=dev)
        out_q, out_sf = ops.kda_recoverssm_verify(
            qkv, rb, w_conv, a_log, dt_bias, cs, ss, sidx, ridx, corr, kg,
            raw_g=rg, o_gate=og, norm_weight=nw, conv_layout="DS", out_mxfp8=True, swizzled=True,
        )
        ref_f32 = _kda_recoverssm_verify_f32_ref(
            qkv, rb, w_conv, a_log, dt_bias, cs_ref, ss_ref, sidx, ridx,
            torch.zeros_like(corr), torch.zeros_like(kg),
            raw_g=rg, o_gate=og, norm_weight=nw, conv_layout="DS",
        )
        ref_q, ref_sf = _mxfp8_quant_f32_2d_ref(ref_f32, swizzled=True)
        dq_got = _dequant_mxfp8(out_q, out_sf, swizzled=True)
        dq_ref = _dequant_mxfp8(ref_q, ref_sf, swizzled=True)
        cos = F.cosine_similarity(dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)).item()
        assert cos > 0.997, f"verify mxfp8 B={b_size} Q={q_val} cos={cos}"

    # CUDA-Graph PDL chain verify(out_mxfp8=True) -> commit -> verify(out_mxfp8=True)
    bc, qc = 16, 4
    tc = bc * qc
    qkv1 = torch.randn((tc, dim3), dtype=torch.bfloat16, device=dev) * 0.35
    qkv2 = torch.randn((tc, dim3), dtype=torch.bfloat16, device=dev) * 0.35
    rg = torch.randn((tc, d_proj), dtype=torch.bfloat16, device=dev) * 0.35
    rb = torch.randn((tc, h), dtype=torch.bfloat16, device=dev)
    si = torch.arange(1, bc + 1, dtype=torch.int32, device=dev)
    ri = torch.arange(bc, dtype=torch.int32, device=dev)
    cl = torch.full((bc,), qc, dtype=torch.int32, device=dev)
    cs0 = torch.randn((bc + 4, dim3, 3 + qc), dtype=torch.bfloat16, device=dev) * 0.25
    ss0 = torch.randn((bc + 4, h, 128, 128), dtype=torch.bfloat16, device=dev) * 0.05

    cs_s, ss_s = cs0.clone(), ss0.clone()
    corr_s = torch.zeros((bc, h, qc, 128), dtype=torch.float32, device=dev)
    kg_s = torch.zeros((bc, h, qc, 256), dtype=torch.bfloat16, device=dev)
    tbl_s = ops.pack_kda_recoverssm_commit_table([cs_s], [ss_s], [corr_s], [kg_s], [a_log], [dt_bias], conv_layout="DS")
    ops.kda_recoverssm_verify(qkv1, rb, w_conv, a_log, dt_bias, cs_s, ss_s, si, ri, corr_s, kg_s, raw_g=rg, conv_layout="DS", out_mxfp8=True, swizzled=True)
    torch.cuda.synchronize()
    ops.kda_recoverssm_commit(si, si, ri, cl, table=tbl_s)
    torch.cuda.synchronize()
    oq_s, sf_s = ops.kda_recoverssm_verify(qkv2, rb, w_conv, a_log, dt_bias, cs_s, ss_s, si, ri, corr_s, kg_s, raw_g=rg, conv_layout="DS", out_mxfp8=True, swizzled=True)
    torch.cuda.synchronize()

    cs_w, ss_w = cs0.clone(), ss0.clone()
    corr_w, kg_w = torch.zeros_like(corr_s), torch.zeros_like(kg_s)
    oq1_w, sf1_w = torch.empty_like(oq_s), torch.empty_like(sf_s)
    oq2_w, sf2_w = torch.empty_like(oq_s), torch.empty_like(sf_s)
    tbl_w = ops.pack_kda_recoverssm_commit_table([cs_w], [ss_w], [corr_w], [kg_w], [a_log], [dt_bias], conv_layout="DS")
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        ops.kda_recoverssm_verify(qkv1, rb, w_conv, a_log, dt_bias, cs_w, ss_w, si, ri, corr_w, kg_w, raw_g=rg, conv_layout="DS", out_mxfp8=True, swizzled=True, out_q=oq1_w, out_sf=sf1_w)
        ops.kda_recoverssm_commit(si, si, ri, cl, table=tbl_w)
        ops.kda_recoverssm_verify(qkv2, rb, w_conv, a_log, dt_bias, cs_w, ss_w, si, ri, corr_w, kg_w, raw_g=rg, conv_layout="DS", out_mxfp8=True, swizzled=True, out_q=oq2_w, out_sf=sf2_w)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        ops.kda_recoverssm_verify(qkv1, rb, w_conv, a_log, dt_bias, cs_w, ss_w, si, ri, corr_w, kg_w, raw_g=rg, conv_layout="DS", out_mxfp8=True, swizzled=True, out_q=oq1_w, out_sf=sf1_w)
        ops.kda_recoverssm_commit(si, si, ri, cl, table=tbl_w)
        ops.kda_recoverssm_verify(qkv2, rb, w_conv, a_log, dt_bias, cs_w, ss_w, si, ri, corr_w, kg_w, raw_g=rg, conv_layout="DS", out_mxfp8=True, swizzled=True, out_q=oq2_w, out_sf=sf2_w)
    for _ in range(10):
        cs_w.copy_(cs0)
        ss_w.copy_(ss0)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(oq2_w.view(torch.uint8), oq_s.view(torch.uint8))
        assert torch.equal(sf2_w, sf_s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run cold-L2 B300 benchmarks")
    args = parser.parse_args()
    if args.bench:
        run_benchmarks()
    else:
        sys.exit(pytest.main(["-v", __file__]))
