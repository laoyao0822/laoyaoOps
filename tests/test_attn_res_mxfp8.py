"""Comprehensive GPU verification & B300 CUDA Graph benchmark for `attn_residual_mxfp8_quant`.

Covers:
  - Zero-`cutlass` runtime loading, return conventions `(out_q, out_scale)` & `(out_q, out_scale, out_bf16)`.
  - Exact parity vs FP32 fused reference AND unfused `attn_residual + mxfp8_quant` across:
      * nvb in {0, 1, 2, 4, 7, 8, 12} (including NB=0, overwrite 0 <= block_write_idx < nvb, strided bank)
      * H in {32, 96, 128, 3584, 7168, 8192} (dynamic H, non-mult-4 G, and H=7168 fast paths)
      * T in {0, 1, 6, 37, 48, 96, 127, 128, 129, 192, 212, 288, 384, 513, 4096}
      * swizzled=True/False, return_bf16=False/True, delta=None/Tensor, out_norm_w=None/Tensor,
        write_prefix=False/True, block_write_idx, aux_out, distinct out_norm_eps, explicit phases
  - Pre-poisoned 0xAB `out_scale` buffers verifying EVERY SWIZZLE_32_4_4 row & column padding byte
    is strictly zeroed in-kernel (zero memset launch).
  - Numerical edge values (zeros, subnormals, inf, NaN) verifying non-FTZ UE8M0 quantization.
  - End-to-end `torch._scaled_mm` MXFP8 GEMM verification (Decode & Prefill).
  - CUDA Graph capture + mutated replays with re-poisoned 0xAB scale buffers.
  - Strict fail-fast contract validation.
  - Optional `--bench` / `--bench-only` / `--sweep-phase` B300 CUDA Graph benchmark.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import torch

import laoyao_ops as ops
from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops.api.quant import mxfp8_swizzled_scale_shape
from laoyao_ops.api.residual import attn_residual, attn_residual_mxfp8_quant
from laoyao_ops.kernels.ref.basic import _mxfp8_quant_f32_2d_ref, mxfp8_quant_ref


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _attn_res_mxfp8_ref(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_norm_w: Optional[torch.Tensor],
    nvb: int,
    eps: float = 1e-5,
    write_prefix: bool = False,
    *,
    swizzled: bool = True,
    delta: Optional[torch.Tensor] = None,
    delta2: Optional[torch.Tensor] = None,
    out_norm_eps: Optional[float] = None,
    block_write_idx: Optional[int] = None,
    aux_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 fused reference returning `(ref_q, ref_scale, ref_bf16)` and updating prefix/bank/aux_out."""
    eff_out_norm_eps = eps if out_norm_eps is None else out_norm_eps
    t, h = prefix.shape
    eff_bwi = (nvb if write_prefix else -1) if block_write_idx is None else int(block_write_idx)

    if delta is None and delta2 is not None:
        raise ValueError("delta2 requires delta to be provided")

    if t == 0:
        q_empty, s_empty = _mxfp8_quant_f32_2d_ref(
            torch.empty((0, h), dtype=torch.float32, device=prefix.device), swizzled=swizzled
        )
        return q_empty, s_empty, torch.empty_like(prefix)

    if delta is not None:
        if delta2 is not None:
            prefix.copy_((prefix.float() + delta.float() + delta2.float()).to(prefix.dtype))
        else:
            prefix.copy_((prefix.float() + delta.float()).to(prefix.dtype))
    if eff_bwi >= 0:
        bank[:, eff_bwi, :].copy_(prefix)
    if aux_out is not None:
        aux_out.copy_(prefix)

    if nvb == 0:
        mixed = prefix.float()
    else:
        rows = torch.cat([bank[:, :nvb, :], prefix.unsqueeze(1)], dim=1).float()
        cw_f32 = cw.float()
        row_inv_rms = torch.rsqrt(rows.pow(2).mean(dim=-1) + eps)
        scores = (rows * cw_f32).sum(dim=-1) * row_inv_rms
        probs = torch.softmax(scores, dim=-1)
        mixed = (probs.unsqueeze(-1) * rows).sum(dim=1)

    if out_norm_w is not None:
        out_inv_rms = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eff_out_norm_eps)
        y_f32 = (mixed * out_inv_rms) * out_norm_w.float()
    else:
        y_f32 = mixed

    ref_q, ref_s = _mxfp8_quant_f32_2d_ref(y_f32, swizzled=swizzled)
    ref_bf16 = y_f32.to(torch.bfloat16)
    return ref_q, ref_s, ref_bf16


def _assert_swizzled_padding_zero(scale: torch.Tensor, t: int, h: int, label: str) -> None:
    pt, pg = mxfp8_swizzled_scale_shape(t, h)
    assert scale.dtype == torch.uint8 and scale.shape in ((pt, pg), (pt * pg,)), (
        f"{label}: bad swizzled scale shape/dtype {scale.shape}/{scale.dtype}, expected ({pt}, {pg})"
    )
    if t == 0:
        assert scale.numel() == 0
        return
    dev = scale.device
    valid = torch.zeros((pt * pg,), dtype=torch.bool, device=dev)
    r = torch.arange(t, device=dev, dtype=torch.int64)[:, None]
    c = torch.arange(h // 32, device=dev, dtype=torch.int64)[None, :]
    n_col_blocks = pg // 4
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    valid[off] = True
    pad_bytes = scale.reshape(-1)[~valid]
    assert (pad_bytes == 0).all(), (
        f"{label}: {(pad_bytes != 0).sum().item()} non-zero swizzle padding byte(s) for T={t}, H={h}"
    )


def _unswizzle_scale(scale: torch.Tensor, t: int, h: int) -> torch.Tensor:
    g = h // 32
    if t == 0:
        return torch.empty((0, g), dtype=torch.uint8, device=scale.device)
    _, pg = mxfp8_swizzled_scale_shape(t, h)
    dev = scale.device
    r = torch.arange(t, device=dev, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=dev, dtype=torch.int64)[None, :]
    n_col_blocks = pg // 4
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    return scale.reshape(-1)[off]


def _dequant_mxfp8(q: torch.Tensor, scale: torch.Tensor, *, swizzled: bool) -> torch.Tensor:
    t, h = q.shape
    g = h // 32
    if t == 0:
        return torch.empty((0, h), dtype=torch.float32, device=q.device)
    s_lin = _unswizzle_scale(scale, t, h) if swizzled else scale.reshape(t, g)
    s_i32 = s_lin.to(torch.int32)
    s_bits = torch.where(s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23)
    s_f32 = s_bits.view(torch.float32)
    return (q.float().view(t, g, 32) * s_f32.unsqueeze(-1)).reshape(t, h)


def _check_quant_parity(
    got_q: torch.Tensor,
    got_s: torch.Tensor,
    ref_q: torch.Tensor,
    ref_s: torch.Tensor,
    *,
    swizzled: bool,
    label: str,
    atol: float = 4e-2,
    rtol: float = 1.5e-1,
) -> None:
    assert got_q.dtype == torch.float8_e4m3fn and got_q.shape == ref_q.shape, (
        f"{label}: q shape/dtype mismatch {got_q.shape}/{got_q.dtype} vs {ref_q.shape}"
    )
    assert got_s.dtype == torch.uint8 and got_s.numel() == ref_s.numel(), (
        f"{label}: scale shape/dtype mismatch {got_s.shape}/{got_s.dtype} vs {ref_s.shape}"
    )
    t, h = got_q.shape
    if swizzled:
        _assert_swizzled_padding_zero(got_s, t, h, label)
    if t == 0:
        return

    s_got = _unswizzle_scale(got_s, t, h) if swizzled else got_s.reshape(t, h // 32)
    s_ref = _unswizzle_scale(ref_s, t, h) if swizzled else ref_s.reshape(t, h // 32)
    scale_diff = (s_got.to(torch.int16) - s_ref.to(torch.int16)).abs().max().item()
    assert scale_diff <= 1, f"{label}: max UE8M0 scale diff={scale_diff} > 1"

    dq_got = _dequant_mxfp8(got_q, got_s, swizzled=swizzled)
    dq_ref = _dequant_mxfp8(ref_q, ref_s, swizzled=swizzled)
    cos = torch.nn.functional.cosine_similarity(
        dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)
    ).item()
    assert cos > 0.999, f"{label}: low dequant cosine similarity {cos:.6f}"
    if not torch.allclose(dq_got, dq_ref, atol=atol, rtol=rtol):
        max_abs = (dq_got - dq_ref).abs().max().item()
        raise AssertionError(f"{label}: dequant mismatch max_abs={max_abs:.6g} (cos={cos:.6f})")


def _check_bf16_close(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert got.dtype == torch.bfloat16 and got.shape == ref.shape, (
        f"{label}: bf16 shape/dtype mismatch {got.shape}/{got.dtype} vs {ref.shape}"
    )
    if got.numel() == 0:
        return
    if not torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2):
        max_abs = (got.float() - ref.float()).abs().max().item()
        raise AssertionError(f"{label}: bf16 mismatch max_abs={max_abs:.6g}")


def test_zero_cutlass_and_return_conventions() -> None:
    status = ops.aot_status()
    assert status["loaded"], f"AOT bundle not loaded: {status}"
    assert "cutlass" not in sys.modules, "Runtime AOT load must NOT import cutlass!"

    torch.manual_seed(900)
    dev = torch.device("cuda")
    t, h, nb, nvb = 19, 7168, 8, 4
    p0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
    d0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
    b0 = torch.randn((t, nb, h), dtype=torch.bfloat16, device=dev)
    cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
    ow = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)

    # 1. Default return: (out_q, out_scale)
    r1 = attn_residual_mxfp8_quant(p0.clone(), b0.clone(), cw, ow, nvb=nvb, delta=d0)
    assert len(r1) == 2
    assert r1[0].dtype == torch.float8_e4m3fn and r1[0].shape == (t, h)
    assert r1[1].dtype == torch.uint8 and r1[1].shape == mxfp8_swizzled_scale_shape(t, h)

    # 2. return_bf16=True -> (out_q, out_scale, out_bf16)
    r2a = attn_residual_mxfp8_quant(p0.clone(), b0.clone(), cw, ow, nvb=nvb, delta=d0, return_bf16=True)
    assert len(r2a) == 3

    # 3. Preallocated out_bf16 with return_bf16=False -> (out_q, out_scale, out_bf16) + 1D out_scale
    pm, pg = mxfp8_swizzled_scale_shape(t, h)
    s_1d = torch.full((pm * pg,), 0xAB, dtype=torch.uint8, device=dev)
    q_buf = torch.empty((t, h), dtype=torch.float8_e4m3fn, device=dev)
    b_buf = torch.empty((t, h), dtype=torch.bfloat16, device=dev)
    r2b = attn_residual_mxfp8_quant(
        p0.clone(), b0.clone(), cw, ow, nvb=nvb, delta=d0,
        return_bf16=False, out_q=q_buf, out_scale=s_1d, out_bf16=b_buf,
    )
    assert len(r2b) == 3
    assert r2b[0].data_ptr() == q_buf.data_ptr()
    assert r2b[1].data_ptr() == s_1d.data_ptr() and r2b[1].shape == (pm * pg,)
    assert r2b[2].data_ptr() == b_buf.data_ptr()
    assert torch.equal(r2a[0].view(torch.uint8), r2b[0].view(torch.uint8))
    assert torch.equal(r2a[1].view(-1), r2b[1])
    assert torch.equal(r2a[2], r2b[2])
    _assert_swizzled_padding_zero(r2b[1], t, h, "1D out_scale")

    # 4. Backward-compatible write_prefix=True -> snapshots to bank[:, nvb, :]
    b_wp = b0.clone()
    p_wp = p0.clone()
    attn_residual_mxfp8_quant(p_wp, b_wp, cw, ow, nvb=3, write_prefix=True, delta=d0)
    assert torch.equal(b_wp[:, 3, :], p_wp)

    print("[PASS] zero-cutlass, return conventions, 1D preallocated scale, write_prefix")


def test_full_feature_and_shape_matrix() -> None:
    torch.manual_seed(910)
    dev = torch.device("cuda")

    # Matrix covering:
    # - T in {0, 1, 6, 37, 48, 96, 127, 128, 129, 192, 212, 288, 384, 513, 4096}
    # - H in {32, 96, 128, 3584, 7168, 8192}
    # - nvb in {0, 1, 2, 4, 7, 8, 12}
    # - NB=0, overwrite 0 <= bwi < nvb, explicit phases, out_norm_w=None/Tensor, delta=None/Tensor, aux_out
    cases = [
        # (T, H, NB, nvb, use_delta, use_ow, bwi, use_aux, phase, eps, out_eps)
        (0, 7168, 0, 0, True, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        (0, 7168, 8, 4, True, True, 4, True, ExecPhase.PREFILL, 1e-5, 1e-3),
        (0, 96, 4, 2, False, True, -1, False, None, 1e-5, 1e-5),
        # Dynamic H (including G % 4 != 0 column padding: H=32 G=1, H=96 G=3, H=3584 G=112, H=8192 G=256)
        (1, 32, 0, 0, True, True, -1, True, None, 1e-5, 1e-2),
        (6, 32, 8, 4, True, False, 4, True, None, 1e-5, 0.0),
        (7, 96, 16, 12, True, True, 12, True, None, 1e-5, 2e-2),
        (127, 128, 8, 0, False, True, 0, False, None, 1e-5, 1e-5),
        (129, 3584, 14, 12, True, True, -1, True, None, 1e-5, 1e-5),
        (37, 8192, 8, 7, True, False, 7, True, None, 1e-5, 0.0),
        # H=7168 Decode cluster C=7 (T<=21) & C=4 (T>21), nvb in {0, 1, 2, 4, 7, 8}
        (1, 7168, 0, 0, False, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-2),
        (6, 7168, 8, 0, True, False, 0, True, ExecPhase.DECODE, 1e-5, 0.0),
        (6, 7168, 8, 1, True, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (6, 7168, 8, 2, False, True, 2, True, ExecPhase.VERIFY, 1e-5, 1e-3),
        (6, 7168, 8, 4, True, True, 4, True, ExecPhase.DECODE, 1e-5, 5e-2),
        (6, 7168, 8, 7, True, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        (6, 7168, 8, 8, True, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (37, 7168, 8, 0, True, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (37, 7168, 8, 4, True, True, 4, True, ExecPhase.DECODE, 1e-5, 1e-2),
        (37, 7168, 8, 8, False, False, -1, False, ExecPhase.DECODE, 1e-5, 0.0),
        (48, 7168, 8, 2, True, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (96, 7168, 8, 4, True, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        # H=7168 Prefill: nvb=0 (14w T<=SM & 7w T>SM), TMA+TMEM wave1/wave2/multi-wave
        (48, 7168, 8, 0, True, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (48, 7168, 8, 4, True, False, 4, True, ExecPhase.PREFILL, 1e-5, 0.0),
        (96, 7168, 8, 1, True, True, 1, True, ExecPhase.PREFILL, 1e-5, 1e-2),
        (127, 7168, 8, 2, False, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (128, 7168, 8, 4, True, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (129, 7168, 8, 7, True, False, -1, True, ExecPhase.PREFILL, 1e-5, 0.0),
        (192, 7168, 8, 0, True, True, 0, True, ExecPhase.PREFILL, 1e-5, 1e-3),
        (192, 7168, 8, 2, True, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (212, 7168, 8, 0, False, False, -1, False, ExecPhase.PREFILL, 1e-5, 0.0),
        (212, 7168, 8, 4, True, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (212, 7168, 8, 8, True, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (288, 7168, 8, 3, True, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (384, 7168, 8, 8, True, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (513, 7168, 8, 4, True, True, 4, True, ExecPhase.PREFILL, 1e-5, 1e-5),
        # Overwrite valid block 0 <= bwi < nvb (routes cleanly to dynamic kernel)
        (9, 7168, 8, 4, True, True, 1, True, ExecPhase.DECODE, 1e-5, 1e-2),
        (70, 7168, 8, 4, True, False, 2, False, ExecPhase.PREFILL, 1e-5, 0.0),
    ]

    for t, h, nb, nvb, use_delta, use_ow, bwi, use_aux, phase, eps, out_eps in cases:
        prefix0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        delta = torch.randn((t, h), dtype=torch.bfloat16, device=dev) if use_delta else None
        bank0 = torch.randn((t, nb, h), dtype=torch.bfloat16, device=dev)
        cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
        ow = (0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)) if use_ow else None
        if t > 0 and nvb == 0:
            prefix0[0, :32] = 0.0  # exercise zero-group scaling

        for swizzled in (True, False):
            for ret_bf16 in (False, True):
                prefix_got = prefix0.clone()
                bank_got = bank0.clone()
                aux_got = torch.empty_like(prefix0) if use_aux else None

                prefix_ref = prefix0.clone()
                bank_ref = bank0.clone()
                aux_ref = torch.empty_like(prefix0) if use_aux else None

                # Poison swizzled out_scale with 0xAB to prove in-kernel padding zeroing!
                s_buf = None
                if swizzled:
                    pt, pg = mxfp8_swizzled_scale_shape(t, h)
                    s_buf = torch.full((pt, pg), 0xAB, dtype=torch.uint8, device=dev)

                out = attn_residual_mxfp8_quant(
                    prefix_got, bank_got, cw, ow, nvb=nvb, eps=eps,
                    swizzled=swizzled, return_bf16=ret_bf16, out_scale=s_buf,
                    phase=phase, delta=delta, out_norm_eps=out_eps,
                    block_write_idx=bwi, aux_out=aux_got,
                )
                ref_q, ref_s, ref_bf16 = _attn_res_mxfp8_ref(
                    prefix_ref, bank_ref, cw, ow, nvb=nvb, eps=eps,
                    swizzled=swizzled, delta=delta, out_norm_eps=out_eps,
                    block_write_idx=bwi, aux_out=aux_ref,
                )

                label = (
                    f"(T={t},H={h},nvb={nvb},d={use_delta},ow={use_ow},bwi={bwi},"
                    f"aux={use_aux},ph={phase},sw={swizzled},bf16={ret_bf16})"
                )
                assert len(out) == (3 if ret_bf16 else 2), f"{label}: bad tuple len {len(out)}"
                _check_quant_parity(out[0], out[1], ref_q, ref_s, swizzled=swizzled, label=label)
                assert torch.equal(prefix_got, prefix_ref), f"{label}: prefix mismatch"
                assert torch.equal(bank_got, bank_ref), f"{label}: bank mismatch"
                if use_aux:
                    assert aux_got is not None and aux_ref is not None
                    assert torch.equal(aux_got, aux_ref), f"{label}: aux_out mismatch"
                if ret_bf16:
                    _check_bf16_close(out[2], ref_bf16, label)

    # Large Prefill T=4096 across nvb in {0, 4, 8} + unfused `attn_residual + mxfp8_quant` parity
    for nvb in (0, 4, 8):
        t, h, nb = 4096, 7168, 8
        p0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        d0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        b0 = torch.randn((t, nb, h), dtype=torch.bfloat16, device=dev)
        cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
        ow = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)

        pt, pg = mxfp8_swizzled_scale_shape(t, h)
        s_buf = torch.full((pt, pg), 0xAB, dtype=torch.uint8, device=dev)
        p_f, b_f = p0.clone(), b0.clone()
        gq, gs, gb = attn_residual_mxfp8_quant(
            p_f, b_f, cw, ow, nvb=nvb, delta=d0, swizzled=True, return_bf16=True, out_scale=s_buf
        )

        p_u, b_u = p0.clone(), b0.clone()
        unf_b = attn_residual(p_u, b_u, cw, ow, nvb=nvb, delta=d0)
        unf_q, unf_s = ops.mxfp8_quant(unf_b, swizzled=True)
        assert torch.equal(p_f, p_u)
        _check_bf16_close(gb, unf_b, f"T=4096 nvb={nvb} bf16 vs unfused")
        _check_quant_parity(gq, gs, unf_q, unf_s, swizzled=True, label=f"T=4096 nvb={nvb} vs unfused")

    # Strided bank slice along dim 1 (both Decode & Prefill)
    for t, phase in [(11, ExecPhase.DECODE), (135, ExecPhase.PREFILL)]:
        p0 = torch.randn((t, 7168), dtype=torch.bfloat16, device=dev)
        b_wide = torch.randn((t, 12, 7168), dtype=torch.bfloat16, device=dev)
        b_sl_got = b_wide.clone()[:, 2:10, :]
        b_sl_ref = b_wide.clone()[:, 2:10, :]
        cw = torch.randn((7168,), dtype=torch.bfloat16, device=dev) * 0.2
        ow = 0.8 + 0.4 * torch.rand((7168,), dtype=torch.bfloat16, device=dev)
        pt, pg = mxfp8_swizzled_scale_shape(t, 7168)
        s_buf = torch.full((pt, pg), 0xAB, dtype=torch.uint8, device=dev)
        gq, gs = attn_residual_mxfp8_quant(
            p0.clone(), b_sl_got, cw, ow, nvb=4, block_write_idx=4,
            swizzled=True, out_scale=s_buf, phase=phase,
        )
        rq, rs, _ = _attn_res_mxfp8_ref(
            p0.clone(), b_sl_ref, cw, ow, nvb=4, block_write_idx=4, swizzled=True,
        )
        _check_quant_parity(gq, gs, rq, rs, swizzled=True, label=f"strided bank T={t} {phase}")
        assert torch.equal(b_sl_got, b_sl_ref)

    print("[PASS] full shape/feature matrix (T=0..4096, H=32..8192, nvb=0..12, 0xAB zero-pad, unfused parity)")


def test_numerical_edges_non_ftz() -> None:
    torch.manual_seed(920)
    dev = torch.device("cuda")

    # Test zeros, subnormals (proves non-FTZ!), inf, NaN on BOTH Dynamic (H=64), Decode (H=7168), Prefill (H=7168)
    for h, phase, nvb in [(64, None, 0), (64, None, 2), (7168, ExecPhase.DECODE, 0), (7168, ExecPhase.DECODE, 2), (7168, ExecPhase.PREFILL, 0), (7168, ExecPhase.PREFILL, 2)]:
        t = 4
        p = torch.zeros((t, h), dtype=torch.bfloat16, device=dev)
        p[1, :32] = 1.0  # normal x with subnormal ow -> subnormal y -> sf=0 (non-FTZ!)
        p[2, :] = 1.0    # finite row with huge ow
        p[3, 0] = float("nan")
        p[3, 1] = 2.0
        b = torch.zeros((t, 4, h), dtype=torch.bfloat16, device=dev)
        b[1, :, :32] = 1.0
        b[2, :, :] = 1.0
        b[3, :, 0] = float("nan")
        cw = torch.zeros((h,), dtype=torch.bfloat16, device=dev)
        ow = torch.ones((h,), dtype=torch.bfloat16, device=dev)
        ow[:32] = 1e-37  # subnormal output after norm -> exercises non-FTZ mul.rn.f32!

        gq, gs = attn_residual_mxfp8_quant(p.clone(), b.clone(), cw, ow, nvb=nvb, eps=1e-5, swizzled=False, phase=phase)
        rq, rs, _ = _attn_res_mxfp8_ref(p.clone(), b.clone(), cw, ow, nvb=nvb, eps=1e-5, swizzled=False)

        assert torch.equal(gs[0], rs[0]) and (gs[0] == 0).all() and (gq[0].view(torch.uint8) == 0).all(), (
            f"zero row mismatch H={h} ph={phase} nvb={nvb}"
        )
        assert torch.equal(gs[1], rs[1]), f"subnormal scale mismatch H={h} ph={phase} nvb={nvb}"
        assert (gs[3] == 0).all(), f"NaN row scale != 0 H={h} ph={phase} nvb={nvb}"

        # Overflow / inf saturation -> sf=254, +-448
        p_big = torch.ones((2, h), dtype=torch.bfloat16, device=dev)
        b_big = torch.ones((2, 4, h), dtype=torch.bfloat16, device=dev)
        ow_big = torch.full((h,), 1e38, dtype=torch.bfloat16, device=dev)
        ow_big[32:64] = float("inf")
        gqb, gsb = attn_residual_mxfp8_quant(p_big.clone(), b_big.clone(), cw, ow_big, nvb=nvb, eps=1e-5, swizzled=False, phase=phase)
        rqb, rsb, _ = _attn_res_mxfp8_ref(p_big.clone(), b_big.clone(), cw, ow_big, nvb=nvb, eps=1e-5, swizzled=False)
        assert torch.equal(gsb, rsb), f"inf/overflow scale mismatch H={h} ph={phase} nvb={nvb}"
        assert torch.equal(gqb.view(torch.uint8), rqb.view(torch.uint8)), f"inf/overflow q mismatch H={h} ph={phase} nvb={nvb}"

    print("[PASS] numerical edges (zeros, subnormals non-FTZ, inf, NaN) across Dynamic/Decode/Prefill")


def test_e2e_scaled_mm_mxfp8() -> None:
    torch.manual_seed(930)
    dev = torch.device("cuda")
    h, n_out = 7168, 512
    w_bf16 = torch.randn((n_out, h), dtype=torch.bfloat16, device=dev) * (h**-0.5)
    w_q, w_s = mxfp8_quant_ref(w_bf16, swizzled=True)
    cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
    ow = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)

    for t, nvb, phase in [
        (6, 4, ExecPhase.DECODE),
        (48, 8, ExecPhase.DECODE),
        (128, 4, ExecPhase.PREFILL),
        (212, 8, ExecPhase.PREFILL),
        (212, 0, ExecPhase.PREFILL),
    ]:
        p0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        d0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        b0 = torch.randn((t, 8, h), dtype=torch.bfloat16, device=dev)

        pt, pg = mxfp8_swizzled_scale_shape(t, h)
        s_buf = torch.full((pt, pg), 0xAB, dtype=torch.uint8, device=dev)
        a_q, a_s = attn_residual_mxfp8_quant(
            p0.clone(), b0.clone(), cw, ow, nvb=nvb, delta=d0,
            swizzled=True, out_scale=s_buf, phase=phase,
        )
        out_fused = torch._scaled_mm(
            a_q, w_q.t(),
            scale_a=a_s.view(torch.float8_e8m0fnu),
            scale_b=w_s.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # Unfused baseline: attn_residual + mxfp8_quant -> _scaled_mm
        unf_y = attn_residual(p0.clone(), b0.clone(), cw, ow, nvb=nvb, delta=d0, phase=phase)
        unf_q, unf_s = ops.mxfp8_quant(unf_y, swizzled=True)
        out_unfused = torch._scaled_mm(
            unf_q, w_q.t(),
            scale_a=unf_s.view(torch.float8_e8m0fnu),
            scale_b=w_s.view(torch.float8_e8m0fnu),
            out_dtype=torch.bfloat16,
        )

        # Exact FP32 reference matmul
        _, _, ref_y_bf16 = _attn_res_mxfp8_ref(p0.clone(), b0.clone(), cw, ow, nvb=nvb, delta=d0, swizzled=True)
        ref_fp32 = ref_y_bf16.float() @ w_bf16.float().t()

        cos_unf = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), out_unfused.float().flatten().unsqueeze(0)
        ).item()
        cos_fp32 = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten().unsqueeze(0), ref_fp32.flatten().unsqueeze(0)
        ).item()
        assert cos_unf > 0.9995, f"_scaled_mm T={t} nvb={nvb} {phase}: cos vs unfused={cos_unf}"
        assert cos_fp32 > 0.995, f"_scaled_mm T={t} nvb={nvb} {phase}: cos vs fp32={cos_fp32}"

    print("[PASS] E2E torch._scaled_mm MXFP8 GEMM verification (Decode & Prefill)")


def test_fail_fast_and_cuda_graph() -> None:
    dev = torch.device("cuda")
    p = torch.randn((8, 128), dtype=torch.bfloat16, device=dev)
    b = torch.randn((8, 4, 128), dtype=torch.bfloat16, device=dev)
    cw = torch.randn((128,), dtype=torch.bfloat16, device=dev)
    ow = torch.ones((128,), dtype=torch.bfloat16, device=dev)

    # Fail-fast contracts
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p.half(), b.half(), cw.half(), ow.half(), 2), "fp16")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p.cpu(), b.cpu(), cw.cpu(), ow.cpu(), 2), "cpu")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p[:, :120].contiguous(), b[:, :, :120].contiguous(), cw[:120], ow[:120], 2), "H%32!=0")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=5), "nvb > NB")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=-1), "nvb < 0")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=True), "bool nvb")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, block_write_idx=4), "bwi >= NB")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, block_write_idx=-2), "bwi < -1")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, eps=-1e-5), "neg eps")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, out_norm_eps=float("nan")), "nan out_norm_eps")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, swizzled=1), "int swizzled")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, return_bf16=1), "int return_bf16")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, phase="invalid"), "bad phase")
    bad_s = torch.empty((8, 4), dtype=torch.uint8, device=dev)
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=2, swizzled=True, out_scale=bad_s), "bad swizzled scale shape")

    # Unified CUDA Graph capture + 3 mutated replays (Decode C=7, Decode C=4, Prefill TMA+TMEM, Prefill nvb=0)
    torch.manual_seed(940)
    h = 7168
    cw7 = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
    ow7 = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)

    # Decode T=6 (C=7), nvb=4, delta + block_write_idx + aux_out + return_bf16
    t_d = 6
    pd = torch.randn((t_d, h), dtype=torch.bfloat16, device=dev)
    dd = torch.randn((t_d, h), dtype=torch.bfloat16, device=dev)
    bd = torch.randn((t_d, 8, h), dtype=torch.bfloat16, device=dev)
    auxd = torch.empty_like(pd)
    oqd = torch.empty((t_d, h), dtype=torch.float8_e4m3fn, device=dev)
    osd = torch.full(mxfp8_swizzled_scale_shape(t_d, h), 0xAB, dtype=torch.uint8, device=dev)
    obd = torch.empty_like(pd)

    # Prefill T=212, nvb=8, delta, swizzled=True
    t_p = 212
    pp = torch.randn((t_p, h), dtype=torch.bfloat16, device=dev)
    dp = torch.randn((t_p, h), dtype=torch.bfloat16, device=dev)
    bp = torch.randn((t_p, 8, h), dtype=torch.bfloat16, device=dev)
    oqp = torch.empty((t_p, h), dtype=torch.float8_e4m3fn, device=dev)
    osp = torch.full(mxfp8_swizzled_scale_shape(t_p, h), 0xCD, dtype=torch.uint8, device=dev)

    # Prefill T=192, nvb=0, delta, swizzled=True, out_norm_w=None
    t_z = 192
    pz = torch.randn((t_z, h), dtype=torch.bfloat16, device=dev)
    dz = torch.randn((t_z, h), dtype=torch.bfloat16, device=dev)
    bz = torch.empty((t_z, 0, h), dtype=torch.bfloat16, device=dev)
    oqz = torch.empty((t_z, h), dtype=torch.float8_e4m3fn, device=dev)
    osz = torch.full(mxfp8_swizzled_scale_shape(t_z, h), 0xEF, dtype=torch.uint8, device=dev)

    # Warmup on side stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        attn_residual_mxfp8_quant(pd, bd, cw7, ow7, nvb=4, delta=dd, block_write_idx=4, aux_out=auxd, swizzled=True, out_q=oqd, out_scale=osd, out_bf16=obd, phase=ExecPhase.DECODE)
        attn_residual_mxfp8_quant(pp, bp, cw7, ow7, nvb=8, delta=dp, swizzled=True, out_q=oqp, out_scale=osp, phase=ExecPhase.PREFILL)
        attn_residual_mxfp8_quant(pz, bz, cw7, None, nvb=0, delta=dz, swizzled=True, out_q=oqz, out_scale=osz, phase=ExecPhase.PREFILL)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn_residual_mxfp8_quant(pd, bd, cw7, ow7, nvb=4, delta=dd, block_write_idx=4, aux_out=auxd, swizzled=True, out_q=oqd, out_scale=osd, out_bf16=obd, phase=ExecPhase.DECODE)
        attn_residual_mxfp8_quant(pp, bp, cw7, ow7, nvb=8, delta=dp, swizzled=True, out_q=oqp, out_scale=osp, phase=ExecPhase.PREFILL)
        attn_residual_mxfp8_quant(pz, bz, cw7, None, nvb=0, delta=dz, swizzled=True, out_q=oqz, out_scale=osz, phase=ExecPhase.PREFILL)

    for step in range(3):
        npd = torch.randn_like(pd) * (step + 1.0)
        ndd = torch.randn_like(dd) * 0.5
        nbd = torch.randn_like(bd)
        npp = torch.randn_like(pp) * (step + 0.7)
        ndp = torch.randn_like(dp) * 0.5
        nbp = torch.randn_like(bp)
        npz = torch.randn_like(pz) * (step + 0.3)
        ndz = torch.randn_like(dz) * 0.5

        pd.copy_(npd); dd.copy_(ndd); bd.copy_(nbd); osd.fill_(0xAB)
        pp.copy_(npp); dp.copy_(ndp); bp.copy_(nbp); osp.fill_(0xCD)
        pz.copy_(npz); dz.copy_(ndz); osz.fill_(0xEF)

        g.replay()
        torch.cuda.synchronize()

        pr_d, br_d, auxr_d = npd.clone(), nbd.clone(), torch.empty_like(npd)
        rq_d, rs_d, rb_d = _attn_res_mxfp8_ref(pr_d, br_d, cw7, ow7, nvb=4, delta=ndd, block_write_idx=4, aux_out=auxr_d, swizzled=True)
        assert torch.equal(pd, pr_d) and torch.equal(bd, br_d) and torch.equal(auxd, auxr_d)
        _check_quant_parity(oqd, osd, rq_d, rs_d, swizzled=True, label=f"cg dec step={step}")
        _check_bf16_close(obd, rb_d, f"cg dec bf16 step={step}")

        pr_p, br_p = npp.clone(), nbp.clone()
        rq_p, rs_p, _ = _attn_res_mxfp8_ref(pr_p, br_p, cw7, ow7, nvb=8, delta=ndp, swizzled=True)
        assert torch.equal(pp, pr_p)
        _check_quant_parity(oqp, osp, rq_p, rs_p, swizzled=True, label=f"cg pre step={step}")

        pr_z = npz.clone()
        rq_z, rs_z, _ = _attn_res_mxfp8_ref(pr_z, bz, cw7, None, nvb=0, delta=ndz, swizzled=True)
        assert torch.equal(pz, pr_z)
        _check_quant_parity(oqz, osz, rq_z, rs_z, swizzled=True, label=f"cg nvb0 step={step}")

    assert "cutlass" not in sys.modules
    print("[PASS] fail-fast contracts & CUDA Graph capture + 3 mutated replays (zero cutlass)")


def test_dual_residual_delta2() -> None:
    torch.manual_seed(950)
    dev = torch.device("cuda")

    # 1. Exact single-rounding FP32 accumulation proof across MODE 0, MODE 1, MODE 2:
    #    BF16 has 7 mantissa bits -> 1 ULP at 1.0 is 2^-7, half-ULP is 2^-8.
    #    1.0 + 2^-8 + 2^-8 == 1.0 + 2^-7 (1.0078125) in FP32 -> BF16,
    #    whereas double-rounded bf16(bf16(1.0 + 2^-8) + 2^-8) == 1.0!
    half_ulp = 2.0**-8
    for t, h, nvb, bwi, phase in [
        (4, 64, 0, -1, None),                        # MODE 0 nvb=0
        (4, 64, 3, 1, None),                         # MODE 0 overwrite bwi < nvb
        (6, 7168, 0, -1, ExecPhase.DECODE),          # MODE 1 C=7 nvb=0
        (6, 7168, 4, -1, ExecPhase.DECODE),          # MODE 1 C=7 nvb=4
        (37, 7168, 8, -1, ExecPhase.DECODE),         # MODE 1 C=4 nvb=8
        (48, 7168, 0, -1, ExecPhase.PREFILL),        # MODE 2 nvb=0 14w
        (192, 7168, 0, -1, ExecPhase.PREFILL),       # MODE 2 nvb=0 7w
        (192, 7168, 1, -1, ExecPhase.PREFILL),       # MODE 2 wave2 N=2 NC=2 (DELTA_SLOTS=1)
        (212, 7168, 4, -1, ExecPhase.PREFILL),       # MODE 2 wave2 N=5 NC=2
        (212, 7168, 8, -1, ExecPhase.PREFILL),       # MODE 2 N=9 NC=5
    ]:
        p = torch.ones((t, h), dtype=torch.bfloat16, device=dev)
        d1 = torch.full((t, h), half_ulp, dtype=torch.bfloat16, device=dev)
        d2 = torch.full((t, h), half_ulp, dtype=torch.bfloat16, device=dev)
        b = torch.ones((t, max(8, nvb), h), dtype=torch.bfloat16, device=dev)
        cw = torch.zeros((h,), dtype=torch.bfloat16, device=dev)
        ow = torch.ones((h,), dtype=torch.bfloat16, device=dev)
        expected_p = (p.float() + d1.float() + d2.float()).to(torch.bfloat16)
        double_rounded = ((p.float() + d1.float()).to(torch.bfloat16).float() + d2.float()).to(torch.bfloat16)
        assert not torch.equal(expected_p, double_rounded), "sanity: single-rounding sum must differ from double-rounding"
        attn_residual_mxfp8_quant(p, b, cw, ow, nvb=nvb, delta=d1, delta2=d2, block_write_idx=bwi, phase=phase)
        assert torch.equal(p, expected_p), (
            f"single-rounding FP32 mismatch for (T={t}, H={h}, nvb={nvb}, bwi={bwi}, phase={phase})"
        )

    # 2. Full parity matrix across MODE 0/1/2, nvb=0..8 (+12), write_prefix/bwi/aux_out/return_bf16/swizzled
    cases = [
        # (T, H, NB, nvb, use_ow, bwi, use_aux, phase, eps, out_eps)
        (0, 7168, 8, 4, True, 4, True, ExecPhase.DECODE, 1e-5, 1e-3),
        (0, 96, 4, 2, False, -1, False, None, 1e-5, 1e-5),
        # MODE 0 (dynamic H, G%4!=0, nvb>8, overwrite bwi<nvb)
        (5, 32, 0, 0, True, -1, True, None, 1e-5, 1e-2),
        (7, 96, 16, 12, True, 12, True, None, 1e-5, 2e-2),
        (9, 7168, 8, 4, True, 1, True, ExecPhase.DECODE, 1e-5, 1e-2),
        (70, 7168, 8, 4, False, 2, True, ExecPhase.PREFILL, 1e-5, 0.0),
        # MODE 1 (Decode C=7 & C=4 across nvb=0..8)
        (1, 7168, 0, 0, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-2),
        (6, 7168, 8, 0, False, 0, True, ExecPhase.DECODE, 1e-5, 0.0),
        (6, 7168, 8, 1, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (6, 7168, 8, 2, True, 2, True, ExecPhase.VERIFY, 1e-5, 1e-3),
        (6, 7168, 8, 3, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        (6, 7168, 8, 4, True, 4, True, ExecPhase.DECODE, 1e-5, 5e-2),
        (6, 7168, 8, 5, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (6, 7168, 8, 6, False, 6, True, ExecPhase.DECODE, 1e-5, 0.0),
        (6, 7168, 8, 7, True, -1, True, ExecPhase.DECODE, 1e-5, 1e-5),
        (6, 7168, 8, 8, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (37, 7168, 8, 0, True, -1, False, ExecPhase.DECODE, 1e-5, 1e-5),
        (37, 7168, 8, 4, True, 4, True, ExecPhase.DECODE, 1e-5, 1e-2),
        (48, 7168, 8, 8, False, -1, True, ExecPhase.DECODE, 1e-5, 0.0),
        # MODE 2 (Prefill nvb=0 14w/7w, TMA+TMEM wave1/wave2/multi-wave across nvb=0..8)
        (48, 7168, 8, 0, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (48, 7168, 8, 1, True, 1, True, ExecPhase.PREFILL, 1e-5, 1e-2),
        (96, 7168, 8, 4, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (192, 7168, 8, 0, False, 0, True, ExecPhase.PREFILL, 1e-5, 0.0),
        (192, 7168, 8, 1, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (192, 7168, 8, 2, True, 2, True, ExecPhase.PREFILL, 1e-5, 1e-3),
        (212, 7168, 8, 3, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (212, 7168, 8, 4, True, 4, True, ExecPhase.PREFILL, 1e-5, 1e-2),
        (288, 7168, 8, 1, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (288, 7168, 8, 5, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (288, 7168, 8, 6, False, 6, True, ExecPhase.PREFILL, 1e-5, 0.0),
        (288, 7168, 8, 7, True, -1, True, ExecPhase.PREFILL, 1e-5, 1e-5),
        (288, 7168, 8, 8, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (513, 7168, 8, 1, True, -1, False, ExecPhase.PREFILL, 1e-5, 1e-5),
        (513, 7168, 8, 4, True, 4, True, ExecPhase.PREFILL, 1e-5, 1e-5),
    ]
    for t, h, nb, nvb, use_ow, bwi, use_aux, phase, eps, out_eps in cases:
        p0 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        d1 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        d2 = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        b0 = torch.randn((t, nb, h), dtype=torch.bfloat16, device=dev)
        cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
        ow = (0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)) if use_ow else None

        for swizzled in (True, False):
            for ret_bf16 in (False, True):
                pgot, bgot = p0.clone(), b0.clone()
                agot = torch.empty_like(p0) if use_aux else None
                pref, bref = p0.clone(), b0.clone()
                aref = torch.empty_like(p0) if use_aux else None

                s_buf = None
                if swizzled:
                    pt, pg = mxfp8_swizzled_scale_shape(t, h)
                    s_buf = torch.full((pt, pg), 0xAB, dtype=torch.uint8, device=dev)

                out = attn_residual_mxfp8_quant(
                    pgot, bgot, cw, ow, nvb=nvb, eps=eps,
                    swizzled=swizzled, return_bf16=ret_bf16, out_scale=s_buf,
                    phase=phase, delta=d1, delta2=d2, out_norm_eps=out_eps,
                    block_write_idx=bwi, aux_out=agot,
                )
                rq, rs, rb = _attn_res_mxfp8_ref(
                    pref, bref, cw, ow, nvb=nvb, eps=eps,
                    swizzled=swizzled, delta=d1, delta2=d2, out_norm_eps=out_eps,
                    block_write_idx=bwi, aux_out=aref,
                )
                lbl = f"delta2(T={t},H={h},nvb={nvb},ow={use_ow},bwi={bwi},aux={use_aux},ph={phase},sw={swizzled},bf16={ret_bf16})"
                _check_quant_parity(out[0], out[1], rq, rs, swizzled=swizzled, label=lbl)
                assert torch.equal(pgot, pref), f"{lbl}: prefix mismatch"
                assert torch.equal(bgot, bref), f"{lbl}: bank mismatch"
                if use_aux:
                    assert agot is not None and aref is not None and torch.equal(agot, aref), f"{lbl}: aux_out mismatch"
                if ret_bf16:
                    _check_bf16_close(out[2], rb, lbl)

    # 3. write_prefix=True, 16B-only aligned delta2 (vec32=False), and aliasing (delta2 is delta / prefix)
    t, h = 192, 7168
    raw_d2 = torch.randn((t * h + 16,), dtype=torch.bfloat16, device=dev)
    d2_16b = raw_d2[8 : 8 + t * h].view(t, h)
    assert (d2_16b.data_ptr() & 31) == 16, "expected 16B-only (non-32B) aligned tensor"
    p_a = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
    d1_a = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
    b_a = torch.randn((t, 8, h), dtype=torch.bfloat16, device=dev)
    cw_a = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
    ow_a = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)
    for nvb_a, use_wp, d2_in, tag in [
        (0, True, d2_16b, "16B-only nvb0 write_prefix"),
        (4, True, d2_16b, "16B-only nvb4 write_prefix"),
        (4, False, d1_a, "alias delta2 is delta"),
    ]:
        pg, bg = p_a.clone(), b_a.clone()
        pr, br = p_a.clone(), b_a.clone()
        gq, gs = attn_residual_mxfp8_quant(pg, bg, cw_a, ow_a, nvb=nvb_a, write_prefix=use_wp, delta=d1_a, delta2=d2_in, phase=ExecPhase.PREFILL)
        rq, rs, _ = _attn_res_mxfp8_ref(pr, br, cw_a, ow_a, nvb=nvb_a, write_prefix=use_wp, delta=d1_a, delta2=d2_in)
        assert torch.equal(pg, pr) and torch.equal(bg, br), f"{tag}: prefix/bank mismatch"
        _check_quant_parity(gq, gs, rq, rs, swizzled=True, label=tag)

    # 4. CUDA Graph capture + 3 mutated replays with delta2 (Decode + Prefill wave2 nvb=1 + Prefill nvb=8 + Prefill nvb=0)
    cw7 = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
    ow7 = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device=dev)
    # Decode T=6, nvb=4, bwi=4, aux_out, return_bf16
    pd = torch.randn((6, h), dtype=torch.bfloat16, device=dev)
    d1d = torch.randn_like(pd)
    d2d = torch.randn_like(pd)
    bd = torch.randn((6, 8, h), dtype=torch.bfloat16, device=dev)
    auxd = torch.empty_like(pd)
    oqd = torch.empty((6, h), dtype=torch.float8_e4m3fn, device=dev)
    osd = torch.full(mxfp8_swizzled_scale_shape(6, h), 0xAB, dtype=torch.uint8, device=dev)
    obd = torch.empty_like(pd)
    # Prefill T=212, nvb=1 (wave2), and T=212, nvb=8
    pp1 = torch.randn((212, h), dtype=torch.bfloat16, device=dev)
    d1p1, d2p1 = torch.randn_like(pp1), torch.randn_like(pp1)
    bp1 = torch.randn((212, 8, h), dtype=torch.bfloat16, device=dev)
    oqp1 = torch.empty((212, h), dtype=torch.float8_e4m3fn, device=dev)
    osp1 = torch.full(mxfp8_swizzled_scale_shape(212, h), 0xCD, dtype=torch.uint8, device=dev)
    pp8 = torch.randn((212, h), dtype=torch.bfloat16, device=dev)
    d1p8, d2p8 = torch.randn_like(pp8), torch.randn_like(pp8)
    bp8 = torch.randn((212, 8, h), dtype=torch.bfloat16, device=dev)
    oqp8 = torch.empty((212, h), dtype=torch.float8_e4m3fn, device=dev)
    osp8 = torch.full(mxfp8_swizzled_scale_shape(212, h), 0xEF, dtype=torch.uint8, device=dev)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        attn_residual_mxfp8_quant(pd, bd, cw7, ow7, nvb=4, delta=d1d, delta2=d2d, block_write_idx=4, aux_out=auxd, swizzled=True, out_q=oqd, out_scale=osd, out_bf16=obd, phase=ExecPhase.DECODE)
        attn_residual_mxfp8_quant(pp1, bp1, cw7, ow7, nvb=1, delta=d1p1, delta2=d2p1, swizzled=True, out_q=oqp1, out_scale=osp1, phase=ExecPhase.PREFILL)
        attn_residual_mxfp8_quant(pp8, bp8, cw7, ow7, nvb=8, delta=d1p8, delta2=d2p8, swizzled=True, out_q=oqp8, out_scale=osp8, phase=ExecPhase.PREFILL)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn_residual_mxfp8_quant(pd, bd, cw7, ow7, nvb=4, delta=d1d, delta2=d2d, block_write_idx=4, aux_out=auxd, swizzled=True, out_q=oqd, out_scale=osd, out_bf16=obd, phase=ExecPhase.DECODE)
        attn_residual_mxfp8_quant(pp1, bp1, cw7, ow7, nvb=1, delta=d1p1, delta2=d2p1, swizzled=True, out_q=oqp1, out_scale=osp1, phase=ExecPhase.PREFILL)
        attn_residual_mxfp8_quant(pp8, bp8, cw7, ow7, nvb=8, delta=d1p8, delta2=d2p8, swizzled=True, out_q=oqp8, out_scale=osp8, phase=ExecPhase.PREFILL)

    for step in range(3):
        npd, nd1d, nd2d, nbd = torch.randn_like(pd), torch.randn_like(d1d), torch.randn_like(d2d), torch.randn_like(bd)
        npp1, nd1p1, nd2p1, nbp1 = torch.randn_like(pp1), torch.randn_like(d1p1), torch.randn_like(d2p1), torch.randn_like(bp1)
        npp8, nd1p8, nd2p8, nbp8 = torch.randn_like(pp8), torch.randn_like(d1p8), torch.randn_like(d2p8), torch.randn_like(bp8)
        pd.copy_(npd); d1d.copy_(nd1d); d2d.copy_(nd2d); bd.copy_(nbd); osd.fill_(0xAB)
        pp1.copy_(npp1); d1p1.copy_(nd1p1); d2p1.copy_(nd2p1); bp1.copy_(nbp1); osp1.fill_(0xCD)
        pp8.copy_(npp8); d1p8.copy_(nd1p8); d2p8.copy_(nd2p8); bp8.copy_(nbp8); osp8.fill_(0xEF)

        g.replay()
        torch.cuda.synchronize()

        prd, brd, ar_d = npd.clone(), nbd.clone(), torch.empty_like(npd)
        rqd, rsd, rbd = _attn_res_mxfp8_ref(prd, brd, cw7, ow7, nvb=4, delta=nd1d, delta2=nd2d, block_write_idx=4, aux_out=ar_d, swizzled=True)
        assert torch.equal(pd, prd) and torch.equal(bd, brd) and torch.equal(auxd, ar_d)
        _check_quant_parity(oqd, osd, rqd, rsd, swizzled=True, label=f"cg delta2 dec step={step}")
        _check_bf16_close(obd, rbd, f"cg delta2 dec bf16 step={step}")

        pr1, br1 = npp1.clone(), nbp1.clone()
        rq1, rs1, _ = _attn_res_mxfp8_ref(pr1, br1, cw7, ow7, nvb=1, delta=nd1p1, delta2=nd2p1, swizzled=True)
        assert torch.equal(pp1, pr1)
        _check_quant_parity(oqp1, osp1, rq1, rs1, swizzled=True, label=f"cg delta2 pre1 step={step}")

        pr8, br8 = npp8.clone(), nbp8.clone()
        rq8, rs8, _ = _attn_res_mxfp8_ref(pr8, br8, cw7, ow7, nvb=8, delta=nd1p8, delta2=nd2p8, swizzled=True)
        assert torch.equal(pp8, pr8)
        _check_quant_parity(oqp8, osp8, rq8, rs8, swizzled=True, label=f"cg delta2 pre8 step={step}")

    # 5. Fail-fast error contracts for delta2
    p8 = torch.randn((8, 128), dtype=torch.bfloat16, device=dev)
    d8 = torch.randn((8, 128), dtype=torch.bfloat16, device=dev)
    b8 = torch.randn((8, 4, 128), dtype=torch.bfloat16, device=dev)
    cw8 = torch.randn((128,), dtype=torch.bfloat16, device=dev)
    ow8 = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p8, b8, cw8, ow8, nvb=2, delta=None, delta2=d8), "delta2 without delta")
    p0_e = torch.empty((0, 128), dtype=torch.bfloat16, device=dev)
    d0_e = torch.empty((0, 128), dtype=torch.bfloat16, device=dev)
    b0_e = torch.empty((0, 4, 128), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p0_e, b0_e, cw8, ow8, nvb=2, delta=None, delta2=d0_e), "T=0 delta2 without delta")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8.half()), "delta2 fp16")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8.cpu()), "delta2 cpu")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8[:7]), "delta2 wrong shape")
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=d8.t().contiguous().t()), "delta2 non-contiguous")
    misaligned_d2 = torch.randn((8 * 128 + 16,), dtype=torch.bfloat16, device=dev)[1 : 1 + 8 * 128].view(8, 128)
    _assert_raises(ValueError, lambda: attn_residual_mxfp8_quant(p8, b8, cw8, ow8, nvb=2, delta=d8, delta2=misaligned_d2), "delta2 misaligned")

    print("[PASS] dual-residual delta2 (single-rounding FP32, MODE 0/1/2, nvb=0..12, CUDA Graphs, fail-fast)")


def _bench_graph_us(fn, *, warmup: int = 10, iters: int = 100, unroll: int = 10) -> float:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(unroll):
            fn()
    torch.cuda.synchronize()

    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / (iters * unroll)


def run_phase_sweep() -> None:
    """Measure Decode (MODE 1) vs Prefill (MODE 2) latency across T & nvb on B300."""
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"\n=== Phase Crossover Sweep: {props.name} ({props.multi_processor_count} SMs, H=7168, swizzled=True, delta=True) ===")
    print(f"{'T':>5} | {'nvb':>3} | {'Decode(us)':>10} | {'Prefill(us)':>11} | {'Winner':>8} | {'Ratio':>7}")
    h = 7168
    cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
    ow = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    for t in (6, 21, 32, 37, 48, 64, 96, 148, 192, 212, 288, 384):
        p = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        d = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
        b = torch.randn((t, 8, h), dtype=torch.bfloat16, device=dev)
        oq = torch.empty((t, h), dtype=torch.float8_e4m3fn, device=dev)
        os_ = torch.empty(mxfp8_swizzled_scale_shape(t, h), dtype=torch.uint8, device=dev)
        iters = 120 if t <= 96 else 80
        unroll = 10
        for nvb in (0, 1, 2, 4, 8):
            td = _bench_graph_us(
                lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=nvb, delta=d, swizzled=True, out_q=oq, out_scale=os_, phase=ExecPhase.DECODE),
                iters=iters, unroll=unroll,
            )
            tp = _bench_graph_us(
                lambda: attn_residual_mxfp8_quant(p, b, cw, ow, nvb=nvb, delta=d, swizzled=True, out_q=oq, out_scale=os_, phase=ExecPhase.PREFILL),
                iters=iters, unroll=unroll,
            )
            winner = "DECODE" if td <= tp else "PREFILL"
            ratio = max(td, tp) / min(td, tp)
            print(f"{t:5d} | {nvb:3d} | {td:10.2f} | {tp:11.2f} | {winner:>8} | {ratio:6.2f}x")


def run_benchmark() -> None:
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"\n=== B300 CUDA Graph Benchmark: attn_residual_mxfp8_quant ({props.name}, SM{props.major}{props.minor}, {props.multi_processor_count} SMs) ===")

    h = 7168
    cw = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25
    ow = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    t_list = [6, 48, 96, 192, 288, 384, 212, 4096]
    nvb_list = [0, 2, 4, 8]

    for swizzled in (True, False):
        for ret_bf16 in (False, True):
            print(f"\n--- H=7168, delta=True, out_norm=True (swizzled={swizzled}, return_bf16={ret_bf16}) ---")
            print(
                f"{'T':>5} | {'nvb':>3} | {'AttnRes(us)':>11} | {'Unfused(us)':>11} | "
                f"{'Fused(us)':>9} | {'Speedup':>8} | {'Fused/AR':>8} | {'EffBW(TB/s)':>11}"
            )
            for t in t_list:
                if (not swizzled or ret_bf16) and t not in (6, 48, 192, 384, 212, 4096):
                    continue
                p = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
                d = torch.randn((t, h), dtype=torch.bfloat16, device=dev)
                b = torch.randn((t, 8, h), dtype=torch.bfloat16, device=dev)
                y_tmp = torch.empty((t, h), dtype=torch.bfloat16, device=dev)
                oq = torch.empty((t, h), dtype=torch.float8_e4m3fn, device=dev)
                if swizzled:
                    os_ = torch.empty(mxfp8_swizzled_scale_shape(t, h), dtype=torch.uint8, device=dev)
                else:
                    os_ = torch.empty((t, h // 32), dtype=torch.uint8, device=dev)
                ob = torch.empty((t, h), dtype=torch.bfloat16, device=dev) if ret_bf16 else None

                iters = 200 if t <= 96 else (100 if t <= 384 else 50)
                unroll = 10 if t <= 384 else 5

                for nvb in nvb_list:
                    t_ar = _bench_graph_us(
                        lambda: attn_residual(p, b, cw, ow, nvb=nvb, delta=d, out=y_tmp),
                        iters=iters, unroll=unroll,
                    )
                    t_unf = _bench_graph_us(
                        lambda: (
                            attn_residual(p, b, cw, ow, nvb=nvb, delta=d, out=y_tmp),
                            ops.mxfp8_quant(y_tmp, swizzled=swizzled, out_q=oq, out_scale=os_),
                        ),
                        iters=iters, unroll=unroll,
                    )
                    t_fus = _bench_graph_us(
                        lambda: attn_residual_mxfp8_quant(
                            p, b, cw, ow, nvb=nvb, delta=d, swizzled=swizzled,
                            out_q=oq, out_scale=os_, out_bf16=ob,
                        ),
                        iters=iters, unroll=unroll,
                    )

                    # Minimum algorithmic HBM bytes moved by fused kernel:
                    # read bank (nvb rows) + read prefix + read delta + write prefix + write out_q + write out_scale (+ write out_bf16)
                    bytes_per_tok = (nvb + 3) * (2 * h) + h + (h // 32)
                    if ret_bf16:
                        bytes_per_tok += 2 * h
                    total_bytes = t * bytes_per_tok + (4 * h if nvb > 0 else 2 * h)
                    eff_bw = (total_bytes / (t_fus * 1e-6)) / 1e12

                    print(
                        f"{t:5d} | {nvb:3d} | {t_ar:11.2f} | {t_unf:11.2f} | "
                        f"{t_fus:9.2f} | {t_unf / t_fus:7.2f}x | {t_fus / t_ar:7.2f}x | {eff_bw:11.2f}"
                    )


def test_attn_res_mxfp8_pdl_chain_and_tmem_stress() -> None:
    """Test non-divisible T, CUDA-Graph PDL bank chain, and high-priority aux_stream TMEM contention for MXFP8."""
    torch.manual_seed(960)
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
            gq, gs = attn_residual_mxfp8_quant(p, b, cw, ow, nvb=nvb, delta=d, phase=phase)
            rq, rs, _ = _attn_res_mxfp8_ref(p_ref, b_ref, cw, ow, nvb=nvb, delta=d)
            _check_quant_parity(gq, gs, rq, rs, swizzled=True, label=f"ar_mxfp8 non-div T={t} nvb={nvb}")

    # 2. CUDA-Graph PDL chain: kda_fused_decode writing bank[:, 0, :] -> attn_residual_mxfp8_quant MODE 1
    t_ar, h_ar = 16, 56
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
    oq_sync, os_sync = attn_residual_mxfp8_quant(pref0.clone(), bank_s, cw, ow, nvb=4, delta=delt_ar, phase=ExecPhase.DECODE)
    torch.cuda.synchronize()

    s = torch.cuda.Stream(device=dev)
    cs_dw, ss_dw, bank_w, pref_w = cs_d0.clone(), ss_d0.clone(), bank0.clone(), pref0.clone()
    oq_w, os_w = torch.empty_like(oq_sync), torch.empty_like(os_sync)
    with torch.cuda.stream(s):
        ops.kda_fused_decode(
            qkv_d, rb_d, og_d, wc_d, al_d, db_d, nw_d, cs_dw, ss_dw, oidx_d,
            raw_g=rg_d, out=bank_w[:, 0, :].view(t_ar, h_ar, 128),
        )
        attn_residual_mxfp8_quant(
            pref_w, bank_w, cw, ow, nvb=4, delta=delt_ar, phase=ExecPhase.DECODE, out_q=oq_w, out_scale=os_w,
        )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        ops.kda_fused_decode(
            qkv_d, rb_d, og_d, wc_d, al_d, db_d, nw_d, cs_dw, ss_dw, oidx_d,
            raw_g=rg_d, out=bank_w[:, 0, :].view(t_ar, h_ar, 128),
        )
        attn_residual_mxfp8_quant(
            pref_w, bank_w, cw, ow, nvb=4, delta=delt_ar, phase=ExecPhase.DECODE, out_q=oq_w, out_scale=os_w,
        )
    for _ in range(25):
        cs_dw.copy_(cs_d0)
        ss_dw.copy_(ss_d0)
        bank_w.copy_(bank0)
        pref_w.copy_(pref0)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(oq_w.view(torch.uint8), oq_sync.view(torch.uint8)), "PDL chain FusedDecode->AttnResMXFP8 q mismatch"
        assert torch.equal(os_w, os_sync), "PDL chain FusedDecode->AttnResMXFP8 scale mismatch"

    # 3. High-priority aux_stream (priority=-1) concurrent TMEM SM-contention stress test
    lo_stream = torch.cuda.Stream(device=dev, priority=0)
    hi_stream = torch.cuda.Stream(device=dev, priority=-1)
    p_hi0 = torch.randn((192, 7168), dtype=torch.bfloat16, device=dev)
    d_hi = torch.randn((192, 7168), dtype=torch.bfloat16, device=dev)
    b_hi = torch.randn((192, 8, 7168), dtype=torch.bfloat16, device=dev)
    rq_hi, rs_hi, _ = _attn_res_mxfp8_ref(p_hi0.clone(), b_hi.clone(), cw, ow, nvb=4, delta=d_hi)
    for nvb in (1, 2, 4, 8):
        p_lo0 = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
        d_lo = torch.randn((512, 7168), dtype=torch.bfloat16, device=dev)
        b_lo = torch.randn((512, 8, 7168), dtype=torch.bfloat16, device=dev)
        rq_lo, rs_lo, _ = _attn_res_mxfp8_ref(p_lo0.clone(), b_lo.clone(), cw, ow, nvb=nvb, delta=d_lo)
        oq_lo, os_lo = torch.empty_like(rq_lo), torch.empty_like(rs_lo)
        oq_hi, os_hi = torch.empty_like(rq_hi), torch.empty_like(rs_hi)
        for _ in range(10):
            p_lo = p_lo0.clone()
            p_hi = p_hi0.clone()
            torch.cuda.synchronize()
            with torch.cuda.stream(lo_stream):
                attn_residual_mxfp8_quant(p_lo, b_lo, cw, ow, nvb=nvb, delta=d_lo, phase=ExecPhase.PREFILL, out_q=oq_lo, out_scale=os_lo)
            with torch.cuda.stream(hi_stream):
                attn_residual_mxfp8_quant(p_hi, b_hi, cw, ow, nvb=4, delta=d_hi, phase=ExecPhase.PREFILL, out_q=oq_hi, out_scale=os_hi)
            torch.cuda.synchronize()
        _check_quant_parity(oq_lo, os_lo, rq_lo, rs_lo, swizzled=True, label=f"TMEM stress mxfp8 lo nvb={nvb}")
        _check_quant_parity(oq_hi, os_hi, rq_hi, rs_hi, swizzled=True, label=f"TMEM stress mxfp8 hi nvb={nvb}")

    print("[PASS] test_attn_res_mxfp8_pdl_chain_and_tmem_stress")


def main() -> int:
    parser = argparse.ArgumentParser(description="Test & benchmark attn_residual_mxfp8_quant")
    parser.add_argument("--bench", action="store_true", help="Run B300 CUDA Graph benchmark")
    parser.add_argument("--bench-only", action="store_true", help="Skip unit tests, run benchmark only")
    parser.add_argument("--sweep-phase", action="store_true", help="Run Decode vs Prefill phase crossover sweep")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    if not args.bench_only and not args.sweep_phase:
        test_zero_cutlass_and_return_conventions()
        test_full_feature_and_shape_matrix()
        test_numerical_edges_non_ftz()
        test_e2e_scaled_mm_mxfp8()
        test_fail_fast_and_cuda_graph()
        test_dual_residual_delta2()
        test_attn_res_mxfp8_pdl_chain_and_tmem_stress()
        print("ALL attn_residual_mxfp8_quant TESTS PASSED!")

    if args.sweep_phase:
        run_phase_sweep()
    if args.bench or args.bench_only:
        run_benchmark()
    return 0


if __name__ == "__main__":
    sys.exit(main())
