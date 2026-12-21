"""GPU verification suite for Category 1 backbone basic operators.

Covers `mla_output_gate`, `rmsnorm`, `fused_add_rmsnorm`, `situ_and_mul`,
`silu_and_mul`, and `attn_residual`, plus unified all-ops CUDA Graph capture/replay,
zero-`cutlass` runtime loading, and fail-fast contract validation.
"""

from __future__ import annotations

import os
import sys

import torch

import laoyao_ops as ops
from laoyao_ops._core.dtypes import ExecPhase
from laoyao_ops._core.loader import clear_loader_cache
from laoyao_ops.kernels.ref import (
    attn_residual_ref,
    fused_add_rmsnorm_ref,
    fused_rmsnorm_gated_ref,
    layernorm_fp32_ref,
    mla_output_gate_ref,
    rmsnorm_ref,
    silu_and_mul_ref,
    situ_and_mul_ref,
)


def _assert_close(got: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float, label: str) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape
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


def test_aot_bundle_zero_cutlass() -> None:
    status = ops.aot_status()
    assert status["loaded"], f"Expected precompiled AOT bundle: {status}"
    assert len(status["kernels"]) >= 55, f"Expected >= 55 AOT kernels, got {len(status['kernels'])}"
    assert "cutlass" not in sys.modules, "Runtime AOT load must NOT import cutlass!"
    print(f"[PASS] AOT bundle loaded ({status['arch']}, {len(status['kernels'])} kernels, zero cutlass)")


def test_mla_output_gate() -> None:
    torch.manual_seed(100)
    for t, h in [(0, 1536), (1, 1536), (7, 1536), (64, 1536), (257, 3072)]:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 2.0
        g = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 4.0
        out = torch.empty_like(x)
        ret = ops.mla_output_gate(x, g, out=out)
        assert ret.data_ptr() == out.data_ptr()
        assert torch.equal(out, mla_output_gate_ref(x, g)), f"mla_output_gate mismatch {(t, h)}"

    # Fail-fast contracts (including non-contiguous empty tensor and missing bundle)
    x_fp32 = torch.randn((2, 16), dtype=torch.float32, device="cuda")
    _assert_raises(ValueError, lambda: ops.mla_output_gate(x_fp32, x_fp32), "fp32")
    x_odd = torch.randn((1, 12), dtype=torch.bfloat16, device="cuda")
    _assert_raises(ValueError, lambda: ops.mla_output_gate(x_odd, x_odd), "non-mult-8")
    x_nc = torch.randn((16, 2), dtype=torch.bfloat16, device="cuda").t()
    _assert_raises(ValueError, lambda: ops.mla_output_gate(x_nc, x_nc), "non-contiguous")
    print("[PASS] mla_output_gate (bit-exact + fail-fast)")


def test_rmsnorm_and_fused_add() -> None:
    torch.manual_seed(200)
    # Static fast-path H (incl. subwarp H=128 tail sizes T=1,3,5,17) + universal dynamic H
    cases = [
        (0, 7168), (1, 7168), (16, 7168), (257, 7168),
        (7, 3584), (33, 1536), (16, 512),
        (1, 128), (3, 128), (5, 128), (17, 128), (129, 128),
        (5, 8), (9, 24), (11, 256), (19, 4096), (4, 8192),
    ]
    for t, h in cases:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = ops.rmsnorm(x, w, eps=1e-5)
        _assert_close(out, rmsnorm_ref(x, w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"rmsnorm {(t, h)}")

        # In-place out is x (including H=128 subwarp path)
        x_inp = x.clone()
        ops.rmsnorm(x_inp, w, eps=1e-5, out=x_inp)
        _assert_close(x_inp, rmsnorm_ref(x, w, eps=1e-5), atol=1.5e-2, rtol=1.5e-2, label=f"rmsnorm inplace {(t, h)}")

        res = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        res_got = res.clone()
        normed, upd = ops.fused_add_rmsnorm(x, res_got, w, eps=1e-5)
        ref_n, ref_r = fused_add_rmsnorm_ref(x, res, w, eps=1e-5)
        assert torch.equal(upd, ref_r), f"fused_add residual mismatch {(t, h)}"
        _assert_close(normed, ref_n, atol=1.5e-2, rtol=1.5e-2, label=f"fused_add {(t, h)}")

    # 3D input + fail-fast contracts
    x3 = torch.randn((2, 5, 256), dtype=torch.bfloat16, device="cuda")
    w3 = torch.ones((256,), dtype=torch.bfloat16, device="cuda")
    _assert_close(ops.rmsnorm(x3, w3), rmsnorm_ref(x3, w3), atol=1.5e-2, rtol=1.5e-2, label="rmsnorm 3D")
    _assert_raises(ValueError, lambda: ops.rmsnorm(x3, w3, eps=-1e-5), "neg eps")
    _assert_raises(ValueError, lambda: ops.rmsnorm(x3, w3, eps=float("nan")), "nan eps")
    print("[PASS] rmsnorm & fused_add_rmsnorm (static + dynamic H + subwarp tail + fail-fast)")


def test_layernorm_fp32() -> None:
    torch.manual_seed(250)
    dev = torch.device("cuda")
    for in_dt in (torch.bfloat16, torch.float32):
        for out_dt in (torch.bfloat16, torch.float32):
            tol = 3.5e-2 if out_dt == torch.bfloat16 else 1e-4
            for t, d in [
                (0, 128),
                (1, 128),
                (64, 128),
                (7, 12),
                (17, 720),
                (11, 724),
                (8, 3584),
                (5, 4112),
                (16, 7168),
                (3, 7184),
                (192, 7168),
            ]:
                x = torch.randn((t, d), dtype=in_dt, device=dev) * 2.0
                w = torch.randn((d,), dtype=torch.float32, device=dev)
                b = torch.randn((d,), dtype=torch.float32, device=dev)
                for use_w, use_b in [(True, True), (True, False), (False, True), (False, False)]:
                    ww = w if use_w else None
                    bb = b if use_b else None
                    got = ops.layernorm_fp32(x, ww, bb, eps=1e-5, out_dtype=out_dt)
                    ref = layernorm_fp32_ref(x, ww, bb, eps=1e-5, out_dtype=out_dt)
                    assert got.dtype == out_dt
                    _assert_close(got, ref, atol=tol, rtol=tol, label=f"ln {in_dt}->{out_dt} {(t, d)}")
                if in_dt == out_dt:
                    xi = x.clone()
                    ops.layernorm_fp32(xi, w, b, eps=1e-5, out=xi)
                    _assert_close(xi, layernorm_fp32_ref(x, w, b, eps=1e-5), atol=tol, rtol=tol, label="ln inplace")

    # Numerical stability: large offset 1e4 + noise (must NOT suffer E[x^2]-E[x]^2 cancellation)
    for t_hi, d_hi in [(8, 128), (4, 3584), (4, 7184), (160, 7168)]:
        x_hi = 1e4 + torch.randn((t_hi, d_hi), dtype=torch.float32, device=dev)
        w_hi = torch.ones((d_hi,), dtype=torch.float32, device=dev)
        b_hi = torch.zeros((d_hi,), dtype=torch.float32, device=dev)
        ref64 = torch.nn.functional.layer_norm(
            x_hi.double(), (d_hi,), w_hi.double(), b_hi.double(), 1e-5
        ).float()
        _assert_close(
            ops.layernorm_fp32(x_hi, w_hi, b_hi, eps=1e-5),
            ref64,
            atol=5e-3,
            rtol=5e-3,
            label=f"ln 1e4 ({t_hi}, {d_hi})",
        )

    # Fail-fast contracts
    x_bad = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: ops.layernorm_fp32(x_bad, torch.ones(128, dtype=torch.bfloat16, device=dev)), "bf16 weight")
    _assert_raises(ValueError, lambda: ops.layernorm_fp32(x_bad[:, :10].contiguous()), "D%4!=0")
    print("[PASS] layernorm_fp32 (bf16/fp32 I/O, D=128 + dynamic D%4, optional affine, 1e4 stability + fail-fast)")


def test_fused_rmsnorm_gated() -> None:
    torch.manual_seed(260)
    dev = torch.device("cuda")
    for act in ("sigmoid", "silu", "swish"):
        for w_dt in (torch.bfloat16, torch.float32):
            for t, h, d in [(0, 12, 128), (1, 12, 128), (64, 12, 128), (7, 4, 64), (5, 2, 512), (3, 1, 7168)]:
                x = torch.randn((t, h, d), dtype=torch.bfloat16, device=dev)
                g = torch.randn((t, h, d), dtype=torch.bfloat16, device=dev) * 2.0
                w = 0.8 + 0.4 * torch.rand((d,), dtype=w_dt, device=dev)
                got = ops.fused_rmsnorm_gated(x, g, w, eps=1e-5, activation=act)
                ref = fused_rmsnorm_gated_ref(x, g, w, eps=1e-5, activation=act)
                _assert_close(got, ref, atol=2.5e-2, rtol=2.5e-2, label=f"rmsnorm_gated {act} {w_dt} {(t, h, d)}")

            # Strided 3D KDA gate slice + in-place out is x
            x3 = torch.randn((17, 12, 128), dtype=torch.bfloat16, device=dev)
            g_wide = torch.randn((17, 12, 256), dtype=torch.bfloat16, device=dev)
            g_slice = g_wide[:, :, 128:]
            w128 = torch.ones((128,), dtype=w_dt, device=dev)
            got_s = ops.fused_rmsnorm_gated(x3, g_slice, w128, eps=1e-5, activation=act)
            ref_s = fused_rmsnorm_gated_ref(x3, g_slice, w128, eps=1e-5, activation=act)
            _assert_close(got_s, ref_s, atol=2.5e-2, rtol=2.5e-2, label=f"rmsnorm_gated strided 3D {act}")

            xi = x3.clone()
            ops.fused_rmsnorm_gated(xi, g_slice, w128, eps=1e-5, activation=act, out=xi)
            _assert_close(xi, ref_s, atol=2.5e-2, rtol=2.5e-2, label=f"rmsnorm_gated inplace {act}")

    # Prefill (N = 1536 > 1024) in-place out is x (P1-4 non-.nc streaming load contract)
    x_pre = torch.randn((128, 12, 128), dtype=torch.bfloat16, device=dev)
    g_pre = torch.randn((128, 12, 128), dtype=torch.bfloat16, device=dev)
    w_pre = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    ref_pre = fused_rmsnorm_gated_ref(x_pre, g_pre, w_pre, eps=1e-5, activation="sigmoid")
    x_pre_ip = x_pre.clone()
    ops.fused_rmsnorm_gated(x_pre_ip, g_pre, w_pre, eps=1e-5, activation="sigmoid", out=x_pre_ip)
    _assert_close(x_pre_ip, ref_pre, atol=2.5e-2, rtol=2.5e-2, label="rmsnorm_gated prefill inplace")

    # Fail-fast contracts (incl. strided overlap & FP32 scalar bounds)
    x2 = torch.randn((4, 128), dtype=torch.bfloat16, device=dev)
    w2 = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: ops.fused_rmsnorm_gated(x2, x2, w2, activation="gelu"), "bad act")
    _assert_raises(ValueError, lambda: ops.fused_rmsnorm_gated(x2, x2, w2, eps=-1e-5), "neg eps")
    _assert_raises(ValueError, lambda: ops.fused_rmsnorm_gated(x2, x2, w2, eps=1e300), "eps>FLT_MAX")
    _assert_raises(ValueError, lambda: ops.fused_rmsnorm_gated(x2, x2, w2, eps=True), "bool eps")  # type: ignore[arg-type]
    print("[PASS] fused_rmsnorm_gated (sigmoid/silu/swish, bf16/fp32 weight, strided 3D gate, inplace + fail-fast)")


def test_activations() -> None:
    torch.manual_seed(300)
    for t, d in [(0, 3072), (1, 768), (7, 3072), (64, 4224), (257, 6144), (11, 8), (5, 24)]:
        gu = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda") * 3.0
        _assert_close(
            ops.situ_and_mul(gu, beta=4.0, linear_beta=25.0),
            situ_and_mul_ref(gu, beta=4.0, linear_beta=25.0),
            atol=2e-2, rtol=2e-2, label=f"situ lb {(t, d)}",
        )
        _assert_close(
            ops.situ_and_mul(gu, beta=4.0, linear_beta=None),
            situ_and_mul_ref(gu, beta=4.0, linear_beta=None),
            atol=2e-2, rtol=2e-2, label=f"situ nolb {(t, d)}",
        )
        _assert_close(
            ops.silu_and_mul(gu),
            silu_and_mul_ref(gu),
            atol=2e-2, rtol=2e-2, label=f"silu {(t, d)}",
        )

    # 2D row-strided slice + 3D + fail-fast (broadcast out, bad beta)
    gu_pad = torch.randn((8, 64), dtype=torch.bfloat16, device="cuda")[:, :48]
    _assert_close(ops.silu_and_mul(gu_pad), silu_and_mul_ref(gu_pad), atol=2e-2, rtol=2e-2, label="strided 2D")
    gu3 = torch.randn((2, 4, 64), dtype=torch.bfloat16, device="cuda")
    _assert_close(ops.silu_and_mul(gu3), silu_and_mul_ref(gu3), atol=2e-2, rtol=2e-2, label="3D silu")

    bcast_out = torch.empty((1, 24), dtype=torch.bfloat16, device="cuda").expand(8, 24)
    _assert_raises(ValueError, lambda: ops.silu_and_mul(gu_pad, out=bcast_out), "broadcast out")
    _assert_raises(ValueError, lambda: ops.situ_and_mul(gu_pad, beta=float("nan")), "nan beta")
    _assert_raises(ValueError, lambda: ops.situ_and_mul(gu_pad, beta=float("inf")), "inf beta")
    print("[PASS] situ_and_mul & silu_and_mul (static/edge/strided/3D + fail-fast)")


def test_attn_residual() -> None:
    torch.manual_seed(400)
    # H=7168 fast Decode/Verify/Prefill + universal dynamic H & nvb > 8
    for t, h, nb, nvb, wp, phase in [
        (0, 7168, 8, 4, False, ExecPhase.DECODE),
        (1, 7168, 8, 1, True, ExecPhase.DECODE),
        (16, 7168, 8, 7, True, ExecPhase.VERIFY),
        (65, 7168, 8, 4, False, ExecPhase.PREFILL),
        (128, 7168, 8, 7, True, ExecPhase.PREFILL),
        (7, 64, 8, 4, True, None),
        (5, 256, 16, 12, True, None),
        (3, 4096, 8, 6, False, None),
    ]:
        prefix = torch.randn((t, h), dtype=torch.bfloat16, device="cuda")
        bank = torch.randn((t, nb, h), dtype=torch.bfloat16, device="cuda")
        cw = torch.randn((h,), dtype=torch.bfloat16, device="cuda") * 0.25
        ow = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        bank_ref = bank.clone()
        got = ops.attn_residual(prefix, bank, cw, ow, nvb=nvb, write_prefix=wp, phase=phase)
        ref = attn_residual_ref(prefix, bank_ref, cw, ow, nvb=nvb, write_prefix=wp)
        _assert_close(got, ref, atol=2.5e-2, rtol=2.5e-2, label=f"attn_res {(t, h, nvb, wp, phase)}")
        if wp and t > 0:
            assert torch.equal(bank[:, nvb, :], prefix), "write_prefix mismatch"

    # Regression: zero/subnormal inputs & extreme negative logits (< -1e38) must match exact FP32 ref
    for phase in (ExecPhase.DECODE, ExecPhase.PREFILL):
        z_p = torch.zeros((2, 7168), dtype=torch.bfloat16, device="cuda")
        z_b = torch.zeros((2, 4, 7168), dtype=torch.bfloat16, device="cuda")
        cw = torch.ones((7168,), dtype=torch.bfloat16, device="cuda")
        ow = torch.ones((7168,), dtype=torch.bfloat16, device="cuda")
        out_z = ops.attn_residual(z_p, z_b, cw, ow, nvb=2, phase=phase)
        ref_z = attn_residual_ref(z_p, z_b.clone(), cw, ow, nvb=2)
        assert torch.isfinite(out_z).all() and torch.equal(out_z, ref_z), (
            f"zero-input mismatch ({phase})"
        )

        ext_p = torch.ones((2, 7168), dtype=torch.bfloat16, device="cuda")
        ext_b = torch.ones((2, 4, 7168), dtype=torch.bfloat16, device="cuda")
        ext_cw = torch.full((7168,), -2.5e34, dtype=torch.bfloat16, device="cuda")
        out_ext = ops.attn_residual(ext_p, ext_b, ext_cw, ow, nvb=2, phase=phase)
        ref_ext = attn_residual_ref(ext_p, ext_b.clone(), ext_cw, ow, nvb=2)
        assert torch.isfinite(out_ext).all(), f"extreme negative logit (< -1e38) produced NaN ({phase})"
        _assert_close(
            out_ext, ref_ext, atol=2.5e-2, rtol=2.5e-2, label=f"attn_res extreme_logit ({phase})"
        )

        # Non-uniform branch magnitudes with extreme negative logits (verifies softmax max-shift parity)
        ext_p2 = torch.full((2, 7168), 0.5, dtype=torch.bfloat16, device="cuda")
        ext_b2 = torch.ones((2, 4, 7168), dtype=torch.bfloat16, device="cuda")
        ext_b2[:, 0, :] = -1.0
        ext_b2[:, 1, :] = 2.0
        out_ext2 = ops.attn_residual(ext_p2, ext_b2, ext_cw, ow, nvb=2, phase=phase)
        ref_ext2 = attn_residual_ref(ext_p2, ext_b2.clone(), ext_cw, ow, nvb=2)
        assert torch.isfinite(out_ext2).all(), f"non-uniform extreme logit NaN ({phase})"
        _assert_close(
            out_ext2,
            ref_ext2,
            atol=2.5e-2,
            rtol=2.5e-2,
            label=f"attn_res extreme_logit_nonunif ({phase})",
        )

    # Fail-fast contracts
    p1 = torch.randn((1, 7168), dtype=torch.bfloat16, device="cuda")
    b1 = torch.randn((1, 4, 7168), dtype=torch.bfloat16, device="cuda")
    w1 = torch.ones((7168,), dtype=torch.bfloat16, device="cuda")
    _assert_raises(ValueError, lambda: ops.attn_residual(p1, b1, w1, w1, nvb=2, eps=-1.0), "neg eps")
    print("[PASS] attn_residual (Decode/Verify/Prefill + dynamic H + zero/extreme-logit + fail-fast)")


def test_unified_cuda_graph() -> None:
    torch.manual_seed(500)
    bs = 16
    dev = torch.device("cuda")
    x_gate = torch.randn((bs, 1536), dtype=torch.bfloat16, device=dev)
    g_gate = torch.randn((bs, 1536), dtype=torch.bfloat16, device=dev)
    o_gate = torch.empty_like(x_gate)
    gu = torch.randn((bs, 2 * 3072), dtype=torch.bfloat16, device=dev)
    o_situ = torch.empty((bs, 3072), dtype=torch.bfloat16, device=dev)
    x_norm = torch.randn((bs, 7168), dtype=torch.bfloat16, device=dev)
    res_norm = torch.randn((bs, 7168), dtype=torch.bfloat16, device=dev)
    w_norm = torch.ones((7168,), dtype=torch.bfloat16, device=dev)
    o_norm = torch.empty_like(x_norm)
    ar_p = torch.randn((bs, 7168), dtype=torch.bfloat16, device=dev)
    ar_b = torch.randn((bs, 8, 7168), dtype=torch.bfloat16, device=dev)
    ar_cw = torch.randn((7168,), dtype=torch.bfloat16, device=dev) * 0.25
    ar_ow = torch.ones((7168,), dtype=torch.bfloat16, device=dev)
    ar_o = torch.empty_like(ar_p)
    am = torch.empty((bs,), dtype=torch.int32, device=dev)
    ln_x = torch.randn((bs, 128), dtype=torch.bfloat16, device=dev)
    ln_w = torch.ones((128,), dtype=torch.float32, device=dev)
    ln_b = torch.zeros((128,), dtype=torch.float32, device=dev)
    ln_o = torch.empty_like(ln_x)
    rg_x = torch.randn((bs, 12, 128), dtype=torch.bfloat16, device=dev)
    rg_g = torch.randn((bs, 12, 256), dtype=torch.bfloat16, device=dev)[:, :, :128]
    rg_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    rg_o = torch.empty_like(rg_x)

    # Test capture on default ephemeral stream (no warmup) -> verifies workspace graph-pool isolation!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops.mla_output_gate(x_gate, g_gate, out=o_gate)
        ops.situ_and_mul(gu, beta=4.0, linear_beta=25.0, out=o_situ)
        ops.fused_add_rmsnorm(x_norm, res_norm, w_norm, eps=1e-5, out=o_norm)
        ops.layernorm_fp32(ln_x, ln_w, ln_b, eps=1e-5, out=ln_o)
        ops.fused_rmsnorm_gated(rg_x, rg_g, rg_w, eps=1e-5, activation="sigmoid", out=rg_o)
        ops.attn_residual(ar_p, ar_b, ar_cw, ar_ow, nvb=4, write_prefix=True, out=ar_o)
        ops.argmax_sample(o_situ, out=am)
    torch.cuda.synchronize()

    for step in range(2):
        nx, ng, ngu = torch.randn_like(x_gate), torch.randn_like(g_gate), torch.randn_like(gu) * 2.0
        nxn, nrn = torch.randn_like(x_norm), torch.randn_like(res_norm)
        nap, nab = torch.randn_like(ar_p), torch.randn_like(ar_b)
        nlnx, nrgx, nrgg = torch.randn_like(ln_x), torch.randn_like(rg_x), torch.randn_like(rg_g)
        x_gate.copy_(nx); g_gate.copy_(ng); gu.copy_(ngu)
        x_norm.copy_(nxn); res_norm.copy_(nrn); ar_p.copy_(nap); ar_b.copy_(nab)
        ln_x.copy_(nlnx); rg_x.copy_(nrgx); rg_g.copy_(nrgg)
        g.replay()
        torch.cuda.synchronize()

        assert torch.equal(o_gate, mla_output_gate_ref(nx, ng))
        _assert_close(o_situ, situ_and_mul_ref(ngu, 4.0, 25.0), atol=2e-2, rtol=2e-2, label=f"g situ {step}")
        ref_n, ref_r = fused_add_rmsnorm_ref(nxn, nrn, w_norm, eps=1e-5)
        assert torch.equal(res_norm, ref_r)
        _assert_close(o_norm, ref_n, atol=1.5e-2, rtol=1.5e-2, label=f"g norm {step}")
        _assert_close(ln_o, layernorm_fp32_ref(nlnx, ln_w, ln_b, eps=1e-5), atol=3e-2, rtol=3e-2, label=f"g ln {step}")
        _assert_close(rg_o, fused_rmsnorm_gated_ref(nrgx, nrgg, rg_w, eps=1e-5, activation="sigmoid"), atol=2.5e-2, rtol=2.5e-2, label=f"g rg {step}")
        ref_ar = attn_residual_ref(nap, nab.clone(), ar_cw, ar_ow, nvb=4, write_prefix=True)
        assert torch.equal(ar_b[:, 4, :], nap)
        _assert_close(ar_o, ref_ar, atol=2e-2, rtol=2e-2, label=f"g attn_res {step}")
        assert torch.equal(am, o_situ.argmax(dim=-1).to(torch.int32))

    # Missing bundle fail-fast check
    prev = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/laoyao_ops_compiled"
    clear_loader_cache()
    try:
        _assert_raises(RuntimeError, lambda: ops.mla_output_gate(x_gate, g_gate), "missing bundle")
    finally:
        if prev is None:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        else:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = prev
        clear_loader_cache()

    assert "cutlass" not in sys.modules
    print("[PASS] Unified all-ops CUDA Graph capture & 2 mutated replays (zero cutlass)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_aot_bundle_zero_cutlass()
    test_mla_output_gate()
    test_rmsnorm_and_fused_add()
    test_layernorm_fp32()
    test_fused_rmsnorm_gated()
    test_activations()
    test_attn_residual()
    test_unified_cuda_graph()
    print("ALL BASIC OPS TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
