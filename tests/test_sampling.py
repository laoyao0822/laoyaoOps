"""GPU verification suite for SM100/SM103 CuTe DSL AOT Sampling kernels.

Covers `argmax_sample`, `top_p_sample`, and `top_k_top_p_sample` (BF16 & FP32):
- Zero-`cutlass` runtime loading, fail-fast contracts, and CUDA Graph safety.
- Exact argmax (ties, NaNs, -0.0/+0.0, +inf/-inf, Split-V & Single-CTA).
- Exact top-p nucleus distribution (TV < 0.01), non-stalling ties at M_raw,
  extreme temperature/logit scaling, and NaN/+inf parameter safety.
- Exact top-k + top-p on fast path (k <= 512), large k (k = 1000 > 512),
  all-equal 163,840-way ties, `-inf` masking, and `top_k <= 0` parity with `top_p_sample`.
"""

from __future__ import annotations

import sys

import torch

import laoyao_ops as ops


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _exact_truncated_probs(logits_1d: torch.Tensor, temp: float, top_p: float, top_k: int = 0) -> torch.Tensor:
    x = logits_1d.float().cpu()
    x = torch.where(torch.isnan(x), torch.tensor(float("-inf")), x)
    vals, idx = torch.sort(x, descending=True, stable=True)
    if 0 < top_k < x.numel():
        vals, idx = vals[:top_k], idx[:top_k]
    probs = torch.softmax(vals / temp, dim=-1)
    if top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        keep = int(torch.searchsorted(cdf, torch.tensor(top_p)).item()) + 1
        keep = min(max(keep, 1), vals.numel())
        probs = probs[:keep]
        idx = idx[:keep]
    probs = probs / probs.sum()
    full = torch.zeros(x.numel(), dtype=torch.float64)
    full[idx] = probs.double()
    return full


def test_argmax_sample() -> None:
    torch.manual_seed(11)
    for dtype in (torch.bfloat16, torch.float32):
        for b, v in [(0, 163840), (1, 163840), (4, 163840), (64, 163840), (128, 128256)]:
            logits = torch.randn((b, v), dtype=dtype, device="cuda") * 4.0
            got = ops.argmax_sample(logits)
            if b > 0:
                ref = logits.argmax(dim=-1).to(torch.int32)
                assert torch.equal(got, ref), f"argmax mismatch {dtype} ({b},{v})"

        # NaN safety, lowest-index ties, -0.0 vs +0.0, +inf
        x = torch.full((4, 1024), -1.0, dtype=dtype, device="cuda")
        x[0, :] = float("nan")                         # all-NaN -> 0
        x[1, :] = float("nan"); x[1, 317] = -5.0       # mixed-NaN -> 317
        x[2, 50] = 0.0; x[2, 25] = -0.0; x[2, :] = torch.where(x[2, :] < -0.5, x[2, :], x[2, :])
        x[2, 25] = -0.0; x[2, 50] = 0.0                # tie -0.0 == +0.0 -> 25
        x[3, 900] = float("inf"); x[3, 12] = float("inf")  # +inf tie -> 12
        got = ops.argmax_sample(x)
        assert got.tolist() == [0, 317, 25, 12], f"argmax edge mismatch {dtype}: {got.tolist()}"
    print("[PASS] argmax_sample (BF16/FP32, Split-V & Single-CTA, NaNs & ties)")


def test_top_p_sample() -> None:
    torch.manual_seed(22)
    v = 163840
    for dtype in (torch.bfloat16, torch.float32):
        # 1. Peaked distribution statistical TV check (Split-V & Single-CTA)
        base = torch.full((v,), -20.0, dtype=dtype, device="cuda")
        top_idx = torch.tensor([17, 513, 4099, 20001, 55555, 99999, 120001, 150000, 163800, 3], device="cuda")
        top_val = torch.tensor([4.5, 4.1, 3.8, 3.5, 3.1, 2.7, 2.3, 1.9, 1.5, 1.0], dtype=dtype, device="cuda")
        base[top_idx] = top_val
        ref_p = _exact_truncated_probs(base, temp=1.0, top_p=0.95)
        support = set(torch.nonzero(ref_p > 0).squeeze(-1).tolist())

        for b in (4, 64):
            logits = base.unsqueeze(0).expand(b, v).contiguous()
            temp = torch.ones((b,), dtype=torch.float32, device="cuda")
            tp = torch.full((b,), 0.95, dtype=torch.float32, device="cuda")
            n_rounds = 20000 // b
            counts = torch.zeros(v, dtype=torch.int64)
            u_grid = torch.linspace(0.5 / (n_rounds * b), 1.0 - 0.5 / (n_rounds * b), n_rounds * b, device="cuda")
            for r in range(n_rounds):
                u = u_grid[r * b : (r + 1) * b].contiguous()
                toks = ops.top_p_sample(logits, temp, tp, u).cpu()
                assert set(toks.tolist()).issubset(support), f"Token outside top-p nucleus ({dtype}, B={b})"
                counts.scatter_add_(0, toks.long(), torch.ones_like(toks, dtype=torch.int64))
            emp = counts.double() / counts.sum().double()
            tv = 0.5 * (emp - ref_p).abs().sum().item()
            assert tv < 0.01, f"top_p TV={tv:.4f} >= 0.01 ({dtype}, B={b})"

        # 2. Regression: ties at M_raw (0.34935) must NOT stall into argmax!
        tie_x = torch.full((64, 1024), -10.0, dtype=dtype, device="cuda")
        tie_x[:, 100:120] = 0.34935
        tie_support = set(torch.nonzero(_exact_truncated_probs(tie_x[0], 1.0, 0.5) > 0).squeeze(-1).tolist())
        temp = torch.ones((64,), dtype=torch.float32, device="cuda")
        tp = torch.full((64,), 0.5, dtype=torch.float32, device="cuda")
        u = torch.linspace(0.01, 0.99, 64, device="cuda")
        toks = ops.top_p_sample(tie_x, temp, tp, u).cpu().tolist()
        assert set(toks).issubset(tie_support), f"Tied M_raw nucleus corrupted: {set(toks) - tie_support}"
        assert len(set(toks)) >= 8, f"Tied M_raw stalled onto argmax: {set(toks)}"

        # 3. Regression: extreme temp/scale & NaN/+inf parameters
        edge = torch.full((4, 1024), -5.0, dtype=dtype, device="cuda")
        edge[:, 0] = 10.0
        edge[:, 77] = 20.0
        # temp=1e-37 (raw*scale would overflow -> argmax must still be 77!), NaN temp -> greedy 77,
        # NaN top_p -> greedy 77, +inf temp -> uniform finite token (no NaN/hang!)
        t_edge = torch.tensor([1e-37, float("nan"), 1.0, float("inf")], dtype=torch.float32, device="cuda")
        p_edge = torch.tensor([0.95, 0.95, float("nan"), 1.0], dtype=torch.float32, device="cuda")
        u_edge = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32, device="cuda")
        got = ops.top_p_sample(edge, t_edge, p_edge, u_edge).cpu().tolist()
        assert got[:3] == [77, 77, 77], f"Extreme temp/NaN greedy failed ({dtype}): {got}"
        assert 0 <= got[3] < 1024, f"temp=+inf failed ({dtype}): {got[3]}"

    print("[PASS] top_p_sample (BF16/FP32, TV<0.01, M_raw ties, extreme temp & NaN/+inf)")


def test_top_k_top_p_sample() -> None:
    torch.manual_seed(33)
    v = 163840
    for dtype in (torch.bfloat16, torch.float32):
        # 1. Regression: all-equal 163,840-way tie with k=10, top_p=1.0 -> strictly in [0, 10)!
        for b in (4, 64):
            eq_x = torch.zeros((b, v), dtype=dtype, device="cuda")
            temp = torch.ones((b,), dtype=torch.float32, device="cuda")
            tp = torch.ones((b,), dtype=torch.float32, device="cuda")
            tk = torch.full((b,), 10, dtype=torch.int32, device="cuda")
            u = torch.linspace(0.01, 0.99, b, device="cuda")
            toks = ops.top_k_top_p_sample(eq_x, temp, tp, tk, u).cpu().tolist()
            assert all(0 <= t < 10 for t in toks), f"All-equal tie top_k=10 leaked outside [0,10): {toks}"
            assert len(set(toks)) >= min(b, 4), f"All-equal tie top_k=10 collapsed: {set(toks)}"

        # 2. Regression: large k=1000 (> 512 SMEM cap) on N(0,1) -> ZERO tokens outside exact top-1000!
        row = torch.randn((v,), dtype=dtype, device="cuda")
        sorted_idx = torch.sort(row.float(), descending=True, stable=True).indices
        exact_topk_set = set(sorted_idx[:1000].cpu().tolist())
        for b in (4, 64):
            x = row.unsqueeze(0).expand(b, v).contiguous()
            temp = torch.ones((b,), dtype=torch.float32, device="cuda")
            tp = torch.ones((b,), dtype=torch.float32, device="cuda")
            tk = torch.full((b,), 1000, dtype=torch.int32, device="cuda")
            u = torch.rand((b,), dtype=torch.float32, device="cuda")
            toks = ops.top_k_top_p_sample(x, temp, tp, tk, u).cpu().tolist()
            leaked = [t for t in toks if t not in exact_topk_set]
            assert not leaked, f"top_k=1000 leaked {len(leaked)} tokens outside exact top-1000 ({dtype}, B={b})"

        # 3. Regression: -inf masked logits with large temp must NEVER sample -inf tokens!
        masked = torch.full((4, 1024), float("-inf"), dtype=dtype, device="cuda")
        masked[:, 50:80] = 1.0
        temp = torch.full((4,), 1e37, dtype=torch.float32, device="cuda")
        tp = torch.ones((4,), dtype=torch.float32, device="cuda")
        tk = torch.full((4,), 100, dtype=torch.int32, device="cuda")
        u = torch.tensor([0.1, 0.4, 0.7, 0.95], dtype=torch.float32, device="cuda")
        toks = ops.top_k_top_p_sample(masked, temp, tp, tk, u).cpu().tolist()
        assert all(50 <= t < 80 for t in toks), f"-inf masked token sampled ({dtype}): {toks}"

        # 4. Regression: top_k=0 matches top_p_sample identically on the same u!
        x_cmp = torch.randn((8, 4096), dtype=dtype, device="cuda") * 2.0
        temp = torch.ones((8,), dtype=torch.float32, device="cuda")
        tp = torch.full((8,), 0.9, dtype=torch.float32, device="cuda")
        tk0 = torch.zeros((8,), dtype=torch.int32, device="cuda")
        u_cmp = torch.linspace(0.05, 0.95, 8, device="cuda")
        a = ops.top_p_sample(x_cmp, temp, tp, u_cmp)
        b_res = ops.top_k_top_p_sample(x_cmp, temp, tp, tk0, u_cmp)
        assert torch.equal(a, b_res), f"top_k=0 disagreed with top_p_sample ({dtype}): {a} vs {b_res}"

        # 5. Statistical TV distance check (< 0.01) for top_k_top_p_sample (Split-V & Single-CTA)
        base_tk = torch.full((v,), -20.0, dtype=dtype, device="cuda")
        top_idx = torch.tensor([19, 521, 4111, 20011, 55577, 99991, 120011, 150001, 163819, 7], device="cuda")
        top_val = torch.tensor([4.6, 4.2, 3.9, 3.5, 3.2, 2.8, 2.4, 2.0, 1.6, 1.1], dtype=dtype, device="cuda")
        base_tk[top_idx] = top_val
        for k_val, p_val in ((6, 0.95), (8, 1.0)):
            ref_p = _exact_truncated_probs(base_tk, temp=1.0, top_p=p_val, top_k=k_val)
            support = set(torch.nonzero(ref_p > 0).squeeze(-1).tolist())
            for b in (4, 64):
                logits_tk = base_tk.unsqueeze(0).expand(b, v).contiguous()
                t_tk = torch.ones((b,), dtype=torch.float32, device="cuda")
                p_tk = torch.full((b,), p_val, dtype=torch.float32, device="cuda")
                k_tk = torch.full((b,), k_val, dtype=torch.int32, device="cuda")
                n_rounds = 20000 // b
                counts = torch.zeros(v, dtype=torch.int64)
                u_grid = torch.linspace(0.5 / (n_rounds * b), 1.0 - 0.5 / (n_rounds * b), n_rounds * b, device="cuda")
                for r in range(n_rounds):
                    u_r = u_grid[r * b : (r + 1) * b].contiguous()
                    toks_r = ops.top_k_top_p_sample(logits_tk, t_tk, p_tk, k_tk, u_r).cpu()
                    assert set(toks_r.tolist()).issubset(support), (
                        f"Token outside top_k={k_val}/top_p={p_val} nucleus ({dtype}, B={b})"
                    )
                    counts.scatter_add_(0, toks_r.long(), torch.ones_like(toks_r, dtype=torch.int64))
                emp = counts.double() / counts.sum().double()
                tv = 0.5 * (emp - ref_p).abs().sum().item()
                assert tv < 0.01, f"top_k_top_p TV={tv:.4f} >= 0.01 ({dtype}, B={b}, k={k_val}, p={p_val})"

    print("[PASS] top_k_top_p_sample (fast + k=1000 exact + all-equal ties + -inf mask + k=0 parity + TV<0.01)")


def test_fail_fast_and_cuda_graph() -> None:
    dev = torch.device("cuda")
    x = torch.randn((4, 1024), dtype=torch.bfloat16, device=dev)
    t = torch.ones((4,), dtype=torch.float32, device=dev)
    p = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    k = torch.full((4,), 50, dtype=torch.int32, device=dev)
    u = torch.full((4,), 0.5, dtype=torch.float32, device=dev)

    _assert_raises(ValueError, lambda: ops.argmax_sample(x.half()), "fp16")
    _assert_raises(ValueError, lambda: ops.top_p_sample(x, 1.0, p, u), "scalar temp")  # type: ignore[arg-type]

    # CUDA Graph capture & 2 mutated replays for both Split-V (B=4) and Single-CTA (B=64)
    for b in (4, 64):
        lg = torch.randn((b, 16384), dtype=torch.bfloat16, device=dev)
        tt = torch.ones((b,), dtype=torch.float32, device=dev)
        pp = torch.full((b,), 0.95, dtype=torch.float32, device=dev)
        kk = torch.full((b,), 50, dtype=torch.int32, device=dev)
        uu = torch.full((b,), 0.3, dtype=torch.float32, device=dev)
        o_am = torch.empty((b,), dtype=torch.int32, device=dev)
        o_tp = torch.empty((b,), dtype=torch.int32, device=dev)
        o_tk = torch.empty((b,), dtype=torch.int32, device=dev)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ops.argmax_sample(lg, out=o_am)
            ops.top_p_sample(lg, tt, pp, uu, out=o_tp)
            ops.top_k_top_p_sample(lg, tt, pp, kk, uu, out=o_tk)
        torch.cuda.synchronize()

        for step in range(2):
            new_lg = torch.randn_like(lg) * (step + 1.5)
            new_u = torch.linspace(0.05 + 0.1 * step, 0.90 - 0.1 * step, b, device=dev)
            lg.copy_(new_lg)
            uu.copy_(new_u)
            o_am.fill_(-1)
            o_tp.fill_(-1)
            o_tk.fill_(-1)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(o_am, new_lg.argmax(dim=-1).to(torch.int32))
            # Verify CUDA Graph replay matches eager reference bit-for-bit AND stays in exact nucleus support!
            ref_tp = ops.top_p_sample(new_lg, tt, pp, new_u)
            ref_tk = ops.top_k_top_p_sample(new_lg, tt, pp, kk, new_u)
            assert torch.equal(o_tp, ref_tp), f"CG top_p mismatch B={b} step={step}"
            assert torch.equal(o_tk, ref_tk), f"CG top_k_top_p mismatch B={b} step={step}"
            for r in range(min(b, 8)):
                tp_probs = _exact_truncated_probs(new_lg[r], float(tt[r].item()), float(pp[r].item()))
                tk_probs = _exact_truncated_probs(
                    new_lg[r], float(tt[r].item()), float(pp[r].item()), int(kk[r].item())
                )
                assert tp_probs[int(o_tp[r].item())] > 0.0, f"CG top_p token outside nucleus B={b} row={r}"
                assert tk_probs[int(o_tk[r].item())] > 0.0, f"CG top_k_top_p token outside nucleus B={b} row={r}"

    assert "cutlass" not in sys.modules
    print("[PASS] Sampling fail-fast + Split-V & Single-CTA CUDA Graph (exact ref parity, zero cutlass)")


def test_prime_vocab_and_aux_stream_stress() -> None:
    """Verify fail-fast on unaligned prime V, exact parity on prime-multiple aligned V & prime B
    across argmax/top_p/top_k_top_p (BF16 & FP32), and high-priority aux_stream stress."""
    torch.manual_seed(44)
    dev = torch.device("cuda")
    for dtype, vec in ((torch.bfloat16, 8), (torch.float32, 4)):
        # Unaligned prime V must fail-fast with ValueError
        for bad_v in (17, 257, 16411):
            xb = torch.randn((3, bad_v), dtype=dtype, device=dev)
            tb = torch.ones((3,), dtype=torch.float32, device=dev)
            pb = torch.full((3,), 0.9, dtype=torch.float32, device=dev)
            kb = torch.full((3,), 8, dtype=torch.int32, device=dev)
            ub = torch.full((3,), 0.5, dtype=torch.float32, device=dev)
            _assert_raises(ValueError, lambda: ops.argmax_sample(xb), f"unaligned prime V={bad_v} {dtype}")
            _assert_raises(ValueError, lambda: ops.top_p_sample(xb, tb, pb, ub), f"unaligned prime V={bad_v} {dtype}")
            _assert_raises(ValueError, lambda: ops.top_k_top_p_sample(xb, tb, pb, kb, ub), f"unaligned prime V={bad_v} {dtype}")

        # Prime-multiple aligned V (vec * prime) with prime B (both Split-V and Single-CTA)
        for b, prime_mult in ((3, 3), (7, 37), (5, 509), (13, 2053), (65, 8191)):
            v = vec * prime_mult
            x = torch.randn((b, v), dtype=dtype, device=dev) * 2.5
            t = torch.ones((b,), dtype=torch.float32, device=dev)
            p = torch.full((b,), 0.9, dtype=torch.float32, device=dev)
            k = torch.full((b,), min(10, v), dtype=torch.int32, device=dev)
            u = torch.linspace(0.05, 0.95, b, device=dev)

            am = ops.argmax_sample(x)
            assert torch.equal(am, x.argmax(dim=-1).to(torch.int32)), f"prime argmax {dtype} B={b} V={v}"
            tp_out = ops.top_p_sample(x, t, p, u).cpu().tolist()
            tk_out = ops.top_k_top_p_sample(x, t, p, k, u).cpu().tolist()
            for r in range(min(b, 5)):
                assert _exact_truncated_probs(x[r], 1.0, 0.9)[tp_out[r]] > 0.0, f"prime top_p {dtype} V={v}"
                assert _exact_truncated_probs(x[r], 1.0, 0.9, min(10, v))[tk_out[r]] > 0.0, f"prime top_k {dtype} V={v}"

    # Concurrent high-priority aux_stream stress
    main_stream = torch.cuda.Stream()
    aux_stream = torch.cuda.Stream(priority=-1)
    a_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
    b_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
    x_s = torch.randn((16, 16424), dtype=torch.bfloat16, device=dev) * 2.0
    t_s = torch.ones((16,), dtype=torch.float32, device=dev)
    p_s = torch.full((16,), 0.95, dtype=torch.float32, device=dev)
    k_s = torch.full((16,), 32, dtype=torch.int32, device=dev)
    u_s = torch.linspace(0.05, 0.95, 16, device=dev)
    ref_am = ops.argmax_sample(x_s)
    ref_tp = ops.top_p_sample(x_s, t_s, p_s, u_s)
    ref_tk = ops.top_k_top_p_sample(x_s, t_s, p_s, k_s, u_s)
    torch.cuda.synchronize()

    for _ in range(12):
        with torch.cuda.stream(aux_stream):
            _ = torch.matmul(a_aux, b_aux)
        with torch.cuda.stream(main_stream):
            g_am = ops.argmax_sample(x_s)
            g_tp = ops.top_p_sample(x_s, t_s, p_s, u_s)
            g_tk = ops.top_k_top_p_sample(x_s, t_s, p_s, k_s, u_s)
    torch.cuda.synchronize()
    assert torch.equal(g_am, ref_am)
    assert torch.equal(g_tp, ref_tp)
    assert torch.equal(g_tk, ref_tk)
    print("[PASS] Prime V (fail-fast + aligned prime-multiple) + high-priority aux_stream stress")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_argmax_sample()
    test_top_p_sample()
    test_top_k_top_p_sample()
    test_fail_fast_and_cuda_graph()
    test_prime_vocab_and_aux_stream_stress()
    print("ALL SAMPLING AOT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
