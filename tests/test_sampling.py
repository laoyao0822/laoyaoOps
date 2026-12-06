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

    print("[PASS] top_k_top_p_sample (fast + k=1000 exact + all-equal ties + -inf mask + k=0 parity)")


def test_fail_fast_and_cuda_graph() -> None:
    dev = torch.device("cuda")
    x = torch.randn((4, 1024), dtype=torch.bfloat16, device=dev)
    t = torch.ones((4,), dtype=torch.float32, device=dev)
    p = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    k = torch.full((4,), 50, dtype=torch.int32, device=dev)
    u = torch.full((4,), 0.5, dtype=torch.float32, device=dev)

    _assert_raises(ValueError, lambda: ops.argmax_sample(x.half()), "fp16")
    _assert_raises(ValueError, lambda: ops.top_p_sample(x, 1.0, p, u), "scalar temp")  # type: ignore[arg-type]
    _assert_raises(ValueError, lambda: ops.argmax_sample(x, out=x.view(-1).view(torch.int32)[:4]), "out overlap")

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
            lg.copy_(new_lg)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(o_am, new_lg.argmax(dim=-1).to(torch.int32))
            assert ((o_tp >= 0) & (o_tp < 16384)).all()
            assert ((o_tk >= 0) & (o_tk < 16384)).all()

    assert "cutlass" not in sys.modules
    print("[PASS] Sampling fail-fast + Split-V & Single-CTA CUDA Graph (zero cutlass)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    test_argmax_sample()
    test_top_p_sample()
    test_top_k_top_p_sample()
    test_fail_fast_and_cuda_graph()
    print("ALL SAMPLING AOT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
