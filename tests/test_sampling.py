"""Comprehensive GPU verification suite for SM100/SM103 CuTe DSL AOT sampling kernels.

Tests:
  1. Zero-`cutlass` runtime execution from precompiled standalone AOT `.so` (TVM-FFI ABI)
     + fail-fast behavior with zero silent fallback.
  2. `argmax_sample` (BF16 & FP32): exact match vs PyTorch on V=163840 and V=128256,
     B in {0, 1, 4, 8, 16, 32, 64, 128, 256}, all-NaN / mixed-NaN safety, exact
     lowest-index tie-breaking (including -0.0 vs +0.0 and +inf), and counter self-reset.
  3. `top_p_sample` & `top_k_top_p_sample` (BF16 & FP32):
     - `top_p -> 0` / sharp logits / `temp <= 0` recovers exact argmax.
     - `top_p = 0.95, temp = 1.0` produces tokens strictly inside the exact top-p
       nucleus set and matches exact truncated categorical probabilities over 20,000
       draws (TV distance < 0.01 and chi-square goodness-of-fit).
     - Adversarial distributions: flat Gaussian, all-equal uniform ties, mixed/all NaNs.
     - Both Split-V (small B) and Single-CTA (large B) paths verified.
  4. CUDA Graph capture & replay (2 mutated replay steps) for both Split-V and
     Single-CTA batch sizes, verifying exact numerical match and counter stability.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Optional

import torch

import laoyao_ops as ops
from laoyao_ops._core.loader import clear_loader_cache
from laoyao_ops._core.workspace import get_typed_workspace

_ARGMAX_WS_COUNTERS_ELEMS = 512
_TOPP_WS_COUNTERS_ELEMS = 512


class SamplingRuntime:
    """Thin test adapter calling the public `laoyao_ops` sampling APIs."""

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)

    @property
    def argmax_counters(self) -> torch.Tensor:
        return get_typed_workspace(
            "sampling_argmax_counters", _ARGMAX_WS_COUNTERS_ELEMS, torch.int32, self.device, zero_init=True
        )

    @property
    def topp_counters(self) -> torch.Tensor:
        return get_typed_workspace(
            "sampling_topp_counters", _TOPP_WS_COUNTERS_ELEMS, torch.int32, self.device, zero_init=True
        )

    def argmax_sample(
        self,
        logits: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return ops.argmax_sample(logits, out=out)

    def top_p_sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_p: torch.Tensor,
        uniform_rand: torch.Tensor,
        top_k: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if top_k is None:
            return ops.top_p_sample(logits, temperatures, top_p, uniform_rand, out=out)
        return ops.top_k_top_p_sample(logits, temperatures, top_p, top_k, uniform_rand, out=out)


# ---------------------------------------------------------------------------
# Pure PyTorch Reference Math
# ---------------------------------------------------------------------------


def argmax_ref(logits: torch.Tensor) -> torch.Tensor:
    """Deterministic NaN-safe argmax reference (NaNs -> -inf, lowest index wins ties)."""
    if logits.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int32, device=logits.device)
    clean = torch.where(torch.isnan(logits), torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device), logits)
    # PyTorch argmax breaks ties by lowest index.
    return clean.argmax(dim=-1).to(torch.int32)


def exact_nucleus_probs_ref(
    row_logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int = 0,
) -> tuple[torch.Tensor, set[int]]:
    """Compute exact FP64 truncated top-(k+)p distribution & nucleus index set for one 1D row."""
    V = row_logits.shape[0]
    x = row_logits.detach().to(torch.float64).cpu()
    x = torch.where(torch.isnan(x), torch.tensor(float("-inf"), dtype=torch.float64), x)

    if temperature <= 0.0 or top_p <= 0.0 or top_k == 1 or torch.all(x == float("-inf")):
        idx = int(torch.argmax(x).item()) if not torch.all(x == float("-inf")) else 0
        probs = torch.zeros((V,), dtype=torch.float64)
        probs[idx] = 1.0
        return probs, {idx}

    scaled = x / float(temperature)
    # Stable descending sort with deterministic ascending-index tie break
    # PyTorch stable=True preserves original ascending index order on equal values.
    sorted_vals, sorted_idx = torch.sort(scaled, descending=True, stable=True)

    valid_mask = sorted_vals > float("-inf")
    if top_k > 0 and top_k < V:
        k_mask = torch.arange(V) < top_k
        keep_mask = valid_mask & k_mask
    else:
        keep_mask = valid_mask

    kept_vals = torch.where(keep_mask, sorted_vals, torch.tensor(float("-inf"), dtype=torch.float64))
    m = kept_vals[0]
    exps = torch.where(keep_mask, torch.exp(kept_vals - m), torch.zeros_like(kept_vals))
    probs_sorted = exps / exps.sum()

    if top_p < 1.0:
        cdf = torch.cumsum(probs_sorted, dim=0)
        # Smallest prefix with cdf >= top_p (always keep index 0)
        exceed = torch.nonzero(cdf >= float(top_p), as_tuple=False)
        cutoff = int(exceed[0].item()) + 1 if exceed.numel() > 0 else int(keep_mask.sum().item())
        cutoff = max(1, cutoff)
        nucleus_mask = torch.arange(V) < cutoff
        probs_sorted = torch.where(nucleus_mask, probs_sorted, torch.zeros_like(probs_sorted))

    probs_sorted = probs_sorted / probs_sorted.sum()
    full_probs = torch.zeros((V,), dtype=torch.float64)
    full_probs.scatter_(0, sorted_idx, probs_sorted)
    nucleus_set = set(sorted_idx[probs_sorted > 0].tolist())
    return full_probs, nucleus_set


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


def test_zero_cutlass_and_fail_fast(rt: SamplingRuntime) -> None:
    """Verify AOT `.so` loads & runs without importing `cutlass`, and fails fast if missing."""
    x = torch.randn((4, 163840), dtype=torch.bfloat16, device="cuda")
    out = rt.argmax_sample(x)
    torch.cuda.synchronize()
    assert torch.equal(out, argmax_ref(x))
    assert "cutlass" not in sys.modules, "Runtime AOT sampling MUST NOT import cutlass!"

    # Fail-fast check when AOT bundle directory is missing (zero silent fallback)
    prev = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/laoyao_ops_sampling_test"
    clear_loader_cache()
    try:
        raised = False
        try:
            rt.argmax_sample(x)
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError on missing AOT bundle (no silent fallback)"
    finally:
        if prev is None:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        else:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = prev
        clear_loader_cache()

    assert "cutlass" not in sys.modules
    print("[PASS] zero-cutlass runtime loading & fail-fast verification")


def test_argmax_exactness_nan_and_ties(rt: SamplingRuntime) -> None:
    """Test argmax_sample across V={163840, 128256}, B={0..256}, BF16/FP32, NaNs, and ties."""
    torch.manual_seed(202601)
    for dtype in (torch.bfloat16, torch.float32):
        for V in (163840, 128256, 2048):
            for B in (0, 1, 4, 8, 16, 32, 64, 128, 256):
                if V == 2048 and B > 64:
                    continue
                logits = torch.randn((B, V), dtype=dtype, device="cuda") * 5.0
                got = rt.argmax_sample(logits)
                ref = argmax_ref(logits)
                assert got.dtype == torch.int32 and got.shape == (B,)
                assert torch.equal(got, ref), f"argmax mismatch dtype={dtype} B={B} V={V}"
                # Verify self-resetting counters are back to zero
                assert int(rt.argmax_counters.abs().max().item()) == 0, (
                    f"argmax counters not reset after dtype={dtype} B={B} V={V}"
                )

        # NaN injection & exact tie-breaking tests on V=163840 across both small-B (Split-V) and large-B (S=1)
        for B in (8, 128):
            V = 163840
            logits = torch.randn((B, V), dtype=dtype, device="cuda")
            # Row 0: all NaN -> must return 0 (in bounds, deterministic, no crash)
            logits[0, :] = float("nan")
            # Row 1: mixed NaNs (90% NaN, single finite at V-1)
            logits[1, :] = float("nan")
            logits[1, V - 1] = -1000.0
            # Row 2: NaN at index 0, -inf everywhere else -> index 0 wins (-inf tie)
            logits[2, :] = float("-inf")
            logits[2, 0] = float("nan")
            # Row 3: exact ties spanning multiple Split-V chunks -> lowest index wins
            logits[3, :] = -10.0
            tie_val = 7.5
            for idx in (13, 14, 4096, 81920, 163839):
                logits[3, idx] = tie_val
            logits[3, 0] = float("nan")
            logits[3, 12] = float("nan")
            # Row 4: ties within the same 128-bit vector
            logits[4, :] = -50.0
            logits[4, 1024 + 3] = 3.25
            logits[4, 1024 + 5] = 3.25
            logits[4, 1024 + 7] = 3.25
            # Row 5: -0.0 vs +0.0 tie breaking (lowest index wins regardless of sign of zero)
            logits[5, :] = -1.0
            logits[5, 500] = -0.0
            logits[5, 501] = +0.0
            # Row 6: +inf ties -> lowest index wins
            logits[6, :] = 100.0
            logits[6, 99999] = float("inf")
            logits[6, 12345] = float("inf")
            # Row 7: all -inf -> index 0
            logits[7, :] = float("-inf")

            got = rt.argmax_sample(logits)
            ref = argmax_ref(logits)
            assert torch.equal(got, ref), (
                f"NaN/tie argmax mismatch dtype={dtype} B={B}: "
                f"got={got[:8].tolist()} ref={ref[:8].tolist()}"
            )
            assert got[0].item() == 0
            assert got[1].item() == V - 1
            assert got[2].item() == 0
            assert got[3].item() == 13
            assert got[4].item() == 1027
            assert got[5].item() == 500
            assert got[6].item() == 12345
            assert got[7].item() == 0

    print("[PASS] argmax_sample (V=163840/128256, B=0..256, BF16/FP32, NaNs & ties)")


def test_top_p_argmax_limit_and_nan_safety(rt: SamplingRuntime) -> None:
    """Verify top_p->0 / sharp logits / temp<=0 recovers exact argmax, and NaNs are never sampled."""
    torch.manual_seed(202602)
    V = 163840

    for dtype in (torch.bfloat16, torch.float32):
        # Test B=0 early return
        empty_l = torch.empty((0, V), dtype=dtype, device="cuda")
        empty_f = torch.empty((0,), dtype=torch.float32, device="cuda")
        out0 = rt.top_p_sample(empty_l, empty_f, empty_f, empty_f)
        assert out0.shape == (0,) and out0.dtype == torch.int32

        for B in (1, 4, 16, 64, 128):
            logits = torch.randn((B, V), dtype=dtype, device="cuda") * 2.0
            # Inject mixed NaNs into every row (20% of vocab)
            nan_mask = torch.rand((B, V), device="cuda") < 0.2
            logits = logits.masked_fill(nan_mask, float("nan"))
            ref_am = argmax_ref(logits)

            # 1) top_p -> 0 (1e-6) must recover exact argmax for arbitrary uniform_rand
            temps = torch.ones((B,), dtype=torch.float32, device="cuda")
            top_p_tiny = torch.full((B,), 1e-6, dtype=torch.float32, device="cuda")
            u = torch.rand((B,), dtype=torch.float32, device="cuda")
            got = rt.top_p_sample(logits, temps, top_p_tiny, u)
            assert torch.equal(got, ref_am), f"top_p=1e-6 != argmax (dtype={dtype}, B={B})"

            # 2) temp = 0.0 greedy mode must recover exact argmax
            temps_zero = torch.zeros((B,), dtype=torch.float32, device="cuda")
            top_p_95 = torch.full((B,), 0.95, dtype=torch.float32, device="cuda")
            got_g = rt.top_p_sample(logits, temps_zero, top_p_95, u)
            assert torch.equal(got_g, ref_am), f"temp=0 != argmax (dtype={dtype}, B={B})"

            # 3) Very sharp logits with top_p=0.95, temp=1.0 -> top-1 prob > 0.999 -> exact argmax
            sharp = logits.clone()
            targets = torch.randint(0, V, (B,), device="cuda")
            sharp[torch.arange(B, device="cuda"), targets] = 40.0
            got_s = rt.top_p_sample(sharp, temps, top_p_95, u)
            assert torch.equal(got_s, targets.to(torch.int32)), f"sharp top_p != target (dtype={dtype}, B={B})"

            # 4) Mixed NaNs at temp=1.0, top_p=0.95: NaN positions must NEVER be sampled
            got_n = rt.top_p_sample(logits, temps, top_p_95, u)
            sampled_vals = logits[torch.arange(B, device="cuda"), got_n.long()]
            assert not torch.isnan(sampled_vals).any(), f"NaN token was sampled! (dtype={dtype}, B={B})"

        # 5) All-NaN & single-valid-token rows (both Split-V B=4 and Single-CTA B=128)
        for B in (4, 128):
            logits = torch.full((B, V), float("nan"), dtype=dtype, device="cuda")
            # Row 0: all NaN -> must return 0
            # Row 1: single valid token at index V-7 surrounded by NaNs
            logits[1, V - 7] = -3.5
            # Row 2: 2 valid tokens + rest NaNs
            logits[2, 100] = 5.0
            logits[2, 200] = 5.0
            # Row 3: all -inf -> must return 0
            logits[3, :] = float("-inf")
            temps = torch.ones((B,), dtype=torch.float32, device="cuda")
            top_p = torch.full((B,), 0.95, dtype=torch.float32, device="cuda")
            u = torch.full((B,), 0.73, dtype=torch.float32, device="cuda")
            got = rt.top_p_sample(logits, temps, top_p, u)
            assert got[0].item() == 0, f"all-NaN row returned {got[0].item()}"
            assert got[1].item() == V - 7, f"single-valid row returned {got[1].item()}"
            assert got[2].item() in (100, 200), f"2-valid row returned {got[2].item()}"
            assert got[3].item() == 0, f"all -inf row returned {got[3].item()}"
            assert int(rt.topp_counters.abs().max().item()) == 0

    print("[PASS] top_p_sample argmax limits, sharp logits & NaN-safety (BF16/FP32, Split-V & Single-CTA)")


def test_top_p_nucleus_and_distribution_20k(rt: SamplingRuntime) -> None:
    """Verify exact nucleus membership & empirical distribution over 20,000 draws (TV < 0.01 & chi-square)."""
    V = 163840
    N_DRAWS = 20000

    # Construct 4 distinct test distributions covering:
    #   (a) Realistic Kimi-style peaked LLM logits (nucleus ~15 tokens, temp=1.0, top_p=0.95)
    #   (b) Multi-modal with exact duplicate logits right on the top-p boundary (tests border sorting + tie-break!)
    #   (c) Moderate entropy with temperature=0.7, top_p=0.95
    #   (d) Top-k + Top-p combined (top_k=12, top_p=0.95)
    #   (e) Uniform all-equal row (163840-way exact tie! tests multi-level radix refinement!)
    torch.manual_seed(202603)

    # Distribution A: realistic LLM logits (~20 tokens in nucleus, background noise suppressed)
    base_a = torch.full((V,), -12.0, dtype=torch.float32, device="cuda")
    # Put 30 meaningful tokens scattered across the full 163840 vocab (crosses Split-V chunks!)
    idx_a = torch.linspace(17, V - 23, 30, dtype=torch.long, device="cuda")
    vals_a = torch.tensor(
        [
            4.2, 3.8, 3.5, 3.2, 2.9, 2.7, 2.5, 2.3, 2.1, 1.9,
            1.7, 1.5, 1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.1, -0.1,
            -0.3, -0.5, -0.8, -1.0, -1.3, -1.6, -2.0, -2.5, -3.0, -4.0,
        ],
        dtype=torch.float32,
        device="cuda",
    )
    base_a[idx_a] = vals_a
    # Also inject 5,000 NaNs into background positions!
    base_a[1000:6000] = float("nan")

    # Distribution B: tied logits straddling top_p=0.95 boundary
    base_b = torch.full((V,), -20.0, dtype=torch.float32, device="cuda")
    base_b[5] = 3.0
    base_b[50000] = 2.5
    # 10 exact ties at 1.0 scattered across vocab
    tie_indices = [100, 10000, 20000, 40000, 60000, 80000, 100000, 120000, 140000, 160000]
    for ti in tie_indices:
        base_b[ti] = 1.0

    for dtype in (torch.bfloat16, torch.float32):
        row_a = base_a.to(dtype)
        row_b = base_b.to(dtype)

        # Test BOTH Split-V (batch_chunk=16 < 64) AND Single-CTA (batch_chunk=100 >= 64)!
        for label, row_1d, temp, p_val, k_val, chunk_b in [
            ("peaked_splitV", row_a, 1.0, 0.95, 0, 16),
            ("peaked_singleCTA", row_a, 1.0, 0.95, 0, 100),
            ("peaked_temp07_singleCTA", row_a, 0.7, 0.95, 0, 100),
            ("border_ties_splitV", row_b, 1.0, 0.95, 0, 16),
            ("border_ties_singleCTA", row_b, 1.0, 0.95, 0, 100),
            ("topk12_topp95_splitV", row_a, 1.0, 0.95, 12, 16),
            ("topk12_topp95_singleCTA", row_a, 1.0, 0.95, 12, 100),
        ]:
            ref_probs, nucleus_set = exact_nucleus_probs_ref(row_1d, temp, p_val, top_k=k_val)
            logits_b = row_1d.unsqueeze(0).expand(chunk_b, V).contiguous()
            temps_b = torch.full((chunk_b,), temp, dtype=torch.float32, device="cuda")
            p_b = torch.full((chunk_b,), p_val, dtype=torch.float32, device="cuda")
            k_b = torch.full((chunk_b,), k_val, dtype=torch.int32, device="cuda") if k_val > 0 else None

            # 1) 20,000 stratified uniform draws (exact zero-bias check: TV < 0.005!)
            u_strat = (torch.arange(N_DRAWS, dtype=torch.float32, device="cuda") + 0.5) / float(N_DRAWS)
            counts_s = torch.zeros((V,), dtype=torch.int64)
            for start in range(0, N_DRAWS, chunk_b):
                u_s = u_strat[start : start + chunk_b]
                bc = u_s.shape[0]
                toks_s = rt.top_p_sample(
                    logits_b[:bc], temps_b[:bc], p_b[:bc], u_s, top_k=k_b[:bc] if k_b is not None else None
                ).cpu()
                for t in toks_s.tolist():
                    assert t in nucleus_set, (
                        f"[{dtype} {label} strat] sampled token {t} OUTSIDE exact nucleus set"
                    )
                    counts_s[t] += 1
            emp_s = counts_s.to(torch.float64) / float(N_DRAWS)
            tv_strat = 0.5 * torch.abs(emp_s - ref_probs).sum().item()
            assert tv_strat < 0.005, f"[{dtype} {label}] stratified TV={tv_strat:.5f} >= 0.005!"

            # 2) 40,000 IID random draws (Monte Carlo TV < 0.01 + chi-square goodness-of-fit!)
            N_IID = 40000
            n_iters = (N_IID + chunk_b - 1) // chunk_b
            gen = torch.Generator(device="cuda").manual_seed(12345)
            counts = torch.zeros((V,), dtype=torch.int64)
            total = 0
            for _ in range(n_iters):
                u = torch.rand((chunk_b,), generator=gen, dtype=torch.float32, device="cuda")
                toks = rt.top_p_sample(logits_b, temps_b, p_b, u, top_k=k_b).cpu()
                for t in toks.tolist():
                    if total < N_IID:
                        assert t in nucleus_set, (
                            f"[{dtype} {label}] sampled token {t} OUTSIDE exact nucleus set "
                            f"(size={len(nucleus_set)}, ref_prob={ref_probs[t].item():.6g})"
                        )
                        counts[t] += 1
                        total += 1

            emp_probs = counts.to(torch.float64) / float(N_IID)
            tv_dist = 0.5 * torch.abs(emp_probs - ref_probs).sum().item()

            # Chi-square statistic over tokens with expected count >= 5
            chi2 = 0.0
            dof = 0
            for tok in nucleus_set:
                exp_c = ref_probs[tok].item() * N_IID
                if exp_c >= 5.0:
                    obs_c = float(counts[tok].item())
                    chi2 += (obs_c - exp_c) ** 2 / exp_c
                    dof += 1
            dof = max(1, dof - 1)
            chi2_limit = dof + 6.0 * math.sqrt(2.0 * dof) + 15.0

            print(
                f"  [{str(dtype).split('.')[-1]:>8} | {label:>24}] "
                f"|S|={len(nucleus_set):2d}, TV_20k_strat={tv_strat:.5f}, TV_40k_iid={tv_dist:.5f}, "
                f"chi2={chi2:.2f}/{dof} (lim={chi2_limit:.1f})"
            )
            assert tv_dist < 0.01, f"[{dtype} {label}] IID TV distance {tv_dist:.5f} >= 0.01!"
            assert chi2 < chi2_limit, f"[{dtype} {label}] chi2={chi2:.2f} exceeded {chi2_limit:.1f}!"

        # Also test adversarial all-equal uniform row (163840-way tie!) with top_p=0.25!
        for B_test in (4, 128):
            uni_logits = torch.zeros((B_test, V), dtype=dtype, device="cuda")
            temps_u = torch.ones((B_test,), dtype=torch.float32, device="cuda")
            p_u = torch.full((B_test,), 0.25, dtype=torch.float32, device="cuda")
            u_vals = torch.linspace(0.0, 0.999, B_test, dtype=torch.float32, device="cuda")
            got_u = rt.top_p_sample(uni_logits, temps_u, p_u, u_vals).cpu()
            expected_cap = int(math.ceil(0.25 * V))
            for idx_r, tok in enumerate(got_u.tolist()):
                assert 0 <= tok < expected_cap, (
                    f"Uniform tie row (B={B_test}, dtype={dtype}) sampled {tok} >= {expected_cap}"
                )

    print("[PASS] top_p_sample & top_k_top_p_sample exact nucleus + 20K distribution (TV < 0.01, chi2, uniform ties)")


def test_cuda_graph_capture_and_replay(rt: SamplingRuntime) -> None:
    """Verify CUDA Graph capture + 2 mutated replay steps for both Split-V and Single-CTA paths."""
    torch.manual_seed(202604)
    V = 163840

    for dtype in (torch.bfloat16, torch.float32):
        for B in (8, 128):
            logits = torch.randn((B, V), dtype=dtype, device="cuda") * 2.0
            temps = torch.ones((B,), dtype=torch.float32, device="cuda")
            top_p = torch.full((B,), 0.95, dtype=torch.float32, device="cuda")
            u_rand = torch.rand((B,), dtype=torch.float32, device="cuda")
            out_am = torch.empty((B,), dtype=torch.int32, device="cuda")
            out_tp = torch.empty((B,), dtype=torch.int32, device="cuda")

            g_stream = torch.cuda.Stream()
            with torch.cuda.stream(g_stream):
                for _ in range(2):
                    rt.argmax_sample(logits, out=out_am)
                    rt.top_p_sample(logits, temps, top_p, u_rand, out=out_tp)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=g_stream):
                rt.argmax_sample(logits, out=out_am)
                rt.top_p_sample(logits, temps, top_p, u_rand, out=out_tp)
            torch.cuda.synchronize()

            for step in range(2):
                new_logits = torch.randn((B, V), dtype=dtype, device="cuda") * (2.0 + step)
                # Inject NaNs on row 0 and sharp peak on row 1 to verify mutation takes effect!
                new_logits[0, :1000] = float("nan")
                peak_idx = 50000 + step * 12345
                new_logits[1, peak_idx] = 50.0
                new_u = torch.rand((B,), dtype=torch.float32, device="cuda")
                new_p = torch.full((B,), 0.95 if step == 0 else 0.85, dtype=torch.float32, device="cuda")

                logits.copy_(new_logits)
                u_rand.copy_(new_u)
                top_p.copy_(new_p)

                graph.replay()
                torch.cuda.synchronize()

                # Verify exact match vs eager execution on the mutated tensors
                eager_am = rt.argmax_sample(new_logits)
                eager_tp = rt.top_p_sample(new_logits, temps, new_p, new_u)
                torch.cuda.synchronize()

                assert torch.equal(out_am, argmax_ref(new_logits)), (
                    f"Graph replay step {step} argmax mismatch (dtype={dtype}, B={B})"
                )
                assert torch.equal(out_am, eager_am), (
                    f"Graph replay step {step} argmax != eager (dtype={dtype}, B={B})"
                )
                assert torch.equal(out_tp, eager_tp), (
                    f"Graph replay step {step} top_p != eager (dtype={dtype}, B={B})"
                )
                assert out_tp[1].item() == peak_idx
                assert not torch.isnan(new_logits[0, out_tp[0].long()]).item()
                assert int(rt.argmax_counters.abs().max().item()) == 0
                assert int(rt.topp_counters.abs().max().item()) == 0

    assert "cutlass" not in sys.modules, "cutlass must still never be imported!"
    print("[PASS] CUDA Graph capture & 2 mutated replay steps (BF16/FP32, Split-V & Single-CTA)")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for sampling tests")

    rt = SamplingRuntime("cuda")
    test_zero_cutlass_and_fail_fast(rt)
    test_argmax_exactness_nan_and_ties(rt)
    test_top_p_argmax_limit_and_nan_safety(rt)
    test_top_p_nucleus_and_distribution_20k(rt)
    test_cuda_graph_capture_and_replay(rt)
    print("ALL SAMPLING AOT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
