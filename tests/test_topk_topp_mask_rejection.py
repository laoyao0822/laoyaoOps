"""Tests for `top_k_top_p_mask_logits` and `dspark_rejection_sample(..., top_k, top_p)`.

Covers:
1. Exact parity of `top_k_top_p_mask_logits` vs `top_k_top_p_mask_logits_ref` across
   BF16/FP32, 2D/3D, Split-V/Single-CTA, out-of-place/in-place, strided views,
   top-k only, top-p only, combined, mixed greedy/stochastic, ties, NaNs, +/-inf,
   -0.0/+0.0, dense FP32 low-16-bit collisions, and coarse-slot misses.
2. Parity vs vLLM's `apply_top_k_top_p_pytorch` on non-tied & tied inputs.
3. `dspark_rejection_sample(mode="logits", top_k=..., top_p=...)` deterministic parity,
   critical `-inf` edge cases (draft masked -> reject; top_k=1 -> only surviving token;
   degenerate all-zero residual -> never samples `-inf` token), and Monte Carlo TV < 0.02
   with zero out-of-support tokens.
4. Fail-fast contract enforcement, CUDA Graph capture + mutated replay, zero `cutlass` import.
"""

from __future__ import annotations

import sys
from typing import Optional

import pytest
import torch

from laoyao_ops.api.sampling import (
    dspark_rejection_sample,
    gumbel_noised_argmax,
    top_k_top_p_mask_logits,
)
from laoyao_ops.kernels.ref.dspark_sampling import (
    dspark_rejection_sample_ref,
    top_k_top_p_mask_logits_ref,
)


def _vllm_apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: Optional[torch.Tensor],
    p: Optional[torch.Tensor],
) -> torch.Tensor:
    """Exact copy of `vllm/v1/sample/ops/topk_topp_sampler.py:apply_top_k_top_p_pytorch`."""
    out = logits.clone()
    if p is None and k is None:
        return out
    logits_sort, logits_idx = out.sort(dim=-1, descending=False)
    if k is not None:
        top_k_mask = logits_sort.size(1) - k.to(torch.long)
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))
    if p is not None:
        probs_sort = logits_sort.softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))
    return out.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def _assert_masked_logits_exact(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert got.dtype == ref.dtype and got.shape == ref.shape, (
        f"{label}: metadata mismatch {got.dtype}/{got.shape} vs {ref.dtype}/{ref.shape}"
    )
    assert not torch.isnan(got).any(), f"{label}: unexpected NaN in output"
    got_neginf = torch.isneginf(got)
    ref_neginf = torch.isneginf(ref)
    if not torch.equal(got_neginf, ref_neginf):
        diff = torch.nonzero(got_neginf != ref_neginf, as_tuple=False)
        idx = tuple(diff[0].tolist())
        raise AssertionError(
            f"{label}: mask mismatch at {diff.shape[0]} positions; first={idx} "
            f"got={got[idx].item()} ref={ref[idx].item()}"
        )
    # Surviving values must be bit-identical (preserves exact original unscaled logits).
    surv = ~ref_neginf
    if surv.any():
        assert torch.equal(got[surv], ref[surv]), f"{label}: surviving value mismatch"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_topk_topp_mask_logits_shapes_and_modes(dtype: torch.dtype) -> None:
    torch.manual_seed(101 if dtype == torch.bfloat16 else 202)
    dev = torch.device("cuda")

    # Covers Single-CTA (small V & N>=128), Split-V (N<128, V>=8192), odd V, 2D & 3D.
    shapes = [
        (4, 1),
        (6, 7),
        (8, 513),
        (5, 4099),
        (4, 8193),       # Split-V odd V
        (8, 16384),      # Split-V
        (2, 8, 163840),  # 3D DSpark hot shape (Split-V, N=16)
        (160, 4096),     # Single-CTA N>=128
        (16, 8, 16384),  # 3D Single-CTA N=128
    ]

    for shape in shapes:
        b = shape[0]
        v = shape[-1]
        logits = torch.randn(shape, dtype=dtype, device=dev) * 2.5
        logits_orig = logits.clone()

        k_vals = torch.tensor(
            [1, min(5, v), min(50, v), 0, v, v + 10, -3, min(17, v)][:b],
            dtype=torch.int32,
            device=dev,
        )
        if k_vals.numel() < b:
            extra = torch.randint(0, min(v + 5, 128), (b - k_vals.numel(),), dtype=torch.int32, device=dev)
            k_vals = torch.cat((k_vals, extra))

        p_base = [0.9, 0.5, 0.1, 1.0, 1.5, 0.0, -0.2, float("nan")]
        p_vals = torch.tensor(
            [p_base[i % len(p_base)] for i in range(b)], dtype=torch.float32, device=dev
        )
        t_base = [0.7, 1.0, 1.8, 0.0, -0.5, float("nan"), 0.4, 2.5]
        temps = torch.tensor(
            [t_base[i % len(t_base)] for i in range(b)], dtype=torch.float32, device=dev
        )

        # 1. Top-K only
        got = top_k_top_p_mask_logits(logits, top_k=k_vals)
        ref = top_k_top_p_mask_logits_ref(logits, top_k=k_vals)
        _assert_masked_logits_exact(got, ref, f"topk-only {dtype} {shape}")
        assert torch.equal(logits, logits_orig), "out-of-place mutated input!"

        # 2. Top-P only
        got = top_k_top_p_mask_logits(logits, top_p=p_vals)
        ref = top_k_top_p_mask_logits_ref(logits, top_p=p_vals)
        _assert_masked_logits_exact(got, ref, f"topp-only {dtype} {shape}")

        # 3. Combined Top-K + Top-P without temperatures
        got = top_k_top_p_mask_logits(logits, top_k=k_vals, top_p=p_vals)
        ref = top_k_top_p_mask_logits_ref(logits, top_k=k_vals, top_p=p_vals)
        _assert_masked_logits_exact(got, ref, f"combined-notemp {dtype} {shape}")

        # 4. Combined Top-K + Top-P WITH temperatures (mixed greedy & stochastic)
        got = top_k_top_p_mask_logits(logits, top_k=k_vals, top_p=p_vals, temperatures=temps)
        ref = top_k_top_p_mask_logits_ref(logits, top_k=k_vals, top_p=p_vals, temperatures=temps)
        _assert_masked_logits_exact(got, ref, f"combined-temp {dtype} {shape}")

        # 5. In-place (out=logits) matches out-of-place bit-for-bit
        inp_copy = logits.clone()
        got_ip = top_k_top_p_mask_logits(
            inp_copy, top_k=k_vals, top_p=p_vals, temperatures=temps, out=inp_copy
        )
        assert got_ip.data_ptr() == inp_copy.data_ptr()
        _assert_masked_logits_exact(got_ip, ref, f"in-place {dtype} {shape}")

        # 6. Neither top_k nor top_p (NaN sanitization only)
        got_none = top_k_top_p_mask_logits(logits)
        ref_none = top_k_top_p_mask_logits_ref(logits)
        _assert_masked_logits_exact(got_none, ref_none, f"none-mask {dtype} {shape}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_topk_topp_mask_logits_strided_and_empty(dtype: torch.dtype) -> None:
    torch.manual_seed(303)
    dev = torch.device("cuda")

    # Strided 2D view with misaligned row pointers (odd stride)
    big2 = torch.randn((6, 9001), dtype=dtype, device=dev) * 2.0
    sub2 = big2[:, 1:8200]  # non-32B aligned, odd V=8199 (Split-V!)
    k2 = torch.tensor([10, 50, 1, 0, 9999, 100], dtype=torch.int32, device=dev)
    p2 = torch.tensor([0.85, 0.95, 0.5, 0.7, 0.6, 1.0], dtype=torch.float32, device=dev)
    out2 = torch.empty((6, 8203), dtype=dtype, device=dev)[:, 3:8202]
    got2 = top_k_top_p_mask_logits(sub2, top_k=k2, top_p=p2, out=out2)
    ref2 = top_k_top_p_mask_logits_ref(sub2, top_k=k2, top_p=p2)
    _assert_masked_logits_exact(got2, ref2, f"strided-2d {dtype}")

    # Strided 3D view + in-place
    big3 = torch.randn((4, 5, 1029), dtype=dtype, device=dev) * 2.0
    sub3 = big3[:, 1:4, 2:1025]  # [4, 3, 1023]
    k3 = torch.tensor([5, 20, 0, 50], dtype=torch.int32, device=dev)
    p3 = torch.tensor([0.9, 0.4, 0.8, 1.0], dtype=torch.float32, device=dev)
    ref3 = top_k_top_p_mask_logits_ref(sub3, top_k=k3, top_p=p3)
    top_k_top_p_mask_logits(sub3, top_k=k3, top_p=p3, out=sub3)
    _assert_masked_logits_exact(sub3, ref3, f"strided-3d-inplace {dtype}")

    # Empty B=0 and S=0
    e_b0 = torch.empty((0, 64), dtype=dtype, device=dev)
    k_b0 = torch.empty((0,), dtype=torch.int32, device=dev)
    assert top_k_top_p_mask_logits(e_b0, top_k=k_b0).shape == (0, 64)
    e_s0 = torch.empty((4, 0, 64), dtype=dtype, device=dev)
    k_s0 = torch.ones((4,), dtype=torch.int32, device=dev)
    assert top_k_top_p_mask_logits(e_s0, top_k=k_s0).shape == (4, 0, 64)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("v", [512, 16384])  # Single-CTA and Split-V
def test_topk_topp_mask_logits_adversarial_edges(dtype: torch.dtype, v: int) -> None:
    dev = torch.device("cuda")
    b = 14
    x = torch.full((b, v), -5.0, dtype=dtype, device=dev)

    # Row 0: all NaN -> all -inf
    x[0, :] = float("nan")
    # Row 1: all -inf -> all -inf
    x[1, :] = float("-inf")
    # Row 2: single finite element amidst NaNs & -inf, k=10 (> num_finite) + top_p=0.5
    x[2, :] = float("-inf")
    x[2, 13] = float("nan")
    x[2, v // 2] = -2.5
    # Row 3: massive tie at t_k (10 tokens tied at 3.0, k=4 -> ALL 10 must survive!)
    x[3, :10] = 3.0
    x[3, 10:20] = 1.0
    # Row 4: massive tie at t_p (all tokens equal -> all survive!)
    x[4, :] = 1.25
    # Row 5: -0.0 and +0.0 ties (must be treated identically!)
    x[5, :8] = -0.0
    x[5, 8:16] = 0.0
    x[5, 16:] = -10.0
    # Row 6: +inf tokens mixed with finite
    x[6, 7] = float("inf")
    x[6, 99] = float("inf")
    x[6, 100:] = 2.0
    # Row 7: greedy row with NaNs (must keep finite unchanged, map NaNs -> -inf!)
    x[7, :] = torch.linspace(-3.0, 3.0, v, dtype=dtype, device=dev)
    x[7, 5] = float("nan")
    x[7, v - 1] = float("nan")
    # Row 8: no-masking row (k=0, p=1.0) with NaNs (in-place and out-of-place)
    x[8, :] = torch.linspace(-2.0, 2.0, v, dtype=dtype, device=dev)
    x[8, 11] = float("nan")
    # Row 9: grammar mask with num_finite < k AND active top_p (must still run top_p!)
    x[9, :] = float("-inf")
    x[9, :6] = torch.tensor([5.0, 4.0, 2.0, 0.0, -1.0, -2.0], dtype=dtype, device=dev)
    # Row 10: p <= 0.0 -> keep only max-logit token(s) (with tie at max!)
    x[10, 42] = 7.5
    x[10, 123] = 7.5
    # Row 11: coarse-slot miss stress (logits spread across 30+ exponential decades)
    exps = torch.linspace(-18.0, 8.0, v, dtype=torch.float32, device=dev)
    vals = torch.where(exps >= 0, torch.pow(2.0, exps / 2.0), -torch.pow(2.0, (-exps) / 2.0))
    # Create a bimodal spike so c_p_est can differ from actual c_p
    vals[:100] = 6.0
    vals[100:200] = 0.001
    x[11, :] = vals.to(dtype)
    # Row 12: guaranteed Zone-2 tail-lookup path (17 distinct top coarse buckets with 1 token each,
    # remaining V-17 tokens at -1.0 with temp=100 -> ~97% mass in tail_exp < c_win_lo!)
    x[12, :] = -1.0
    for j in range(17):
        x[12, j] = float(2.0 ** (4 - 2 * j))
    # Row 13: guaranteed Zone-3 path (k_trunc + c0_k < c_win_lo + >90% mass in c0_k!)
    x[13, :] = -2.0
    for j in range(16):
        x[13, j] = float(2.0 ** (4 - 2 * j))
    x[13, 16:24] = -0.5

    k = torch.tensor([5, 5, 10, 4, 50, 5, 5, 3, 0, 20, 10, 0, 0, v - 5], dtype=torch.int32, device=dev)
    p = torch.tensor(
        [0.9, 0.9, 0.5, 1.0, 0.5, 0.6, 0.8, 0.5, 1.0, 0.75, 0.0, 0.92, 0.5, 0.9],
        dtype=torch.float32,
        device=dev,
    )
    t = torch.tensor(
        [1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.2, 100.0, 100.0],
        dtype=torch.float32,
        device=dev,
    )

    got = top_k_top_p_mask_logits(x, top_k=k, top_p=p, temperatures=t)
    ref = top_k_top_p_mask_logits_ref(x, top_k=k, top_p=p, temperatures=t)
    _assert_masked_logits_exact(got, ref, f"adversarial {dtype} V={v}")

    # Verify explicit semantic assertions
    assert torch.isneginf(got[0]).all()
    assert torch.isneginf(got[1]).all()
    assert (~torch.isneginf(got[2])).sum().item() == 1 and got[2, v // 2].item() == -2.5
    assert (~torch.isneginf(got[3])).sum().item() == 10  # all 10 ties at t_k survive
    assert (~torch.isneginf(got[4])).sum().item() == v   # all ties at t_p survive
    assert (~torch.isneginf(got[5])).sum().item() == 16  # all -0.0 and +0.0 ties survive
    assert (~torch.isneginf(got[6])).sum().item() == 2   # both +inf tokens survive
    assert torch.isneginf(got[7, 5]) and torch.isneginf(got[7, v - 1])
    assert (~torch.isneginf(got[7])).sum().item() == v - 2
    assert torch.isneginf(got[8, 11]) and (~torch.isneginf(got[8])).sum().item() == v - 1
    assert (~torch.isneginf(got[10])).sum().item() == 2  # both tied max tokens survive

    # Also test in-place on greedy/no-op rows with NaNs
    x_ip = x.clone()
    top_k_top_p_mask_logits(x_ip, top_k=k, top_p=p, temperatures=t, out=x_ip)
    _assert_masked_logits_exact(x_ip, ref, f"adversarial-inplace {dtype} V={v}")


@pytest.mark.parametrize("v", [1024, 16384])  # Single-CTA and Split-V
def test_fp32_low16_collision_refinement(v: int) -> None:
    """Force ALL V FP32 elements into a single 16-bit BF16 bucket (Level-2 & Level-3 radix)."""
    dev = torch.device("cuda")
    b = 4
    # Row 0 & 1: all elements in [1.0, 1.0 + 1e-3) -> same top 16 bits!
    # Row 2 & 3: all elements in [1.0, 1.0 + 2e-5) -> same top 24 bits (forces Level 3)!
    x = torch.empty((b, v), dtype=torch.float32, device=dev)
    x[0] = 1.0 + torch.linspace(0.0, 1e-3, v, device=dev)
    x[1] = 1.0 + torch.rand(v, device=dev) * 1e-3
    x[2] = 1.0 + torch.linspace(0.0, 2e-5, v, device=dev)
    x[3] = 1.0 + torch.rand(v, device=dev) * 2e-5

    k = torch.tensor([17, 300, 13, 500], dtype=torch.int32, device=dev)
    p = torch.tensor([0.5, 0.75, 0.3, 0.8], dtype=torch.float32, device=dev)
    t = torch.tensor([1e-4, 1e-4, 1e-5, 1e-5], dtype=torch.float32, device=dev)

    for use_k, use_p in [(True, False), (False, True), (True, True)]:
        got = top_k_top_p_mask_logits(
            x,
            top_k=k if use_k else None,
            top_p=p if use_p else None,
            temperatures=t,
        )
        ref = top_k_top_p_mask_logits_ref(
            x,
            top_k=k if use_k else None,
            top_p=p if use_p else None,
            temperatures=t,
        )
        _assert_masked_logits_exact(got, ref, f"fp32-low16 V={v} k={use_k} p={use_p}")


@pytest.mark.parametrize("shape", [(16, 4096), (16, 16384), (128, 163840)])
def test_fp32_degenerate_and_extreme_temp_stress(shape: tuple[int, int]) -> None:
    """Stress degenerate FP32 distributions (ties, narrow hi16, extreme temps, multi-flush)."""
    torch.manual_seed(707)
    dev = torch.device("cuda")
    b, v = shape
    x = torch.zeros((b, v), dtype=torch.float32, device=dev)

    # Row 0: all-zero
    # Row 1: all-equal positive
    x[1].fill_(1.25)
    # Row 2: all-equal negative
    x[2].fill_(-3.5)
    # Row 3: 2-value tie contiguous half-half (exercises 256-elem uniform-warp fast path)
    x[3, : v // 2] = 1.0
    # Row 4: 2-value tie alternating (exercises non-uniform 2-value ties)
    x[4, 0::2] = 1.0
    # Row 5: 2-value tie near boundary (top cluster ~0.95 mass)
    x[5, : max(1, v // 20)] = 2.0
    # Row 6: narrow dynamic range within 1 hi16 bucket (linear)
    x[6] = 1.0 + torch.linspace(0.0, 1e-4, v, device=dev)
    # Row 7: narrow dynamic range within 1 hi16 bucket (random)
    x[7] = 1.0 + torch.rand(v, device=dev) * 1e-4
    # Row 8: 1-ULP apart values around 1.0
    base = torch.full((v,), 1.0, dtype=torch.float32, device=dev)
    hi = torch.nextafter(base, torch.full_like(base, 2.0))
    x[8] = torch.where((torch.arange(v, device=dev) % 3) == 0, hi, base)
    # Row 9: extreme tiny temp -> max_scaled overflows +inf (exact radix fallback)
    x[9] = torch.randn(v, device=dev) * 2.0 + 5.0
    # Row 10: extreme huge temp -> span <= 1e-30 underflow (exact radix fallback)
    x[10] = torch.randn(v, device=dev) * 2.0
    # Row 11: !use_inv temp boundary (1e-32 -> exact radix fallback)
    x[11] = torch.randn(v, device=dev) * 1e-32
    # Row 12: high-entropy N(0, 0.5) (exercises adaptive linear bins + mid-loop flush at V=163840)
    x[12] = torch.randn(v, device=dev) * 0.5
    # Row 13: peaked LLM-like logits with rare -inf/NaN mixed in
    x[13] = torch.randn(v, device=dev) * 2.0 - 2.0
    x[13, :8] = torch.tensor([14.0, 12.5, 11.2, 10.5, 9.8, 9.0, 8.2, 7.5], device=dev)
    x[13, 100] = float("-inf")
    x[13, 200] = float("nan")
    # Remaining rows: dense N(0, 0.5) to stress multi-flush & gather on Single-CTA (N=128, V=163840)
    if b > 14:
        x[14:] = torch.randn((b - 14, v), device=dev) * 0.5

    p = torch.full((b,), 0.95, dtype=torch.float32, device=dev)
    p[3] = 0.5
    p[4] = 0.5
    p[6] = 0.7
    p[7] = 0.6
    p[8] = 0.5
    t = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
    t[6] = 1e-4
    t[7] = 1e-4
    t[8] = 1e-6
    t[9] = 1e-35
    t[10] = 1e35
    t[11] = 1e-32
    k = torch.full((b,), min(50, v), dtype=torch.int32, device=dev)
    k[0] = 10
    k[3] = v // 2
    k[12] = min(5000, v)

    for use_k, use_p in [(False, True), (True, True), (True, False)]:
        got = top_k_top_p_mask_logits(
            x,
            top_k=k if use_k else None,
            top_p=p if use_p else None,
            temperatures=t,
        )
        ref = top_k_top_p_mask_logits_ref(
            x,
            top_k=k if use_k else None,
            top_p=p if use_p else None,
            temperatures=t,
        )
        _assert_masked_logits_exact(got, ref, f"fp32-degenerate {shape} k={use_k} p={use_p}")

    # In-place check on all-zero & degenerate mix
    x_ip = x.clone()
    ref_p = top_k_top_p_mask_logits_ref(x, top_p=p, temperatures=t)
    top_k_top_p_mask_logits(x_ip, top_p=p, temperatures=t, out=x_ip)
    _assert_masked_logits_exact(x_ip, ref_p, f"fp32-degenerate-inplace {shape}")


def test_fp32_realistic_decode_n192_v163840() -> None:
    """Realistic B300 decode shape N=192, V=163840, T=0.7, top_p=0.95 (peaked + mixed + ties)."""
    torch.manual_seed(808)
    dev = torch.device("cuda")
    n, v = 192, 163840

    # Mixed realistic batch: peaked LLM logits, N(0,0.5), N(0,1.0), gauss(2.5), all-zero, 2-val-tie
    x = torch.randn((n, v), dtype=torch.float32, device=dev) * 2.0 - 2.0
    peaks = torch.tensor([14.0, 12.5, 11.2, 10.5, 9.8, 9.0, 8.2, 7.5], device=dev)
    for i in range(140):
        idx = torch.randint(0, v, (8,), device=dev)
        x[i, idx] = peaks
    x[140:160] = torch.randn((20, v), device=dev) * 0.5
    x[160:176] = torch.randn((16, v), device=dev) * 1.0
    x[176:184] = torch.randn((8, v), device=dev) * 2.5
    x[184:188].zero_()
    x[188:192].zero_()
    x[188:192, : v // 2] = 1.0

    p = torch.full((n,), 0.95, dtype=torch.float32, device=dev)
    t = torch.full((n,), 0.7, dtype=torch.float32, device=dev)
    k = torch.full((n,), 50, dtype=torch.int32, device=dev)

    # Top-P only (out-of-place & in-place)
    got_p = top_k_top_p_mask_logits(x, top_p=p, temperatures=t)
    ref_p = top_k_top_p_mask_logits_ref(x, top_p=p, temperatures=t)
    _assert_masked_logits_exact(got_p, ref_p, "n192-v163840 topp-only")

    x_ip = x.clone()
    top_k_top_p_mask_logits(x_ip, top_p=p, temperatures=t, out=x_ip)
    _assert_masked_logits_exact(x_ip, ref_p, "n192-v163840 topp-inplace")

    # Combined Top-K + Top-P
    got_kp = top_k_top_p_mask_logits(x, top_k=k, top_p=p, temperatures=t)
    ref_kp = top_k_top_p_mask_logits_ref(x, top_k=k, top_p=p, temperatures=t)
    _assert_masked_logits_exact(got_kp, ref_kp, "n192-v163840 combined")

    # Top-K only
    got_k = top_k_top_p_mask_logits(x, top_k=k)
    ref_k = top_k_top_p_mask_logits_ref(x, top_k=k)
    _assert_masked_logits_exact(got_k, ref_k, "n192-v163840 topk-only")


def test_topk_topp_mask_logits_cuda_graph_decode_replay() -> None:
    """Standalone CUDA Graph capture + mutated replay covering N=192 V=163840 Split-V & Single-CTA."""
    torch.manual_seed(909)
    dev = torch.device("cuda")
    n_split, v_split = 192, 163840
    n_single, v_single = 128, 16384

    l_fp32 = torch.randn((n_split, v_split), dtype=torch.float32, device=dev) * 2.0
    out_fp32 = torch.empty_like(l_fp32)
    l_bf16 = torch.randn((n_split, v_split), dtype=torch.bfloat16, device=dev) * 2.0
    out_bf16 = torch.empty_like(l_bf16)
    l_single_ip = torch.randn((n_single, v_single), dtype=torch.float32, device=dev) * 2.0

    p_split = torch.full((n_split,), 0.95, dtype=torch.float32, device=dev)
    t_split = torch.full((n_split,), 0.7, dtype=torch.float32, device=dev)
    k_single = torch.full((n_single,), 50, dtype=torch.int32, device=dev)
    p_single = torch.full((n_single,), 0.9, dtype=torch.float32, device=dev)
    t_single = torch.full((n_single,), 0.8, dtype=torch.float32, device=dev)

    # Warmup
    top_k_top_p_mask_logits(l_fp32, top_p=p_split, temperatures=t_split, out=out_fp32)
    top_k_top_p_mask_logits(l_bf16, top_p=p_split, temperatures=t_split, out=out_bf16)
    tmp_single_ip = l_single_ip.clone()
    top_k_top_p_mask_logits(
        tmp_single_ip, top_k=k_single, top_p=p_single, temperatures=t_single, out=tmp_single_ip
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        top_k_top_p_mask_logits(l_fp32, top_p=p_split, temperatures=t_split, out=out_fp32)
        top_k_top_p_mask_logits(l_bf16, top_p=p_split, temperatures=t_split, out=out_bf16)
        top_k_top_p_mask_logits(
            l_single_ip, top_k=k_single, top_p=p_single, temperatures=t_single, out=l_single_ip
        )
    torch.cuda.synchronize()

    # Replay 0: all-zero degenerate -> Replay 1: N(0, 0.5) high-entropy -> Replay 2: peaked
    for step in range(3):
        if step == 0:
            new_fp32 = torch.zeros_like(l_fp32)
            new_bf16 = torch.zeros_like(l_bf16)
            new_single = torch.zeros_like(l_single_ip)
        elif step == 1:
            new_fp32 = torch.randn_like(l_fp32) * 0.5
            new_bf16 = torch.randn_like(l_bf16) * 0.5
            new_single = torch.randn_like(l_single_ip) * 0.5
        else:
            new_fp32 = torch.randn_like(l_fp32) * 2.5
            new_bf16 = torch.randn_like(l_bf16) * 2.5
            new_single = torch.randn_like(l_single_ip) * 2.5

        l_fp32.copy_(new_fp32)
        l_bf16.copy_(new_bf16)
        l_single_ip.copy_(new_single)
        graph.replay()
        torch.cuda.synchronize()

        _assert_masked_logits_exact(
            out_fp32,
            top_k_top_p_mask_logits_ref(new_fp32, top_p=p_split, temperatures=t_split),
            f"decode-graph fp32 step={step}",
        )
        _assert_masked_logits_exact(
            out_bf16,
            top_k_top_p_mask_logits_ref(new_bf16, top_p=p_split, temperatures=t_split),
            f"decode-graph bf16 step={step}",
        )
        _assert_masked_logits_exact(
            l_single_ip,
            top_k_top_p_mask_logits_ref(
                new_single, top_k=k_single, top_p=p_single, temperatures=t_single
            ),
            f"decode-graph single-ip step={step}",
        )

    assert "cutlass" not in sys.modules, "Runtime top_k_top_p_mask_logits must not import cutlass!"


def test_parity_vs_vllm_apply_top_k_top_p_pytorch() -> None:
    """Verify exact match vs vLLM `apply_top_k_top_p_pytorch` on non-tied FP32 & tied checks."""
    torch.manual_seed(404)
    dev = torch.device("cuda")
    b, v = 8, 8192

    # Non-tied continuous FP32 logits (distinct values with clear spacing at boundaries)
    x = torch.randn((b, v), dtype=torch.float32, device=dev) * 3.0
    k = torch.tensor([1, 5, 20, 50, 100, 500, 2000, v], dtype=torch.int32, device=dev)
    p = torch.tensor([0.9, 0.85, 0.7, 0.5, 0.95, 0.3, 0.99, 0.8], dtype=torch.float32, device=dev)

    # Top-K only
    got_k = top_k_top_p_mask_logits(x, top_k=k)
    vllm_k = _vllm_apply_top_k_top_p_pytorch(x, k, None)
    _assert_masked_logits_exact(got_k, vllm_k, "vs-vllm topk-only")

    # Top-P only
    got_p = top_k_top_p_mask_logits(x, top_p=p)
    vllm_p = _vllm_apply_top_k_top_p_pytorch(x, None, p)
    _assert_masked_logits_exact(got_p, vllm_p, "vs-vllm topp-only")

    # Combined Top-K + Top-P
    got_kp = top_k_top_p_mask_logits(x, top_k=k, top_p=p)
    vllm_kp = _vllm_apply_top_k_top_p_pytorch(x, k, p)
    _assert_masked_logits_exact(got_kp, vllm_kp, "vs-vllm combined")

    # Tied case: vLLM Top-K keeps all ties >= kth_val identically; for Top-P our value-threshold
    # keeps all tokens >= t_p symmetrically (superset of vLLM's arbitrary tie split).
    x_tie = torch.full((2, 64), -10.0, dtype=torch.float32, device=dev)
    x_tie[0, :10] = 2.0
    x_tie[0, 10:20] = 1.0
    x_tie[1, :5] = 4.0
    x_tie[1, 5:15] = 2.0
    k_tie = torch.tensor([5, 10], dtype=torch.int32, device=dev)
    p_tie = torch.tensor([0.5, 0.8], dtype=torch.float32, device=dev)

    _assert_masked_logits_exact(
        top_k_top_p_mask_logits(x_tie, top_k=k_tie),
        _vllm_apply_top_k_top_p_pytorch(x_tie, k_tie, None),
        "vs-vllm tied topk",
    )
    got_tie_kp = top_k_top_p_mask_logits(x_tie, top_k=k_tie, top_p=p_tie)
    ref_tie_kp = top_k_top_p_mask_logits_ref(x_tie, top_k=k_tie, top_p=p_tie)
    vllm_tie_kp = _vllm_apply_top_k_top_p_pytorch(x_tie, k_tie, p_tie)
    _assert_masked_logits_exact(got_tie_kp, ref_tie_kp, "tied combined vs ref")
    # Every token surviving vLLM must also survive our symmetric value-threshold mask
    assert ((~torch.isneginf(got_tie_kp)) >= (~torch.isneginf(vllm_tie_kp))).all()


@pytest.mark.parametrize(
    "t_dt,d_dt",
    [
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
def test_dspark_rejection_sample_with_topk_topp_parity(
    t_dt: torch.dtype, d_dt: torch.dtype
) -> None:
    torch.manual_seed(505)
    dev = torch.device("cuda")

    for b, k_max, v in [(4, 4, 4096), (2, 7, 163840), (8, 3, 16384)]:
        t_logits = torch.randn((b, k_max + 1, v), dtype=t_dt, device=dev) * 2.5
        t_logits_orig = t_logits.clone()
        d_logits = torch.randn((b, k_max, v), dtype=d_dt, device=dev) * 2.5
        draft_ids = torch.randint(0, v, (b, k_max), dtype=torch.int32, device=dev)
        draft_ids[0] = t_logits[0, :k_max].argmax(dim=-1).to(torch.int32)
        if b >= 4 and k_max >= 3:
            draft_ids[1, 1] = -1

        temps = torch.full((b,), 0.8, dtype=torch.float32, device=dev)
        temps[0] = 0.0  # mixed greedy + stochastic
        top_k = torch.tensor([50, 1, 20, 0, 5, 100, 10, v][:b], dtype=torch.int32, device=dev)
        top_p = torch.tensor([0.9, 0.9, 0.85, 0.7, 0.5, 1.0, 0.0, 0.95][:b], dtype=torch.float32, device=dev)
        seeds = torch.randint(1, 1 << 50, (b,), dtype=torch.int64, device=dev)
        pos = torch.randint(0, 4096, (b,), dtype=torch.int64, device=dev)
        num_draft = torch.full((b,), k_max, dtype=torch.int32, device=dev)
        if b >= 4:
            num_draft[3] = 0

        for apply_temp in (True, False):
            # With draft_logits
            tok, acc = dspark_rejection_sample(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits,
                draft_logits=d_logits,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
            )
            ref_tok, ref_acc = dspark_rejection_sample_ref(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits,
                draft_logits=d_logits,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
            )
            assert torch.equal(t_logits, t_logits_orig), "target_logits was mutated!"
            assert torch.equal(acc, ref_acc), f"acc mismatch {(t_dt, d_dt, b, k_max, v, apply_temp)}"
            assert torch.equal(tok, ref_tok), f"tok mismatch {(t_dt, d_dt, b, k_max, v, apply_temp)}"

            # One-hot draft (draft_logits=None) + bonus_token_ids
            bonus = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
            tok_oh, acc_oh = dspark_rejection_sample(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits[:, :k_max, :].contiguous(),
                bonus_token_ids=bonus,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
            )
            ref_tok_oh, ref_acc_oh = dspark_rejection_sample_ref(
                draft_ids,
                num_draft_tokens=num_draft,
                target_logits=t_logits[:, :k_max, :].contiguous(),
                bonus_token_ids=bonus,
                temperatures=temps,
                top_k=top_k,
                top_p=top_p,
                seeds=seeds,
                pos=pos,
                apply_temperature=apply_temp,
            )
            assert torch.equal(acc_oh, ref_acc_oh) and torch.equal(tok_oh, ref_tok_oh)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_dspark_rejection_neg_inf_support_invariance(dtype: torch.dtype) -> None:
    """Critical -inf audit tests: ZERO out-of-support tokens may ever be accepted or resampled!"""
    dev = torch.device("cuda")
    v = 16384
    b, k_max = 6, 3

    # Build target logits with known unique surviving peaks far from index 0
    t_logits = torch.full((b, k_max + 1, v), -5.0, dtype=dtype, device=dev)
    peaks = [1234, 5678, 9012, 13456]
    for bi in range(b):
        for s in range(k_max + 1):
            t_logits[bi, s, peaks[s]] = 10.0

    # Row 0: top_k=1, draft proposes masked-out token 42 with u_acc=0.0 -> MUST reject & emit peaks[0]!
    # Row 1: top_k=1, draft proposes peaks[0] with u_acc=1.0 (boundary rejection!), one-hot ->
    #         residual is all -inf, MUST still emit peaks[0] (NEVER token 0!)!
    # Row 2: top_k=1, draft proposes peaks[0..2] with u_acc=0.5 -> accept all 3, bonus MUST be peaks[3]!
    # Row 3: top_k=3 (support {1234, 4321, 8765}), draft_logits identical to masked target_logits,
    #         u_acc=1.0 -> rejected with p==q everywhere -> MUST emit in {1234, 4321, 8765}, NEVER 0!
    # Row 4: top_p=0.0 (keeps only argmax peaks[s]), draft masked -> reject & emit peaks[0]!
    # Row 5: top_k=1, draft_logits peaked at peaks[0], draft proposes 77 (masked) -> reject & emit peaks[0]!
    t_logits[3, 0, 4321] = 9.5
    t_logits[3, 0, 8765] = 9.0

    draft_ids = torch.tensor(
        [
            [42, 42, 42],
            [peaks[0], peaks[1], peaks[2]],
            [peaks[0], peaks[1], peaks[2]],
            [peaks[0], peaks[1], peaks[2]],
            [77, 77, 77],
            [77, 77, 77],
        ],
        dtype=torch.int32,
        device=dev,
    )
    u_rand = torch.tensor(
        [
            [0.0, 0.0, 0.0],   # even u=0 MUST reject masked-out draft token 42!
            [1.0, 0.5, 0.5],   # boundary rejection on unique surviving token
            [0.5, 0.5, 0.5],   # accept all 3 -> bonus
            [1.0, 0.5, 0.5],   # forced reject when p==q on top-3 support
            [0.0, 0.0, 0.0],   # even u=0 MUST reject masked-out draft token 77!
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device=dev,
    )
    temps = torch.ones((b,), dtype=torch.float32, device=dev)
    top_k = torch.tensor([1, 1, 1, 3, 0, 1], dtype=torch.int32, device=dev)
    top_p = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0], dtype=torch.float32, device=dev)
    seeds = torch.arange(100, 100 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(10, 10 + b, dtype=torch.int64, device=dev)

    # One-hot draft test (covers Rows 0, 1, 2, 4)
    tok_oh, acc_oh = dspark_rejection_sample(
        draft_ids,
        target_logits=t_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
    )
    ref_tok_oh, ref_acc_oh = dspark_rejection_sample_ref(
        draft_ids,
        target_logits=t_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
    )
    assert torch.equal(acc_oh, ref_acc_oh) and torch.equal(tok_oh, ref_tok_oh)
    assert acc_oh[0].item() == 0 and tok_oh[0, 0].item() == peaks[0]
    assert acc_oh[1].item() == 0 and tok_oh[1, 0].item() == peaks[0]
    assert acc_oh[2].item() == 3 and tok_oh[2].tolist() == peaks
    assert acc_oh[3].item() == 0 and tok_oh[3, 0].item() in {peaks[0], 4321, 8765}
    assert acc_oh[4].item() == 0 and tok_oh[4, 0].item() == peaks[0]

    # With draft_logits == masked target_logits (forces p == q everywhere on Row 3 & Row 5!)
    d_logits = top_k_top_p_mask_logits(t_logits[:, :k_max, :].contiguous(), top_k=top_k, top_p=top_p)
    tok_dl, acc_dl = dspark_rejection_sample(
        draft_ids,
        target_logits=t_logits,
        draft_logits=d_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
    )
    ref_tok_dl, ref_acc_dl = dspark_rejection_sample_ref(
        draft_ids,
        target_logits=t_logits,
        draft_logits=d_logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        uniform_rand=u_rand,
    )
    assert torch.equal(acc_dl, ref_acc_dl) and torch.equal(tok_dl, ref_tok_dl)
    assert acc_dl[0].item() == 0 and tok_dl[0, 0].item() == peaks[0]
    assert acc_dl[1].item() == 0 and tok_dl[1, 0].item() == peaks[0]
    assert acc_dl[2].item() == 3 and tok_dl[2].tolist() == peaks
    assert acc_dl[3].item() == 0 and tok_dl[3, 0].item() in {peaks[0], 4321, 8765}
    assert acc_dl[4].item() == 0 and tok_dl[4, 0].item() == peaks[0]
    assert acc_dl[5].item() == 0 and tok_dl[5, 0].item() == peaks[0]


def test_dspark_rejection_topk_topp_statistical_distribution() -> None:
    """Monte Carlo check: Leviathan rejection with top_k & top_p matches exact truncated target dist."""
    dev = torch.device("cuda")
    v_mc = 16
    n_mc = 20000
    temp_val = 0.85

    # Target has descending logits; draft puts high mass on tokens that get masked out!
    target_l_1d = torch.tensor(
        [2.6, 2.2, 1.8, 1.3, 0.9, 0.4, 0.0, -0.5, -1.0, -1.4, -1.8, -2.2, -2.6, -3.0, -3.5, -4.0],
        dtype=torch.float32,
        device=dev,
    )
    draft_l_1d = torch.tensor(
        [0.5, 1.8, 0.2, 1.0, 0.6, 2.5, 2.2, 2.0, 1.5, 0.8, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5],
        dtype=torch.float32,
        device=dev,
    )

    top_k_val = 6
    top_p_val = 0.82
    masked_1d = top_k_top_p_mask_logits_ref(
        target_l_1d.unsqueeze(0),
        top_k=torch.tensor([top_k_val], dtype=torch.int32, device=dev),
        top_p=torch.tensor([top_p_val], dtype=torch.float32, device=dev),
        temperatures=torch.tensor([temp_val], dtype=torch.float32, device=dev),
    ).squeeze(0)
    support_mask = ~torch.isneginf(masked_1d)
    support_set = set(torch.nonzero(support_mask, as_tuple=False).flatten().tolist())
    assert 1 <= len(support_set) <= top_k_val and len(support_set) < v_mc
    p_exact = torch.softmax(masked_1d / temp_val, dim=-1).cpu().double()

    seeds_mc = torch.full((n_mc,), 20261209, dtype=torch.int64, device=dev)
    pos_mc = torch.arange(n_mc, dtype=torch.int64, device=dev)
    temps_mc = torch.full((n_mc,), temp_val, dtype=torch.float32, device=dev)
    top_k_mc = torch.full((n_mc,), top_k_val, dtype=torch.int32, device=dev)
    top_p_mc = torch.full((n_mc,), top_p_val, dtype=torch.float32, device=dev)

    draft_mc = gumbel_noised_argmax(
        draft_l_1d.unsqueeze(0).expand(n_mc, v_mc).contiguous(),
        temps_mc,
        seeds_mc,
        pos_mc,
        is_drafting=True,
    ).unsqueeze(1)  # [N, 1]

    tl_mc = target_l_1d.view(1, 1, v_mc).expand(n_mc, 2, v_mc).contiguous()
    dl_mc = draft_l_1d.view(1, 1, v_mc).expand(n_mc, 1, v_mc).contiguous()
    out_mc, _ = dspark_rejection_sample(
        draft_mc,
        target_logits=tl_mc,
        draft_logits=dl_mc,
        temperatures=temps_mc,
        top_k=top_k_mc,
        top_p=top_p_mc,
        seeds=seeds_mc,
        pos=pos_mc,
    )

    first_toks = out_mc[:, 0].cpu()
    # ZERO out-of-support tokens may ever be accepted or resampled!
    oob = [int(x) for x in first_toks.unique().tolist() if int(x) not in support_set]
    assert not oob, f"Out-of-support tokens sampled: {oob} (support={sorted(support_set)})"

    emp = torch.bincount(first_toks.long(), minlength=v_mc).double() / n_mc
    tv = 0.5 * (emp - p_exact).abs().sum().item()
    assert tv < 0.02, f"Truncated rejection target dist TV={tv:.4f} >= 0.02"


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    x = torch.randn((4, 64), dtype=torch.bfloat16, device=dev)
    k = torch.full((4,), 10, dtype=torch.int32, device=dev)
    p = torch.full((4,), 0.9, dtype=torch.float32, device=dev)
    t = torch.full((4,), 0.8, dtype=torch.float32, device=dev)

    with pytest.raises(ValueError):
        top_k_top_p_mask_logits(x.half(), top_k=k)  # fp16 unsupported
    with pytest.raises(ValueError):
        top_k_top_p_mask_logits(x.view(-1), top_k=k)  # 1D unsupported
    with pytest.raises(ValueError):
        top_k_top_p_mask_logits(x.t(), top_k=k)  # stride(-1) != 1
    with pytest.raises(ValueError):
        top_k_top_p_mask_logits(x, top_k=k.long())  # int64 top_k
    with pytest.raises(ValueError):
        top_k_top_p_mask_logits(x, top_k=k[:3])  # wrong batch size
    with pytest.raises(ValueError):
        top_k_top_p_mask_logits(x, top_p=p.bfloat16())  # bf16 top_p
    with pytest.raises(ValueError):
        top_k_top_p_mask_logits(x, temperatures=t.bfloat16())  # bf16 temperatures

    # dspark_rejection_sample rejects top_k/top_p in greedy & probs modes
    d_ids = torch.zeros((4, 3), dtype=torch.int32, device=dev)
    t_ids = torch.zeros((4, 4), dtype=torch.int32, device=dev)
    tp = torch.full((4, 4, 16), 1.0 / 16.0, dtype=torch.float32, device=dev)
    seeds = torch.arange(4, dtype=torch.int64, device=dev)
    pos = torch.arange(4, dtype=torch.int64, device=dev)
    with pytest.raises(ValueError):
        dspark_rejection_sample(d_ids, target_token_ids=t_ids, top_k=k)
    with pytest.raises(ValueError):
        dspark_rejection_sample(d_ids, target_token_ids=t_ids, top_p=p)
    with pytest.raises(ValueError):
        dspark_rejection_sample(d_ids, target_probs=tp, seeds=seeds, pos=pos, top_k=k)
    with pytest.raises(ValueError):
        dspark_rejection_sample(d_ids, target_probs=tp, seeds=seeds, pos=pos, top_p=p)


def test_cuda_graph_capture_and_replay_zero_cutlass() -> None:
    torch.manual_seed(606)
    dev = torch.device("cuda")

    b, k_max, v_split, v_single = 8, 7, 16384, 4096

    # Static buffers covering BF16 Split-V, FP32 Split-V, BF16 Single-CTA (in-place), and
    # dspark_rejection_sample(mode="logits", top_k, top_p).
    l_bf16 = torch.randn((b, k_max + 1, v_split), dtype=torch.bfloat16, device=dev) * 2.0
    out_bf16 = torch.empty_like(l_bf16)

    l_fp32 = torch.randn((b, v_split), dtype=torch.float32, device=dev) * 2.0
    out_fp32 = torch.empty_like(l_fp32)

    l_ip = torch.randn((160, v_single), dtype=torch.bfloat16, device=dev) * 2.0
    k_ip = torch.full((160,), 32, dtype=torch.int32, device=dev)
    p_ip = torch.full((160,), 0.85, dtype=torch.float32, device=dev)

    dl_buf = torch.randn((b, k_max, v_split), dtype=torch.float32, device=dev) * 2.0
    draft_ids = torch.randint(0, v_split, (b, k_max), dtype=torch.int32, device=dev)
    num_draft = torch.full((b,), k_max, dtype=torch.int32, device=dev)
    temps = torch.full((b,), 0.8, dtype=torch.float32, device=dev)
    temps[0] = 0.0
    top_k = torch.tensor([50, 1, 20, 0, 10, 100, 5, v_split], dtype=torch.int32, device=dev)
    top_p = torch.tensor([0.9, 0.9, 0.8, 0.7, 0.5, 1.0, 0.0, 0.95], dtype=torch.float32, device=dev)
    seeds = torch.arange(1, 1 + b, dtype=torch.int64, device=dev)
    pos = torch.arange(10, 10 + b, dtype=torch.int64, device=dev)
    out_tok = torch.empty((b, k_max + 1), dtype=torch.int32, device=dev)
    out_acc = torch.empty((b,), dtype=torch.int32, device=dev)

    # Warmup
    top_k_top_p_mask_logits(l_bf16, top_k=top_k, top_p=top_p, temperatures=temps, out=out_bf16)
    top_k_top_p_mask_logits(l_fp32, top_k=top_k, top_p=top_p, temperatures=temps, out=out_fp32)
    tmp_ip = l_ip.clone()
    top_k_top_p_mask_logits(tmp_ip, top_k=k_ip, top_p=p_ip, out=tmp_ip)
    dspark_rejection_sample(
        draft_ids,
        num_draft_tokens=num_draft,
        target_logits=l_bf16,
        draft_logits=dl_buf,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        pos=pos,
        out_token_ids=out_tok,
        out_accepted_counts=out_acc,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        top_k_top_p_mask_logits(l_bf16, top_k=top_k, top_p=top_p, temperatures=temps, out=out_bf16)
        top_k_top_p_mask_logits(l_fp32, top_k=top_k, top_p=top_p, temperatures=temps, out=out_fp32)
        top_k_top_p_mask_logits(l_ip, top_k=k_ip, top_p=p_ip, out=l_ip)
        dspark_rejection_sample(
            draft_ids,
            num_draft_tokens=num_draft,
            target_logits=l_bf16,
            draft_logits=dl_buf,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            seeds=seeds,
            pos=pos,
            out_token_ids=out_tok,
            out_accepted_counts=out_acc,
        )
    torch.cuda.synchronize()

    for step in range(2):
        new_l_bf16 = torch.randn_like(l_bf16) * (step + 1.5)
        new_l_fp32 = torch.randn_like(l_fp32) * (step + 1.5)
        new_l_ip = torch.randn_like(l_ip) * 2.0
        new_dl = torch.randn_like(dl_buf) * 2.0
        new_draft = torch.randint(0, v_split, (b, k_max), dtype=torch.int32, device=dev)
        new_pos = pos + (step + 1) * 13
        new_k = torch.tensor([16, 4, 64, 0, 1, 200, 8, 32], dtype=torch.int32, device=dev)
        new_p = torch.tensor([0.85, 0.95, 0.6, 0.9, 0.5, 1.0, 0.75, 0.0], dtype=torch.float32, device=dev)

        l_bf16.copy_(new_l_bf16)
        l_fp32.copy_(new_l_fp32)
        l_ip.copy_(new_l_ip)
        dl_buf.copy_(new_dl)
        draft_ids.copy_(new_draft)
        pos.copy_(new_pos)
        top_k.copy_(new_k)
        top_p.copy_(new_p)

        graph.replay()
        torch.cuda.synchronize()

        _assert_masked_logits_exact(
            out_bf16,
            top_k_top_p_mask_logits_ref(new_l_bf16, top_k=new_k, top_p=new_p, temperatures=temps),
            f"graph bf16 step={step}",
        )
        _assert_masked_logits_exact(
            out_fp32,
            top_k_top_p_mask_logits_ref(new_l_fp32, top_k=new_k, top_p=new_p, temperatures=temps),
            f"graph fp32 step={step}",
        )
        _assert_masked_logits_exact(
            l_ip,
            top_k_top_p_mask_logits_ref(new_l_ip, top_k=k_ip, top_p=p_ip),
            f"graph inplace step={step}",
        )
        ref_tok, ref_acc = dspark_rejection_sample_ref(
            new_draft,
            num_draft_tokens=num_draft,
            target_logits=new_l_bf16,
            draft_logits=new_dl,
            temperatures=temps,
            top_k=new_k,
            top_p=new_p,
            seeds=seeds,
            pos=new_pos,
        )
        assert torch.equal(out_acc, ref_acc) and torch.equal(out_tok, ref_tok)

    assert "cutlass" not in sys.modules, "Runtime sampling path must not import cutlass!"


def test_fp32_prime_v_and_unaligned_bin_mass_overflow_regression() -> None:
    """Regression for uint32 bin-mass overflow on unaligned / prime V FP32 rows (Single-CTA & Split-V)."""
    torch.manual_seed(1313)
    dev = torch.device("cuda")

    # 1. Exact Single-CTA overflow reproducer: B=128, V=65537, top_p=0.9948.
    #    Row 1 has addr % 32 == 4; rows 0..7 cover every 4B alignment residue mod 32.
    b, v = 128, 65537
    logits = torch.randn((b, v), dtype=torch.float32, device=dev) * 0.5
    for r in range(8):
        logits[r, 0] = 0.0
        logits[r, 1:65001] = -0.07
        logits[r, 65001:65536] = -0.5
        logits[r, 65536] = -20.0
    top_p = torch.full((b,), 0.9948, dtype=torch.float32, device=dev)

    got = top_k_top_p_mask_logits(logits, top_p=top_p)
    ref = top_k_top_p_mask_logits_ref(logits, top_p=top_p)
    _assert_masked_logits_exact(got, ref, "fp32 prime V=65537 B=128 top_p=0.9948")
    for r in range(8):
        assert int((~torch.isneginf(got[r])).sum().item()) == 65536, f"row {r} unexpected survivor count"

    # Also combined top_k + top_p and in-place on prime V=65537
    top_k = torch.full((b,), 65536, dtype=torch.int32, device=dev)
    temps = torch.full((b,), 1.0, dtype=torch.float32, device=dev)
    got_kp = top_k_top_p_mask_logits(logits, top_k=top_k, top_p=top_p, temperatures=temps)
    ref_kp = top_k_top_p_mask_logits_ref(logits, top_k=top_k, top_p=top_p, temperatures=temps)
    _assert_masked_logits_exact(got_kp, ref_kp, "fp32 prime V=65537 combined")

    logits_ip = logits.clone()
    top_k_top_p_mask_logits(logits_ip, top_p=top_p, out=logits_ip)
    _assert_masked_logits_exact(logits_ip, ref, "fp32 prime V=65537 inplace")

    # 2. Split-V prime V=151937 (N < 128 -> Split-V path with unaligned rows and multi-flush mass)
    b_sv, v_sv = 8, 151937
    x_sv = torch.randn((b_sv, v_sv), dtype=torch.float32, device=dev) * 0.5
    for r in (0, 1, 2, 3):
        x_sv[r, 0] = 0.0
        x_sv[r, 1:150001] = -0.07
        x_sv[r, 150001:151936] = -0.5
        x_sv[r, 151936] = -20.0
    p_sv = torch.tensor([0.9948, 0.9948, 0.9948, 0.9948, 0.95, 0.9, 0.85, 0.5], dtype=torch.float32, device=dev)
    t_sv = torch.tensor([1.0, 1.0, 0.7, 1.3, 0.7, 1.0, 0.8, 1.0], dtype=torch.float32, device=dev)
    k_sv = torch.tensor([0, 151936, 0, 100000, 50, 0, 200, 16], dtype=torch.int32, device=dev)
    got_sv = top_k_top_p_mask_logits(x_sv, top_p=p_sv, temperatures=t_sv)
    ref_sv = top_k_top_p_mask_logits_ref(x_sv, top_p=p_sv, temperatures=t_sv)
    _assert_masked_logits_exact(got_sv, ref_sv, "fp32 split-v prime V=151937 topp")
    got_sv_kp = top_k_top_p_mask_logits(x_sv, top_k=k_sv, top_p=p_sv, temperatures=t_sv)
    ref_sv_kp = top_k_top_p_mask_logits_ref(x_sv, top_k=k_sv, top_p=p_sv, temperatures=t_sv)
    _assert_masked_logits_exact(got_sv_kp, ref_sv_kp, "fp32 split-v prime V=151937 combined")

    # 3. Unaligned slices logits[:, offset:offset+V] across offsets 1, 3, 5, 7 (even V=65536 & prime V=65537)
    for v_sl in (65536, 65537):
        backing = torch.randn((8, v_sl + 16), dtype=torch.float32, device=dev) * 0.5
        for off in (1, 3, 5, 7):
            sub = backing[:, off : off + v_sl]
            sub[0, 0] = 0.0
            sub[0, 1:65001] = -0.07
            sub[0, 65001 : v_sl - 1] = -0.5
            sub[0, v_sl - 1] = -20.0
            p_sl = torch.full((8,), 0.9948, dtype=torch.float32, device=dev)
            got_sl = top_k_top_p_mask_logits(sub, top_p=p_sl)
            ref_sl = top_k_top_p_mask_logits_ref(sub, top_p=p_sl)
            _assert_masked_logits_exact(got_sl, ref_sl, f"fp32 unaligned slice V={v_sl} off={off}")


def test_topk_topp_mask_logits_high_priority_aux_stream_stress() -> None:
    """Concurrent stress on high-priority aux_stream (priority=-1) alongside default-stream load."""
    torch.manual_seed(1414)
    dev = torch.device("cuda")
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)

    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)

    cases = [
        (torch.float32, (16, 65537), 0.9948, 1.0, None),
        (torch.float32, (8, 151937), 0.95, 0.7, 64),
        (torch.bfloat16, (16, 65537), 0.95, 0.7, 32),
    ]
    for dt, shape, p_val, t_val, k_val in cases:
        x = torch.randn(shape, dtype=dt, device=dev) * 0.5
        if dt == torch.float32:
            x[1, 0] = 0.0
            x[1, 1:65001] = -0.07
            x[1, 65001 : shape[1] - 1] = -0.5
            x[1, shape[1] - 1] = -20.0
        p = torch.full((shape[0],), p_val, dtype=torch.float32, device=dev)
        t = torch.full((shape[0],), t_val, dtype=torch.float32, device=dev)
        k = torch.full((shape[0],), k_val, dtype=torch.int32, device=dev) if k_val is not None else None
        ref = top_k_top_p_mask_logits_ref(x, top_k=k, top_p=p, temperatures=t)
        torch.cuda.synchronize(dev)

        outs = []
        for _ in range(6):
            _ = a @ b  # background compute on default stream
            with torch.cuda.stream(aux_stream):
                outs.append(top_k_top_p_mask_logits(x, top_k=k, top_p=p, temperatures=t))
        aux_stream.synchronize()
        torch.cuda.synchronize(dev)

        for idx, got in enumerate(outs):
            _assert_masked_logits_exact(got, ref, f"aux-stream {dt} {shape} iter={idx}")
