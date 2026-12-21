"""Comprehensive tests for `compute_logprobs` (Blackwell SM100/SM103 CUDA AOT).

Covers:
1. FP64 reference parity (`max abs err < 1e-5`) for BF16 & FP32 across 2D/3D,
   `int32`/`int64` `sampled_token_ids`, `top_k in {0, 1, 5, 16, 20, 32}`,
   and `V in {1, 7, 31, 32, 33, 127, 4096, 8192, 8193, 16384, 163840}`.
2. Wide dynamic ranges, large logit offsets (`1e4`), monotonically increasing rows,
   and near-underflow tails.
3. Massive ties & exact lowest-index tie-breaking (`-0.0`/`+0.0`, all-equal, split-spanning
   ties, full-vector top-K bursts, grammar-masked sparse finite rows).
4. Adversarial special values: NaNs (scattered, whole-vector, all-NaN), all `-inf`,
   `+inf` (single, multiple, all), out-of-bounds `sampled_token_ids` (`-1`, `V`, `1<<40`),
   and empty batches (`B=0`, `Q=0`).
5. Strided/misaligned 2D & 3D views (including singleton outer stride 0).
6. Pre-allocated `out_*` buffers & CUDA Graph capture + mutated replay (Single-CTA & Split-V).
7. Zero `[B, V]` allocation proof (`B=384, V=163840`), workspace sizing bounds,
   zero `cutlass` runtime import, and fail-fast contract enforcement.
"""

from __future__ import annotations

import math
import sys
from typing import Optional

import pytest
import torch
import torch.nn.functional as F

from laoyao_ops.api._compute_logprobs import compute_logprobs
from laoyao_ops.kernels.sm100.basic.compute_logprobs import (
    compute_logprobs_workspace_bytes,
    get_compute_logprobs_aot_specs,
)


def _compute_logprobs_ref(
    logits: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    *,
    top_k: int = 0,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Exact FP64 reference matching the `compute_logprobs` contract."""
    row_shape = tuple(logits.shape[:-1])
    v = logits.shape[-1]
    x2d = logits.reshape(-1, v).to(torch.float64)
    ids1d = sampled_token_ids.reshape(-1).to(torch.int64)
    n = x2d.shape[0]
    dev = logits.device

    # Sanitize NaN -> -inf
    x_clean = torch.where(torch.isnan(x2d), torch.full_like(x2d, float("-inf")), x2d)

    # Exact row-wise log_softmax in FP64 with degenerate +/-inf handling
    posinf_mask = torch.isposinf(x_clean)
    inf_cnt = posinf_mask.sum(dim=-1)  # [N]
    all_neginf = torch.isneginf(x_clean).all(dim=-1)  # [N]

    # Standard finite rows
    finite_rows = (inf_cnt == 0) & (~all_neginf)
    log_probs = torch.full((n, v), float("-inf"), dtype=torch.float64, device=dev)
    if finite_rows.any():
        lp_fin = F.log_softmax(x_clean[finite_rows], dim=-1)
        log_probs[finite_rows] = torch.clamp(lp_fin, max=0.0)
    if (inf_cnt > 0).any():
        inf_rows = inf_cnt > 0
        neg_log_cnt = (-torch.log(inf_cnt[inf_rows].to(torch.float64))).unsqueeze(-1)
        log_probs[inf_rows] = torch.where(
            posinf_mask[inf_rows],
            neg_log_cnt.expand(-1, v),
            torch.full((int(inf_rows.sum().item()), v), float("-inf"), dtype=torch.float64, device=dev),
        )

    # Sampled logprobs
    in_bounds = (ids1d >= 0) & (ids1d < v)
    safe_ids = ids1d.clamp(0, max(v - 1, 0))
    row_idx = torch.arange(n, device=dev)
    sampled_lp = torch.where(
        in_bounds,
        log_probs[row_idx, safe_ids],
        torch.full((n,), float("-inf"), dtype=torch.float64, device=dev),
    )
    sampled_lp_f32 = sampled_lp.to(torch.float32)
    sampled_lp_f32 = torch.where(sampled_lp_f32 >= 0.0, torch.zeros_like(sampled_lp_f32), sampled_lp_f32)
    sampled_lp_f32 = sampled_lp_f32.reshape(row_shape)

    if top_k == 0:
        return sampled_lp_f32, None, None

    # Exact descending (val, -token_id): stable sort descending on sanitized values
    # breaks ties strictly by lowest original index!
    _, sorted_idx = torch.sort(x_clean, dim=-1, descending=True, stable=True)
    top_ids = sorted_idx[:, :top_k].to(torch.int32)
    top_lp = torch.gather(log_probs, dim=-1, index=sorted_idx[:, :top_k]).to(torch.float32)
    top_lp = torch.where(top_lp >= 0.0, torch.zeros_like(top_lp), top_lp)
    return (
        sampled_lp_f32,
        top_ids.reshape(*row_shape, top_k),
        top_lp.reshape(*row_shape, top_k),
    )


def _assert_logprobs_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    atol: float = 1e-5,
) -> None:
    assert got.dtype == torch.float32 and got.shape == ref.shape, (
        f"{label}: metadata mismatch {got.dtype}/{got.shape} vs {ref.dtype}/{ref.shape}"
    )
    assert not torch.isnan(got).any(), f"{label}: unexpected NaN in output"
    assert not (got > 0.0).any(), f"{label}: logprob exceeded 0.0 (max={got.max().item()})"
    # Never produce -0.0 when value is 0.0
    zero_mask = got == 0.0
    if zero_mask.any():
        assert not torch.signbit(got[zero_mask]).any(), f"{label}: produced -0.0 instead of +0.0"

    got_neginf = torch.isneginf(got)
    ref_neginf = torch.isneginf(ref)
    assert torch.equal(got_neginf, ref_neginf), (
        f"{label}: -inf mask mismatch ({(got_neginf != ref_neginf).sum().item()} diffs)"
    )
    fin = ~ref_neginf
    if fin.any():
        max_err = (got[fin] - ref[fin]).abs().max().item()
        assert max_err < atol, f"{label}: max abs error {max_err:.3e} >= {atol:.1e}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("top_k", [0, 1, 5, 16, 20, 32])
def test_compute_logprobs_v_edges_and_shapes(
    dtype: torch.dtype,
    id_dtype: torch.dtype,
    top_k: int,
) -> None:
    torch.manual_seed(1001 + top_k + (0 if dtype == torch.bfloat16 else 500))
    dev = torch.device("cuda")

    shapes = [
        (4, 1),
        (5, 7),
        (6, 31),
        (4, 32),
        (4, 33),
        (4, 127),
        (8, 4096),
        (4, 8192),       # Split-V boundary
        (4, 8193),       # Split-V odd V
        (2, 8, 16384),   # 3D DSpark Split-V (N=16)
        (16, 4, 4096),   # 3D Single-CTA (N=64, V<8192)
        (160, 8192),     # Single-CTA (N=160, V<16384)
    ]

    for shape in shapes:
        v = shape[-1]
        if top_k > v:
            continue
        row_shape = shape[:-1]
        logits = torch.randn(shape, dtype=dtype, device=dev) * 3.0
        sampled_ids = torch.randint(0, v, row_shape, dtype=id_dtype, device=dev)

        res = compute_logprobs(logits, sampled_ids, top_k=top_k)
        ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(logits, sampled_ids, top_k=top_k)

        if top_k == 0:
            assert isinstance(res, torch.Tensor)
            _assert_logprobs_close(res, ref_slp, f"slp {dtype} {id_dtype} {shape} k=0")
        else:
            assert isinstance(res, tuple) and len(res) == 3
            got_slp, got_ids, got_tlp = res
            _assert_logprobs_close(got_slp, ref_slp, f"slp {dtype} {id_dtype} {shape} k={top_k}")
            assert got_ids.dtype == torch.int32 and got_ids.shape == (*row_shape, top_k)
            assert torch.equal(got_ids, ref_ids), (
                f"top_ids mismatch {dtype} {shape} k={top_k}: got={got_ids[0]} ref={ref_ids[0]}"
            )
            _assert_logprobs_close(got_tlp, ref_tlp, f"tlp {dtype} {id_dtype} {shape} k={top_k}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("top_k", [0, 5, 20, 32])
def test_compute_logprobs_large_vocab_and_split_regimes(dtype: torch.dtype, top_k: int) -> None:
    """Tests production V=163,840 across Split-V (B=1, 8, 192) and Single-CTA (B=300)."""
    torch.manual_seed(2026 + top_k)
    dev = torch.device("cuda")
    v = 163840

    for b in (1, 8, 192, 300):
        logits = torch.randn((b, v), dtype=dtype, device=dev) * 4.0
        sampled_ids = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
        res = compute_logprobs(logits, sampled_ids, top_k=top_k)
        ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(logits, sampled_ids, top_k=top_k)
        if top_k == 0:
            _assert_logprobs_close(res, ref_slp, f"V=163840 B={b} {dtype} k=0")
        else:
            got_slp, got_ids, got_tlp = res
            _assert_logprobs_close(got_slp, ref_slp, f"V=163840 B={b} {dtype} k={top_k}")
            assert torch.equal(got_ids, ref_ids), f"top_ids mismatch V=163840 B={b} {dtype} k={top_k}"
            _assert_logprobs_close(got_tlp, ref_tlp, f"V=163840 B={b} {dtype} k={top_k}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compute_logprobs_wide_dynamic_range_and_precision(dtype: torch.dtype) -> None:
    """Verifies max abs error < 1e-5 on extreme dynamic ranges, huge offsets, and monotonic rows."""
    dev = torch.device("cuda")
    v = 163840
    rows = []

    # Row 0: Huge constant shift (~10,000) testing cancellation immunity
    r0 = torch.randn(v, dtype=torch.float32, device=dev) * 2.0 + 10000.0
    rows.append(r0.to(dtype))

    # Row 1: Strictly monotonically increasing (worst-case online rescaling!)
    r1 = torch.linspace(-12.0, 12.0, v, dtype=torch.float32, device=dev)
    rows.append(r1.to(dtype))

    # Row 2: Gently monotonically increasing [0, 1] (many tiny rescales)
    r2 = torch.linspace(0.0, 1.0, v, dtype=torch.float32, device=dev)
    rows.append(r2.to(dtype))

    # Row 3: 1 peak at 0.0 + 163839 small tail entries at -17.0 (tests df64 absorption immunity!)
    r3 = torch.full((v,), -17.0, dtype=dtype, device=dev)
    r3[0] = 0.0
    rows.append(r3)

    # Row 4: 1 peak at 0.0 + 163839 tail entries at -12.0 (~50% mass in tail)
    r4 = torch.full((v,), -12.0, dtype=dtype, device=dev)
    r4[v // 2] = 0.0
    rows.append(r4)

    # Row 5: Wide bimodal dynamic range [-80, +80]
    r5 = torch.linspace(-80.0, 80.0, v, dtype=torch.float32, device=dev)
    r5[12345] = 80.5
    rows.append(r5.to(dtype))

    # Row 6: Extreme negative shift (-5000)
    r6 = torch.randn(v, dtype=torch.float32, device=dev) * 3.0 - 5000.0
    rows.append(r6.to(dtype))

    # Row 7: Strictly monotonically decreasing
    r7 = torch.linspace(12.0, -12.0, v, dtype=torch.float32, device=dev)
    rows.append(r7.to(dtype))

    # Row 8: Forced SMEM candidate queue overflow (>2048 higher elements in middle region!)
    r8 = torch.full((v,), -5.0, dtype=dtype, device=dev)
    r8[20000:25000] = torch.linspace(1.0, 6.0, 5000, dtype=torch.float32, device=dev).to(dtype)
    rows.append(r8)

    # Row 9: Forced SMEM candidate queue overflow with 5000-way tie in middle region!
    r9 = torch.full((v,), -5.0, dtype=dtype, device=dev)
    r9[20000:25000] = 3.5
    rows.append(r9)

    logits = torch.stack(rows, dim=0)
    sampled_ids = torch.tensor(
        [0, v - 1, v // 3, 0, v // 2, 12345, 7, 0, 24999, 20000], dtype=torch.int32, device=dev
    )

    for top_k in (0, 20, 32):
        res = compute_logprobs(logits, sampled_ids, top_k=top_k)
        ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(logits, sampled_ids, top_k=top_k)
        if top_k == 0:
            _assert_logprobs_close(res, ref_slp, f"dynamic-range {dtype} k=0")
        else:
            got_slp, got_ids, got_tlp = res
            _assert_logprobs_close(got_slp, ref_slp, f"dynamic-range {dtype} k={top_k}")
            assert torch.equal(got_ids, ref_ids), f"dynamic-range top_ids mismatch {dtype} k={top_k}"
            _assert_logprobs_close(got_tlp, ref_tlp, f"dynamic-range top_lp {dtype} k={top_k}")

    # Also test forced SMEM queue overflow in Single-CTA mode (N=150, V=24576 -> splits=1)
    v_sc = 24576
    x_sc = torch.full((150, v_sc), -5.0, dtype=dtype, device=dev)
    x_sc[0, 10000:14000] = torch.linspace(1.0, 6.0, 4000, dtype=torch.float32, device=dev).to(dtype)
    x_sc[1, 10000:14000] = 4.0
    x_sc[2:] = torch.randn((148, v_sc), dtype=dtype, device=dev)
    ids_sc = torch.randint(0, v_sc, (150,), dtype=torch.int32, device=dev)
    got_sc = compute_logprobs(x_sc, ids_sc, top_k=32)
    ref_sc = _compute_logprobs_ref(x_sc, ids_sc, top_k=32)
    _assert_logprobs_close(got_sc[0], ref_sc[0], f"single-cta-ovf {dtype}")
    assert torch.equal(got_sc[1], ref_sc[1]), f"single-cta-ovf top_ids mismatch {dtype}"
    _assert_logprobs_close(got_sc[2], ref_sc[2], f"single-cta-ovf top_lp {dtype}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("v", [64, 16384])  # Single-CTA and Split-V
@pytest.mark.parametrize("top_k", [0, 1, 5, 20, 32])
def test_compute_logprobs_adversarial_edges_and_ties(
    dtype: torch.dtype,
    v: int,
    top_k: int,
) -> None:
    dev = torch.device("cuda")
    b = 14
    x = torch.full((b, v), -5.0, dtype=dtype, device=dev)

    # Row 0: All NaN -> -inf everywhere, top_ids = [0..K-1]
    x[0, :] = float("nan")

    # Row 1: All -inf -> -inf everywhere, top_ids = [0..K-1]
    x[1, :] = float("-inf")

    # Row 2: Mixed NaN + -inf with 3 finite tokens (< K when K>=5)
    x[2, :] = float("-inf")
    x[2, :32] = float("nan")  # Entire first vector is NaN!
    x[2, 13] = 2.0
    x[2, v - 1] = 4.0
    x[2, v // 2] = 2.0  # Tie with index 13!

    # Row 3: All tokens equal (massive tie across entire vocab & all splits!)
    x[3, :] = 1.5

    # Row 4: -0.0 and +0.0 ties (must treat identically and break by lowest index!)
    x[4, :] = -10.0
    x[4, 2:18] = -0.0
    x[4, 18:34] = 0.0
    x[4, v - 20 : v] = -0.0

    # Row 5: Single +inf -> logprob = +0.0 at +inf, -inf elsewhere
    x[5, :] = 2.0
    x[5, 42] = float("inf")

    # Row 6: Multiple +inf (3 entries across splits) -> -log(3) at +inf, -inf elsewhere
    x[6, :] = 1.0
    x[6, 5] = float("inf")
    x[6, v // 2] = float("inf")
    x[6, v - 3] = float("inf")

    # Row 7: All +inf -> -log(V), top_ids = [0..K-1]
    x[7, :] = float("inf")

    # Row 8: Full-vector Top-K burst (40 consecutive highest tokens in one region -> forces buf flush!)
    x[8, :] = -20.0
    x[8, 0:40] = torch.linspace(10.0, 12.0, 40, dtype=dtype, device=dev)

    # Row 9: Split-boundary spanning massive tie at rank K boundary
    x[9, :] = -10.0
    x[9, 10] = 5.0
    x[9, v - 10] = 5.0
    # 50 tokens tied at 3.0 scattered across the entire row
    tie_idx = torch.linspace(0, v - 1, 50, device=dev).long().unique()
    x[9, tie_idx] = 3.0
    x[9, 10] = 5.0
    x[9, v - 10] = 5.0

    # Row 10: Scattered NaNs amidst finite values (sampled token is NaN!)
    x[10, :] = torch.linspace(-3.0, 3.0, v, dtype=dtype, device=dev)
    x[10, 7] = float("nan")
    x[10, v - 1] = float("nan")
    x[10, v - 2] = float("nan")

    # Row 11: Out-of-bounds sampled_token_ids = -1 (CUDA Graph padding)
    x[11, :] = torch.linspace(-2.0, 2.0, v, dtype=dtype, device=dev)

    # Row 12: Out-of-bounds sampled_token_ids = V
    x[12, :] = torch.linspace(-2.0, 2.0, v, dtype=dtype, device=dev)

    # Row 13: Grammar-masked 99% -inf with 1 finite token
    x[13, :] = float("-inf")
    x[13, v - 1] = -0.25

    sampled_ids_i64 = torch.tensor(
        [0, 3, 13, v - 1, 5, 42, v // 2, 1, 39, 10, 7, -1, v, v - 1],
        dtype=torch.int64,
        device=dev,
    )
    # Also verify extreme int64 out-of-bounds on row 12
    sampled_ids_i64_oob = sampled_ids_i64.clone()
    sampled_ids_i64_oob[12] = 1 << 40
    sampled_ids_i64_oob[11] = -(1 << 40)

    for ids in (sampled_ids_i64.to(torch.int32), sampled_ids_i64_oob):
        res = compute_logprobs(x, ids, top_k=top_k)
        ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(x, ids, top_k=top_k)
        if top_k == 0:
            _assert_logprobs_close(res, ref_slp, f"adv {dtype} v={v} k=0 {ids.dtype}")
        else:
            got_slp, got_ids, got_tlp = res
            _assert_logprobs_close(got_slp, ref_slp, f"adv slp {dtype} v={v} k={top_k} {ids.dtype}")
            assert torch.equal(got_ids, ref_ids), (
                f"adv top_ids mismatch {dtype} v={v} k={top_k}:\n"
                f"diff rows={(got_ids != ref_ids).any(dim=-1).nonzero().flatten().tolist()}\n"
                f"got={got_ids[(got_ids != ref_ids).any(dim=-1)]}\n"
                f"ref={ref_ids[(got_ids != ref_ids).any(dim=-1)]}"
            )
            _assert_logprobs_close(got_tlp, ref_tlp, f"adv tlp {dtype} v={v} k={top_k} {ids.dtype}")

    # Explicit sanity check on +inf row 6: -log(3)
    res_check = compute_logprobs(x[5:7], torch.tensor([42, v // 2], dtype=torch.int32, device=dev), top_k=0)
    assert res_check[0].item() == 0.0 and not math.copysign(1.0, res_check[0].item()) < 0
    assert abs(res_check[1].item() - (-math.log(3.0))) < 1e-6


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compute_logprobs_strided_views_and_empty(dtype: torch.dtype) -> None:
    torch.manual_seed(777)
    dev = torch.device("cuda")

    # 2D misaligned odd-offset strided view (Split-V: N=6, V=8199)
    big2 = torch.randn((6, 9001), dtype=dtype, device=dev) * 2.5
    sub2 = big2[:, 1:8200]
    ids2 = torch.tensor([0, 8198, -1, 4099, 15, 8199], dtype=torch.int32, device=dev)
    for top_k in (0, 20):
        res = compute_logprobs(sub2, ids2, top_k=top_k)
        ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(sub2, ids2, top_k=top_k)
        if top_k == 0:
            _assert_logprobs_close(res, ref_slp, f"strided-2d {dtype} k=0")
        else:
            _assert_logprobs_close(res[0], ref_slp, f"strided-2d {dtype} k={top_k}")
            assert torch.equal(res[1], ref_ids)
            _assert_logprobs_close(res[2], ref_tlp, f"strided-2d top {dtype} k={top_k}")

    # 3D misaligned strided view [4, 3, 1023]
    big3 = torch.randn((4, 5, 1029), dtype=dtype, device=dev) * 2.0
    sub3 = big3[:, 1:4, 2:1025]
    ids3 = torch.randint(0, 1023, (4, 3), dtype=torch.int64, device=dev)
    res3 = compute_logprobs(sub3, ids3, top_k=16)
    ref3 = _compute_logprobs_ref(sub3, ids3, top_k=16)
    _assert_logprobs_close(res3[0], ref3[0], f"strided-3d {dtype}")
    assert torch.equal(res3[1], ref3[1])
    _assert_logprobs_close(res3[2], ref3[2], f"strided-3d top {dtype}")

    # Singleton outer dimension with stride 0 (valid per contract!)
    row1 = torch.randn((1, 512), dtype=dtype, device=dev)
    view_s0 = torch.as_strided(row1, size=(1, 1, 512), stride=(0, 0, 1))
    ids_s0 = torch.tensor([[17]], dtype=torch.int32, device=dev)
    got_s0 = compute_logprobs(view_s0, ids_s0, top_k=5)
    ref_s0 = _compute_logprobs_ref(view_s0, ids_s0, top_k=5)
    _assert_logprobs_close(got_s0[0], ref_s0[0], f"singleton-stride0 {dtype}")
    assert torch.equal(got_s0[1], ref_s0[1])
    _assert_logprobs_close(got_s0[2], ref_s0[2], f"singleton-stride0 top {dtype}")

    # Empty B=0 and Q=0
    e_b0 = torch.empty((0, 64), dtype=dtype, device=dev)
    ids_b0 = torch.empty((0,), dtype=torch.int32, device=dev)
    assert compute_logprobs(e_b0, ids_b0, top_k=0).shape == (0,)
    slp_b0, tid_b0, tlp_b0 = compute_logprobs(e_b0, ids_b0, top_k=5)
    assert slp_b0.shape == (0,) and tid_b0.shape == (0, 5) and tlp_b0.shape == (0, 5)

    e_q0 = torch.empty((4, 0, 64), dtype=dtype, device=dev)
    ids_q0 = torch.empty((4, 0), dtype=torch.int64, device=dev)
    slp_q0, tid_q0, tlp_q0 = compute_logprobs(e_q0, ids_q0, top_k=5)
    assert slp_q0.shape == (4, 0) and tid_q0.shape == (4, 0, 5) and tlp_q0.shape == (4, 0, 5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("b,v", [(8, 16384), (300, 8192)])  # Split-V and Single-CTA
@pytest.mark.parametrize("top_k", [0, 20])
def test_compute_logprobs_cuda_graph_and_out_buffers(
    dtype: torch.dtype,
    b: int,
    v: int,
    top_k: int,
) -> None:
    torch.manual_seed(909)
    dev = torch.device("cuda")

    logits = torch.randn((b, v), dtype=dtype, device=dev) * 2.0
    sampled_ids = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
    out_slp = torch.empty((b,), dtype=torch.float32, device=dev)
    out_ids = torch.empty((b, top_k), dtype=torch.int32, device=dev) if top_k > 0 else None
    out_tlp = torch.empty((b, top_k), dtype=torch.float32, device=dev) if top_k > 0 else None

    # Warmup outside capture
    res_w = compute_logprobs(
        logits,
        sampled_ids,
        top_k=top_k,
        out_sampled_logprobs=out_slp,
        out_top_ids=out_ids,
        out_top_logprobs=out_tlp,
    )
    if top_k == 0:
        assert res_w.data_ptr() == out_slp.data_ptr()
    else:
        assert res_w[0].data_ptr() == out_slp.data_ptr()
        assert res_w[1].data_ptr() == out_ids.data_ptr()
        assert res_w[2].data_ptr() == out_tlp.data_ptr()

    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        # Warmup on capture stream
        compute_logprobs(
            logits,
            sampled_ids,
            top_k=top_k,
            out_sampled_logprobs=out_slp,
            out_top_ids=out_ids,
            out_top_logprobs=out_tlp,
        )
        stream.synchronize()
        with torch.cuda.graph(g, stream=stream):
            compute_logprobs(
                logits,
                sampled_ids,
                top_k=top_k,
                out_sampled_logprobs=out_slp,
                out_top_ids=out_ids,
                out_top_logprobs=out_tlp,
            )

    # Mutate inputs in-place and replay captured graph
    new_logits = torch.randn((b, v), dtype=dtype, device=dev) * 3.5
    new_logits[0, 5] = float("nan")
    new_ids = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
    new_ids[0] = -1
    logits.copy_(new_logits)
    sampled_ids.copy_(new_ids)
    out_slp.fill_(123.0)
    if top_k > 0:
        out_ids.fill_(-99)
        out_tlp.fill_(123.0)

    g.replay()
    torch.cuda.synchronize()

    ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(logits, sampled_ids, top_k=top_k)
    _assert_logprobs_close(out_slp, ref_slp, f"cudagraph slp {dtype} B={b} V={v} k={top_k}")
    if top_k > 0:
        assert torch.equal(out_ids, ref_ids)
        _assert_logprobs_close(out_tlp, ref_tlp, f"cudagraph tlp {dtype} B={b} V={v} k={top_k}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compute_logprobs_zero_bv_materialization(dtype: torch.dtype) -> None:
    """Proves zero [B, V] FP32 allocation (B=384, V=163840 -> [B, V] FP32 would be 251.7 MiB)."""
    dev = torch.device("cuda")
    b, v = 384, 163840
    logits = torch.randn((b, v), dtype=dtype, device=dev)
    sampled_ids = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
    out_slp = torch.empty((b,), dtype=torch.float32, device=dev)
    out_ids = torch.empty((b, 20), dtype=torch.int32, device=dev)
    out_tlp = torch.empty((b, 20), dtype=torch.float32, device=dev)

    # Warmup (populates caches)
    compute_logprobs(
        logits, sampled_ids, top_k=20,
        out_sampled_logprobs=out_slp, out_top_ids=out_ids, out_top_logprobs=out_tlp,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    base_mem = torch.cuda.memory_allocated(dev)

    compute_logprobs(
        logits, sampled_ids, top_k=20,
        out_sampled_logprobs=out_slp, out_top_ids=out_ids, out_top_logprobs=out_tlp,
    )
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated(dev) - base_mem
    assert peak_delta == 0, f"Expected 0 bytes allocated with pre-allocated outputs, got {peak_delta}"


def test_compute_logprobs_workspace_sizing_and_zero_cutlass() -> None:
    # Single-CTA regimes must require 0 workspace bytes
    assert compute_logprobs_workspace_bytes(384, 163840, 0) == 0
    assert compute_logprobs_workspace_bytes(384, 163840, 32) == 0
    assert compute_logprobs_workspace_bytes(296, 163840, 20) == 0
    assert compute_logprobs_workspace_bytes(288, 163840, 20) == 0
    assert compute_logprobs_workspace_bytes(8, 4096, 20) == 0
    assert compute_logprobs_workspace_bytes(0, 163840, 20) == 0

    # Split-V regimes stay tiny (<= 2 MiB L2-resident across all N & top_k)
    max_ws = 0
    for n in range(1, 300):
        ws = compute_logprobs_workspace_bytes(n, 163840, 32)
        if ws > max_ws:
            max_ws = ws
    assert 0 < max_ws <= 2 * 1024 * 1024, f"Workspace exceeded 2 MiB: {max_ws}"

    # Verify AOT specs count and zero cutlass runtime import
    specs = get_compute_logprobs_aot_specs()
    assert len(specs) == 2
    assert {s.manifest_key for s in specs} == {
        "compute_logprobs[dtype=bf16]",
        "compute_logprobs[dtype=fp32]",
    }
    assert "cutlass" not in sys.modules, "compute_logprobs must not import cutlass at runtime"


def test_compute_logprobs_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    logits = torch.randn((4, 16), dtype=torch.bfloat16, device=dev)
    ids = torch.zeros((4,), dtype=torch.int32, device=dev)

    # Invalid top_k values
    for bad_k in (-1, 33, True, False, 1.5, 17):
        with pytest.raises(ValueError):
            compute_logprobs(logits, ids, top_k=bad_k)  # type: ignore[arg-type]

    # out_top_* provided when top_k == 0
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, top_k=0, out_top_ids=torch.empty((4, 1), dtype=torch.int32, device=dev))
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, top_k=0, out_top_logprobs=torch.empty((4, 1), dtype=torch.float32, device=dev))

    # Wrong logits dtype / device / ndim / strides
    with pytest.raises(ValueError):
        compute_logprobs(logits.to(torch.float16), ids)
    with pytest.raises(ValueError):
        compute_logprobs(logits.cpu(), ids)
    with pytest.raises(ValueError):
        compute_logprobs(logits.reshape(-1), ids)
    with pytest.raises(ValueError):
        compute_logprobs(logits.reshape(2, 2, 4, 4), torch.zeros((2, 2, 4), dtype=torch.int32, device=dev))
    with pytest.raises(ValueError):
        compute_logprobs(logits.t(), torch.zeros((16,), dtype=torch.int32, device=dev))
    with pytest.raises(ValueError):
        # Zero stride on non-singleton outer dim
        bad_outer = torch.as_strided(logits[0], size=(4, 16), stride=(0, 1))
        compute_logprobs(bad_outer, ids)

    # Wrong sampled_token_ids dtype / shape / contiguity / device
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids.to(torch.float32))
    with pytest.raises(ValueError):
        compute_logprobs(logits, torch.zeros((3,), dtype=torch.int32, device=dev))
    with pytest.raises(ValueError):
        compute_logprobs(logits, torch.zeros((8,), dtype=torch.int32, device=dev)[::2])
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids.cpu())

    # Wrong out_* shapes / dtypes / contiguity
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, out_sampled_logprobs=torch.empty((4,), dtype=torch.bfloat16, device=dev))
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, out_sampled_logprobs=torch.empty((8,), dtype=torch.float32, device=dev)[::2])
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, top_k=4, out_top_ids=torch.empty((4, 4), dtype=torch.int64, device=dev))
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, top_k=4, out_top_ids=torch.empty((4, 3), dtype=torch.int32, device=dev))
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, top_k=4, out_top_logprobs=torch.empty((4, 4), dtype=torch.bfloat16, device=dev))
    with pytest.raises(ValueError):
        compute_logprobs(logits, ids, top_k=4, out_top_logprobs=torch.empty((4, 8), dtype=torch.float32, device=dev)[:, ::2])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("b,v", [(1, 17), (3, 257), (7, 4099), (13, 8209), (31, 16411), (127, 65537), (297, 16411)])
def test_compute_logprobs_non_divisible_b_and_prime_v(dtype: torch.dtype, b: int, v: int) -> None:
    """Verify exact FP64 parity on non-divisible B and prime V across Single-CTA and Split-V."""
    torch.manual_seed(3100 + b * 13 + v)
    dev = torch.device("cuda")
    logits = torch.randn((b, v), dtype=dtype, device=dev) * 3.0
    ids = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
    for top_k in (0, 16):
        res = compute_logprobs(logits, ids, top_k=top_k)
        ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(logits, ids, top_k=top_k)
        if top_k == 0:
            _assert_logprobs_close(res, ref_slp, f"prime {dtype} B={b} V={v} k=0")
        else:
            _assert_logprobs_close(res[0], ref_slp, f"prime {dtype} B={b} V={v} k={top_k}")
            assert torch.equal(res[1], ref_ids), f"prime top_ids mismatch {dtype} B={b} V={v}"
            _assert_logprobs_close(res[2], ref_tlp, f"prime tlp {dtype} B={b} V={v} k={top_k}")


@pytest.mark.parametrize("b,v", [(8, 16384), (300, 8192)])  # Split-V and Single-CTA
@pytest.mark.parametrize("top_k", [0, 20])
def test_compute_logprobs_pdl_chained_producer_and_aux_stream(b: int, v: int, top_k: int) -> None:
    """Verify PDL-chained producer (dspark_markov -> compute_logprobs) has zero stale-read race
    in both Single-CTA and Split-V modes, including CUDA Graph capture and high-priority aux_stream."""
    from laoyao_ops.api._dspark_markov import dspark_markov_sample_step

    torch.manual_seed(4200 + b + v + top_k)
    dev = torch.device("cuda")
    r = 512
    w1 = (torch.randn((v, r), device=dev) * (r ** -0.5)).to(torch.bfloat16)
    w2 = (torch.randn((v, r), device=dev) * (r ** -0.5)).to(torch.bfloat16)
    prev = torch.randint(0, v, (b,), dtype=torch.int32, device=dev)
    base = (torch.randn((b, v), device=dev) * 2.0).to(torch.bfloat16)

    draft_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
    sampled_tok = torch.empty((b,), dtype=torch.int32, device=dev)
    out_slp = torch.empty((b,), dtype=torch.float32, device=dev)
    out_ti = torch.empty((b, top_k), dtype=torch.int32, device=dev) if top_k > 0 else None
    out_tl = torch.empty((b, top_k), dtype=torch.float32, device=dev) if top_k > 0 else None

    main_stream = torch.cuda.Stream()
    aux_stream = torch.cuda.Stream(priority=-1)
    a_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
    b_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)

    # Warmup on main_stream
    main_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(main_stream):
        dspark_markov_sample_step(prev, w1, w2, base, out_token_ids=sampled_tok, out_draft_logits=draft_logits)
        compute_logprobs(
            draft_logits, sampled_tok, top_k=top_k,
            out_sampled_logprobs=out_slp, out_top_ids=out_ti, out_top_logprobs=out_tl,
        )
    main_stream.synchronize()

    # Capture PDL-chained producer -> compute_logprobs into a CUDA Graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=main_stream):
        dspark_markov_sample_step(prev, w1, w2, base, out_token_ids=sampled_tok, out_draft_logits=draft_logits)
        compute_logprobs(
            draft_logits, sampled_tok, top_k=top_k,
            out_sampled_logprobs=out_slp, out_top_ids=out_ti, out_top_logprobs=out_tl,
        )

    # Poison outputs/intermediates before each replay so any missing pdl_wait() reads stale garbage!
    for it in range(10):
        prev.copy_(torch.randint(0, v, (b,), dtype=torch.int32, device=dev))
        base.copy_((torch.randn((b, v), device=dev) * 2.5).to(torch.bfloat16))
        draft_logits.fill_(-99.0)
        sampled_tok.fill_(0)
        out_slp.fill_(123.0)
        if top_k > 0:
            out_ti.fill_(-1)
            out_tl.fill_(123.0)

        with torch.cuda.stream(aux_stream):
            _ = torch.matmul(a_aux, b_aux)
        with torch.cuda.stream(main_stream):
            graph.replay()
        torch.cuda.synchronize()

        ref_slp, ref_ids, ref_tlp = _compute_logprobs_ref(draft_logits, sampled_tok, top_k=top_k)
        _assert_logprobs_close(out_slp, ref_slp, f"PDL chain B={b} V={v} k={top_k} it={it}")
        if top_k > 0:
            assert torch.equal(out_ti, ref_ids), f"PDL chain top_ids mismatch B={b} V={v} k={top_k} it={it}"
            _assert_logprobs_close(out_tl, ref_tlp, f"PDL chain top_lp B={b} V={v} k={top_k} it={it}")
