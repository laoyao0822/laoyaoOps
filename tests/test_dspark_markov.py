"""GPU verification suite for fused Markov head single-step sampler (`dspark_markov_sample_step`).

Covers:
- AOT symbol presence (`dspark_markov_sample_step[dtype=bf16]`) and zero `cutlass` runtime import
- Exact parity vs `dspark_markov_sample_step_ref` and `gumbel_noised_argmax_ref` across all 4 SM103 regimes:
  - Regime 1 (B <= 4): B = 1, 2, 3, 4
  - Regime 2 (5 <= B <= 64): B = 5, 7, 8, 15, 16, 17, 32, 33, 64
  - Regime 3 (65 <= B <= 128): B = 65, 96, 128
  - Regime 4 (B > 128, 2-CTA cluster): B = 129, 200, 256, 300
- Greedy (`temperatures=None`), pure stochastic, mixed greedy (`temp<=0` / `NaN`) & stochastic rows,
  `apply_temperature=True/False`, `is_drafting=True/False`, extreme temperatures (`1e-35`, `1e35`, `+inf`)
- `out_draft_logits=None` vs contiguous vs row-strided 3D cache view (`cache[:, step, :]`) vs in-place
  exact alias of `base_logits`
- `prev_token_ids` int32 & int64, strided 1D view (`draft_tokens[:, step]`), and negative / OOB clamping
- `pos` int32 & int64
- NaN / `-inf` / `+inf` / `-0.0` / all-NaN / exact lowest-index tie-breaking
- Arbitrary odd `V` (`1, 7, 13, 31, 33, 63, 65, 127, 129, 257, 4099`) and non-64-multiple / large `R`
  (`R = 8, 16, 24, 56, 64, 72, 128, 512, 520, 768, 1024`) + K3.1p-DSpark full vocab (`V=163840, R=512`)
- `B == 0` empty batch
- Bitwise determinism across repeated launches
- CUDA Graph 7-step sequential Markov chain capture & mutated replay (greedy & stochastic, with & without cache)
- Strict fail-fast contract checks (partial overlap, wrong dtypes/shapes/alignment, missing seeds/pos)
"""

from __future__ import annotations

import sys

import pytest
import torch

from laoyao_ops._core.loader import aot_status
from laoyao_ops.api._dspark_markov import dspark_markov_sample_step
from laoyao_ops.kernels.ref.dspark_markov import dspark_markov_sample_step_ref
from laoyao_ops.kernels.ref.dspark_sampling import gumbel_noised_argmax_ref


def _assert_bf16_close(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape and got.dtype == ref.dtype
        return
    g = got.float()
    r = ref.float()
    # Both NaN match; finite values within BF16 accumulation tolerance.
    nan_match = torch.isnan(g) == torch.isnan(r)
    assert bool(nan_match.all().item()), f"{label}: NaN mask mismatch"
    fin = ~torch.isnan(g)
    if fin.any():
        if not torch.allclose(g[fin], r[fin], atol=2.5e-2, rtol=2.0e-2):
            diff = (g[fin] - r[fin]).abs()
            raise AssertionError(
                f"{label}: BF16 draft_logits mismatch max_abs={diff.max().item():.6g}"
            )


def _make_inputs(
    b: int,
    v: int,
    r: int,
    *,
    v_in: int | None = None,
    seed: int = 123,
    exact_dot: bool = False,
    prev_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    v_in = v if v_in is None else v_in
    prev = torch.randint(0, v_in, (b,), dtype=prev_dtype, device="cuda", generator=g)
    if exact_dot:
        # Small integers in [-2, 2] -> exact FP32 dot product independent of summation order.
        w1 = torch.randint(-2, 3, (v_in, r), device="cuda", generator=g).to(torch.bfloat16)
        w2 = torch.randint(-2, 3, (v, r), device="cuda", generator=g).to(torch.bfloat16)
        base = (torch.randn((b, v), device="cuda", generator=g) * 4.0).to(torch.bfloat16)
    else:
        scale = r ** -0.5
        w1 = (torch.randn((v_in, r), device="cuda", generator=g) * scale).to(torch.bfloat16)
        w2 = (torch.randn((v, r), device="cuda", generator=g) * scale).to(torch.bfloat16)
        base = (torch.randn((b, v), device="cuda", generator=g) * 2.0).to(torch.bfloat16)
    return prev, w1, w2, base


def test_aot_symbol_zero_cutlass() -> None:
    status = aot_status()
    assert status["loaded"], f"Expected precompiled AOT bundle: {status}"
    assert "dspark_markov_sample_step[dtype=bf16]" in status["kernels"], (
        f"Missing dspark_markov_sample_step[dtype=bf16] in AOT bundle: {status['kernels']}"
    )
    assert "cutlass" not in sys.modules, "Runtime AOT load must NOT import cutlass!"


def test_empty_batch() -> None:
    dev = torch.device("cuda")
    prev = torch.empty((0,), dtype=torch.int32, device=dev)
    w1 = torch.randn((32, 64), dtype=torch.bfloat16, device=dev)
    w2 = torch.randn((128, 64), dtype=torch.bfloat16, device=dev)
    base = torch.empty((0, 128), dtype=torch.bfloat16, device=dev)
    out_buf = torch.empty((0,), dtype=torch.int32, device=dev)
    out_logits = torch.empty((0, 128), dtype=torch.bfloat16, device=dev)

    got = dspark_markov_sample_step(prev, w1, w2, base)
    assert got.shape == (0,) and got.dtype == torch.int32 and got.device == base.device

    got2 = dspark_markov_sample_step(
        prev,
        w1,
        w2,
        base,
        temperatures=torch.empty((0,), dtype=torch.float32, device=dev),
        seeds=torch.empty((0,), dtype=torch.int64, device=dev),
        pos=torch.empty((0,), dtype=torch.int32, device=dev),
        out_token_ids=out_buf,
        out_draft_logits=out_logits,
    )
    assert got2.data_ptr() == out_buf.data_ptr()


@pytest.mark.parametrize(
    "b",
    [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 33, 64, 65, 96, 128, 129, 200, 256, 300],
)
def test_all_batch_regimes_exact_parity(b: int) -> None:
    dev = torch.device("cuda")
    v, r = 4096, 512
    prev, w1, w2, base = _make_inputs(b, v, r, seed=1000 + b, exact_dot=True)
    g = torch.Generator(device=dev).manual_seed(2000 + b)

    # 1. Greedy (temperatures=None) with out_draft_logits=None and out_draft_logits=buf
    ref_logits_g = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
    ref_tok_g = dspark_markov_sample_step_ref(prev, w1, w2, base, out_draft_logits=ref_logits_g)

    got_tok_g_nocache = dspark_markov_sample_step(prev, w1, w2, base)
    assert torch.equal(got_tok_g_nocache, ref_tok_g), f"B={b} greedy nocache mismatch"

    got_logits_g = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
    got_tok_g = dspark_markov_sample_step(prev, w1, w2, base, out_draft_logits=got_logits_g)
    assert torch.equal(got_logits_g, ref_logits_g), f"B={b} exact-dot greedy logits mismatch"
    assert torch.equal(got_tok_g, ref_tok_g), f"B={b} greedy cached mismatch"

    # 2. Mixed greedy (temp=0, -1, NaN) and stochastic (temp=0.7, 1.0, 1.5)
    temps = torch.rand((b,), dtype=torch.float32, device=dev, generator=g) * 1.5 + 0.3
    if b >= 1:
        temps[0] = 0.0
    if b >= 2:
        temps[1] = 1.0
    if b >= 3:
        temps[2] = float("nan")
    if b >= 4:
        temps[3] = -0.5
    seeds = torch.randint(-(1 << 60), 1 << 60, (b,), dtype=torch.int64, device=dev, generator=g)
    pos = torch.randint(0, 100000, (b,), dtype=torch.int32 if (b % 2 == 0) else torch.int64, device=dev, generator=g)

    for apply_temp, is_draft in ((True, False), (True, True), (False, True)):
        ref_tok = dspark_markov_sample_step_ref(
            prev,
            w1,
            w2,
            base,
            temperatures=temps,
            seeds=seeds,
            pos=pos,
            apply_temperature=apply_temp,
            is_drafting=is_draft,
        )
        got_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
        got_tok = dspark_markov_sample_step(
            prev,
            w1,
            w2,
            base,
            temperatures=temps,
            seeds=seeds,
            pos=pos,
            apply_temperature=apply_temp,
            is_drafting=is_draft,
            out_draft_logits=got_logits,
        )
        assert torch.equal(got_tok, ref_tok), (
            f"B={b} apply_temp={apply_temp} is_draft={is_draft} token mismatch"
        )
        # Also verify exact agreement with gumbel_noised_argmax_ref on emitted draft logits
        ref_from_emitted = gumbel_noised_argmax_ref(
            got_logits, temps, seeds, pos, apply_temperature=apply_temp, is_drafting=is_draft
        )
        assert torch.equal(got_tok, ref_from_emitted)
        # And nocache must produce the exact same token IDs
        got_tok_nc = dspark_markov_sample_step(
            prev,
            w1,
            w2,
            base,
            temperatures=temps,
            seeds=seeds,
            pos=pos,
            apply_temperature=apply_temp,
            is_drafting=is_draft,
        )
        assert torch.equal(got_tok_nc, got_tok)


@pytest.mark.parametrize(
    "b,v,r",
    [
        # Odd V and small/non-64-multiple R across all regimes
        (1, 1, 8),
        (2, 7, 16),
        (3, 31, 24),
        (4, 33, 56),
        (4, 129, 768),
        (5, 1, 8),
        (7, 13, 24),
        (8, 63, 72),
        (16, 65, 128),
        (32, 257, 520),
        (64, 127, 768),
        (65, 129, 512),
        (128, 255, 1024),
        (129, 63, 512),
        (129, 129, 64),
        (256, 257, 520),
        (260, 1023, 1024),
    ],
)
def test_arbitrary_odd_shapes_and_large_rank(b: int, v: int, r: int) -> None:
    dev = torch.device("cuda")
    v_in = max(16, v + 7)  # Test V_in != V
    prev, w1, w2, base = _make_inputs(b, v, r, v_in=v_in, seed=3000 + b * 17 + v + r)
    g = torch.Generator(device=dev).manual_seed(4000 + b)
    temps = torch.rand((b,), dtype=torch.float32, device=dev, generator=g) + 0.5
    temps[0] = 0.0
    seeds = torch.randint(0, 1 << 50, (b,), dtype=torch.int64, device=dev, generator=g)
    pos = torch.randint(0, 50000, (b,), dtype=torch.int64, device=dev, generator=g)

    got_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
    ref_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)

    got_tok = dspark_markov_sample_step(
        prev,
        w1,
        w2,
        base,
        temperatures=temps,
        seeds=seeds,
        pos=pos,
        is_drafting=True,
        out_draft_logits=got_logits,
    )
    dspark_markov_sample_step_ref(
        prev,
        w1,
        w2,
        base,
        temperatures=temps,
        seeds=seeds,
        pos=pos,
        is_drafting=True,
        out_draft_logits=ref_logits,
    )
    _assert_bf16_close(got_logits, ref_logits, f"odd B={b} V={v} R={r}")
    # Sampled token MUST match gumbel_noised_argmax_ref on the exact BF16 draft logits bit-for-bit!
    expected_tok = gumbel_noised_argmax_ref(
        got_logits, temps, seeds, pos, apply_temperature=True, is_drafting=True
    )
    assert torch.equal(got_tok, expected_tok), f"odd B={b} V={v} R={r} token parity mismatch"

    # Also verify nocache matches cached token bit-for-bit
    got_tok_nc = dspark_markov_sample_step(
        prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos, is_drafting=True
    )
    assert torch.equal(got_tok_nc, got_tok)


def test_k31p_full_vocab_parity() -> None:
    """Test realistic K3.1p-DSpark V=163840, R=512 across all 4 regimes."""
    dev = torch.device("cuda")
    v, r = 163840, 512
    g = torch.Generator(device=dev).manual_seed(777)
    scale = r ** -0.5
    w1 = (torch.randn((v, r), device=dev, generator=g) * scale).to(torch.bfloat16)
    w2 = (torch.randn((v, r), device=dev, generator=g) * scale).to(torch.bfloat16)

    for b in (1, 4, 8, 32, 64, 128, 256):
        prev = torch.randint(0, v, (b,), dtype=torch.int32, device=dev, generator=g)
        base = (torch.randn((b, v), device=dev, generator=g) * 2.0).to(torch.bfloat16)
        temps = torch.full((b,), 0.8, dtype=torch.float32, device=dev)
        temps[0] = 0.0
        seeds = torch.randint(0, 1 << 50, (b,), dtype=torch.int64, device=dev, generator=g)
        pos = torch.arange(b, dtype=torch.int32, device=dev) + 42

        got_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
        got_tok = dspark_markov_sample_step(
            prev,
            w1,
            w2,
            base,
            temperatures=temps,
            seeds=seeds,
            pos=pos,
            is_drafting=True,
            out_draft_logits=got_logits,
        )
        # Verify draft logits match PyTorch BF16 GEMM + add
        ref_logits = (
            base.float() + torch.matmul(w1[prev.long()].float(), w2.float().t())
        ).to(torch.bfloat16)
        _assert_bf16_close(got_logits, ref_logits, f"K3.1p B={b}")

        # Verify exact bit-for-bit token match with gumbel_noised_argmax_ref on emitted logits
        ref_tok = gumbel_noised_argmax_ref(
            got_logits, temps, seeds, pos, apply_temperature=True, is_drafting=True
        )
        assert torch.equal(got_tok, ref_tok), f"K3.1p B={b} token parity mismatch"

        # Verify nocache matches cached bit-for-bit
        got_tok_nc = dspark_markov_sample_step(
            prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos, is_drafting=True
        )
        assert torch.equal(got_tok_nc, got_tok), f"K3.1p B={b} nocache determinism mismatch"


def test_prev_token_clamping_and_dtypes() -> None:
    """Negative padded IDs (-1, -10^12) and OOB IDs (>= V_in) clamp safely to [0, V_in - 1]."""
    dev = torch.device("cuda")
    v_in, v, r = 64, 512, 128
    for b, prev_dtype in ((4, torch.int32), (16, torch.int64), (128, torch.int32), (256, torch.int64)):
        _, w1, w2, base = _make_inputs(b, v, r, v_in=v_in, seed=55 + b, exact_dot=True)
        prev = torch.arange(b, dtype=prev_dtype, device=dev)
        prev[0] = -1
        prev[1] = -999999
        prev[2] = v_in
        prev[3] = v_in + 123456
        if prev_dtype == torch.int64:
            prev[0] = -(1 << 40)
            prev[3] = 1 << 40

        got_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
        ref_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
        got_tok = dspark_markov_sample_step(prev, w1, w2, base, out_draft_logits=got_logits)
        ref_tok = dspark_markov_sample_step_ref(prev, w1, w2, base, out_draft_logits=ref_logits)
        assert torch.equal(got_logits, ref_logits), f"clamp B={b} dtype={prev_dtype} logits mismatch"
        assert torch.equal(got_tok, ref_tok), f"clamp B={b} dtype={prev_dtype} tok mismatch"

    # Non-contiguous 1D prev_token_ids slice (e.g. draft_tokens[:, step])
    b = 32
    _, w1, w2, base = _make_inputs(b, v, r, v_in=v_in, seed=88, exact_dot=True)
    draft_buf = torch.randint(-2, v_in + 2, (b, 7), dtype=torch.int32, device=dev)
    prev_slice = draft_buf[:, 3]
    assert prev_slice.stride(0) == 7
    got_tok = dspark_markov_sample_step(prev_slice, w1, w2, base)
    ref_tok = dspark_markov_sample_step_ref(prev_slice, w1, w2, base)
    assert torch.equal(got_tok, ref_tok)


def test_strided_views_and_inplace_alias() -> None:
    """Row-strided base_logits & out_draft_logits views (e.g. [B, steps, V]) + in-place alias."""
    dev = torch.device("cuda")
    steps = 7
    for b, v in ((3, 512), (3, 513), (16, 1024), (16, 1027), (130, 512), (130, 515)):
        r = 512
        prev, w1, w2, _ = _make_inputs(b, v, r, seed=600 + b + v, exact_dot=True)
        base_all = torch.randn((b, steps, v), dtype=torch.bfloat16, device=dev)
        cache_all = torch.full((b, steps, v), -7.0, dtype=torch.bfloat16, device=dev)

        step = 3
        base_view = base_all[:, step, :]
        cache_view = cache_all[:, step, :]
        ref_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
        ref_tok = dspark_markov_sample_step_ref(prev, w1, w2, base_view, out_draft_logits=ref_logits)

        got_tok = dspark_markov_sample_step(prev, w1, w2, base_view, out_draft_logits=cache_view)
        assert torch.equal(got_tok, ref_tok)
        assert torch.equal(cache_view, ref_logits)
        # Adjacent steps untouched
        assert torch.all(cache_all[:, step - 1, :] == -7.0)
        assert torch.all(cache_all[:, step + 1, :] == -7.0)

        # In-place exact alias: out_draft_logits is base_view
        inplace_buf = base_all.clone()
        inplace_view = inplace_buf[:, step, :]
        got_tok_ip = dspark_markov_sample_step(
            prev, w1, w2, inplace_view, out_draft_logits=inplace_view
        )
        assert torch.equal(got_tok_ip, ref_tok)
        assert torch.equal(inplace_view, ref_logits)

        # Broadcast stride(0) == 0 base_logits
        base_bcast = base_view[:1].expand(b, v)
        ref_bcast = dspark_markov_sample_step_ref(prev, w1, w2, base_bcast)
        got_bcast = dspark_markov_sample_step(prev, w1, w2, base_bcast)
        assert torch.equal(got_bcast, ref_bcast)


def test_nan_inf_ties_and_extreme_temperatures() -> None:
    """Strict NaN -> -inf, lowest-index tie-breaking, +-inf, -0.0, extreme temps."""
    dev = torch.device("cuda")
    v, r = 513, 64
    for b in (4, 16, 128, 140):
        prev = torch.zeros((b,), dtype=torch.int32, device=dev)
        # Zero weights so final logits == base_logits exactly (testing exact edge values).
        w1 = torch.zeros((16, r), dtype=torch.bfloat16, device=dev)
        w2 = torch.zeros((v, r), dtype=torch.bfloat16, device=dev)
        base = torch.full((b, v), -5.0, dtype=torch.bfloat16, device=dev)

        # Row 0: all NaN -> lowest index 0
        base[0, :] = float("nan")
        # Row 1: exact ties across multiple splits (indices 17, 200, 512) -> lowest index 17
        base[1, 17] = 3.5
        base[1, 200] = 3.5
        base[1, 512] = 3.5
        # Row 2: mix of NaN, -inf, -0.0, +0.0 -> lowest index of 0.0 (index 5)
        base[2, :] = float("-inf")
        base[2, 0] = float("nan")
        base[2, 5] = -0.0
        base[2, 10] = 0.0
        # Row 3: +inf ties at indices 64 and 300 -> lowest index 64
        base[3, 64] = float("inf")
        base[3, 300] = float("inf")
        if b > 4:
            # Row 4: all -inf -> lowest index 0
            base[4, :] = float("-inf")

        # Greedy check
        got_g = dspark_markov_sample_step(prev, w1, w2, base)
        ref_g = dspark_markov_sample_step_ref(prev, w1, w2, base)
        assert torch.equal(got_g, ref_g), f"B={b} NaN/tie greedy mismatch"
        assert got_g[0].item() == 0
        assert got_g[1].item() == 17
        assert got_g[2].item() == 5
        assert got_g[3].item() == 64

        # Stochastic with extreme temps (0, NaN, 1e-35, 1e35, +inf, 0.7)
        temps = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
        temps[0] = 1.0
        temps[1] = 0.0  # greedy tie-break
        temps[2] = 1e-35  # !use_fast_inv
        temps[3] = float("inf")  # inf / inf -> NaN -> -inf!
        if b > 5:
            temps[4] = 1.0  # all -inf stochastic -> index 0
            temps[5] = 1e35  # !use_fast_inv
        seeds = torch.arange(b, dtype=torch.int64, device=dev) + 999
        pos = torch.arange(b, dtype=torch.int64, device=dev) + 7

        got_s = dspark_markov_sample_step(
            prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos
        )
        ref_s = dspark_markov_sample_step_ref(
            prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos
        )
        assert torch.equal(got_s, ref_s), f"B={b} NaN/tie/extreme-temp stochastic mismatch"


@pytest.mark.parametrize("b", [1, 16, 64, 128, 256])
def test_cuda_graph_7step_chain(b: int) -> None:
    """Capture and replay a 7-step sequential Markov drafting chain in a CUDA Graph."""
    dev = torch.device("cuda")
    v, r, steps = 8192, 512, 7
    _, w1, w2, _ = _make_inputs(b, v, r, seed=9000 + b, exact_dot=True)
    g = torch.Generator(device=dev).manual_seed(9500 + b)

    base_all = torch.randn((b, steps, v), dtype=torch.bfloat16, device=dev, generator=g)
    cache_all = torch.empty((b, steps, v), dtype=torch.bfloat16, device=dev)
    anchor_prev = torch.randint(-1, v + 1, (b,), dtype=torch.int32, device=dev, generator=g)
    step_tokens = [torch.empty((b,), dtype=torch.int32, device=dev) for _ in range(steps)]
    temps = torch.rand((b,), dtype=torch.float32, device=dev, generator=g) + 0.5
    temps[0] = 0.0
    seeds = torch.randint(0, 1 << 50, (b,), dtype=torch.int64, device=dev, generator=g)
    pos_steps = [torch.full((b,), 100 + s, dtype=torch.int32, device=dev) for s in range(steps)]

    def run_chain() -> None:
        cur = anchor_prev
        for s in range(steps):
            cur = dspark_markov_sample_step(
                cur,
                w1,
                w2,
                base_all[:, s, :],
                temperatures=temps,
                seeds=seeds,
                pos=pos_steps[s],
                is_drafting=True,
                out_token_ids=step_tokens[s],
                out_draft_logits=cache_all[:, s, :],
            )

    # Warmup on side stream before capture
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        run_chain()
    torch.cuda.current_stream().wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side_stream):
        run_chain()

    # Mutate all dynamic inputs and replay!
    anchor_prev.copy_(torch.randint(-1, v + 1, (b,), dtype=torch.int32, device=dev, generator=g))
    base_all.copy_(torch.randn((b, steps, v), dtype=torch.bfloat16, device=dev, generator=g))
    seeds.copy_(torch.randint(0, 1 << 50, (b,), dtype=torch.int64, device=dev, generator=g))
    cache_all.zero_()
    for t in step_tokens:
        t.fill_(-99)

    graph.replay()
    torch.cuda.synchronize()

    # Compare every step against pure PyTorch reference
    ref_cur = anchor_prev.clone()
    for s in range(steps):
        ref_logits = torch.empty((b, v), dtype=torch.bfloat16, device=dev)
        ref_tok = dspark_markov_sample_step_ref(
            ref_cur,
            w1,
            w2,
            base_all[:, s, :],
            temperatures=temps,
            seeds=seeds,
            pos=pos_steps[s],
            is_drafting=True,
            out_draft_logits=ref_logits,
        )
        assert torch.equal(cache_all[:, s, :], ref_logits), f"CUDAGraph B={b} step={s} logits mismatch"
        assert torch.equal(step_tokens[s], ref_tok), f"CUDAGraph B={b} step={s} token mismatch"
        ref_cur = ref_tok


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    b, v, r = 8, 128, 64
    prev = torch.zeros((b,), dtype=torch.int32, device=dev)
    w1 = torch.randn((v, r), dtype=torch.bfloat16, device=dev)
    w2 = torch.randn((v, r), dtype=torch.bfloat16, device=dev)
    base = torch.randn((b, v), dtype=torch.bfloat16, device=dev)
    temps = torch.ones((b,), dtype=torch.float32, device=dev)
    seeds = torch.ones((b,), dtype=torch.int64, device=dev)
    pos = torch.ones((b,), dtype=torch.int32, device=dev)

    # Missing seeds/pos when temperatures is provided
    with pytest.raises(ValueError):
        dspark_markov_sample_step(prev, w1, w2, base, temperatures=temps)
    with pytest.raises(ValueError):
        dspark_markov_sample_step(prev, w1, w2, base, temperatures=temps, seeds=seeds)

    # Invalid R not divisible by 8
    with pytest.raises(ValueError):
        dspark_markov_sample_step(
            prev,
            torch.randn((v, 12), dtype=torch.bfloat16, device=dev),
            torch.randn((v, 12), dtype=torch.bfloat16, device=dev),
            base,
        )

    # Overlapping rows in out_draft_logits (broadcast)
    with pytest.raises(ValueError):
        dspark_markov_sample_step(prev, w1, w2, base, out_draft_logits=base[:1].expand(b, v))

    # Wrong dtype for base_logits
    with pytest.raises(ValueError):
        dspark_markov_sample_step(prev, w1, w2, base.float())

    # Wrong bool type
    with pytest.raises(ValueError):
        dspark_markov_sample_step(prev, w1, w2, base, is_drafting=1)  # type: ignore[arg-type]

    # Non-contiguous w2
    with pytest.raises(ValueError):
        dspark_markov_sample_step(prev, w1, w2.t().contiguous().t(), base)

    # Non-contiguous seeds
    with pytest.raises(ValueError):
        dspark_markov_sample_step(
            prev, w1, w2, base, temperatures=temps, seeds=torch.zeros((b, 2), dtype=torch.int64, device=dev)[:, 0], pos=pos
        )


@pytest.mark.parametrize("b", [1, 3, 7, 13, 31, 33, 63, 65, 127])
def test_non_divisible_batch_sizes_exact_parity(b: int) -> None:
    """Verify exact parity on non-divisible/prime batch sizes across all regimes (greedy & stochastic)."""
    dev = torch.device("cuda")
    v, r = 4099, 512
    prev, w1, w2, base = _make_inputs(b, v, r, seed=7100 + b, exact_dot=True)
    g = torch.Generator(device=dev).manual_seed(7200 + b)
    temps = torch.rand((b,), dtype=torch.float32, device=dev, generator=g) + 0.4
    temps[0] = 0.0
    seeds = torch.randint(0, 1 << 50, (b,), dtype=torch.int64, device=dev, generator=g)
    pos = torch.arange(b, dtype=torch.int32, device=dev) + 17

    ref_g = dspark_markov_sample_step_ref(prev, w1, w2, base)
    got_g = dspark_markov_sample_step(prev, w1, w2, base)
    assert torch.equal(got_g, ref_g), f"non-div B={b} greedy mismatch"

    ref_s = dspark_markov_sample_step_ref(
        prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos, is_drafting=True
    )
    got_s = dspark_markov_sample_step(
        prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos, is_drafting=True
    )
    assert torch.equal(got_s, ref_s), f"non-div B={b} stochastic mismatch"


def test_pdl_tcgen05_chain_and_high_priority_aux_stream_stress() -> None:
    """Stress back-to-back tcgen05 (matmul/paged_gqa) -> dspark_markov -> dspark_markov PDL chain
    under concurrent high-priority aux_stream contention (verifies zero Blackwell TMEM+PDL AB-BA deadlock)."""
    from laoyao_ops.api._paged_gqa import paged_gqa_fwd

    dev = torch.device("cuda")
    v, r = 8192, 512
    aux_stream = torch.cuda.Stream(priority=-1)
    main_stream = torch.cuda.Stream()
    a_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
    b_aux = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)

    # Small tcgen05 paged_gqa fixture to precede dspark_markov on the exact same stream
    q_attn = torch.randn((1, 6, 12, 64), dtype=torch.bfloat16, device=dev) * 0.3
    kv_attn = torch.randn((65, 2, 64, 2, 64), dtype=torch.bfloat16, device=dev) * 0.3
    bt_attn = torch.arange(1, 65, dtype=torch.int32, device=dev).unsqueeze(0)
    sl_attn = torch.tensor([4096], dtype=torch.int32, device=dev)

    for b in (8, 32, 64, 128):
        prev, w1, w2, base = _make_inputs(b, v, r, seed=8100 + b, exact_dot=True)
        g = torch.Generator(device=dev).manual_seed(8200 + b)
        temps = torch.rand((b,), dtype=torch.float32, device=dev, generator=g) + 0.5
        seeds = torch.randint(0, 1 << 50, (b,), dtype=torch.int64, device=dev, generator=g)
        pos = torch.arange(b, dtype=torch.int32, device=dev)

        # Compute 4-step reference chain
        ref_cur = prev.clone()
        for step in range(4):
            ref_cur = dspark_markov_sample_step_ref(
                ref_cur, w1, w2, base,
                temperatures=None if (step % 2 == 0) else temps,
                seeds=None if (step % 2 == 0) else seeds,
                pos=None if (step % 2 == 0) else pos,
            )

        main_stream.wait_stream(torch.cuda.current_stream())
        aux_stream.wait_stream(torch.cuda.current_stream())
        got_cur = prev
        for it in range(8):
            with torch.cuda.stream(aux_stream):
                _ = torch.matmul(a_aux, b_aux)
            with torch.cuda.stream(main_stream):
                # tcgen05 paged_gqa (Split-KV + PDL) -> 4x back-to-back dspark_markov (greedy/stoch)
                _ = paged_gqa_fwd(q_attn, kv_attn, block_table=bt_attn, seq_lens=sl_attn, causal=True)
                cur = prev
                for step in range(4):
                    cur = dspark_markov_sample_step(
                        cur, w1, w2, base,
                        temperatures=None if (step % 2 == 0) else temps,
                        seeds=None if (step % 2 == 0) else seeds,
                        pos=None if (step % 2 == 0) else pos,
                    )
                if it == 7:
                    got_cur = cur
        torch.cuda.synchronize()
        assert torch.equal(got_cur, ref_cur), f"PDL tcgen05->markov chain B={b} mismatch"


def test_multibucket_all_greedy_sibling_cuda_graph_capture() -> None:
    """Warm up with ONLY B=8 stochastic, then capture CUDA Graphs across multiple buckets
    (B=8, 16, 32, 64, 128) for BOTH all_greedy=True and all_greedy=False siblings."""
    dev = torch.device("cuda")
    v, r = 4096, 512
    _, w1, w2, _ = _make_inputs(128, v, r, seed=8500, exact_dot=True)

    # Single warmup on B=8 stochastic ONLY
    prev_w, _, _, base_w = _make_inputs(8, v, r, seed=8501, exact_dot=True)
    temps_w = torch.ones((8,), dtype=torch.float32, device=dev)
    seeds_w = torch.arange(8, dtype=torch.int64, device=dev) + 1
    pos_w = torch.arange(8, dtype=torch.int32, device=dev)
    dspark_markov_sample_step(prev_w, w1, w2, base_w, temperatures=temps_w, seeds=seeds_w, pos=pos_w)
    torch.cuda.synchronize()

    side_stream = torch.cuda.Stream()
    for b in (8, 16, 32, 64, 128):
        prev, _, _, base = _make_inputs(b, v, r, seed=8600 + b, exact_dot=True)
        temps = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
        seeds = torch.arange(b, dtype=torch.int64, device=dev) + 100
        pos = torch.arange(b, dtype=torch.int32, device=dev) + 5
        out_g = torch.empty((b,), dtype=torch.int32, device=dev)
        out_s = torch.empty((b,), dtype=torch.int32, device=dev)

        # Capture BOTH all_greedy=True (temperatures=None) and all_greedy=False in one graph
        side_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side_stream):
            dspark_markov_sample_step(prev, w1, w2, base, out_token_ids=out_g)
            dspark_markov_sample_step(
                prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos, out_token_ids=out_s
            )

        # Mutate inputs and replay
        prev_new, _, _, base_new = _make_inputs(b, v, r, seed=8700 + b, exact_dot=True)
        prev.copy_(prev_new)
        base.copy_(base_new)
        out_g.fill_(-1)
        out_s.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()

        ref_g = dspark_markov_sample_step_ref(prev, w1, w2, base)
        ref_s = dspark_markov_sample_step_ref(prev, w1, w2, base, temperatures=temps, seeds=seeds, pos=pos)
        assert torch.equal(out_g, ref_g), f"Multi-bucket CG B={b} greedy mismatch"
        assert torch.equal(out_s, ref_s), f"Multi-bucket CG B={b} stoch mismatch"
