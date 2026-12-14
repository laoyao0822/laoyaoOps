"""GPU verification & B300 benchmark suite for Blackwell CUDA AOT `gelu`.

Covers:
  - Zero-`cutlass` runtime loading and fail-fast contract validation.
  - Exhaustive 65,536 BF16 bit-pattern verification for BOTH `approximate="tanh"` (0 ULP exact)
    and `approximate="none"` (<= 1 ULP across all 65,536 values) across all alignment paths
    (32B `v8`, 16B `v4`, and 2B misaligned scalar), including `±0`, `±inf`, `NaN`, `±max_finite`,
    and subnormals.
  - Arbitrary N-D shapes, empty tensors (`numel == 0`), odd sizes (`1, 3, 7, 15, 17, 31, 33, ...`),
    large >40M-elem HBM tensors, row-major strided 2D (32B/16B/2B aligned, broadcast `stride(0)==0`,
    disjoint parent slices), and exact in-place (`out is x` & identical-layout views).
  - CUDA Graph capture and mutated replays.
  - Optional `--bench` B300 CUDA Graph benchmark vs `torch.nn.functional.gelu` across MoonViT shapes.
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F

import laoyao_ops as ops
from laoyao_ops.api._gelu import gelu


def _ordered_bf16_i32(t: torch.Tensor) -> torch.Tensor:
    u = t.contiguous().view(torch.uint16).to(torch.int32)
    return torch.where((u & 0x8000) != 0, 0x8000 - u, u)


def _assert_gelu_match(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    approximate: str,
    label: str,
) -> tuple[int, int]:
    assert got.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16, (
        f"{label}: dtype mismatch {got.dtype} vs {ref.dtype}"
    )
    assert got.shape == ref.shape, f"{label}: shape mismatch {got.shape} vs {ref.shape}"
    if got.numel() == 0:
        return 0, 0

    got_c = got.contiguous()
    ref_c = ref.contiguous()
    ref_nan = torch.isnan(ref_c)
    got_nan = torch.isnan(got_c)
    assert torch.equal(got_nan, ref_nan), (
        f"{label}: NaN mask mismatch (got_nan={got_nan.sum().item()}, ref_nan={ref_nan.sum().item()})"
    )
    non_nan = ~ref_nan
    if not non_nan.any():
        return 0, 0

    # Inf must match exact sign & position
    ref_inf = torch.isinf(ref_c)
    got_inf = torch.isinf(got_c)
    assert torch.equal(got_inf, ref_inf), f"{label}: Inf mask mismatch"
    if ref_inf.any():
        assert torch.equal(got_c[ref_inf], ref_c[ref_inf]), f"{label}: Inf sign mismatch"

    fin = non_nan & ~ref_inf
    if not fin.any():
        return 0, 0

    ulp = (_ordered_bf16_i32(got_c[fin]) - _ordered_bf16_i32(ref_c[fin])).abs()
    max_ulp = int(ulp.max().item())
    n_diff = int((ulp > 0).sum().item())
    limit = 0 if approximate == "tanh" else 1
    assert max_ulp <= limit, (
        f"{label} (approximate={approximate!r}): max_ulp={max_ulp} > {limit} (diffs={n_diff})"
    )
    return max_ulp, n_diff


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def test_exhaustive_65536_bf16() -> None:
    dev = torch.device("cuda")
    bits = torch.arange(65536, dtype=torch.int32, device=dev).to(torch.uint16)
    x_all = bits.view(torch.bfloat16)

    for approximate in ("tanh", "none"):
        ref = F.gelu(x_all, approximate=approximate)

        # 1. 32B-aligned 256-bit v8 path
        got_v8 = gelu(x_all, approximate=approximate)
        max_ulp, n_diff = _assert_gelu_match(
            got_v8, ref, approximate=approximate, label=f"exhaustive v8 {approximate}"
        )

        # Explicit special-value bit checks
        got_u16 = got_v8.view(torch.uint16)
        ref_u16 = ref.view(torch.uint16)
        assert int(got_u16[0x0000].item()) == 0x0000, f"{approximate}: +0 mismatch"
        assert int(got_u16[0x8000].item()) == 0x8000, f"{approximate}: -0 mismatch"
        assert int(got_u16[0x7F80].item()) == 0x7F80, f"{approximate}: +inf mismatch"
        assert torch.isnan(got_v8[0xFF80]).item(), f"{approximate}: -inf must match PyTorch NaN"
        assert torch.isnan(got_v8[0x7FC0]).item(), f"{approximate}: qNaN mismatch"
        assert int(got_u16[0x7F7F].item()) == 0x7F7F, f"{approximate}: +max_finite mismatch"
        assert int(got_u16[0xFF7F].item()) == 0x8000, f"{approximate}: -max_finite must be -0.0"
        assert int(got_u16[0x0001].item()) == int(ref_u16[0x0001].item()), f"{approximate}: min subnormal"
        assert int(got_u16[0x0002].item()) == int(ref_u16[0x0002].item()), f"{approximate}: 2*min subnormal"
        fin = torch.isfinite(x_all)
        assert not torch.isnan(got_v8[fin]).any(), f"{approximate}: finite input produced NaN!"

        # 2. 16B-only aligned 128-bit v4 path (offset by 8 bf16 = 16 bytes)
        pad_in = torch.empty(65536 + 16, dtype=torch.bfloat16, device=dev)
        pad_out = torch.empty(65536 + 16, dtype=torch.bfloat16, device=dev)
        x_v4 = pad_in[8 : 8 + 65536]
        o_v4 = pad_out[8 : 8 + 65536]
        x_v4.copy_(x_all)
        gelu(x_v4, approximate=approximate, out=o_v4)
        assert torch.equal(o_v4[fin].view(torch.uint16), got_v8[fin].view(torch.uint16)), (
            f"{approximate}: v4 path differs from v8 path"
        )

        # 3. 2B misaligned scalar path (offset by 1 bf16 = 2 bytes) — verifies scalar math matches f32x2!
        x_sc = pad_in[1 : 1 + 65536]
        o_sc = pad_out[1 : 1 + 65536]
        x_sc.copy_(x_all)
        gelu(x_sc, approximate=approximate, out=o_sc)
        _assert_gelu_match(o_sc, ref, approximate=approximate, label=f"exhaustive scalar {approximate}")

        print(
            f"[PASS] exhaustive 65,536 BF16 ({approximate:4s}): "
            f"max_ulp={max_ulp}, 1-ulp diffs={n_diff}/65536 (v8 + v4 + scalar + specials)"
        )


def test_shapes_tails_and_inplace() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")

    # 1. Empty tensors (zero kernel launch)
    for shape in [(0,), (0, 4096), (4, 0), (2, 0, 17)]:
        x = torch.empty(shape, dtype=torch.bfloat16, device=dev)
        for approx in ("none", "tanh"):
            y = gelu(x, approximate=approx)
            assert y.shape == shape and y.dtype == torch.bfloat16 and y.numel() == 0
            y_ip = gelu(x, approximate=approx, out=x)
            assert y_ip.data_ptr() == x.data_ptr()

    # 2. Odd & boundary 1D sizes (hits v8 + tail, v4 + tail, and <8 scalar)
    odd_sizes = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 257, 4096, 4097]
    for n in odd_sizes:
        x = torch.randn((n,), dtype=torch.bfloat16, device=dev) * 3.0
        for approx in ("none", "tanh"):
            ref = F.gelu(x, approximate=approx)
            got = gelu(x, approximate=approx)
            _assert_gelu_match(got, ref, approximate=approx, label=f"1d n={n} {approx}")

            # Exact in-place out=x
            x_ip = x.clone()
            ret = gelu(x_ip, approximate=approx, out=x_ip)
            assert ret.data_ptr() == x_ip.data_ptr()
            _assert_gelu_match(x_ip, ref, approximate=approx, label=f"1d inplace n={n} {approx}")

            # 16B-only slice (offset 8) + tail & 2B misaligned slice (offset 1) + in-place
            buf = torch.randn((n + 16,), dtype=torch.bfloat16, device=dev) * 3.0
            for off in (1, 8):
                sl = buf[off : off + n]
                ref_sl = F.gelu(sl, approximate=approx)
                got_sl = gelu(sl, approximate=approx)
                _assert_gelu_match(got_sl, ref_sl, approximate=approx, label=f"1d off={off} n={n}")
                sl_ip = buf.clone()
                before = sl_ip[:off].clone()
                after = sl_ip[off + n :].clone()
                gelu(sl_ip[off : off + n], approximate=approx, out=sl_ip[off : off + n])
                _assert_gelu_match(
                    sl_ip[off : off + n], ref_sl, approximate=approx, label=f"1d ip off={off} n={n}"
                )
                assert torch.equal(sl_ip[:off], before) and torch.equal(sl_ip[off + n :], after)

    # 3. N-D contiguous shapes (2D, 3D, 4D, MoonViT, and >40M-elem non-evict HBM path)
    nd_shapes = [
        (1, 1),
        (3, 7),
        (2, 5, 17),
        (2, 3, 4, 33),
        (256, 4096),
        (576, 4096),
        (16384, 4096),  # 67.1M elems > 40M threshold (exercises non-evict v8 path!)
    ]
    for shape in nd_shapes:
        x = torch.randn(shape, dtype=torch.bfloat16, device=dev) * 2.5
        for approx in ("none", "tanh"):
            ref = F.gelu(x, approximate=approx)
            got = gelu(x, approximate=approx)
            _assert_gelu_match(got, ref, approximate=approx, label=f"nd {shape} {approx}")
            if shape != (16384, 4096):
                x_ip = x.clone()
                gelu(x_ip, approximate=approx, out=x_ip.view(shape))
                _assert_gelu_match(x_ip, ref, approximate=approx, label=f"nd inplace {shape} {approx}")

    print("[PASS] arbitrary shapes, empty, odd tails, misaligned slices, >40M HBM path & in-place")


def test_strided_2d() -> None:
    torch.manual_seed(2027)
    dev = torch.device("cuda")

    cases = [
        # (M, N, pad_cols, col_off) -> hits 32B v8, 32B v8+tail, 16B v4, 16B v4+tail, 2B scalar
        (0, 64, 16, 0),
        (7, 0, 16, 0),
        (1, 33, 15, 0),
        (17, 4096, 32, 0),    # 32B-aligned v8
        (19, 515, 13, 0),     # 32B-aligned v8 + scalar tail (stride=528 % 16 == 0)
        (13, 64, 8, 8),       # 16B-only v4 (stride=72 % 16 == 8, off=8)
        (11, 25, 7, 8),       # 16B-only v4 + tail (stride=32, off=8 -> 16B aligned)
        (23, 37, 4, 1),       # 2B misaligned scalar (odd stride=41, off=1)
        (257, 17, 3, 3),      # 2B misaligned scalar
    ]
    for m, n, pad, off in cases:
        parent_in = torch.randn((m, off + n + pad), dtype=torch.bfloat16, device=dev) * 3.0
        parent_out = torch.randn((m, off + n + pad), dtype=torch.bfloat16, device=dev)
        xs = parent_in[:, off : off + n]
        os_ = parent_out[:, off : off + n]

        for approx in ("none", "tanh"):
            ref = F.gelu(xs, approximate=approx)
            # Strided input -> allocated contiguous output
            got = gelu(xs, approximate=approx)
            assert got.is_contiguous()
            _assert_gelu_match(got, ref, approximate=approx, label=f"strided2d alloc {(m, n, pad, off)}")

            # Strided input -> strided output (guard columns untouched)
            p_out = parent_out.clone()
            guard_l = p_out[:, :off].clone()
            guard_r = p_out[:, off + n :].clone()
            ret = gelu(xs, approximate=approx, out=p_out[:, off : off + n])
            assert ret.data_ptr() == p_out[:, off : off + n].data_ptr()
            _assert_gelu_match(
                p_out[:, off : off + n], ref, approximate=approx, label=f"strided2d out {(m, n, pad, off)}"
            )
            assert torch.equal(p_out[:, :off], guard_l) and torch.equal(p_out[:, off + n :], guard_r)

            # Exact in-place strided 2D (guard columns untouched)
            p_ip = parent_in.clone()
            ip_l = p_ip[:, :off].clone()
            ip_r = p_ip[:, off + n :].clone()
            gelu(p_ip[:, off : off + n], approximate=approx, out=p_ip[:, off : off + n])
            _assert_gelu_match(
                p_ip[:, off : off + n], ref, approximate=approx, label=f"strided2d ip {(m, n, pad, off)}"
            )
            assert torch.equal(p_ip[:, :off], ip_l) and torch.equal(p_ip[:, off + n :], ip_r)

    # Disjoint column slices inside the SAME parent buffer (buf[:, :N] -> buf[:, N:2*N])
    for m, n in [(19, 64), (11, 37)]:
        buf = torch.randn((m, 2 * n + 8), dtype=torch.bfloat16, device=dev) * 2.0
        a = buf[:, :n]
        b = buf[:, n : 2 * n]
        tail = buf[:, 2 * n :].clone()
        ref_a = F.gelu(a, approximate="tanh")
        gelu(a, approximate="tanh", out=b)
        _assert_gelu_match(b, ref_a, approximate="tanh", label=f"strided2d disjoint {(m, n)}")
        assert torch.equal(buf[:, 2 * n :], tail)

    # Broadcast 2D input (stride(0) == 0) -> distinct output
    for n in (17, 64, 512):
        row = torch.randn((1, n), dtype=torch.bfloat16, device=dev) * 2.5
        xb = row.expand(15, n)
        for approx in ("none", "tanh"):
            got_b = gelu(xb, approximate=approx)
            _assert_gelu_match(got_b, F.gelu(xb, approximate=approx), approximate=approx, label=f"bcast {n}")

    print("[PASS] row-major strided 2D (32B v8, 16B v4, 2B scalar, disjoint, in-place, broadcast)")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    x = torch.randn((8, 32), dtype=torch.bfloat16, device=dev)

    # Bad approximate
    for bad_approx in ("gelu", "fast", "", None, 1, True):
        _assert_raises(ValueError, lambda a=bad_approx: gelu(x, approximate=a), f"bad approximate={bad_approx!r}")

    # CPU / wrong dtype / 0D
    _assert_raises(ValueError, lambda: gelu(x.cpu()), "CPU tensor")
    _assert_raises(ValueError, lambda: gelu(x.float()), "FP32 tensor")
    _assert_raises(ValueError, lambda: gelu(x.half()), "FP16 tensor")
    _assert_raises(ValueError, lambda: gelu(torch.tensor(1.0, dtype=torch.bfloat16, device=dev)), "0D scalar")

    # Unsupported non-contiguous layouts
    _assert_raises(ValueError, lambda: gelu(x.t()), "2D col-major stride(1)!=1")
    x3 = torch.randn((2, 4, 8), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: gelu(x3.transpose(0, 1)), "3D non-contiguous")

    # Bad out shape / dtype / device / layout
    _assert_raises(ValueError, lambda: gelu(x, out=torch.empty((8, 16), dtype=torch.bfloat16, device=dev)), "out shape")
    _assert_raises(ValueError, lambda: gelu(x, out=torch.empty_like(x, dtype=torch.float32)), "out dtype")
    _assert_raises(ValueError, lambda: gelu(x, out=torch.empty_like(x, device="cpu")), "out cpu")
    _assert_raises(ValueError, lambda: gelu(x, out=torch.empty((32, 8), dtype=torch.bfloat16, device=dev).t()), "out col-major")

    # Self-overlapping out & partial overlap out vs x
    bcast_o = torch.empty((1, 32), dtype=torch.bfloat16, device=dev).expand(8, 32)
    _assert_raises(ValueError, lambda: gelu(x, out=bcast_o), "self-overlapping broadcast out")

    buf1d = torch.randn((48,), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: gelu(buf1d[:32], out=buf1d[16:48]), "1D partial overlap")

    buf2d = torch.randn((8, 64), dtype=torch.bfloat16, device=dev)
    _assert_raises(ValueError, lambda: gelu(buf2d[:, :32], out=buf2d[:, 16:48]), "2D partial col overlap")
    _assert_raises(ValueError, lambda: gelu(buf2d[:-1, :32], out=buf2d[1:, :32]), "2D shifted row overlap")

    print("[PASS] fail-fast contracts (approximate, dtype, device, 0D, layout, overlap)")


def test_cuda_graph() -> None:
    torch.manual_seed(2028)
    dev = torch.device("cuda")

    x_contig = torch.randn((576, 4096), dtype=torch.bfloat16, device=dev) * 2.5
    o_tanh = torch.empty_like(x_contig)
    o_none = torch.empty_like(x_contig)

    x_odd = torch.randn((1027,), dtype=torch.bfloat16, device=dev) * 3.0
    o_odd = torch.empty_like(x_odd)

    parent = torch.randn((32, 544), dtype=torch.bfloat16, device=dev) * 2.5
    x_strided = parent[:, :515]
    o_strided_parent = torch.empty_like(parent)
    o_strided = o_strided_parent[:, :515]

    x_ip = torch.randn((256, 4096), dtype=torch.bfloat16, device=dev) * 2.0

    # Warmup
    gelu(x_contig, approximate="tanh", out=o_tanh)
    gelu(x_contig, approximate="none", out=o_none)
    gelu(x_odd, approximate="none", out=o_odd)
    gelu(x_strided, approximate="tanh", out=o_strided)
    gelu(x_ip.clone(), approximate="tanh", out=x_ip.clone())
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gelu(x_contig, approximate="tanh", out=o_tanh)
        gelu(x_contig, approximate="none", out=o_none)
        gelu(x_odd, approximate="none", out=o_odd)
        gelu(x_strided, approximate="tanh", out=o_strided)
        gelu(x_ip, approximate="tanh", out=x_ip)
    torch.cuda.synchronize()

    for step in range(3):
        nx_c = torch.randn_like(x_contig) * 2.5
        nx_o = torch.randn_like(x_odd) * 3.0
        np_s = torch.randn_like(parent) * 2.5
        nx_i = torch.randn_like(x_ip) * 2.5

        x_contig.copy_(nx_c)
        x_odd.copy_(nx_o)
        parent.copy_(np_s)
        x_ip.copy_(nx_i)

        g.replay()
        torch.cuda.synchronize()

        _assert_gelu_match(o_tanh, F.gelu(nx_c, approximate="tanh"), approximate="tanh", label=f"cg tanh {step}")
        _assert_gelu_match(o_none, F.gelu(nx_c, approximate="none"), approximate="none", label=f"cg none {step}")
        _assert_gelu_match(o_odd, F.gelu(nx_o, approximate="none"), approximate="none", label=f"cg odd {step}")
        _assert_gelu_match(
            o_strided, F.gelu(np_s[:, :515], approximate="tanh"), approximate="tanh", label=f"cg strided {step}"
        )
        _assert_gelu_match(x_ip, F.gelu(nx_i, approximate="tanh"), approximate="tanh", label=f"cg inplace {step}")

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"
    print("[PASS] CUDA Graph capture & 3 mutated replays (zero cutlass)")


def run_benchmark() -> None:
    dev = torch.device("cuda")
    shapes = [
        (256, 4096),
        (576, 4096),
        (1024, 4096),
        (4096, 4096),
        (8192, 4096),
        (16384, 4096),
    ]

    def bench_graph(fn, iters: int, reps: int = 40) -> float:
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(iters):
                fn()
        torch.cuda.synchronize()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000.0 / (reps * iters)

    for approx in ("tanh", "none"):
        print(f"\n=== B300 CUDA Graph Benchmark: gelu(approximate={approx!r}) vs PyTorch ===")
        print(f"{'Shape':>14s} | {'Bytes(MB)':>9s} | {'PyTorch(us)':>11s} | {'laoyao(us)':>10s} | {'BW(TB/s)':>8s} | {'Speedup':>7s}")
        print("-" * 74)
        for m, n in shapes:
            x = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
            o = torch.empty_like(x)
            bytes_rw = m * n * 4
            iters = 40 if m <= 4096 else 20
            pt_us = bench_graph(lambda: F.gelu(x, approximate=approx), iters=iters)
            ly_us = bench_graph(lambda: gelu(x, approximate=approx, out=o), iters=iters)
            bw_tb = bytes_rw / (ly_us * 1e-6) / 1e12
            sp = pt_us / ly_us
            print(
                f"{f'[{m}, {n}]':>14s} | {bytes_rw / 1e6:9.2f} | {pt_us:11.2f} | {ly_us:10.2f} | {bw_tb:8.2f} | {sp:6.2f}x"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run B300 CUDA Graph benchmark")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    status = ops.aot_status()
    assert status["loaded"], f"Expected precompiled AOT bundle: {status}"
    assert "cutlass" not in sys.modules, "Runtime AOT load must NOT import cutlass!"

    test_exhaustive_65536_bf16()
    test_shapes_tails_and_inplace()
    test_strided_2d()
    test_fail_fast_contracts()
    test_cuda_graph()
    print("ALL GELU TESTS PASSED!")

    if args.bench:
        run_benchmark()
    return 0


if __name__ == "__main__":
    sys.exit(main())
