"""Head-to-head GPU benchmark: laoyaoOps SM100 CuTe DSL AOT `.so` vs vLLM CUDA.

Benchmarks `rmsnorm` and `fused_add_rmsnorm` across Kimi K3.1 Pro Decode and
Prefill shapes on Blackwell B300 (SM103):
- Cold-L2 timing: 256MB read-only L2 cache flush before every timed iteration.
- Decode CUDA Graph timing: 200x back-to-back replays isolating GPU + PDL latency.
"""

from __future__ import annotations

import argparse
import sys

import torch
import vllm._custom_ops as vops

import laoyao_ops as ops
from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key

PEAK_BW_TBS = 8.0
DECODE_SHAPES = [(t, h) for h in (7168, 3584, 1536, 512) for t in (1, 4, 8, 16, 64)]
PREFILL_SHAPES = [(t, h) for h in (7168, 3584) for t in (512, 2048, 4096, 8192)]


def bench_cold_l2(fn, flush_buf: torch.Tensor, *, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        _ = flush_buf.sum()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    return times_us[len(times_us) // 2]


def bench_cuda_graph(fn, *, warmup: int = 20, reps: int = 200) -> float:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    times_us = []
    for _ in range(11):
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        g.replay()
        en.record()
        torch.cuda.synchronize()
        times_us.append(st.elapsed_time(en) * 1000.0 / reps)
    times_us.sort()
    return times_us[len(times_us) // 2]


def _fmt_bw(bytes_rw: int, us: float) -> float:
    return bytes_rw / (us * 1e-6) / 1e12


def run_benchmark(args: argparse.Namespace) -> None:
    props = torch.cuda.get_device_properties(0)
    print(
        f"Device: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs, "
        f"L2={props.L2_cache_size // (1024 * 1024)}MB, ref peak={PEAK_BW_TBS:.1f} TB/s)"
    )
    flush_buf = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda")
    eps = 1e-5
    rms_aot = {
        h: require_aot_kernel("rmsnorm", canonicalize_key(dtype="bf16", hidden_size=h))
        for h in (512, 1536, 3584, 7168)
    }
    fus_aot = {
        h: require_aot_kernel("fused_add_rmsnorm", canonicalize_key(dtype="bf16", hidden_size=h))
        for h in (512, 1536, 3584, 7168)
    }
    assert "cutlass" not in sys.modules

    print("\n=== RMSNorm — Decode (CUDA Graph & 256MB L2-Flushed) ===")
    print(f"{'T':>5} {'H':>5} | {'CuTe(G)':>8} {'vLLM(G)':>8} {'Spd(G)':>7} | {'CuTe(L2)':>8} {'vLLM(L2)':>8} {'Spd(L2)':>7}")
    for t, h in DECODE_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.1
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        fn = rms_aot[h]
        cg = bench_cuda_graph(lambda: fn(x, w, out, eps), reps=args.graph_reps)
        vg = bench_cuda_graph(lambda: vops.rms_norm(out, x, w, eps), reps=args.graph_reps)
        cl = bench_cold_l2(lambda: fn(x, w, out, eps), flush_buf, iters=args.iters)
        vl = bench_cold_l2(lambda: vops.rms_norm(out, x, w, eps), flush_buf, iters=args.iters)
        print(f"{t:5d} {h:5d} | {cg:7.2f}u {vg:7.2f}u {vg / cg:6.2f}x | {cl:7.2f}u {vl:7.2f}u {vl / cl:6.2f}x")

    print("\n=== RMSNorm — Prefill (256MB L2-Flushed HBM3e Bandwidth) ===")
    print(f"{'T':>5} {'H':>5} | {'CuTe us':>8} {'TB/s':>6} {'%8T':>6} | {'vLLM us':>8} {'TB/s':>6} | {'vs vLLM':>7}")
    for t, h in PREFILL_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.1
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        fn = rms_aot[h]
        rw = 4 * t * h + 2 * h
        cl = bench_cold_l2(lambda: fn(x, w, out, eps), flush_buf, iters=args.iters)
        vl = bench_cold_l2(lambda: vops.rms_norm(out, x, w, eps), flush_buf, iters=args.iters)
        cbw, vbw = _fmt_bw(rw, cl), _fmt_bw(rw, vl)
        print(f"{t:5d} {h:5d} | {cl:8.2f} {cbw:6.2f} {100.0 * cbw / PEAK_BW_TBS:5.1f}% | {vl:8.2f} {vbw:6.2f} | {vl / cl:6.2f}x")

    print("\n=== Fused-Add-RMSNorm — Decode (CUDA Graph & 256MB L2-Flushed) ===")
    print(f"{'T':>5} {'H':>5} | {'CuTe(G)':>8} {'vLLM(G)':>8} {'Spd(G)':>7} | {'CuTe(L2)':>8} {'vLLM(L2)':>8} {'Spd(L2)':>7}")
    for t, h in DECODE_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        r = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        fn = fus_aot[h]
        cg = bench_cuda_graph(lambda: fn(x, r, w, out, eps), reps=args.graph_reps)
        vg = bench_cuda_graph(lambda: vops.fused_add_rms_norm(x, r, w, eps), reps=args.graph_reps)
        x.normal_(0.0, 0.01); r.normal_(0.0, 0.01)
        cl = bench_cold_l2(lambda: fn(x, r, w, out, eps), flush_buf, iters=args.iters)
        x.normal_(0.0, 0.01); r.normal_(0.0, 0.01)
        vl = bench_cold_l2(lambda: vops.fused_add_rms_norm(x, r, w, eps), flush_buf, iters=args.iters)
        print(f"{t:5d} {h:5d} | {cg:7.2f}u {vg:7.2f}u {vg / cg:6.2f}x | {cl:7.2f}u {vl:7.2f}u {vl / cl:6.2f}x")

    print("\n=== Fused-Add-RMSNorm — Prefill (256MB L2-Flushed HBM3e Bandwidth) ===")
    print(f"{'T':>5} {'H':>5} | {'CuTe us':>8} {'TB/s':>6} {'%8T':>6} | {'vLLM us':>8} {'TB/s':>6} | {'vs vLLM':>7}")
    for t, h in PREFILL_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        r = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        fn = fus_aot[h]
        rw = 8 * t * h + 2 * h
        cl = bench_cold_l2(lambda: fn(x, r, w, out, eps), flush_buf, iters=args.iters)
        x.normal_(0.0, 0.01); r.normal_(0.0, 0.01)
        vl = bench_cold_l2(lambda: vops.fused_add_rms_norm(x, r, w, eps), flush_buf, iters=args.iters)
        cbw, vbw = _fmt_bw(rw, cl), _fmt_bw(rw, vl)
        print(f"{t:5d} {h:5d} | {cl:8.2f} {cbw:6.2f} {100.0 * cbw / PEAK_BW_TBS:5.1f}% | {vl:8.2f} {vbw:6.2f} | {vl / cl:6.2f}x")
    _ = ops.aot_status()


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SM100 CuTe DSL AOT RMSNorm vs vLLM")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--graph-reps", type=int, default=200)
    args = parser.parse_args()
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
