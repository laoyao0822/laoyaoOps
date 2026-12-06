"""Head-to-head benchmark of SM100/SM103 CuTe DSL AOT activation kernels vs vLLM.

Benchmarks `situ_and_mul` (beta=4.0, linear_beta=25.0) and `silu_and_mul` on
Decode and Prefill shapes with 256MB L2 cache flush and CUDA Graph replay.
"""

from __future__ import annotations

import argparse
import sys

import torch
import vllm._custom_ops  # noqa: F401

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key

PEAK_BW_TBS = 8.0
L2_FLUSH_BYTES = 256 * 1024 * 1024
DECODE_SHAPES = [(t, d) for t in (1, 4, 8, 16, 64) for d in (768, 3072, 4224, 6144)]
PREFILL_SHAPES = [(t, d) for t in (512, 2048, 4096, 8192) for d in (3072, 4224, 6144, 33792)]
SITU_LB_KEY = canonicalize_key(dtype="bf16", has_linear_beta=True)
SILU_KEY = canonicalize_key(dtype="bf16")


def _bench_cold_l2(fn, flush_buf: torch.Tensor, *, warmup: int = 15, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    return times_us[len(times_us) // 2]


def _bench_cuda_graph(fn, *, warmup: int = 20, reps: int = 200) -> float:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
    for i in range(15):
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = sorted(s.elapsed_time(e) * 1000.0 / reps for s, e in zip(starts, ends))
    return times_us[len(times_us) // 2]


def _fmt_bw(bytes_rw: int, us: float) -> tuple[float, float]:
    bw = (bytes_rw / (us * 1e-6)) / 1e12
    return bw, (bw / PEAK_BW_TBS) * 100.0


def run_benchmarks(args: argparse.Namespace) -> None:
    situ_aot = require_aot_kernel("situ_and_mul", SITU_LB_KEY)
    silu_aot = require_aot_kernel("silu_and_mul", SILU_KEY)
    vllm_situ = torch.ops._C.situ_and_mul
    vllm_silu = torch.ops._C.silu_and_mul
    assert "cutlass" not in sys.modules

    flush_buf = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")

    for title, call_aot, call_vllm in (
        ("SiTU-GLU (beta=4.0, linear_beta=25.0)", lambda x, o: situ_aot(x, o, 4.0, 25.0), lambda x, o: vllm_situ(o, x, 4.0, 25.0)),
        ("SwiGLU (silu_and_mul)", lambda x, o: silu_aot(x, o), lambda x, o: vllm_silu(o, x)),
    ):
        print(f"\n=== {title} — Cold L2 (256MB Flush) ===")
        print(f"{'Phase':7} {'T':>5} {'D':>6} | {'CuTe AOT':>9} {'BW':>7} {'%8T':>6} | {'vLLM':>9} {'vs vLLM':>8}")
        for phase, shapes in (("Decode", DECODE_SHAPES), ("Prefill", PREFILL_SHAPES)):
            for t, d in shapes:
                x = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda")
                o = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")
                t_aot = _bench_cold_l2(lambda: call_aot(x, o), flush_buf, iters=args.iters)
                t_vllm = _bench_cold_l2(lambda: call_vllm(x, o), flush_buf, iters=args.iters)
                bw, pct = _fmt_bw(t * d * 6, t_aot)
                print(f"{phase:7} {t:5d} {d:6d} | {t_aot:7.2f}us {bw:6.2f}T {pct:5.1f}% | {t_vllm:7.2f}us {t_vllm / t_aot:7.2f}x")

    print("\n=== Decode Pure GPU Latency (CUDA Graph 200x) ===")
    print(f"{'T':>4} {'D':>6} | {'SiTU AOT':>9} {'vLLM SiTU':>10} {'vs vLLM':>8} | {'SiLU AOT':>9} {'vLLM SiLU':>10} {'vs vLLM':>8}")
    for t, d in DECODE_SHAPES:
        x = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")
        g_sa = _bench_cuda_graph(lambda: situ_aot(x, o, 4.0, 25.0))
        g_sv = _bench_cuda_graph(lambda: vllm_situ(o, x, 4.0, 25.0))
        g_la = _bench_cuda_graph(lambda: silu_aot(x, o))
        g_lv = _bench_cuda_graph(lambda: vllm_silu(o, x))
        print(f"{t:4d} {d:6d} | {g_sa:7.2f}us {g_sv:8.2f}us {g_sv / g_sa:7.2f}x | {g_la:7.2f}us {g_lv:8.2f}us {g_lv / g_la:7.2f}x")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SM100/SM103 CuTe DSL AOT activations vs vLLM")
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    run_benchmarks(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
