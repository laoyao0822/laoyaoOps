"""Head-to-head benchmark of SM100/SM103 CuTe DSL AOT activation kernels vs vLLM, Triton, and torch.compile.

Benchmarks both `situ_and_mul` (beta=4.0, linear_beta=25.0) and `silu_and_mul` on:
  - Decode shapes:  T in {1, 4, 8, 16, 64}       x D in {768, 3072, 4224, 6144}
  - Prefill shapes: T in {512, 2048, 4096, 8192} x D in {3072, 4224, 6144, 33792}

Methodology:
  - GPU SM clock spin-up before measurement.
  - Proper kernel warmup (20 iters) + 256MB L2 cache flush before every timed iteration.
  - Reports median latency (us), effective HBM bandwidth (TB/s = 6*T*D / t), % of 8.0 TB/s
    peak HBM3e bandwidth, and speedup vs vLLM / Triton / torch.compile.
  - Also reports pure GPU-side CUDA Graph Decode latency (us) to expose true sub-microsecond
    Decode execution speed free of L2-flush drain overhead.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import torch

from laoyao_ops._core.arch import get_arch_tag
from laoyao_ops._core.loader import clear_loader_cache, require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key
from laoyao_ops.kernels.triton.basic.situ_and_mul import (
    silu_and_mul_triton,
    situ_and_mul_triton,
)

PEAK_BW_TBS = 8.0
L2_FLUSH_BYTES = 256 * 1024 * 1024  # 256 MB (> 2x B300 126 MB L2)

DECODE_T = (1, 4, 8, 16, 64)
DECODE_D = (768, 3072, 4224, 6144)

PREFILL_T = (512, 2048, 4096, 8192)
PREFILL_D = (3072, 4224, 6144, 33792)

SITU_LB_KEY = canonicalize_key(dtype="bf16", has_linear_beta=True)
SILU_KEY = canonicalize_key(dtype="bf16")


def _ensure_aot_bundle(compiled_dir: Path, rebuild: bool = False) -> None:
    arch = get_arch_tag()
    lib_path = compiled_dir / arch / "liblaoyao_ops.so"
    manifest_path = compiled_dir / arch / "manifest.json"
    if rebuild or not (lib_path.is_file() and manifest_path.is_file()):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "laoyao_ops.aot",
                "build",
                "--profile",
                "kimi_k31p_sm103",
                "--arch",
                arch,
                "--output-dir",
                str(compiled_dir),
            ],
            check=True,
        )
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = str(compiled_dir)
    clear_loader_cache()


def _spin_up_clocks() -> None:
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")
    for _ in range(40):
        _ = a @ a
    torch.cuda.synchronize()
    del a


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

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()

    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
    for i in range(15):
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = sorted(s.elapsed_time(e) * 1000.0 / reps for s, e in zip(starts, ends))
    return times_us[len(times_us) // 2]


def _make_torch_compile_fns():
    @torch.compile(dynamic=True)
    def situ_compiled(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        g = x[..., :d].float()
        u = x[..., d:].float()
        return (
            4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
        ).to(torch.bfloat16)

    @torch.compile(dynamic=True)
    def silu_compiled(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return (torch.nn.functional.silu(x[..., :d].float()) * x[..., d:].float()).to(
            torch.bfloat16
        )

    return situ_compiled, silu_compiled


def _load_vllm_ops():
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

    vllm_silu = torch.ops._C.silu_and_mul
    vllm_situ = torch.ops._C.situ_and_mul
    return vllm_situ, vllm_silu


def _fmt_bw(bytes_rw: int, us: float) -> tuple[float, float]:
    bw = (bytes_rw / (us * 1e-6)) / 1e12
    pct = (bw / PEAK_BW_TBS) * 100.0
    return bw, pct


def run_benchmarks(args: argparse.Namespace) -> None:
    _ensure_aot_bundle(args.compiled_dir, rebuild=args.rebuild)
    assert "cutlass" not in sys.modules, "Benchmark runtime must not import cutlass!"

    situ_aot = require_aot_kernel("situ_and_mul", SITU_LB_KEY)
    silu_aot = require_aot_kernel("silu_and_mul", SILU_KEY)
    vllm_situ, vllm_silu = _load_vllm_ops()
    situ_compiled, silu_compiled = (
        _make_torch_compile_fns() if not args.skip_compile else (None, None)
    )

    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs, "
        f"L2={props.L2_cache_size // (1024 * 1024)}MB, ref peak={PEAK_BW_TBS:.1f} TB/s)"
    )
    print(f"L2 flush buffer: {L2_FLUSH_BYTES // (1024 * 1024)} MB | zero cutlass import: {'cutlass' not in sys.modules}\n")

    _spin_up_clocks()
    flush_buf = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")

    # ------------------------------------------------------------------
    # 1. SiTU-GLU (beta=4.0, linear_beta=25.0) — Decode + Prefill (Cold L2)
    # ------------------------------------------------------------------
    print("=" * 118)
    print("SiTU-GLU (situ_and_mul, beta=4.0, linear_beta=25.0) — Cold L2 (256MB Flush)")
    print("=" * 118)
    hdr = (
        f"{'Phase':7} {'T':>5} {'D':>6} | "
        f"{'CuTe AOT':>9} {'BW(TB/s)':>8} {'%Peak':>6} | "
        f"{'vLLM':>9} {'vs vLLM':>8} | "
        f"{'Triton':>9} {'vs Trit':>8}"
    )
    if situ_compiled is not None:
        hdr += f" | {'Compile':>9} {'vs Comp':>8}"
    print(hdr)
    print("-" * len(hdr))

    situ_min_speedup = float("inf")
    decode_shapes = [(t, d) for t in DECODE_T for d in DECODE_D]
    prefill_shapes = [(t, d) for t in PREFILL_T for d in PREFILL_D]

    for phase, shapes in (("Decode", decode_shapes), ("Prefill", prefill_shapes)):
        for t, d in shapes:
            x = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda")
            o = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")
            rw = t * d * 6

            t_aot = _bench_cold_l2(lambda: situ_aot(x, o, 4.0, 25.0), flush_buf, iters=args.iters)
            t_vllm = _bench_cold_l2(lambda: vllm_situ(o, x, 4.0, 25.0), flush_buf, iters=args.iters)
            t_trit = _bench_cold_l2(
                lambda: situ_and_mul_triton(x, beta=4.0, linear_beta=25.0, out=o),
                flush_buf,
                iters=args.iters,
            )
            bw_aot, pct_aot = _fmt_bw(rw, t_aot)
            sp_vllm = t_vllm / t_aot
            sp_trit = t_trit / t_aot
            situ_min_speedup = min(situ_min_speedup, sp_vllm)

            line = (
                f"{phase:7} {t:5d} {d:6d} | "
                f"{t_aot:7.2f}us {bw_aot:7.2f}T {pct_aot:5.1f}% | "
                f"{t_vllm:7.2f}us {sp_vllm:7.2f}x | "
                f"{t_trit:7.2f}us {sp_trit:7.2f}x"
            )
            if situ_compiled is not None:
                t_comp = _bench_cold_l2(lambda: situ_compiled(x), flush_buf, iters=min(args.iters, 30))
                line += f" | {t_comp:7.2f}us {t_comp / t_aot:7.2f}x"
            print(line)

    # ------------------------------------------------------------------
    # 2. SwiGLU (silu_and_mul) — Decode + Prefill (Cold L2)
    # ------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("SwiGLU (silu_and_mul) — Cold L2 (256MB Flush)")
    print("=" * 118)
    print(hdr)
    print("-" * len(hdr))

    silu_min_speedup = float("inf")
    for phase, shapes in (("Decode", decode_shapes), ("Prefill", prefill_shapes)):
        for t, d in shapes:
            x = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda")
            o = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")
            rw = t * d * 6

            t_aot = _bench_cold_l2(lambda: silu_aot(x, o), flush_buf, iters=args.iters)
            t_vllm = _bench_cold_l2(lambda: vllm_silu(o, x), flush_buf, iters=args.iters)
            t_trit = _bench_cold_l2(
                lambda: silu_and_mul_triton(x, out=o), flush_buf, iters=args.iters
            )
            bw_aot, pct_aot = _fmt_bw(rw, t_aot)
            sp_vllm = t_vllm / t_aot
            sp_trit = t_trit / t_aot
            silu_min_speedup = min(silu_min_speedup, sp_vllm)

            line = (
                f"{phase:7} {t:5d} {d:6d} | "
                f"{t_aot:7.2f}us {bw_aot:7.2f}T {pct_aot:5.1f}% | "
                f"{t_vllm:7.2f}us {sp_vllm:7.2f}x | "
                f"{t_trit:7.2f}us {sp_trit:7.2f}x"
            )
            if silu_compiled is not None:
                t_comp = _bench_cold_l2(lambda: silu_compiled(x), flush_buf, iters=min(args.iters, 30))
                line += f" | {t_comp:7.2f}us {t_comp / t_aot:7.2f}x"
            print(line)

    # ------------------------------------------------------------------
    # 3. Decode Pure GPU Latency in CUDA Graph (200 back-to-back replays)
    # ------------------------------------------------------------------
    print("\n" + "=" * 102)
    print("Decode Pure GPU Latency (CUDA Graph Replay, 200x avg per call)")
    print("=" * 102)
    ghdr = (
        f"{'T':>4} {'D':>6} | "
        f"{'SiTU AOT':>9} {'vLLM SiTU':>10} {'Trit SiTU':>10} {'vs vLLM':>8} | "
        f"{'SiLU AOT':>9} {'vLLM SiLU':>10} {'Trit SiLU':>10} {'vs vLLM':>8}"
    )
    print(ghdr)
    print("-" * len(ghdr))

    for t, d in decode_shapes:
        x = torch.randn((t, 2 * d), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((t, d), dtype=torch.bfloat16, device="cuda")
        g_situ_aot = _bench_cuda_graph(lambda: situ_aot(x, o, 4.0, 25.0))
        g_situ_vllm = _bench_cuda_graph(lambda: vllm_situ(o, x, 4.0, 25.0))
        g_situ_trit = _bench_cuda_graph(
            lambda: situ_and_mul_triton(x, beta=4.0, linear_beta=25.0, out=o)
        )
        g_silu_aot = _bench_cuda_graph(lambda: silu_aot(x, o))
        g_silu_vllm = _bench_cuda_graph(lambda: vllm_silu(o, x))
        g_silu_trit = _bench_cuda_graph(lambda: silu_and_mul_triton(x, out=o))
        print(
            f"{t:4d} {d:6d} | "
            f"{g_situ_aot:7.2f}us {g_situ_vllm:8.2f}us {g_situ_trit:8.2f}us {g_situ_vllm / g_situ_aot:7.2f}x | "
            f"{g_silu_aot:7.2f}us {g_silu_vllm:8.2f}us {g_silu_trit:8.2f}us {g_silu_vllm / g_silu_aot:7.2f}x"
        )

    print(
        f"\nSummary (Cold-L2 min speedup vs vLLM): "
        f"situ_and_mul={situ_min_speedup:.2f}x | silu_and_mul={silu_min_speedup:.2f}x"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SM100/SM103 CuTe DSL AOT activation kernels.")
    parser.add_argument(
        "--compiled-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "LAOYAO_OPS_COMPILED_DIR",
                str(Path(__file__).resolve().parents[1] / "python" / "laoyao_ops" / "_compiled"),
            )
        ),
        help="Directory holding standalone <arch>/liblaoyao_ops.so + manifest.json.",
    )
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of AOT .so before benchmarking.")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations per shape.")
    parser.add_argument("--skip-compile", action="store_true", help="Skip torch.compile baseline.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for bench_activation.py")

    run_benchmarks(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
