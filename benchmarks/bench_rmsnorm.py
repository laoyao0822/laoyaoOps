"""Head-to-head GPU benchmark: laoyaoOps SM100 CuTe DSL AOT `.so` vs vLLM CUDA vs Triton.

Benchmarks both `rmsnorm` and `fused_add_rmsnorm` across Kimi K3.1 Pro Decode and
Prefill shapes on Blackwell B300 (SM103, 148 SMs, 126MB L2, ~8.0 TB/s HBM3e):
- Cold-L2 timing: 256MB read-only L2 cache flush before every timed CUDA-event
  iteration (clean eviction, zero dirty-line writeback artifact).
- Decode CUDA Graph timing: captures & replays back-to-back graph launches to
  isolate true GPU execution + PDL latency without Python/host launch overhead.
- Runtime zero-`cutlass` verification: loads precompiled AOT `.so` via `tvm_ffi`
  only (building in a child subprocess if needed).
"""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys

import torch
import vllm._custom_ops as vops

from laoyao_ops._core.arch import get_arch_tag
from laoyao_ops._core.loader import clear_loader_cache, require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key
from laoyao_ops.kernels.triton.basic.rmsnorm import (
    fused_add_rmsnorm_triton,
    rmsnorm_triton,
)

PEAK_BW_TBS = 8.0

DECODE_SHAPES: list[tuple[int, int]] = [
    (t, h)
    for h in (7168, 3584, 1536, 512)
    for t in (1, 4, 8, 16, 64)
]

PREFILL_SHAPES: list[tuple[int, int]] = [
    (t, h)
    for h in (7168, 3584)
    for t in (512, 2048, 4096, 8192)
]


def _default_compiled_root() -> Path:
    env = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "python" / "laoyao_ops" / "_compiled"


def ensure_aot_bundle(compiled_root: Path, arch_tag: str, *, rebuild: bool = False) -> Path:
    arch_dir = compiled_root / arch_tag
    so_path = arch_dir / "liblaoyao_ops.so"
    manifest_path = arch_dir / "manifest.json"
    if not rebuild and so_path.is_file() and manifest_path.is_file():
        return so_path

    print(f"[BUILD] Compiling unified kimi_k31p_sm103 AOT .so into {arch_dir} ...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "laoyao_ops.aot",
            "build",
            "--profile",
            "kimi_k31p_sm103",
            "--arch",
            arch_tag,
            "--output-dir",
            str(compiled_root),
        ],
        check=True,
    )
    return so_path


def _query_hw_peak_bw_tbs() -> float | None:
    try:
        cudart = ctypes.CDLL("libcudart.so")
        val = ctypes.c_int()
        cudart.cudaDeviceGetAttribute(ctypes.byref(val), 36, 0)  # MemoryClockRate (kHz)
        mem_khz = val.value
        cudart.cudaDeviceGetAttribute(ctypes.byref(val), 37, 0)  # GlobalMemoryBusWidth (bits)
        bus_bits = val.value
        if mem_khz > 0 and bus_bits > 0:
            return 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e12
    except Exception:
        return None
    return None


def bench_cold_l2(fn, flush_buf: torch.Tensor, *, warmup: int = 10, iters: int = 50) -> float:
    """Median GPU kernel time (us) with 256MB read-only L2 cache flush before each iter."""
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
    """Per-launch GPU time (us) inside a captured CUDA Graph (isolates kernel + PDL latency)."""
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

    times_us: list[float] = []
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
    hw_peak = _query_hw_peak_bw_tbs()
    hw_str = f"{hw_peak:.2f} TB/s HW theoretical" if hw_peak else "N/A"
    print(
        f"Device: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs, "
        f"L2={props.L2_cache_size // (1024 * 1024)}MB, {hw_str}, ref peak={PEAK_BW_TBS:.1f} TB/s)"
    )

    # 256MB read-only L2 flush buffer (> 2x 126MB L2 cache).
    flush_buf = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda")
    eps = 1e-5

    # Pre-resolve all AOT symbols (zero cutlass import).
    rms_aot = {
        h: require_aot_kernel("rmsnorm", canonicalize_key(dtype="bf16", hidden_size=h))
        for h in (512, 1536, 3584, 7168)
    }
    fus_aot = {
        h: require_aot_kernel("fused_add_rmsnorm", canonicalize_key(dtype="bf16", hidden_size=h))
        for h in (512, 1536, 3584, 7168)
    }
    assert "cutlass" not in sys.modules, "Benchmark runtime must NOT import cutlass!"

    # ------------------------------------------------------------------
    # 1. RMSNorm — Decode (CUDA Graph + Cold L2)
    # ------------------------------------------------------------------
    print("\n=== RMSNorm — Decode (CUDA Graph & 256MB L2-Flushed) ===")
    print(
        f"{'T':>5} {'H':>5} | "
        f"{'CuTe(G)':>8} {'vLLM(G)':>8} {'Tri(G)':>8} {'Spd(G)':>7} | "
        f"{'CuTe(L2)':>8} {'vLLM(L2)':>8} {'Tri(L2)':>8} {'Spd(L2)':>7}"
    )
    print("-" * 92)
    for t, h in DECODE_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.1
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        aot_fn = rms_aot[h]

        cg = bench_cuda_graph(lambda: aot_fn(x, w, out, eps), reps=args.graph_reps)
        vg = bench_cuda_graph(lambda: vops.rms_norm(out, x, w, eps), reps=args.graph_reps)
        tg = bench_cuda_graph(lambda: rmsnorm_triton(x, w, eps, out=out), reps=args.graph_reps)

        cl = bench_cold_l2(lambda: aot_fn(x, w, out, eps), flush_buf, iters=args.iters)
        vl = bench_cold_l2(lambda: vops.rms_norm(out, x, w, eps), flush_buf, iters=args.iters)
        tl = bench_cold_l2(lambda: rmsnorm_triton(x, w, eps, out=out), flush_buf, iters=args.iters)

        print(
            f"{t:5d} {h:5d} | "
            f"{cg:7.2f}u {vg:7.2f}u {tg:7.2f}u {vg / cg:6.2f}x | "
            f"{cl:7.2f}u {vl:7.2f}u {tl:7.2f}u {vl / cl:6.2f}x"
        )

    # ------------------------------------------------------------------
    # 2. RMSNorm — Prefill (256MB L2-Flushed HBM3e Bandwidth)
    # ------------------------------------------------------------------
    print("\n=== RMSNorm — Prefill (256MB L2-Flushed HBM3e Bandwidth) ===")
    print(
        f"{'T':>5} {'H':>5} {'Bytes':>8} | "
        f"{'CuTe us':>8} {'TB/s':>6} {'%8T':>6} | "
        f"{'vLLM us':>8} {'TB/s':>6} | "
        f"{'Tri us':>8} {'TB/s':>6} | {'vs vLLM':>7} {'vs Tri':>7}"
    )
    print("-" * 107)
    for t, h in PREFILL_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.1
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        aot_fn = rms_aot[h]
        bytes_rw = 4 * t * h + 2 * h

        cl = bench_cold_l2(lambda: aot_fn(x, w, out, eps), flush_buf, iters=args.iters)
        vl = bench_cold_l2(lambda: vops.rms_norm(out, x, w, eps), flush_buf, iters=args.iters)
        tl = bench_cold_l2(lambda: rmsnorm_triton(x, w, eps, out=out), flush_buf, iters=args.iters)

        cbw, vbw, tbw = _fmt_bw(bytes_rw, cl), _fmt_bw(bytes_rw, vl), _fmt_bw(bytes_rw, tl)
        print(
            f"{t:5d} {h:5d} {bytes_rw / 1e6:7.1f}M | "
            f"{cl:8.2f} {cbw:6.2f} {100.0 * cbw / PEAK_BW_TBS:5.1f}% | "
            f"{vl:8.2f} {vbw:6.2f} | "
            f"{tl:8.2f} {tbw:6.2f} | {vl / cl:6.2f}x {tl / cl:6.2f}x"
        )

    # ------------------------------------------------------------------
    # 3. Fused-Add-RMSNorm — Decode (CUDA Graph + Cold L2)
    # ------------------------------------------------------------------
    print("\n=== Fused-Add-RMSNorm — Decode (CUDA Graph & 256MB L2-Flushed) ===")
    print(
        f"{'T':>5} {'H':>5} | "
        f"{'CuTe(G)':>8} {'vLLM(G)':>8} {'Tri(G)':>8} {'Spd(G)':>7} | "
        f"{'CuTe(L2)':>8} {'vLLM(L2)':>8} {'Tri(L2)':>8} {'Spd(L2)':>7}"
    )
    print("-" * 92)
    for t, h in DECODE_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        r = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        aot_fn = fus_aot[h]

        cg = bench_cuda_graph(lambda: aot_fn(x, r, w, out, eps), reps=args.graph_reps)
        vg = bench_cuda_graph(lambda: vops.fused_add_rms_norm(x, r, w, eps), reps=args.graph_reps)
        tg = bench_cuda_graph(
            lambda: fused_add_rmsnorm_triton(x, r, w, eps, out=out), reps=args.graph_reps
        )

        # Reset buffers before cold-L2 runs so values stay well-conditioned.
        x.normal_(0.0, 0.01)
        r.normal_(0.0, 0.01)
        cl = bench_cold_l2(lambda: aot_fn(x, r, w, out, eps), flush_buf, iters=args.iters)
        x.normal_(0.0, 0.01)
        r.normal_(0.0, 0.01)
        vl = bench_cold_l2(lambda: vops.fused_add_rms_norm(x, r, w, eps), flush_buf, iters=args.iters)
        x.normal_(0.0, 0.01)
        r.normal_(0.0, 0.01)
        tl = bench_cold_l2(
            lambda: fused_add_rmsnorm_triton(x, r, w, eps, out=out), flush_buf, iters=args.iters
        )

        print(
            f"{t:5d} {h:5d} | "
            f"{cg:7.2f}u {vg:7.2f}u {tg:7.2f}u {vg / cg:6.2f}x | "
            f"{cl:7.2f}u {vl:7.2f}u {tl:7.2f}u {vl / cl:6.2f}x"
        )

    # ------------------------------------------------------------------
    # 4. Fused-Add-RMSNorm — Prefill (256MB L2-Flushed HBM3e Bandwidth)
    # ------------------------------------------------------------------
    print("\n=== Fused-Add-RMSNorm — Prefill (256MB L2-Flushed HBM3e Bandwidth) ===")
    print(
        f"{'T':>5} {'H':>5} {'Bytes':>8} | "
        f"{'CuTe us':>8} {'TB/s':>6} {'%8T':>6} | "
        f"{'vLLM us':>8} {'TB/s':>6} | "
        f"{'Tri us':>8} {'TB/s':>6} | {'vs vLLM':>7} {'vs Tri':>7}"
    )
    print("-" * 107)
    for t, h in PREFILL_SHAPES:
        x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        r = torch.randn((t, h), dtype=torch.bfloat16, device="cuda") * 0.01
        w = 0.8 + 0.4 * torch.rand((h,), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)
        aot_fn = fus_aot[h]
        bytes_rw = 8 * t * h + 2 * h

        cl = bench_cold_l2(lambda: aot_fn(x, r, w, out, eps), flush_buf, iters=args.iters)
        x.normal_(0.0, 0.01)
        r.normal_(0.0, 0.01)
        vl = bench_cold_l2(lambda: vops.fused_add_rms_norm(x, r, w, eps), flush_buf, iters=args.iters)
        x.normal_(0.0, 0.01)
        r.normal_(0.0, 0.01)
        tl = bench_cold_l2(
            lambda: fused_add_rmsnorm_triton(x, r, w, eps, out=out), flush_buf, iters=args.iters
        )

        cbw, vbw, tbw = _fmt_bw(bytes_rw, cl), _fmt_bw(bytes_rw, vl), _fmt_bw(bytes_rw, tl)
        print(
            f"{t:5d} {h:5d} {bytes_rw / 1e6:7.1f}M | "
            f"{cl:8.2f} {cbw:6.2f} {100.0 * cbw / PEAK_BW_TBS:5.1f}% | "
            f"{vl:8.2f} {vbw:6.2f} | "
            f"{tl:8.2f} {tbw:6.2f} | {vl / cl:6.2f}x {tl / cl:6.2f}x"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SM100 CuTe DSL AOT RMSNorm vs vLLM & Triton")
    parser.add_argument("--compiled-dir", type=Path, default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--graph-reps", type=int, default=200)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for RMSNorm benchmarks")

    compiled_root = (args.compiled_dir or _default_compiled_root()).resolve()
    arch_tag = get_arch_tag()
    ensure_aot_bundle(compiled_root, arch_tag, rebuild=args.rebuild)

    os.environ["LAOYAO_OPS_COMPILED_DIR"] = str(compiled_root)
    clear_loader_cache()
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
