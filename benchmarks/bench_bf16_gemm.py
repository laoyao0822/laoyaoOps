"""Head-to-head benchmark: Blackwell SM103 BF16 Decode GEMM AOT `.so` vs cuBLASLt & vLLM.

Methodology:
- 256 MB L2 cache flush (`l2_flush.zero_()`) before EVERY timed iteration.
- Interleaved timing so our standalone TVM-FFI AOT `.so`, `torch.mm` (cuBLASLt),
  and vLLM CuTe DSL kernels (`warp_splitk` / `kda_skinny_gemm`, CUDA-graphed so
  Python `from_dlpack` dispatch overhead does not handicap vLLM!) run at
  identical GPU SM clock and thermal state.
- Also reports true cold-L2 rotating-buffer CUDA Graph latency (`>300 MB` weight
  rotation without dirty-L2 writeback from `zero_()`) for clean HBM3e saturation
  visibility alongside the primary 256 MB L2-flush table.
- Includes brief Prefill (`M in {512, 2048, 4096, 8192}`) `torch.mm` (cuBLASLt)
  baseline summary for completeness.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Optional

import torch

from laoyao_ops.kernels.sm100.basic.bf16_gemm import (
    bf16_gemm_decode_aot,
    select_bf16_gemm_decode_variant,
)

DECODE_SHAPES: tuple[tuple[int, int, str], ...] = (
    (6144, 7168, "KDA qkvg"),
    (3584, 7168, "routed_down"),
    (7168, 3584, "routed_up"),
    (2112, 7168, "MLA qkv_a"),
    (1536, 7168, "MLA g / shared"),
    (7168, 1536, "KDA/MLA o_proj"),
    (144, 7168, "KDA [f_a|b]"),
    (1536, 128, "KDA f_b"),
)

DECODE_MS: tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128, 256)
PREFILL_SHAPES: tuple[tuple[int, int, str], ...] = (
    (6144, 7168, "KDA qkvg"),
    (3584, 7168, "routed_down"),
    (7168, 3584, "routed_up"),
    (1536, 7168, "MLA g / shared"),
    (2112, 7168, "MLA qkv_a"),
    (7168, 1536, "KDA/MLA o_proj"),
)
PREFILL_MS: tuple[int, ...] = (512, 2048, 4096, 8192)

B300_HBM_PEAK_TBPS = 8.0
B300_BF16_PEAK_TFLOPS = 2250.0


def _capture_single_call(fn: Callable[[], None]) -> Callable[[], None]:
    """Capture a single kernel call into a CUDA Graph (eliminates host dispatch jitter)."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn()
    torch.cuda.synchronize()
    return g.replay


def _bench_interleaved_l2_flush(
    fns: dict[str, Callable[[], None]],
    l2_flush: torch.Tensor,
    *,
    warmup: int = 8,
    iters: int = 35,
) -> dict[str, float]:
    """Interleaved 256MB L2-flush timing returning median latency (us) per label."""
    keys = list(fns.keys())
    for _ in range(warmup):
        for k in keys:
            fns[k]()
    torch.cuda.synchronize()

    starts = {k: [torch.cuda.Event(enable_timing=True) for _ in range(iters)] for k in keys}
    ends = {k: [torch.cuda.Event(enable_timing=True) for _ in range(iters)] for k in keys}

    for i in range(iters):
        for k in keys:
            l2_flush.zero_()
            starts[k][i].record()
            fns[k]()
            ends[k][i].record()
    torch.cuda.synchronize()

    out: dict[str, float] = {}
    for k in keys:
        ts = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts[k], ends[k]))
        out[k] = ts[len(ts) // 2]
    return out


def _bench_rotating_cold_graph(
    fn_builder: Callable[[torch.Tensor, torch.Tensor], Callable[[], None]],
    m: int,
    n: int,
    k: int,
    dev: torch.device,
    *,
    iters: int = 30,
) -> float:
    """True cold-L2 rotating-weight CUDA Graph timing (no dirty-L2 writeback)."""
    w_bytes = n * k * 2
    n_bufs = max(4, min(64, int(300e6 // max(w_bytes, 1)) + 1))
    ws = [torch.randn((n, k), dtype=torch.bfloat16, device=dev) for _ in range(n_bufs)]
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    calls = [fn_builder(x, w) for w in ws]
    for c in calls[:2]:
        c()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / n_bufs)
    ts.sort()
    del ws, calls, g
    return ts[len(ts) // 2]


def _try_build_vllm_runner(
    m: int,
    n: int,
    k: int,
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    *,
    enable_vllm: bool,
) -> Optional[Callable[[], None]]:
    """Build a CUDA-graphed vLLM CuTe DSL Decode runner when vLLM supports (M, N, K)."""
    if not enable_vllm:
        return None
    try:
        # 1. KDA ultra-skinny projections (M in [2, 16])
        if (n, k) == (144, 7168) and 2 <= m <= 16:
            from vllm.models.kimi_k3.nvidia.ops.cute_dsl.kda_skinny_gemm import kda_skinny_gemm

            kda_skinny_gemm.run_n(x, w)
            return _capture_single_call(lambda: kda_skinny_gemm.run_n(x, w))
        if (n, k) == (1536, 128) and 2 <= m <= 16:
            from vllm.models.kimi_k3.nvidia.ops.cute_dsl.kda_skinny_gemm import kda_skinny_gemm

            packed = torch.randn((m, 144), dtype=torch.bfloat16, device=x.device)
            kda_skinny_gemm.run_k(packed, w)
            return _capture_single_call(lambda: kda_skinny_gemm.run_k(packed, w))

        # 2. Wide projections: vLLM warp_splitk (M <= 32, N % 16 == 0, K % 128 == 0)
        if m <= 32 and n >= 1536 and k >= 1536:
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.decode import (
                warp_eligible,
                warp_tactic,
            )
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.warp_splitk import (
                PreparedWarpSplitK,
            )

            if warp_eligible(n, k):
                sms = torch.cuda.get_device_properties(x.device).multi_processor_count
                tactic = warp_tactic(m, n, k, sms)
                prep = PreparedWarpSplitK(w, {m: tactic})
                prep.run(x, out)
                return _capture_single_call(lambda: prep.run(x, out))
    except Exception:
        return None
    return None


def run_decode_benchmarks(*, include_vllm: bool, include_cold_graph: bool) -> None:
    dev = torch.device("cuda")
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=dev)

    # Verify zero cutlass import before running our AOT kernels (if vLLM is disabled)
    if not include_vllm:
        assert "cutlass" not in sys.modules

    print("=" * 124)
    print(
        "DECODE BENCHMARK (256 MB L2 flush, interleaved A/B timing; "
        "effective BW = 2*(M*K + N*K + M*N) / us; peak = 8.0 TB/s)"
    )
    print("=" * 124)
    header = (
        f"{'Shape (N,K)':14s} {'Role':14s} {'M':>4s} {'Variant':22s} "
        f"{'Ours(us)':>9s} {'BW(TB/s)':>9s} {'%8T':>6s} "
        f"{'cuBLAS(us)':>10s} {'vs cuB':>7s} {'vLLM(us)':>9s} {'vs vLLM':>8s}"
    )
    print(header)
    print("-" * 124)

    for n, k, role in DECODE_SHAPES:
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
        for m in DECODE_MS:
            x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            out_a = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            out_b = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            out_v = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

            variant = select_bf16_gemm_decode_variant(m, n, k)
            # Capture single-kernel CUDA graphs for fair zero-host-overhead comparison too,
            # while verifying eager TVM-FFI AOT dispatch directly.
            fns: dict[str, Callable[[], None]] = {
                "ours": lambda x=x, w=w, out_a=out_a: bf16_gemm_decode_aot(x, w, out=out_a),
                "cublas": lambda x=x, w=w, out_b=out_b: torch.mm(x, w.t(), out=out_b),
            }
            vllm_fn = _try_build_vllm_runner(m, n, k, x, w, out_v, enable_vllm=include_vllm)
            if vllm_fn is not None:
                fns["vllm"] = vllm_fn

            res = _bench_interleaved_l2_flush(fns, l2_flush)
            t_ours = res["ours"]
            t_cb = res["cublas"]
            bytes_rw = (m * k + n * k + m * n) * 2
            tbps = bytes_rw / (t_ours * 1e-6) / 1e12
            pct_8t = 100.0 * tbps / B300_HBM_PEAK_TBPS
            sp_cb = t_cb / t_ours

            if "vllm" in res:
                t_v = res["vllm"]
                v_str = f"{t_v:9.2f}"
                sp_v = f"{t_v / t_ours:7.2f}x"
            else:
                v_str = f"{'N/A':>9s}"
                sp_v = f"{'N/A':>8s}"

            print(
                f"({n:4d},{k:4d})  {role:14s} {m:4d} {variant:22s} "
                f"{t_ours:9.2f} {tbps:9.2f} {pct_8t:5.1f}% "
                f"{t_cb:10.2f} {sp_cb:6.2f}x {v_str} {sp_v}",
                flush=True,
            )
        print("-" * 124, flush=True)

    if include_cold_graph:
        print("\n" + "=" * 96)
        print("TRUE COLD-L2 ROTATING-WEIGHT CUDA GRAPH (no dirty-L2 writeback; M=8, 32, 64)")
        print("=" * 96)
        print(
            f"{'Shape (N,K)':14s} {'M':>4s} {'Ours(us)':>9s} {'BW(TB/s)':>9s} "
            f"{'%8T':>6s} {'cuBLAS(us)':>10s} {'vs cuB':>7s}"
        )
        print("-" * 96)
        for n, k, _ in DECODE_SHAPES[:6]:
            for m in (8, 32, 64):
                out_tmp = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                t_o = _bench_rotating_cold_graph(
                    lambda x, w, out_tmp=out_tmp: (lambda: bf16_gemm_decode_aot(x, w, out=out_tmp)),
                    m, n, k, dev,
                )
                t_c = _bench_rotating_cold_graph(
                    lambda x, w, out_tmp=out_tmp: (lambda: torch.mm(x, w.t(), out=out_tmp)),
                    m, n, k, dev,
                )
                bytes_rw = (m * k + n * k + m * n) * 2
                tbps = bytes_rw / (t_o * 1e-6) / 1e12
                print(
                    f"({n:4d},{k:4d})  {m:4d} {t_o:9.2f} {tbps:9.2f} "
                    f"{100.0 * tbps / B300_HBM_PEAK_TBPS:5.1f}% {t_c:10.2f} {t_c / t_o:6.2f}x",
                    flush=True,
                )


def run_prefill_baseline() -> None:
    dev = torch.device("cuda")
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=dev)
    print("\n" + "=" * 100)
    print("PREFILL BASELINE SUMMARY (ExecPhase.PREFILL -> torch.mm / cuBLASLt; peak = 2250 TFLOPS)")
    print("=" * 100)
    print(f"{'Shape (N,K)':14s} {'Role':14s} " + "  ".join(f"{'M=' + str(m):>18s}" for m in PREFILL_MS))
    print("-" * 100)
    for n, k, role in PREFILL_SHAPES:
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
        cols = []
        for m in PREFILL_MS:
            x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            us = _bench_interleaved_l2_flush(
                {"cublas": lambda: torch.mm(x, w.t(), out=out)}, l2_flush, warmup=6, iters=20
            )["cublas"]
            tf = 2.0 * m * n * k / (us * 1e-6) / 1e12
            mfu = 100.0 * tf / B300_BF16_PEAK_TFLOPS
            cols.append(f"{us:6.1f}us/{tf:5.0f}TF({mfu:4.1f}%)")
        print(f"({n:4d},{k:4d})  {role:14s} " + "  ".join(cols), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Blackwell SM103 BF16 GEMM AOT vs cuBLASLt & vLLM")
    parser.add_argument("--no-vllm", action="store_true", help="Skip vLLM comparison (also verifies zero cutlass import)")
    parser.add_argument("--no-cold-graph", action="store_true", help="Skip rotating-weight cold CUDA Graph table")
    parser.add_argument("--no-prefill", action="store_true", help="Skip Prefill cuBLASLt baseline summary")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    props = torch.cuda.get_device_properties(0)
    print(
        f"Device: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs, "
        f"L2={props.L2_cache_size // (1024 * 1024)} MB)"
    )
    print(f"LAOYAO_OPS_COMPILED_DIR={os.environ.get('LAOYAO_OPS_COMPILED_DIR', '<default>')}")

    run_decode_benchmarks(
        include_vllm=not args.no_vllm,
        include_cold_graph=not args.no_cold_graph,
    )
    if not args.no_prefill:
        run_prefill_baseline()
    return 0


if __name__ == "__main__":
    sys.exit(main())
