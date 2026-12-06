"""Head-to-head B300 (SM103) benchmark: laoyaoOps CuTe DSL AOT Sampling vs PyTorch, FlashInfer & vLLM.

Covers:
  - Decode batch sizes:      B in {1, 4, 8, 16, 32, 64}
  - Large-batch / Prefill:   B in {128, 256, 512}
  - Vocab size:              V = 163840 (Kimi K3.1 Pro)
  - Dtypes:                  BF16 & FP32
  - 256 MB L2 cache flush before every timed iteration (B300 L2 = 126 MB)
  - Reports latency (us), effective HBM bandwidth (TB/s), % of 8.0 TB/s peak, and speedups.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key

PEAK_BW_TBS = 8.0  # B300 HBM3e ~8.0 TB/s
VOCAB_SIZE = 163840
BATCH_SIZES = [1, 4, 8, 16, 32, 64, 128, 256, 512]

# Workspace constants matching kernels/sm100/basic/sampling.py (zero cutlass import)
_ARGMAX_WS_PARTIALS_ELEMS = 1024
_ARGMAX_WS_COUNTERS_ELEMS = 512
_TOPP_SPLIT_THRESHOLD = 64
_TOPP_SPLIT_MAX_CTAS = 256
_TOPP_WS_F32_ELEMS = 4 * _TOPP_SPLIT_MAX_CTAS + 4 * _TOPP_SPLIT_THRESHOLD
_TOPP_WS_I32_ELEMS = _TOPP_SPLIT_MAX_CTAS + 3 * _TOPP_SPLIT_THRESHOLD + _TOPP_SPLIT_MAX_CTAS * 8
_TOPP_WS_COUNTERS_ELEMS = 512


class _BenchContext:
    def __init__(self) -> None:
        self.flush_buf = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
        self.am_partials = torch.empty((_ARGMAX_WS_PARTIALS_ELEMS,), dtype=torch.int64, device="cuda")
        self.am_counters = torch.zeros((_ARGMAX_WS_COUNTERS_ELEMS,), dtype=torch.int32, device="cuda")
        self.tp_ws_f32 = torch.empty((_TOPP_WS_F32_ELEMS,), dtype=torch.float32, device="cuda")
        self.tp_ws_i32 = torch.empty((_TOPP_WS_I32_ELEMS,), dtype=torch.int32, device="cuda")
        self.tp_counters = torch.zeros((_TOPP_WS_COUNTERS_ELEMS,), dtype=torch.int32, device="cuda")

        self.fn_am_bf16 = require_aot_kernel("argmax_sample", canonicalize_key(dtype="bf16"))
        self.fn_am_fp32 = require_aot_kernel("argmax_sample", canonicalize_key(dtype="fp32"))
        self.fn_tp_bf16 = require_aot_kernel("top_p_sample", canonicalize_key(dtype="bf16"))
        self.fn_tp_fp32 = require_aot_kernel("top_p_sample", canonicalize_key(dtype="fp32"))
        self.fn_tkp_bf16 = require_aot_kernel("top_k_top_p_sample", canonicalize_key(dtype="bf16"))
        self.fn_tkp_fp32 = require_aot_kernel("top_k_top_p_sample", canonicalize_key(dtype="fp32"))

    def bench_us(self, fn, *, warmup: int = 15, iters: int = 50) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(iters):
            self.flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1000.0)
        times.sort()
        return times[len(times) // 2]


def _make_realistic_logits(B: int, V: int, dtype: torch.dtype, *, mode: str = "llm_peaked") -> torch.Tensor:
    torch.manual_seed(42 + B)
    if mode == "llm_peaked":
        # Realistic Kimi K3.1 decode distribution: top-16 tokens carry ~95% mass, scattered across vocab
        x = torch.randn((B, V), dtype=torch.float32, device="cuda") * 1.5
        peaks = torch.tensor(
            [15.0, 14.3, 13.7, 13.2, 12.8, 12.4, 12.0, 11.6, 11.2, 10.8, 10.4, 10.0, 9.6, 9.2, 8.8, 8.4],
            dtype=torch.float32,
            device="cuda",
        )
        cols = torch.linspace(37, V - 41, len(peaks), dtype=torch.long, device="cuda")
        x[:, cols] += peaks
    else:
        # High-entropy Gaussian (large nucleus, stresses border sorting!)
        x = torch.randn((B, V), dtype=torch.float32, device="cuda") * 2.0
    return x.to(dtype).contiguous()


def bench_argmax(ctx: _BenchContext, dtype: torch.dtype, iters: int) -> None:
    dname = "BF16" if dtype == torch.bfloat16 else "FP32"
    elem_bytes = 2 if dtype == torch.bfloat16 else 4
    fn_aot = ctx.fn_am_bf16 if dtype == torch.bfloat16 else ctx.fn_am_fp32

    print(f"\n=== [1] argmax_sample ({dname}, V={VOCAB_SIZE}, 256MB L2 flush, median us) ===")
    print(
        f"{'B':>4} | {'CuTe AOT':>10} | {'BW (TB/s)':>9} | {'%Peak':>6} | "
        f"{'PyTorch':>10} | {'PT BW':>8} | {'Speedup':>8}"
    )
    print("-" * 74)
    for B in BATCH_SIZES:
        logits = _make_realistic_logits(B, VOCAB_SIZE, dtype)
        out = torch.empty((B,), dtype=torch.int32, device="cuda")

        t_aot = ctx.bench_us(lambda: fn_aot(logits, out, ctx.am_partials, ctx.am_counters), iters=iters)
        t_pt = ctx.bench_us(lambda: torch.argmax(logits, dim=-1), iters=iters)

        bytes_moved = B * VOCAB_SIZE * elem_bytes + B * 4
        bw_aot = (bytes_moved / (t_aot * 1e-6)) / 1e12
        bw_pt = (bytes_moved / (t_pt * 1e-6)) / 1e12
        pct = 100.0 * bw_aot / PEAK_BW_TBS
        sp = t_pt / t_aot
        print(
            f"{B:4d} | {t_aot:8.2f}us | {bw_aot:7.2f}TB | {pct:5.1f}% | "
            f"{t_pt:8.2f}us | {bw_pt:6.2f}TB | {sp:7.2f}x"
        )


def bench_top_p(ctx: _BenchContext, dtype: torch.dtype, iters: int, mode: str) -> None:
    import flashinfer
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

    dname = "BF16" if dtype == torch.bfloat16 else "FP32"
    elem_bytes = 2 if dtype == torch.bfloat16 else 4
    fn_aot = ctx.fn_tp_bf16 if dtype == torch.bfloat16 else ctx.fn_tp_fp32

    print(
        f"\n=== [2] top_p_sample ({dname}, V={VOCAB_SIZE}, temp=1.0, top_p=0.95, dist={mode}, 256MB L2 flush) ==="
    )
    print(
        f"{'B':>4} | {'CuTe AOT':>10} | {'Eff BW':>8} | {'%Peak':>6} | "
        f"{'FI sm+topp':>11} | {'vs FI':>7} | {'FI probs-only':>13} | {'vLLM triton':>11} | {'vs vLLM':>7}"
    )
    print("-" * 102)

    for B in BATCH_SIZES:
        logits = _make_realistic_logits(B, VOCAB_SIZE, dtype, mode=mode)
        logits_fp32 = logits.float().contiguous()
        probs_fp32 = logits_fp32.softmax(dim=-1)
        temps = torch.ones((B,), dtype=torch.float32, device="cuda")
        p_arr = torch.full((B,), 0.95, dtype=torch.float32, device="cuda")
        u_arr = torch.full((B,), 0.42, dtype=torch.float32, device="cuda")
        out = torch.empty((B,), dtype=torch.int32, device="cuda")

        t_aot = ctx.bench_us(
            lambda: fn_aot(logits, temps, p_arr, u_arr, out, ctx.tp_ws_f32, ctx.tp_ws_i32, ctx.tp_counters),
            iters=iters,
        )

        # FlashInfer end-to-end from logits: fastest FlashInfer softmax + top_p_sampling_from_probs
        if dtype == torch.float32:
            t_fi_e2e = ctx.bench_us(
                lambda: flashinfer.sampling.top_p_sampling_from_probs(
                    flashinfer.sampling.softmax(logits, 1.0), p_arr, deterministic=True
                ),
                iters=iters,
            )
        else:
            t_fi_e2e = ctx.bench_us(
                lambda: flashinfer.sampling.top_p_sampling_from_probs(
                    logits.softmax(dim=-1, dtype=torch.float32), p_arr, deterministic=True
                ),
                iters=iters,
            )

        # FlashInfer probs-only (does not even count softmax!)
        t_fi_probs = ctx.bench_us(
            lambda: flashinfer.sampling.top_p_sampling_from_probs(probs_fp32, p_arr, deterministic=True),
            iters=iters,
        )

        # vLLM Triton top-p masking (operates on fp32 logits, mutates in-place so benchmark on pre-copied buf
        # or clone - measure in-place masking on clean fp32 copy per iter to avoid corrupting input!)
        vllm_scratch = torch.empty_like(logits_fp32)
        def _run_vllm_with_flush():
            vllm_scratch.copy_(logits_fp32)
            ctx.flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            apply_top_k_top_p_triton(vllm_scratch, None, p_arr)
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) * 1000.0

        for _ in range(5):
            vllm_scratch.copy_(logits_fp32)
            apply_top_k_top_p_triton(vllm_scratch, None, p_arr)
        torch.cuda.synchronize()
        vllm_times = sorted(_run_vllm_with_flush() for _ in range(min(iters, 30)))
        t_vllm = vllm_times[len(vllm_times) // 2]

        bytes_moved = B * VOCAB_SIZE * elem_bytes + B * 4
        eff_bw = (bytes_moved / (t_aot * 1e-6)) / 1e12
        pct = 100.0 * eff_bw / PEAK_BW_TBS
        print(
            f"{B:4d} | {t_aot:8.2f}us | {eff_bw:6.2f}TB | {pct:5.1f}% | "
            f"{t_fi_e2e:9.2f}us | {t_fi_e2e / t_aot:6.2f}x | {t_fi_probs:11.2f}us | "
            f"{t_vllm:9.2f}us | {t_vllm / t_aot:6.2f}x"
        )


def bench_top_k_top_p(ctx: _BenchContext, dtype: torch.dtype, iters: int) -> None:
    import flashinfer
    import vllm._custom_ops as vops

    dname = "BF16" if dtype == torch.bfloat16 else "FP32"
    elem_bytes = 2 if dtype == torch.bfloat16 else 4
    fn_aot = ctx.fn_tkp_bf16 if dtype == torch.bfloat16 else ctx.fn_tkp_fp32

    print(
        f"\n=== [3] top_k_top_p_sample ({dname}, V={VOCAB_SIZE}, temp=1.0, top_k=50, top_p=0.95, 256MB L2 flush) ==="
    )
    print(
        f"{'B':>4} | {'CuTe AOT':>10} | {'Eff BW':>8} | {'%Peak':>6} | "
        f"{'FI tk_tp':>11} | {'vs FI':>7} | {'vLLM topk_dec':>13} | {'vs vLLM':>7}"
    )
    print("-" * 86)

    for B in BATCH_SIZES:
        logits = _make_realistic_logits(B, VOCAB_SIZE, dtype, mode="llm_peaked")
        logits_fp32 = logits.float().contiguous()
        temps = torch.ones((B,), dtype=torch.float32, device="cuda")
        p_arr = torch.full((B,), 0.95, dtype=torch.float32, device="cuda")
        k_arr = torch.full((B,), 50, dtype=torch.int32, device="cuda")
        u_arr = torch.full((B,), 0.42, dtype=torch.float32, device="cuda")
        out = torch.empty((B,), dtype=torch.int32, device="cuda")

        t_aot = ctx.bench_us(
            lambda: fn_aot(logits, temps, p_arr, k_arr, u_arr, out, ctx.tp_ws_f32, ctx.tp_ws_i32, ctx.tp_counters),
            iters=iters,
        )
        t_fi = ctx.bench_us(
            lambda: flashinfer.sampling.top_k_top_p_sampling_from_logits(
                logits_fp32 if dtype == torch.bfloat16 else logits, k_arr, p_arr, deterministic=True
            ),
            iters=iters,
        )
        # vLLM CUDA radix top_k_per_row_decode (topK=50 on fp32 logits)
        seq_lens = torch.full((B,), VOCAB_SIZE, dtype=torch.int32, device="cuda")
        vllm_idx = torch.empty((B, 50), dtype=torch.int32, device="cuda")
        t_vllm_tk = ctx.bench_us(
            lambda: vops.top_k_per_row_decode(logits_fp32, 1, seq_lens, vllm_idx, B, VOCAB_SIZE, 1, 50),
            iters=iters,
        )

        bytes_moved = B * VOCAB_SIZE * elem_bytes + B * 4
        eff_bw = (bytes_moved / (t_aot * 1e-6)) / 1e12
        pct = 100.0 * eff_bw / PEAK_BW_TBS
        print(
            f"{B:4d} | {t_aot:8.2f}us | {eff_bw:6.2f}TB | {pct:5.1f}% | "
            f"{t_fi:9.2f}us | {t_fi / t_aot:6.2f}x | {t_vllm_tk:11.2f}us | {t_vllm_tk / t_aot:6.2f}x"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SM103 CuTe DSL AOT sampling vs PyTorch/FlashInfer/vLLM")
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--dist", choices=("llm_peaked", "gaussian", "both"), default="both")
    args = parser.parse_args()

    p = torch.cuda.get_device_properties(0)
    print(f"Device: {p.name} (SM{p.major}{p.minor}, {p.multi_processor_count} SMs, L2={p.L2_cache_size // (1024 * 1024)} MB)")
    ctx = _BenchContext()
    assert "cutlass" not in sys.modules, "Benchmark runtime must not import cutlass!"

    bench_argmax(ctx, torch.bfloat16, args.iters)
    bench_argmax(ctx, torch.float32, args.iters)

    dists = ["llm_peaked", "gaussian"] if args.dist == "both" else [args.dist]
    for mode in dists:
        bench_top_p(ctx, torch.bfloat16, args.iters, mode)
        bench_top_p(ctx, torch.float32, args.iters, mode)

    bench_top_k_top_p(ctx, torch.bfloat16, args.iters)
    bench_top_k_top_p(ctx, torch.float32, args.iters)
    return 0


if __name__ == "__main__":
    sys.exit(main())
