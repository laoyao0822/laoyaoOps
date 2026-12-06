"""Head-to-head B300 (SM103) benchmark: laoyaoOps CuTe DSL AOT vs vLLM CUDA / Triton / ClusterAttnRes.

Covers:
  - Decode:  T in {1, 4, 8, 16, 32, 64}, nvb in {1, 4, 8}
  - Crossover sweep: T in {64, 128, 256, 512} (Decode vs Prefill)
  - Prefill: T in {512, 2048, 4096, 8192}, nvb in {1, 4, 8}

Methodology:
  - 256 MB L2 cache flush before every timed kernel launch (> 126 MB B300 L2).
  - Per-iteration CUDA events with proper warmup, reporting median GPU latency (us),
    effective HBM bandwidth (TB/s), % of 8.0 TB/s peak, and speedup vs vLLM baselines.
  - Pre-allocated output buffers for all implementations (fair kernel-to-kernel comparison).
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from typing import Callable, Optional

import torch

from laoyao_ops._core.loader import require_aot_kernel
from laoyao_ops._core.registry import canonicalize_key

HIDDEN_SIZE = 7168
PEAK_BW_TBPS = 8.0
L2_FLUSH_BYTES = 256 * 1024 * 1024  # 256 MB (> 126 MB B300 L2)

_KEY_DECODE = canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="decode")
_KEY_PREFILL = canonicalize_key(dtype="bf16", hidden_size=HIDDEN_SIZE, phase="prefill")


def effective_hbm_bytes(t: int, nvb: int, write_prefix: bool = False) -> int:
    """Minimum single-pass HBM traffic in bytes."""
    row_bytes = HIDDEN_SIZE * 2
    # Reads: nvb bank rows + 1 prefix row + 2 weight vectors (cw, ow)
    # Writes: 1 output row (+ 1 bank row if write_prefix)
    return t * (nvb + 2 + int(write_prefix)) * row_bytes + 2 * row_bytes


def bench_kernel_us(
    fn: Callable[[], None],
    l2_buf: torch.Tensor,
    *,
    warmup: int = 15,
    iters: int = 50,
) -> float:
    """Return median GPU kernel latency in microseconds with 256 MB L2 flush before every iter."""
    for _ in range(warmup):
        l2_buf.zero_()
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_us = [s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends)]
    return statistics.median(times_us)


def _try_import_vllm():
    vllm_cuda = None
    vllm_triton = None
    triton_mod = None
    try:
        import vllm._custom_ops as _  # noqa: F401
        if hasattr(torch.ops._C, "kimi_k3_attn_res"):
            vllm_cuda = torch.ops._C.kimi_k3_attn_res
    except Exception as e:
        print(f"[WARN] vLLM CUDA kimi_k3_attn_res unavailable: {e}")

    try:
        from vllm.models.kimi_k3.nvidia.ops.attn_res import _attn_res_kernel
        from vllm.triton_utils import triton as _triton
        vllm_triton = _attn_res_kernel
        triton_mod = _triton
    except Exception as e:
        print(f"[WARN] vLLM Triton attn_res unavailable: {e}")

    return vllm_cuda, vllm_triton, triton_mod


def _compile_vllm_cluster_attn_res(nvb: int, prefix, bank, ones_w, cw, ow, out, eps: float):
    """Compile vLLM's standalone ClusterAttnRes (slots=0, has_delta=False) for Decode comparison."""
    try:
        import cuda.bindings.driver as cuda_drv
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.attn_res.kernel import (
            ClusterAttnRes,
        )

        # Standalone no-mailbox mode: delta holds prefix, has_delta=False, write=-1, final=False.
        # Note: ClusterAttnRes writes `prefix` in-place too, so pass a scratch copy for arg[1].
        prefix_scratch = prefix.clone()
        stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
        inst = ClusterAttnRes(nb=nvb, slots=0, has_delta=False, write=-1, final=False, precomputed=False)

        def _wrap(t):
            return from_dlpack(t, assumed_align=16)

        compiled = cute.compile(
            inst,
            _wrap(prefix),
            _wrap(prefix_scratch),
            _wrap(bank),
            _wrap(ones_w),
            _wrap(cw),
            _wrap(ow),
            _wrap(out),
            cutlass.Float32(eps),
            cutlass.Float32(eps),
            stream,
        )

        # Pre-wrap tensors to avoid DLPack conversion overhead inside the timing loop.
        a0, a1, a2 = _wrap(prefix), _wrap(prefix_scratch), _wrap(bank)
        a3, a4, a5, a6 = _wrap(ones_w), _wrap(cw), _wrap(ow), _wrap(out)
        f_eps = cutlass.Float32(eps)

        def run():
            compiled(a0, a1, a2, a3, a4, a5, a6, f_eps, f_eps, stream)

        return run
    except Exception as e:
        print(f"[WARN] vLLM ClusterAttnRes(nb={nvb}) unavailable: {e}")
        return None


def run_benchmark(
    decode_ts: list[int],
    prefill_ts: list[int],
    nvbs: list[int],
    *,
    write_prefix: bool = False,
    include_cluster_vllm: bool = True,
    crossover_sweep: bool = True,
    decode_threshold: int = 64,
    eps: float = 1e-5,
) -> None:
    aot_decode = require_aot_kernel("attn_residual", _KEY_DECODE)
    aot_prefill = require_aot_kernel("attn_residual", _KEY_PREFILL)
    vllm_cuda, vllm_triton, triton_mod = _try_import_vllm()

    l2_buf = torch.empty((L2_FLUSH_BYTES // 4,), dtype=torch.int32, device="cuda")

    cw = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda") * 0.25
    ow = 0.8 + 0.4 * torch.rand((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda")
    ones_w = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device="cuda")

    def make_vllm_triton_runner(prefix, bank, out, nvb: int):
        if vllm_triton is None:
            return None
        t = prefix.shape[0]
        block_l, num_warps = (1, 4) if (t >= 256 or nvb <= 1) else (4, 8)
        block_d = triton_mod.next_power_of_2(HIDDEN_SIZE)
        wp_idx = nvb if write_prefix else -1

        def run():
            vllm_triton[(t,)](
                prefix,
                None,
                bank,
                ones_w,
                cw,
                ow,
                out,
                prefix.stride(0),
                0,
                bank.stride(0),
                bank.stride(1),
                out.stride(0),
                nvb,
                HIDDEN_SIZE,
                wp_idx,
                eps,
                eps,
                HAS_DELTA=False,
                WRITE_BLOCK=write_prefix,
                APPLY_OUTPUT_NORM=True,
                BLOCK_L=block_l,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=2,
                launch_pdl=True,
            )

        return run

    print("=" * 118)
    print(
        f"Kimi-K3 AttnRes Benchmark on {torch.cuda.get_device_name(0)} "
        f"(H={HIDDEN_SIZE}, write_prefix={write_prefix}, L2 flush=256MB, peak={PEAK_BW_TBPS:.1f} TB/s)"
    )
    print("=" * 118)

    # 1. Decode vs Prefill crossover sweep
    if crossover_sweep:
        print("\n--- Crossover Sweep: Decode 7-CTA Cluster vs Prefill Persistent TMA (nvb=4 & nvb=8) ---")
        print(
            f"{'T':>6} {'nvb':>4} | {'Decode us':>10} {'TB/s':>6} | "
            f"{'Prefill us':>10} {'TB/s':>6} | {'Winner':>10}"
        )
        print("-" * 70)
        for t in [16, 32, 64, 128, 256, 512]:
            for nvb in [4, 8]:
                nb_total = 9 if (write_prefix and nvb == 8) else 8
                prefix = torch.randn((t, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
                bank = torch.randn((t, nb_total, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
                out = torch.empty_like(prefix)
                wp_i = int(1 if write_prefix else 0)
                nbytes = effective_hbm_bytes(t, nvb, write_prefix)

                d_us = bench_kernel_us(
                    lambda: aot_decode(prefix, bank, cw, ow, out, nvb, eps, wp_i), l2_buf
                )
                p_us = bench_kernel_us(
                    lambda: aot_prefill(prefix, bank, cw, ow, out, nvb, eps, wp_i), l2_buf
                )
                d_bw = nbytes / (d_us * 1e6)
                p_bw = nbytes / (p_us * 1e6)
                winner = "DECODE" if d_us <= p_us else "PREFILL"
                print(
                    f"{t:>6} {nvb:>4} | {d_us:>10.2f} {d_bw:>6.2f} | "
                    f"{p_us:>10.2f} {p_bw:>6.2f} | {winner:>10}"
                )

    # 2. Decode table
    print("\n--- DECODE BENCHMARK (laoyaoOps AOT vs vLLM CUDA vs vLLM Triton vs vLLM ClusterAttnRes) ---")
    hdr = (
        f"{'T':>5} {'nvb':>3} | {'Ours us':>8} {'TB/s':>6} {'%Pk':>5} | "
        f"{'vCUDA us':>8} {'Spd':>6} | {'vTrit us':>8} {'Spd':>6} | "
        f"{'vClust us':>9} {'Spd':>6}"
    )
    print(hdr)
    print("-" * len(hdr))

    for t in decode_ts:
        for nvb in nvbs:
            nb_total = 9 if (write_prefix and nvb == 8) else 8
            prefix = torch.randn((t, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
            bank = torch.randn((t, nb_total, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
            out = torch.empty_like(prefix)
            wp_i = int(1 if write_prefix else 0)
            wp_idx = nvb if write_prefix else -1
            nbytes = effective_hbm_bytes(t, nvb, write_prefix)

            ours_fn = aot_decode if t <= decode_threshold else aot_prefill
            ours_us = bench_kernel_us(
                lambda: ours_fn(prefix, bank, cw, ow, out, nvb, eps, wp_i), l2_buf, warmup=20, iters=60
            )
            ours_bw = nbytes / (ours_us * 1e6)
            ours_pct = 100.0 * ours_bw / PEAK_BW_TBPS

            vcuda_us = float("nan")
            if vllm_cuda is not None:
                vcuda_us = bench_kernel_us(
                    lambda: vllm_cuda(prefix, None, bank, ones_w, cw, ow, out, nvb, wp_idx, eps, eps),
                    l2_buf,
                    warmup=20,
                    iters=60,
                )

            vtrit_us = float("nan")
            trit_runner = make_vllm_triton_runner(prefix, bank, out, nvb)
            if trit_runner is not None:
                vtrit_us = bench_kernel_us(trit_runner, l2_buf, warmup=20, iters=60)

            vclust_us = float("nan")
            if include_cluster_vllm and not write_prefix:
                clust_runner = _compile_vllm_cluster_attn_res(nvb, prefix, bank, ones_w, cw, ow, out, eps)
                if clust_runner is not None:
                    vclust_us = bench_kernel_us(clust_runner, l2_buf, warmup=20, iters=60)

            spd_c = vcuda_us / ours_us if vcuda_us == vcuda_us else float("nan")
            spd_t = vtrit_us / ours_us if vtrit_us == vtrit_us else float("nan")
            spd_cl = vclust_us / ours_us if vclust_us == vclust_us else float("nan")

            print(
                f"{t:>5} {nvb:>3} | {ours_us:>8.2f} {ours_bw:>6.2f} {ours_pct:>4.1f}% | "
                f"{vcuda_us:>8.2f} {spd_c:>5.2f}x | {vtrit_us:>8.2f} {spd_t:>5.2f}x | "
                f"{vclust_us:>9.2f} {spd_cl:>5.2f}x"
            )

    # 3. Prefill table
    print("\n--- PREFILL BENCHMARK (laoyaoOps AOT vs vLLM CUDA vs vLLM Triton) ---")
    hdr_p = (
        f"{'T':>5} {'nvb':>3} | {'Ours us':>9} {'TB/s':>6} {'%Pk':>5} | "
        f"{'vCUDA us':>9} {'TB/s':>6} {'Spd':>6} | {'vTrit us':>9} {'TB/s':>6} {'Spd':>6}"
    )
    print(hdr_p)
    print("-" * len(hdr_p))

    for t in prefill_ts:
        iters = 30 if t >= 4096 else 50
        for nvb in nvbs:
            nb_total = 9 if (write_prefix and nvb == 8) else 8
            prefix = torch.randn((t, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
            bank = torch.randn((t, nb_total, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
            out = torch.empty_like(prefix)
            wp_i = int(1 if write_prefix else 0)
            wp_idx = nvb if write_prefix else -1
            nbytes = effective_hbm_bytes(t, nvb, write_prefix)

            ours_us = bench_kernel_us(
                lambda: aot_prefill(prefix, bank, cw, ow, out, nvb, eps, wp_i),
                l2_buf,
                warmup=10,
                iters=iters,
            )
            ours_bw = nbytes / (ours_us * 1e6)
            ours_pct = 100.0 * ours_bw / PEAK_BW_TBPS

            vcuda_us = float("nan")
            vcuda_bw = float("nan")
            if vllm_cuda is not None:
                vcuda_us = bench_kernel_us(
                    lambda: vllm_cuda(prefix, None, bank, ones_w, cw, ow, out, nvb, wp_idx, eps, eps),
                    l2_buf,
                    warmup=10,
                    iters=iters,
                )
                vcuda_bw = nbytes / (vcuda_us * 1e6)

            vtrit_us = float("nan")
            vtrit_bw = float("nan")
            trit_runner = make_vllm_triton_runner(prefix, bank, out, nvb)
            if trit_runner is not None:
                vtrit_us = bench_kernel_us(trit_runner, l2_buf, warmup=10, iters=iters)
                vtrit_bw = nbytes / (vtrit_us * 1e6)

            spd_c = vcuda_us / ours_us if vcuda_us == vcuda_us else float("nan")
            spd_t = vtrit_us / ours_us if vtrit_us == vtrit_us else float("nan")

            print(
                f"{t:>5} {nvb:>3} | {ours_us:>9.2f} {ours_bw:>6.2f} {ours_pct:>4.1f}% | "
                f"{vcuda_us:>9.2f} {vcuda_bw:>6.2f} {spd_c:>5.2f}x | "
                f"{vtrit_us:>9.2f} {vtrit_bw:>6.2f} {spd_t:>5.2f}x"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Kimi-K3 AttnRes CuTe DSL AOT vs vLLM")
    parser.add_argument("--write-prefix", action="store_true")
    parser.add_argument("--no-vllm-cluster", action="store_true")
    parser.add_argument("--no-crossover", action="store_true")
    parser.add_argument("--decode-threshold", type=int, default=64)
    args = parser.parse_args()

    run_benchmark(
        decode_ts=[1, 4, 8, 16, 32, 64],
        prefill_ts=[512, 2048, 4096, 8192],
        nvbs=[1, 4, 8],
        write_prefix=args.write_prefix,
        include_cluster_vllm=not args.no_vllm_cluster,
        crossover_sweep=not args.no_crossover,
        decode_threshold=args.decode_threshold,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
