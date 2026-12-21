"""Tests & benchmarks for SM100/SM103 fused `gemm_reduce_scatter`.

Run single-GPU contract tests via pytest:
    pytest -v tests/test_gemm_rs.py

Run multi-GPU distributed correctness tests (world_size in {2, 4, 6, 8}):
    torchrun --nproc_per_node=8 tests/test_gemm_rs.py --distributed

Run 8-GPU head-to-head benchmark (K=1536, N=7168 BF16):
    torchrun --nproc_per_node=8 tests/test_gemm_rs.py --bench
"""

from __future__ import annotations

import argparse
import os
import sys

import pytest
import torch
import torch.distributed as dist

import laoyao_ops
from laoyao_ops import (
    LamportCommBuffer,
    create_lamport_comm_buffer,
    gemm_reduce_scatter,
    lamport_all_gather,
    lamport_all_gather_2d_batch,
    lamport_reduce_scatter,
)


def _dummy_buf(
    dev: torch.device,
    world_size: int = 8,
    stage_bytes: int = 64 * 1024,
    *,
    num_stages: int = 3,
    mc_base: int = 0,
) -> LamportCommBuffer:
    raw = torch.zeros(
        (num_stages * stage_bytes + 96 * 24 * 128 + 16384 * 4 + 256,), dtype=torch.uint8, device=dev
    )
    base = (raw.data_ptr() + 255) & ~255
    return LamportCommBuffer(
        rank=0,
        world_size=world_size,
        stage_bytes=stage_bytes,
        device=dev,
        peer_ptrs_cpu=torch.tensor([base] * world_size, dtype=torch.int64, device="cpu"),
        mc_base=mc_base,
        epochs=torch.zeros((7,), dtype=torch.int32, device=dev),
        _raw_symm=raw,
        _symm_hdl=None,
        num_stages=num_stages,
    )


def test_gemm_rs_exports_and_zero_cutlass() -> None:
    assert hasattr(laoyao_ops, "gemm_reduce_scatter")
    assert "cutlass" not in sys.modules


def test_gemm_rs_fail_fast_contracts() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda", torch.cuda.current_device())
    buf = _dummy_buf(dev, world_size=8, stage_bytes=1024 * 1024)

    a_ok = torch.zeros((8 * 16, 64), dtype=torch.bfloat16, device=dev)
    b_ok = torch.zeros((128, 64), dtype=torch.bfloat16, device=dev)

    # Bad comm_buf / device / dtype / rank / contiguity
    with pytest.raises(ValueError, match="LamportCommBuffer"):
        gemm_reduce_scatter(a_ok, b_ok, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA bfloat16"):
        gemm_reduce_scatter(torch.zeros((8 * 16, 64), dtype=torch.bfloat16), b_ok, buf)
    with pytest.raises(ValueError, match="CUDA bfloat16"):
        gemm_reduce_scatter(a_ok.float(), b_ok, buf)
    with pytest.raises(ValueError, match="CUDA bfloat16"):
        gemm_reduce_scatter(a_ok, b_ok.half(), buf)
    with pytest.raises(ValueError, match="contiguous 2D"):
        gemm_reduce_scatter(a_ok.view(8, 16, 64), b_ok, buf)
    with pytest.raises(ValueError, match="contiguous 2D"):
        gemm_reduce_scatter(a_ok.t(), b_ok, buf)
    with pytest.raises(ValueError, match="contiguous 2D"):
        gemm_reduce_scatter(a_ok, b_ok.t(), buf)

    # Bad shapes / divisibility
    with pytest.raises(ValueError, match="divisible by world_size"):
        gemm_reduce_scatter(torch.zeros((15, 64), dtype=torch.bfloat16, device=dev), b_ok, buf)
    with pytest.raises(ValueError, match="K mismatch"):
        gemm_reduce_scatter(
            a_ok, torch.zeros((128, 32), dtype=torch.bfloat16, device=dev), buf
        )
    with pytest.raises(ValueError, match="K must be a multiple of 16"):
        gemm_reduce_scatter(
            torch.zeros((8 * 4, 24), dtype=torch.bfloat16, device=dev),
            torch.zeros((32, 24), dtype=torch.bfloat16, device=dev),
            buf,
        )
    with pytest.raises(ValueError, match="N must be a multiple of 16"):
        gemm_reduce_scatter(
            torch.zeros((8 * 4, 32), dtype=torch.bfloat16, device=dev),
            torch.zeros((24, 32), dtype=torch.bfloat16, device=dev),
            buf,
        )

    # Unaligned pointers
    unaligned = torch.zeros((8 * 16 * 64 + 8,), dtype=torch.bfloat16, device=dev)[1:]
    with pytest.raises(ValueError, match="16-byte aligned"):
        gemm_reduce_scatter(unaligned[: 8 * 16 * 64].view(8 * 16, 64), b_ok, buf)

    # Bad out shape / dtype / contiguity
    with pytest.raises(ValueError, match="out must be"):
        gemm_reduce_scatter(
            a_ok, b_ok, buf, out=torch.empty((8, 128), dtype=torch.bfloat16, device=dev)
        )
    with pytest.raises(ValueError, match="out must be"):
        gemm_reduce_scatter(
            a_ok, b_ok, buf, out=torch.empty((16, 128), dtype=torch.float16, device=dev)
        )

    # stage_bytes too small for even 1 row (including odd stage_packs forcing P2P even with mc_base != 0)
    tiny_buf = _dummy_buf(dev, world_size=8, stage_bytes=1024)
    with pytest.raises(ValueError, match="too small"):
        gemm_reduce_scatter(
            torch.zeros((8 * 4, 64), dtype=torch.bfloat16, device=dev),
            torch.zeros((7168, 64), dtype=torch.bfloat16, device=dev),
            tiny_buf,
        )
    odd_mc_buf = _dummy_buf(dev, world_size=8, stage_bytes=272, mc_base=4096)
    with pytest.raises(ValueError, match="too small"):
        gemm_reduce_scatter(
            torch.zeros((8 * 4, 64), dtype=torch.bfloat16, device=dev),
            torch.zeros((16, 64), dtype=torch.bfloat16, device=dev),
            odd_mc_buf,
        )

    # Bad max_ctas
    for bad_ctas in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_ctas"):
            gemm_reduce_scatter(a_ok, b_ok, buf, max_ctas=bad_ctas)  # type: ignore[arg-type]

    # num_stages=2 without mc_base must fail fast
    bad_2s_buf = _dummy_buf(dev, world_size=8, stage_bytes=1024 * 1024, num_stages=2, mc_base=0)
    with pytest.raises(ValueError, match="mc_base != 0"):
        gemm_reduce_scatter(a_ok, b_ok, bad_2s_buf)

    # Empty P=0 early return (verifies AOT bundle presence)
    empty_a = torch.empty((0, 64), dtype=torch.bfloat16, device=dev)
    empty_out = gemm_reduce_scatter(empty_a, b_ok, buf)
    assert empty_out.shape == (0, 128) and empty_out.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Distributed Multi-GPU Tests & Benchmarks (torchrun --nproc_per_node=2/4/6/8)
# ---------------------------------------------------------------------------

_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
_REDUCE_SCATTER_FN = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)


def _ref_gemm_rs_fp32(
    a: torch.Tensor, b: torch.Tensor, rank: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (exact_fp32_sum_bf16, bf16_gemm_then_fp32_rs_bf16) for rank."""
    p = a.shape[0] // world_size
    n = b.shape[0]
    local_fp32 = torch.mm(a.float(), b.float().t())  # [W*P, N] fp32
    local_bf16 = local_fp32.to(torch.bfloat16)

    # Gather rank's slice [P, N] from every rank via reduce_scatter in FP32
    ref_exact_fp32 = torch.empty((p, n), dtype=torch.float32, device=a.device)
    _REDUCE_SCATTER_FN(ref_exact_fp32, local_fp32)

    ref_staged_fp32 = torch.empty((p, n), dtype=torch.float32, device=a.device)
    _REDUCE_SCATTER_FN(ref_staged_fp32, local_bf16.float())

    return ref_exact_fp32.to(torch.bfloat16), ref_staged_fp32.to(torch.bfloat16)


def _assert_gemm_rs_close(
    actual: torch.Tensor,
    ref_exact: torch.Tensor,
    ref_staged: torch.Tensor,
    label: str,
    *,
    exact_zero_err: bool = False,
) -> None:
    assert actual.shape == ref_exact.shape and actual.dtype == torch.bfloat16, (
        f"{label}: meta mismatch {actual.shape}/{actual.dtype} vs {ref_exact.shape}"
    )
    if actual.numel() == 0:
        return
    if exact_zero_err:
        assert torch.equal(actual, ref_exact), (
            f"{label}: expected bit-exact match, max_diff={(actual.float() - ref_exact.float()).abs().max().item()}"
        )
        return

    a_f = actual.float()
    re_f = ref_exact.float()
    rs_f = ref_staged.float()

    # Check against exact FP32 reference (standard BF16 GEMM + cross-rank sum tolerance)
    abs_err_exact = (a_f - re_f).abs()
    max_err_exact = abs_err_exact.max().item()
    rms_ref = re_f.pow(2).mean().sqrt().item()
    rms_err = abs_err_exact.pow(2).mean().sqrt().item()
    rel_rms = rms_err / max(rms_ref, 1e-6)
    cos = torch.nn.functional.cosine_similarity(
        a_f.flatten().unsqueeze(0), re_f.flatten().unsqueeze(0)
    ).item()

    # Check near-0-ULP parity against BF16 GEMM -> FP32 RS reference
    max_err_staged = (a_f - rs_f).abs().max().item()
    scale = max(1.0, rs_f.abs().max().item())

    assert cos > 0.9999, f"{label}: low cosine sim={cos:.6f} (rel_rms={rel_rms:.5f})"
    assert rel_rms < 0.015, (
        f"{label}: high rel_rms={rel_rms:.5f} (max_exact={max_err_exact:.5f}, max_staged={max_err_staged:.5f})"
    )
    assert max_err_staged <= 0.025 * scale + 0.02, (
        f"{label}: staged mismatch max_err_staged={max_err_staged:.5f} (scale={scale:.3f})"
    )


def _assert_ag_exact(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    a_u32 = actual.view(torch.uint8).view(torch.int32)
    r_u32 = ref.view(torch.uint8).view(torch.int32)
    bad = (a_u32 != r_u32) & ~((r_u32 == -0x80000000) & (a_u32 == 0))
    assert bad.sum().item() == 0, f"{label}: {bad.sum().item()} words differ"


def _assert_rs_parity(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    diff_mask = (actual != ref) & ((actual.float() - ref.float()).abs() > 1e-5)
    if diff_mask.any():
        a_i = actual.view(torch.int16).to(torch.int32)
        r_i = ref.view(torch.int16).to(torch.int32)
        a_ord = torch.where(a_i < 0, -0x8000 - a_i, a_i)
        r_ord = torch.where(r_i < 0, -0x8000 - r_i, r_i)
        max_ulp = (a_ord - r_ord).abs()[diff_mask].max().item()
        assert max_ulp <= 1, f"{label}: max_ulp={max_ulp}"


def _ref_ag(x: torch.Tensor, world_size: int) -> torch.Tensor:
    out = torch.empty((world_size * x.shape[0], *x.shape[1:]), dtype=x.dtype, device=x.device)
    _ALL_GATHER_FN(out, x)
    return out


def _ref_rs(x: torch.Tensor, world_size: int) -> torch.Tensor:
    out = torch.empty((x.shape[0] // world_size, *x.shape[1:]), dtype=torch.float32, device=x.device)
    _REDUCE_SCATTER_FN(out, x.float())
    return out.to(x.dtype)


def _run_distributed_tests() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD

        buf = create_lamport_comm_buffer(
            group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=True
        )

        # 1. Bit-exact integer test across ALL kernel regimes (Small-16, Small-64, Med-128, 2SM-128, 2SM-256)
        exact_cases = [
            (1, 16, 16),
            (7, 48, 144),
            (16, 128, 128),
            (37, 128, 256),
            (64, 48, 144),
            (64, 128, 512),
            (128, 80, 304),
            (128, 128, 512),
            (131, 80, 304),
            (256, 128, 128),
            (257, 128, 512),
            (512, 128, 768),
        ]
        if rank == 0:
            print(f"[W={world_size}] 1/6 exact integer tests ...", flush=True)
        for p, k, n in exact_cases:
            torch.manual_seed(100 + rank * 19 + p + n)
            a = torch.randint(-2, 3, (world_size * p, k), device=dev).to(torch.bfloat16)
            b = torch.randint(-2, 3, (n, k), device=dev).to(torch.bfloat16)
            # Keep sums <= 128 (exact in BF16) by zeroing all but 8 K-cols
            a[:, 8:] = 0
            b[:, 8:] = 0
            ref_e, ref_s = _ref_gemm_rs_fp32(a, b, rank, world_size)
            out = gemm_reduce_scatter(a, b, buf)
            _assert_gemm_rs_close(
                out, ref_e, ref_s, f"exact P={p} K={k} N={n}", exact_zero_err=True
            )

        # 2. Comprehensive random BF16 sweep covering production, prime/non-divisible & edge shapes
        sweep_cases = [
            (1, 128, 128),
            (3, 128, 256),
            (6, 1536, 7168),
            (7, 128, 128),
            (13, 256, 512),
            (16, 1536, 7168),
            (31, 256, 512),
            (32, 1536, 7168),
            (48, 1536, 7168),
            (63, 256, 512),
            (64, 1536, 7168),
            (65, 256, 512),
            (96, 1536, 7168),
            (127, 256, 512),
            (128, 1536, 7168),
            (192, 768, 7168),
            (192, 1536, 7168),
            (193, 256, 512),
            (257, 1536, 7168),
            (288, 768, 7168),
            (288, 1536, 7168),
            (512, 1536, 7168),
            (1024, 1536, 7168),
            (4096, 1536, 7168),
            (512, 3584, 7168),
            (256, 128, 128),
            (300, 144, 144),
        ]
        if rank == 0:
            print(f"[W={world_size}] 2/6 BF16 sweep tests ...", flush=True)
        for p, k, n in sweep_cases:
            torch.manual_seed(1000 + rank * 37 + p + k + n)
            scale = 1.0 / (k**0.5)
            a = (torch.randn((world_size * p, k), dtype=torch.bfloat16, device=dev) * scale).contiguous()
            b = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
            ref_e, ref_s = _ref_gemm_rs_fp32(a, b, rank, world_size)
            out = gemm_reduce_scatter(a, b, buf)
            _assert_gemm_rs_close(out, ref_e, ref_s, f"sweep P={p} K={k} N={n}")

            # Pre-allocated out= and max_ctas= tests on representative shapes
            if p in (6, 48, 96, 192, 288, 1024):
                out_pre = torch.empty((p, n), dtype=torch.bfloat16, device=dev)
                ret = gemm_reduce_scatter(a, b, buf, out=out_pre, max_ctas=112)
                assert ret.data_ptr() == out_pre.data_ptr()
                _assert_gemm_rs_close(out_pre, ref_e, ref_s, f"out=/max_ctas=112 P={p} K={k} N={n}")
            if p in (48, 192, 1024):
                out_cap = gemm_reduce_scatter(a, b, buf, max_ctas=16)
                _assert_gemm_rs_close(out_cap, ref_e, ref_s, f"max_ctas=16 P={p} K={k} N={n}")

        # 3. 60 consecutive calls with varying P (ring wraparound & monotonic epochs)
        p_cycle = [16, 256, 64, 512, 7, 128, 300, 1024]
        if rank == 0:
            print(f"[W={world_size}] 3/6 60x consecutive wraparound ...", flush=True)
        for it in range(60):
            p = p_cycle[it % len(p_cycle)]
            k, n = 1536, 7168
            torch.manual_seed(4000 + it * 17 + rank)
            a = torch.randn((world_size * p, k), dtype=torch.bfloat16, device=dev) * (1.0 / (k**0.5))
            b = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
            out = gemm_reduce_scatter(a, b, buf)
            if it in (0, 1, 7, 15, 31, 59):
                ref_e, ref_s = _ref_gemm_rs_fp32(a, b, rank, world_size)
                _assert_gemm_rs_close(out, ref_e, ref_s, f"consec it={it} P={p}")

        # 4. Aggressive multi-chunk test on small LamportCommBuffer (stage_bytes = 256 KiB)
        small_buf = create_lamport_comm_buffer(
            group, stage_bytes=256 * 1024, device=dev, use_multicast=True
        )
        if rank == 0:
            print(f"[W={world_size}] 4/6 small_buf multi-chunk ...", flush=True)
        for p, k, n in ((257, 128, 128), (128, 128, 512), (45, 64, 1024)):
            torch.manual_seed(6000 + rank * 23 + p)
            a = torch.randn((world_size * p, k), dtype=torch.bfloat16, device=dev) * (1.0 / (k**0.5))
            b = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
            ref_e, ref_s = _ref_gemm_rs_fp32(a, b, rank, world_size)
            out = gemm_reduce_scatter(a, b, small_buf)
            _assert_gemm_rs_close(out, ref_e, ref_s, f"small_buf P={p} K={k} N={n}")
        del small_buf
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        # 4b. Non-multicast P2P fallback path (`use_multicast=False`, mc_base == 0)
        p2p_buf = create_lamport_comm_buffer(
            group, stage_bytes=4 * 1024 * 1024, device=dev, use_multicast=False
        )
        if rank == 0:
            print(f"[W={world_size}] 4b/6 non-multicast P2P path ...", flush=True)
        for p, k, n in ((6, 128, 256), (48, 128, 512), (257, 128, 512)):
            torch.manual_seed(6500 + rank * 29 + p)
            a = torch.randn((world_size * p, k), dtype=torch.bfloat16, device=dev) * (1.0 / (k**0.5))
            b = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
            ref_e, ref_s = _ref_gemm_rs_fp32(a, b, rank, world_size)
            out = gemm_reduce_scatter(a, b, p2p_buf)
            _assert_gemm_rs_close(out, ref_e, ref_s, f"p2p_buf P={p} K={k} N={n}")
        del p2p_buf
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        # 5. Interleaving gemm_reduce_scatter <-> lamport_all_gather <-> lamport_reduce_scatter
        #    (both Direct and Large Lamport paths!) on the SAME LamportCommBuffer!
        t_large = 8192 // world_size  # 1024 for W=8 (> 64 MiB -> Large path)
        if rank == 0:
            print(f"[W={world_size}] 5/6 Lamport AG/RS interleaving ...", flush=True)
        for rep in range(6):
            torch.manual_seed(7000 + rep * 31 + rank)
            # Direct AG -> Direct RS -> Direct AG (ensures dirty stage 2 can be hit across reps)
            x_sm_ag = torch.randn((16, 7168), dtype=torch.bfloat16, device=dev)
            _assert_ag_exact(lamport_all_gather(x_sm_ag, buf), _ref_ag(x_sm_ag, world_size), f"int Direct AG1 r={rep}")
            x_sm_rs = torch.randn((world_size * 16, 7168), dtype=torch.bfloat16, device=dev) * 0.25
            _assert_rs_parity(lamport_reduce_scatter(x_sm_rs, buf), _ref_rs(x_sm_rs, world_size), f"int Direct RS1 r={rep}")
            x_sm_ag2 = torch.randn((32, 7168), dtype=torch.bfloat16, device=dev)
            _assert_ag_exact(lamport_all_gather(x_sm_ag2, buf), _ref_ag(x_sm_ag2, world_size), f"int Direct AG2 r={rep}")

            # Direct -> Large gemm_reduce_scatter -> 2x consecutive Direct gemm_rs (P=64, P=128)
            a_i = torch.randn((world_size * 512, 1536), dtype=torch.bfloat16, device=dev) * (1.0 / (1536**0.5))
            b_i = torch.randn((7168, 1536), dtype=torch.bfloat16, device=dev)
            ref_e, ref_s = _ref_gemm_rs_fp32(a_i, b_i, rank, world_size)
            _assert_gemm_rs_close(gemm_reduce_scatter(a_i, b_i, buf), ref_e, ref_s, f"int Direct->GemmRS r={rep}")

            a_64 = torch.randn((world_size * 64, 1536), dtype=torch.bfloat16, device=dev) * (1.0 / (1536**0.5))
            ref64_e, ref64_s = _ref_gemm_rs_fp32(a_64, b_i, rank, world_size)
            _assert_gemm_rs_close(gemm_reduce_scatter(a_64, b_i, buf), ref64_e, ref64_s, f"int Large->Direct64 r={rep}")

            a_128 = torch.randn((world_size * 128, 1536), dtype=torch.bfloat16, device=dev) * (1.0 / (1536**0.5))
            ref128_e, ref128_s = _ref_gemm_rs_fp32(a_128, b_i, rank, world_size)
            _assert_gemm_rs_close(gemm_reduce_scatter(a_128, b_i, buf), ref128_e, ref128_s, f"int Direct64->Direct128 r={rep}")

            # Direct128 -> Direct AG & Direct RS -> Large gemm_rs -> Direct AG & Direct RS
            _assert_ag_exact(lamport_all_gather(x_sm_ag, buf), _ref_ag(x_sm_ag, world_size), f"int Direct128->DirectAG r={rep}")
            _assert_gemm_rs_close(gemm_reduce_scatter(a_i, b_i, buf), ref_e, ref_s, f"int DirectAG->GemmRSLarge r={rep}")
            _assert_ag_exact(lamport_all_gather(x_sm_ag, buf), _ref_ag(x_sm_ag, world_size), f"int GemmRS->DirectAG r={rep}")
            _assert_rs_parity(lamport_reduce_scatter(x_sm_rs, buf), _ref_rs(x_sm_rs, world_size), f"int GemmRS->DirectRS r={rep}")

            # Large AG -> gemm_reduce_scatter -> Large RS -> gemm_reduce_scatter
            x_lg_ag = torch.randn((t_large, 7168), dtype=torch.bfloat16, device=dev)
            _assert_ag_exact(lamport_all_gather(x_lg_ag, buf), _ref_ag(x_lg_ag, world_size), f"int LargeAG r={rep}")
            _assert_gemm_rs_close(gemm_reduce_scatter(a_i, b_i, buf), ref_e, ref_s, f"int LargeAG->GemmRS r={rep}")

            x_lg_rs = torch.randn((world_size * t_large, 7168), dtype=torch.bfloat16, device=dev) * 0.25
            _assert_rs_parity(lamport_reduce_scatter(x_lg_rs, buf), _ref_rs(x_lg_rs, world_size), f"int GemmRS->LargeRS r={rep}")
            _assert_gemm_rs_close(gemm_reduce_scatter(a_i, b_i, buf), ref_e, ref_s, f"int LargeRS->GemmRS r={rep}")

        # 6. Full CUDA Graph capture & replay (Large GemmRS + Direct64/128 GemmRS + AG + RS)
        p_cg = 1024
        k_cg, n_cg = 1536, 7168
        a_cg = torch.randn((world_size * p_cg, k_cg), dtype=torch.bfloat16, device=dev) * (1.0 / (k_cg**0.5))
        a64_cg = torch.randn((world_size * 64, k_cg), dtype=torch.bfloat16, device=dev) * (1.0 / (k_cg**0.5))
        a128_cg = torch.randn((world_size * 128, k_cg), dtype=torch.bfloat16, device=dev) * (1.0 / (k_cg**0.5))
        b_cg = torch.randn((n_cg, k_cg), dtype=torch.bfloat16, device=dev)
        out_cg = torch.empty((p_cg, n_cg), dtype=torch.bfloat16, device=dev)
        out64_cg = torch.empty((64, n_cg), dtype=torch.bfloat16, device=dev)
        out128_cg = torch.empty((128, n_cg), dtype=torch.bfloat16, device=dev)
        x_ag_cg = torch.randn((32, n_cg), dtype=torch.bfloat16, device=dev)
        out_ag_cg = torch.empty((world_size * 32, n_cg), dtype=torch.bfloat16, device=dev)
        x_rs_cg = torch.randn((world_size * 32, n_cg), dtype=torch.bfloat16, device=dev) * 0.25
        out_rs_cg = torch.empty((32, n_cg), dtype=torch.bfloat16, device=dev)

        # Warmup outside capture
        gemm_reduce_scatter(a_cg, b_cg, buf, out=out_cg)
        gemm_reduce_scatter(a64_cg, b_cg, buf, out=out64_cg)
        gemm_reduce_scatter(a128_cg, b_cg, buf, out=out128_cg)
        lamport_all_gather(x_ag_cg, buf, out=out_ag_cg)
        lamport_reduce_scatter(x_rs_cg, buf, out=out_rs_cg)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mix):
            gemm_reduce_scatter(a_cg, b_cg, buf, out=out_cg)
            gemm_reduce_scatter(a64_cg, b_cg, buf, out=out64_cg)
            gemm_reduce_scatter(a128_cg, b_cg, buf, out=out128_cg)
            lamport_all_gather(x_ag_cg, buf, out=out_ag_cg)
            lamport_reduce_scatter(x_rs_cg, buf, out=out_rs_cg)

        if rank == 0:
            print(f"[W={world_size}] 6/6 mixed CUDA Graph 20x replay ...", flush=True)
        for it in range(20):
            torch.manual_seed(9000 + it * 29 + rank)
            a_cg.copy_(torch.randn_like(a_cg) * (1.0 / (k_cg**0.5)))
            a64_cg.copy_(torch.randn_like(a64_cg) * (1.0 / (k_cg**0.5)))
            a128_cg.copy_(torch.randn_like(a128_cg) * (1.0 / (k_cg**0.5)))
            b_cg.copy_(torch.randn_like(b_cg))
            x_ag_cg.copy_(torch.randn_like(x_ag_cg))
            x_rs_cg.copy_(torch.randn_like(x_rs_cg) * 0.25)
            g_mix.replay()
            if it in (0, 10, 19):
                ref_e, ref_s = _ref_gemm_rs_fp32(a_cg, b_cg, rank, world_size)
                _assert_gemm_rs_close(out_cg, ref_e, ref_s, f"CG_mix GemmRS it={it}")
                ref64_e, ref64_s = _ref_gemm_rs_fp32(a64_cg, b_cg, rank, world_size)
                _assert_gemm_rs_close(out64_cg, ref64_e, ref64_s, f"CG_mix Direct64 it={it}")
                ref128_e, ref128_s = _ref_gemm_rs_fp32(a128_cg, b_cg, rank, world_size)
                _assert_gemm_rs_close(out128_cg, ref128_e, ref128_s, f"CG_mix Direct128 it={it}")
                _assert_ag_exact(out_ag_cg, _ref_ag(x_ag_cg, world_size), f"CG_mix AG it={it}")
                _assert_rs_parity(out_rs_cg, _ref_rs(x_rs_cg, world_size), f"CG_mix RS it={it}")

        # 7. num_stages=2 MC-only LamportCommBuffer (`stage_bytes=32 MiB`, saves 1/3 symm memory)
        if buf.use_multicast:
            if rank == 0:
                print(f"[W={world_size}] 7/7 num_stages=2 MC-only buffer (eager + CUDA Graph) ...", flush=True)
            with pytest.raises(ValueError, match="use_multicast=True"):
                create_lamport_comm_buffer(
                    group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=False, num_stages=2
                )
            buf_2s = create_lamport_comm_buffer(
                group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            assert buf_2s.num_stages == 2 and buf_2s.total_bytes == 2 * 32 * 1024 * 1024
            with pytest.raises(ValueError, match="num_stages == 3"):
                lamport_all_gather(x_ag_cg, buf_2s)
            with pytest.raises(ValueError, match="num_stages == 3"):
                lamport_reduce_scatter(x_rs_cg, buf_2s)

            # Eager across P in {6, 48, 192, 288, 1024, 4096} (P=6 exercises M<=64 -> 1-SM MC single!)
            b_2s = torch.randn((7168, 1536), dtype=torch.bfloat16, device=dev)
            for p_2s in (6, 48, 192, 288, 1024, 4096):
                torch.manual_seed(15000 + rank * 19 + p_2s)
                a_2s = (
                    torch.randn((world_size * p_2s, 1536), dtype=torch.bfloat16, device=dev)
                    * (1.0 / (1536**0.5))
                )
                ref_e, ref_s = _ref_gemm_rs_fp32(a_2s, b_2s, rank, world_size)
                out_2s = gemm_reduce_scatter(a_2s, b_2s, buf_2s)
                _assert_gemm_rs_close(out_2s, ref_e, ref_s, f"2stage eager P={p_2s}")

            # CUDA Graph capture + 10 replays on num_stages=2 (P=6 small, P=192 direct, P=288, P=1024 SHARP)
            cg_ps = (6, 192, 288, 1024)
            cg_as = [
                torch.randn((world_size * p_c, 1536), dtype=torch.bfloat16, device=dev)
                * (1.0 / (1536**0.5))
                for p_c in cg_ps
            ]
            cg_outs = [torch.empty((p_c, 7168), dtype=torch.bfloat16, device=dev) for p_c in cg_ps]
            for a_c, o_c in zip(cg_as, cg_outs):
                gemm_reduce_scatter(a_c, b_2s, buf_2s, out=o_c)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

            g_2s = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_2s):
                for a_c, o_c in zip(cg_as, cg_outs):
                    gemm_reduce_scatter(a_c, b_2s, buf_2s, out=o_c)

            for it in range(10):
                torch.manual_seed(16000 + it * 11 + rank)
                for a_c in cg_as:
                    a_c.copy_(torch.randn_like(a_c) * (1.0 / (1536**0.5)))
                g_2s.replay()
                if it in (0, 5, 9):
                    for p_c, a_c, o_c in zip(cg_ps, cg_as, cg_outs):
                        ref_e, ref_s = _ref_gemm_rs_fp32(a_c, b_2s, rank, world_size)
                        _assert_gemm_rs_close(o_c, ref_e, ref_s, f"2stage CG P={p_c} it={it}")
            del buf_2s

            # Also verify 64 MiB num_stages=2 where P=288 runs direct_persist 2-slot + P=1024 SHARP
            buf_2s64 = create_lamport_comm_buffer(
                group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            for p_2s, cap_2s in ((6, None), (192, 112), (288, None), (1024, None), (288, 112)):
                torch.manual_seed(17000 + rank * 19 + p_2s + (cap_2s or 0))
                a_2s = (
                    torch.randn((world_size * p_2s, 1536), dtype=torch.bfloat16, device=dev)
                    * (1.0 / (1536**0.5))
                )
                ref_e, ref_s = _ref_gemm_rs_fp32(a_2s, b_2s, rank, world_size)
                out_2s = gemm_reduce_scatter(a_2s, b_2s, buf_2s64, max_ctas=cap_2s)
                _assert_gemm_rs_close(out_2s, ref_e, ref_s, f"2stage64 eager P={p_2s} cap={cap_2s}")
            del buf_2s64

            # 8. Async skewed P=4096 BF16 mc_chunked (ns=2 & ns=3) + high-priority aux_stream
            #    concurrent heavy GEMM + lamport_all_gather_2d_batch SM-contention + large max_ctas clamping.
            if rank == 0:
                print(
                    f"[W={world_size}] 8/9 async skewed P=4096 + high-prio aux_stream AG2D/GEMM stress ...",
                    flush=True,
                )
            p_st, k_st, n_st = 4096, 1536, 7168
            torch.manual_seed(18000 + rank * 41)
            a_st0 = torch.randn((world_size * p_st, k_st), dtype=torch.bfloat16, device=dev) * (1.0 / (k_st**0.5))
            a_st1 = torch.randn((world_size * p_st, k_st), dtype=torch.bfloat16, device=dev) * (1.0 / (k_st**0.5))
            b_st = torch.randn((n_st, k_st), dtype=torch.bfloat16, device=dev)
            out_st0 = torch.empty((p_st, n_st), dtype=torch.bfloat16, device=dev)
            out_st1 = torch.empty((p_st, n_st), dtype=torch.bfloat16, device=dev)
            ref_st0_e, ref_st0_s = _ref_gemm_rs_fp32(a_st0, b_st, rank, world_size)
            ref_st1_e, ref_st1_s = _ref_gemm_rs_fp32(a_st1, b_st, rank, world_size)
            skew_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
            skew_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
            big_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
            big_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
            big_c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
            aux_stream = torch.cuda.Stream(device=dev, priority=-1)
            main_stream = torch.cuda.current_stream(dev)
            ev_s, ev_e = torch.cuda.Event(), torch.cuda.Event()

            buf_2s_st = create_lamport_comm_buffer(
                group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            for tag, sbuf in (("ns3", buf), ("ns2", buf_2s_st)):
                torch.cuda.synchronize(dev)
                dist.barrier(group=group)
                for step in range(24):
                    for _ in range((rank + step) % world_size):
                        torch.mm(skew_a, skew_b)
                    ev_s.record(main_stream)
                    aux_stream.wait_event(ev_s)
                    with torch.cuda.stream(aux_stream):
                        torch.mm(big_a, big_b, out=big_c)
                        ev_e.record(aux_stream)
                    if (step & 1) == 0:
                        gemm_reduce_scatter(a_st0, b_st, sbuf, out=out_st0)
                    else:
                        gemm_reduce_scatter(a_st1, b_st, sbuf, out=out_st1)
                    main_stream.wait_event(ev_e)
                torch.cuda.synchronize(dev)
                _assert_gemm_rs_close(out_st0, ref_st0_e, ref_st0_s, f"bf16 skewed P=4096 {tag} even")
                _assert_gemm_rs_close(out_st1, ref_st1_e, ref_st1_s, f"bf16 skewed P=4096 {tag} odd")

            # High-priority aux_stream concurrent heavy GEMM + lamport_all_gather_2d_batch ABBA stress
            # across Direct (P=288) & Chunked (P=4096) with default & >UINT32_MAX max_ctas clamping!
            import torch.distributed._symmetric_memory as symm_mem

            aux_buf = create_lamport_comm_buffer(
                group, stage_bytes=16 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            seg_rows, seg_cols = 512, 4096
            symm_2d = symm_mem.empty((world_size * seg_rows, seg_cols), dtype=torch.uint8, device=dev)
            hdl_2d = symm_mem.rendezvous(symm_2d, group=group)
            mc_2d = int(hdl_2d.multicast_ptr)
            src_2d = torch.randint(0, 255, (seg_rows, seg_cols), dtype=torch.uint8, device=dev)
            ref_2d = torch.empty((world_size * seg_rows, seg_cols), dtype=torch.uint8, device=dev)
            _ALL_GATHER_FN(ref_2d, src_2d)

            a_d288 = torch.randn((world_size * 288, k_st), dtype=torch.bfloat16, device=dev) * (1.0 / (k_st**0.5))
            out_d288 = torch.empty((288, n_st), dtype=torch.bfloat16, device=dev)
            ref_d288_e, ref_d288_s = _ref_gemm_rs_fp32(a_d288, b_st, rank, world_size)
            huge_cap = (1 << 32) + 1

            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            for step in range(16):
                cap_s = None if (step & 1) == 0 else huge_cap
                use_direct = (step & 2) == 0
                ev_s.record(main_stream)
                aux_stream.wait_event(ev_s)
                if ((rank + step) & 1) == 0:
                    with torch.cuda.stream(aux_stream):
                        torch.mm(big_a, big_b, out=big_c)
                        lamport_all_gather_2d_batch(
                            [src_2d], [symm_2d], [mc_2d], aux_buf, max_ctas=24, barrier_slot=1
                        )
                        ev_e.record(aux_stream)
                    if use_direct:
                        gemm_reduce_scatter(a_d288, b_st, buf, out=out_d288, max_ctas=cap_s)
                    else:
                        gemm_reduce_scatter(a_st0, b_st, buf_2s_st, out=out_st0, max_ctas=cap_s)
                else:
                    if use_direct:
                        gemm_reduce_scatter(a_d288, b_st, buf, out=out_d288, max_ctas=cap_s)
                    else:
                        gemm_reduce_scatter(a_st0, b_st, buf_2s_st, out=out_st0, max_ctas=cap_s)
                    with torch.cuda.stream(aux_stream):
                        torch.mm(big_a, big_b, out=big_c)
                        lamport_all_gather_2d_batch(
                            [src_2d], [symm_2d], [mc_2d], aux_buf, max_ctas=24, barrier_slot=1
                        )
                        ev_e.record(aux_stream)
                main_stream.wait_event(ev_e)
            torch.cuda.synchronize(dev)
            _assert_gemm_rs_close(out_d288, ref_d288_e, ref_d288_s, "bf16 hi-prio aux Direct288")
            _assert_gemm_rs_close(out_st0, ref_st0_e, ref_st0_s, "bf16 hi-prio aux Chunked4096")
            assert torch.equal(symm_2d, ref_2d), "bf16 hi-prio aux AG2D mismatch"
            del symm_2d, hdl_2d, aux_buf, buf_2s_st

        # 9. Deterministic P2P local-CTA barrier regression (`tiles_per_chunk < cta_cap`, odd stage_packs,
        #    poison-filled out & rank skew) + oversized max_ctas clamping + cross-stream _get_local_state init.
        if rank == 0:
            print(
                f"[W={world_size}] 9/9 deterministic P2P local-CTA barrier, odd stage_packs & cross-stream init ...",
                flush=True,
            )
        p_p2p, k_p2p, n_p2p = 512, 16384, 256
        hi_stream = torch.cuda.Stream(device=dev, priority=-1)
        cur_stream = torch.cuda.current_stream(dev)
        ev_p0, ev_p1 = torch.cuda.Event(), torch.cuda.Event()
        skew_big_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        skew_big_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        skew_big_c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)

        # 9a. Odd stage_packs P2P on full WORLD (also tests >UINT32_MAX max_ctas clamping on P2P)
        p2p_odd_buf = create_lamport_comm_buffer(
            group, stage_bytes=2 * 1024 * 1024 + 16, device=dev, use_multicast=False
        )
        torch.manual_seed(22000 + rank * 19)
        a_p2p = (
            torch.randn((world_size * p_p2p, k_p2p), dtype=torch.bfloat16, device=dev)
            * (1.0 / (k_p2p**0.5))
        ).contiguous()
        b_p2p = torch.randn((n_p2p, k_p2p), dtype=torch.bfloat16, device=dev)
        ref_p2p_fp32 = torch.empty((p_p2p, n_p2p), dtype=torch.float32, device=dev)
        _REDUCE_SCATTER_FN(ref_p2p_fp32, torch.mm(a_p2p.float(), b_p2p.float().t()))
        ref_p2p_e, ref_p2p_s = _ref_gemm_rs_fp32(a_p2p, b_p2p, rank, world_size)
        out_p2p = torch.empty((p_p2p, n_p2p), dtype=torch.bfloat16, device=dev)
        for rep in range(6):
            out_p2p.fill_(77.0)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            if rank == 0:
                ev_p0.record(cur_stream)
                hi_stream.wait_event(ev_p0)
                with torch.cuda.stream(hi_stream):
                    for _ in range(4):
                        torch.mm(skew_big_a, skew_big_b, out=skew_big_c)
                    ev_p1.record(hi_stream)
            cap_p2p = ((1 << 32) + 1) if rep == 5 else 24
            gemm_reduce_scatter(a_p2p, b_p2p, p2p_odd_buf, out=out_p2p, max_ctas=cap_p2p)
            if rank == 0:
                cur_stream.wait_event(ev_p1)
            torch.cuda.synchronize(dev)
            diff = (out_p2p.float() - ref_p2p_fp32).abs()
            max_abs = diff.max().item()
            rel_l2 = (diff.pow(2).sum().sqrt() / ref_p2p_fp32.pow(2).sum().sqrt().clamp_min(1e-6)).item()
            assert max_abs < 0.25 and rel_l2 < 0.01, (
                f"bf16 P2P W={world_size} rep={rep}: max_abs={max_abs:.4f}, rel_l2={rel_l2:.6f}"
            )
            _assert_gemm_rs_close(out_p2p, ref_p2p_e, ref_p2p_s, f"bf16 P2P W={world_size} rep={rep}")
        del p2p_odd_buf
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        # 9b. Cross-stream _get_local_state first-init safety: initialize local_state on main_stream
        #     and immediately launch gemm_reduce_scatter on hi_stream with NO cross-stream event!
        from laoyao_ops.api._gemm_rs import _get_local_state

        fresh_buf = create_lamport_comm_buffer(
            group, stage_bytes=2 * 1024 * 1024, device=dev, use_multicast=buf.use_multicast
        )
        a_fr = torch.randn((world_size * 16, 128), dtype=torch.bfloat16, device=dev) * (1.0 / (128**0.5))
        b_fr = torch.randn((128, 128), dtype=torch.bfloat16, device=dev)
        ref_fr_e, ref_fr_s = _ref_gemm_rs_fp32(a_fr, b_fr, rank, world_size)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        _ = _get_local_state(fresh_buf)
        with torch.cuda.stream(hi_stream):
            out_fr = gemm_reduce_scatter(a_fr, b_fr, fresh_buf)
            ev_p1.record(hi_stream)
        cur_stream.wait_event(ev_p1)
        out_fr2 = gemm_reduce_scatter(a_fr, b_fr, fresh_buf)
        torch.cuda.synchronize(dev)
        _assert_gemm_rs_close(out_fr, ref_fr_e, ref_fr_s, "bf16 fresh_buf hi_stream")
        _assert_gemm_rs_close(out_fr2, ref_fr_e, ref_fr_s, "bf16 fresh_buf main_stream")
        del fresh_buf
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        # 9c. W=2 deterministic P2P repro (run last so subgroup symm_mem allocations never skew
        #     subsequent WORLD symm_mem rendezvous): tiles_per_chunk=4 < max_ctas=16 so CTAs 4..7
        #     are idle during GEMM yet execute the p.out reduction loop!
        sub_g = dist.new_group([0, 1]) if world_size > 2 else group
        if rank in (0, 1):
            p2p_w2_buf = create_lamport_comm_buffer(
                sub_g, stage_bytes=2 * 1024 * 1024 + 16, device=dev, use_multicast=False
            )
            torch.manual_seed(23000 + rank * 23)
            a_w2 = (
                torch.randn((2 * p_p2p, k_p2p), dtype=torch.bfloat16, device=dev)
                * (1.0 / (k_p2p**0.5))
            ).contiguous()
            b_w2 = torch.randn((n_p2p, k_p2p), dtype=torch.bfloat16, device=dev)
            ref_w2_fp32 = torch.empty((p_p2p, n_p2p), dtype=torch.float32, device=dev)
            _REDUCE_SCATTER_FN(ref_w2_fp32, torch.mm(a_w2.float(), b_w2.float().t()), group=sub_g)
            out_w2 = torch.empty((p_p2p, n_p2p), dtype=torch.bfloat16, device=dev)
            for rep in range(8):
                out_w2.fill_(77.0)
                torch.cuda.synchronize(dev)
                dist.barrier(group=sub_g)
                if rank == 0:
                    ev_p0.record(cur_stream)
                    hi_stream.wait_event(ev_p0)
                    with torch.cuda.stream(hi_stream):
                        for _ in range(6):
                            torch.mm(skew_big_a, skew_big_b, out=skew_big_c)
                        ev_p1.record(hi_stream)
                gemm_reduce_scatter(a_w2, b_w2, p2p_w2_buf, out=out_w2, max_ctas=16)
                if rank == 0:
                    cur_stream.wait_event(ev_p1)
                torch.cuda.synchronize(dev)
                diff = (out_w2.float() - ref_w2_fp32).abs()
                max_abs = diff.max().item()
                rel_l2 = (diff.pow(2).sum().sqrt() / ref_w2_fp32.pow(2).sum().sqrt().clamp_min(1e-6)).item()
                assert max_abs < 0.25 and rel_l2 < 0.01, (
                    f"bf16 P2P W=2 rep={rep}: max_abs={max_abs:.4f}, rel_l2={rel_l2:.6f}"
                )
            del p2p_w2_buf
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        assert "cutlass" not in sys.modules
        dist.barrier(group=group)
        if rank == 0:
            print(
                f"[PASS] gemm_reduce_scatter distributed suite (world_size={world_size}, "
                f"exact int, P=1..4096 sweep, 60x consec, small_buf multi-chunk, "
                f"Direct+Large AG/RS interop, 20x mixed CUDA Graph, async skewed + aux stress)!"
            )
    finally:
        dist.destroy_process_group()


def _bench_eager(fn, warmup: int, iters: int, dev: torch.device, group: dist.ProcessGroup) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(dev)
        samples.append(start.elapsed_time(end) * 1000.0)
    t_med = sorted(samples)[len(samples) // 2]
    t_tensor = torch.tensor([t_med], dtype=torch.float32, device=dev)
    dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX, group=group)
    return float(t_tensor.item())


def _bench_cuda_graph(
    fn, warmup: int, iters: int, unroll: int, dev: torch.device, group: dist.ProcessGroup
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(unroll):
            fn()
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    for _ in range(3):
        g.replay()
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize(dev)
        samples.append(start.elapsed_time(end) * 1000.0 / unroll)
    t_med = sorted(samples)[len(samples) // 2]
    t_tensor = torch.tensor([t_med], dtype=torch.float32, device=dev)
    dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX, group=group)
    return float(t_tensor.item())


def _run_benchmarks() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD
        k, n = 1536, 7168
        buf = create_lamport_comm_buffer(
            group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=True
        )

        if rank == 0:
            print(
                f"\n=== Fused gemm_reduce_scatter vs Baselines "
                f"(world_size={world_size}, K={k}, N={n} BF16, 8-rank MAX median) ==="
            )
            print(
                f"{'P':>5} | {'M_tot':>6} | {'mm only':>9} | {'mm+LampRS':>10} | {'mm+NCCLRS':>10} | "
                f"{'GemmRS(CG)':>10} | {'GemmRS(Eg)':>10} | {'vs Lamp':>8} | {'vs NCCL':>8} | {'69L Save':>9}"
            )
            print("-" * 116)

        for p in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
            m_tot = world_size * p
            a = torch.randn((m_tot, k), dtype=torch.bfloat16, device=dev) * (1.0 / (k**0.5))
            b = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
            b_t = b.t()
            mm_out = torch.empty((m_tot, n), dtype=torch.bfloat16, device=dev)
            rs_out = torch.empty((p, n), dtype=torch.bfloat16, device=dev)

            # Warmup NCCL outside capture
            _REDUCE_SCATTER_FN(rs_out, mm_out, group=group)
            torch.cuda.synchronize(dev)

            unroll = 6 if p <= 512 else (4 if p <= 4096 else 2)
            iters = 20 if p <= 512 else (12 if p <= 4096 else 10)

            def _mm_only():
                torch.mm(a, b_t, out=mm_out)

            def _mm_lamp():
                torch.mm(a, b_t, out=mm_out)
                lamport_reduce_scatter(mm_out, buf, out=rs_out)

            def _mm_nccl():
                torch.mm(a, b_t, out=mm_out)
                _REDUCE_SCATTER_FN(rs_out, mm_out, group=group)

            def _fused():
                gemm_reduce_scatter(a, b, buf, out=rs_out)

            t_mm = _bench_cuda_graph(_mm_only, 4, iters, unroll, dev, group)
            t_lamp = _bench_cuda_graph(_mm_lamp, 4, iters, unroll, dev, group)
            t_nccl = _bench_cuda_graph(_mm_nccl, 4, iters, unroll, dev, group)
            t_cg = _bench_cuda_graph(_fused, 4, iters, unroll, dev, group)
            t_eg = _bench_eager(_fused, 6, iters, dev, group)

            if rank == 0:
                save_69l_ms = (t_lamp - t_cg) * 69.0 / 1000.0
                print(
                    f"{p:>5} | {m_tot:>6} | {t_mm:>6.1f} us | {t_lamp:>7.1f} us | {t_nccl:>7.1f} us | "
                    f"{t_cg:>7.1f} us | {t_eg:>7.1f} us | {t_lamp/t_cg:>7.2f}x | {t_nccl/t_cg:>7.2f}x | "
                    f"{save_69l_ms:>+6.2f} ms"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if args.distributed:
        _run_distributed_tests()
    elif args.bench:
        _run_benchmarks()
    else:
        pytest.main([__file__, "-v"])
