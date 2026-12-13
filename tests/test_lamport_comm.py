"""Tests & benchmarks for MNNVL 3-stage Lamport AllGather / ReduceScatter.

Run single-GPU contract tests via pytest:
    pytest -v tests/test_lamport_comm.py

Run multi-GPU distributed correctness tests (world_size in {2, 4, 6, 8}):
    torchrun --nproc_per_node=8 tests/test_lamport_comm.py --distributed

Run 8-GPU head-to-head benchmark vs NCCL (H=7168 BF16):
    torchrun --nproc_per_node=8 tests/test_lamport_comm.py --bench
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest.mock as mock

import pytest
import torch
import torch.distributed as dist

import laoyao_ops
from laoyao_ops import (
    LamportCommBuffer,
    create_lamport_comm_buffer,
    lamport_all_gather,
    lamport_reduce_scatter,
)


def _dummy_buf(dev: torch.device, world_size: int = 8, stage_bytes: int = 64 * 1024) -> LamportCommBuffer:
    raw = torch.zeros((3 * stage_bytes + 96 * 24 * 128 + 256,), dtype=torch.uint8, device=dev)
    base = (raw.data_ptr() + 255) & ~255
    return LamportCommBuffer(
        rank=0,
        world_size=world_size,
        stage_bytes=stage_bytes,
        device=dev,
        peer_ptrs_cpu=torch.tensor([base] * world_size, dtype=torch.int64, device="cpu"),
        mc_base=0,
        epochs=torch.zeros((7,), dtype=torch.int32, device=dev),
        _raw_symm=raw,
        _symm_hdl=None,
    )


def test_lamport_comm_exports_and_zero_cutlass() -> None:
    for name in (
        "LamportCommBuffer",
        "create_lamport_comm_buffer",
        "lamport_all_gather",
        "lamport_reduce_scatter",
    ):
        assert hasattr(laoyao_ops, name)
    assert "cutlass" not in sys.modules


def test_lamport_comm_fail_fast_contracts() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda", torch.cuda.current_device())
    buf = _dummy_buf(dev, world_size=8)

    with pytest.raises(ValueError, match="group"):
        create_lamport_comm_buffer(None)  # type: ignore[arg-type]

    fake_group = object()
    with mock.patch.object(dist, "get_world_size", return_value=3), mock.patch.object(
        dist, "get_rank", return_value=0
    ):
        with pytest.raises(ValueError, match="world_size"):
            create_lamport_comm_buffer(fake_group)  # type: ignore[arg-type]

    with mock.patch.object(dist, "get_world_size", return_value=8), mock.patch.object(
        dist, "get_rank", return_value=0
    ):
        with pytest.raises(ValueError, match="use_multicast"):
            create_lamport_comm_buffer(fake_group, use_multicast=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="stage_bytes"):
            create_lamport_comm_buffer(fake_group, stage_bytes=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="stage_bytes"):
            create_lamport_comm_buffer(fake_group, stage_bytes=120)  # < 8 * 16
        with pytest.raises(ValueError, match="stage_bytes"):
            create_lamport_comm_buffer(fake_group, stage_bytes=136)  # not div by 16
        with pytest.raises(ValueError, match="CUDA device"):
            create_lamport_comm_buffer(fake_group, device=torch.device("cpu"))  # type: ignore[arg-type]

    # Non-CUDA / unsupported dtype / non-contiguous / unaligned nbytes / unaligned ptr
    with pytest.raises(ValueError, match="CUDA"):
        lamport_all_gather(torch.zeros((8, 16), dtype=torch.bfloat16), buf)
    with pytest.raises(ValueError, match="dtype"):
        lamport_all_gather(torch.zeros((8, 16), dtype=torch.int32, device=dev), buf)
    with pytest.raises(ValueError, match="contiguous"):
        lamport_all_gather(torch.zeros((16, 16), dtype=torch.bfloat16, device=dev).t(), buf)
    with pytest.raises(ValueError, match="divisible by 16"):
        lamport_all_gather(torch.zeros((1, 7), dtype=torch.bfloat16, device=dev), buf)
    with pytest.raises(ValueError, match="16-byte aligned"):
        lamport_all_gather(torch.zeros((16,), dtype=torch.bfloat16, device=dev)[1:9], buf)

    # RS dim-0 divisibility and shard 16B alignment
    with pytest.raises(ValueError, match="divisible by world_size"):
        lamport_reduce_scatter(torch.zeros((7, 16), dtype=torch.bfloat16, device=dev), buf)
    with pytest.raises(ValueError, match="shard nbytes"):
        lamport_reduce_scatter(torch.zeros((8, 7), dtype=torch.bfloat16, device=dev), buf)

    # Bad out shape / dtype / overlap
    x_ag = torch.zeros((4, 16), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="out must be"):
        lamport_all_gather(x_ag, buf, out=torch.empty((16, 16), dtype=torch.bfloat16, device=dev))
    with pytest.raises(ValueError, match="out must be"):
        lamport_all_gather(x_ag, buf, out=torch.empty((32, 16), dtype=torch.float16, device=dev))
    big = torch.zeros((32, 16), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="overlap"):
        lamport_all_gather(big[:4], buf, out=big)
    with pytest.raises(ValueError, match="overlap"):
        lamport_reduce_scatter(big, buf, out=big[:4])

    # Empty M=0 early return (still checks AOT presence)
    empty_ag = lamport_all_gather(torch.empty((0, 64), dtype=torch.bfloat16, device=dev), buf)
    assert empty_ag.shape == (0, 64) and empty_ag.dtype == torch.bfloat16
    empty_rs = lamport_reduce_scatter(torch.empty((0, 64), dtype=torch.bfloat16, device=dev), buf)
    assert empty_rs.shape == (0, 64) and empty_rs.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Distributed Multi-GPU Tests & Benchmarks (torchrun --nproc_per_node=2/4/6/8)
# ---------------------------------------------------------------------------


def _assert_ag_exact(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert actual.shape == ref.shape and actual.dtype == ref.dtype, f"{label}: meta mismatch"
    if actual.numel() == 0:
        return
    # Bit-exact, allowing Direct Lamport's -0.0 (0x80000000U) -> +0.0 sanitization (never +0.0 -> -0.0)
    a_u32 = actual.view(torch.uint8).view(torch.int32)
    r_u32 = ref.view(torch.uint8).view(torch.int32)
    bad = (a_u32 != r_u32) & ~((r_u32 == -0x80000000) & (a_u32 == 0))
    mismatch = bad.sum().item()
    assert mismatch == 0, f"{label}: {mismatch} uint32 words differ"


def _assert_rs_parity(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert actual.shape == ref.shape and actual.dtype == ref.dtype, f"{label}: meta mismatch"
    if actual.numel() == 0:
        return
    if actual.dtype == torch.float32:
        max_diff = (actual - ref).abs().max().item()
        max_ref = ref.abs().max().item()
        assert max_diff <= 1e-5 * max(1.0, max_ref), f"{label}: fp32 max_diff={max_diff}"
    else:
        # Check <= 1 ULP in target 16-bit format (treating -0.0 and +0.0 as equal)
        diff_mask = actual != ref
        if diff_mask.any():
            a_i = actual.view(torch.int16).to(torch.int32)
            r_i = ref.view(torch.int16).to(torch.int32)
            # Map signed magnitude to ordered int for ULP distance
            a_ord = torch.where(a_i < 0, -0x8000 - a_i, a_i)
            r_ord = torch.where(r_i < 0, -0x8000 - r_i, r_i)
            max_ulp = (a_ord - r_ord).abs()[diff_mask].max().item()
            assert max_ulp <= 1, f"{label}: max_ulp={max_ulp} (> 1 ULP)"


_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
_REDUCE_SCATTER_FN = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)


def _ref_all_gather(x: torch.Tensor, world_size: int) -> torch.Tensor:
    out = torch.empty((world_size * x.shape[0], *x.shape[1:]), dtype=x.dtype, device=x.device)
    _ALL_GATHER_FN(out, x)
    return out


def _ref_reduce_scatter_fp32(x: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    # Gather all full inputs in FP32 and sum rank's shard in FP32 -> target dtype
    full = torch.empty((world_size, *x.shape), dtype=torch.float32, device=x.device)
    _ALL_GATHER_FN(full, x.float())
    m = x.shape[0] // world_size
    shard_sum = full[:, rank * m : (rank + 1) * m].sum(dim=0)
    return shard_sum.to(x.dtype)


def _run_distributed_tests() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD

        # 1. Test both use_multicast=True and use_multicast=False
        for use_mc in (True, False):
            buf = create_lamport_comm_buffer(
                group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=use_mc
            )
            assert buf.rank == rank and buf.world_size == world_size
            assert buf.total_bytes == 3 * 64 * 1024 * 1024

            # Dtypes: bf16, fp16, fp32 + shapes (1D, 2D, 3D)
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                for shape in ((8, 7168), (32, 7168), (2, 4, 128), (256,)):
                    torch.manual_seed(1000 + rank * 37 + shape[0])
                    x = torch.randn(shape, dtype=dtype, device=dev) * 0.5
                    ref_ag = _ref_all_gather(x, world_size)
                    out_ag = lamport_all_gather(x, buf)
                    _assert_ag_exact(out_ag, ref_ag, f"AG mc={use_mc} {dtype} {shape}")

                    # Pre-allocated out=
                    out_pre = torch.empty_like(ref_ag)
                    ret_ag = lamport_all_gather(x, buf, out=out_pre)
                    assert ret_ag.data_ptr() == out_pre.data_ptr()
                    _assert_ag_exact(out_pre, ref_ag, f"AG_out mc={use_mc} {dtype} {shape}")

                    # RS
                    rs_shape = (world_size * shape[0], *shape[1:])
                    x_rs = torch.randn(rs_shape, dtype=dtype, device=dev) * 0.5
                    ref_rs = _ref_reduce_scatter_fp32(x_rs, rank, world_size)
                    out_rs = lamport_reduce_scatter(x_rs, buf)
                    _assert_rs_parity(out_rs, ref_rs, f"RS mc={use_mc} {dtype} {rs_shape}")

                    out_rs_pre = torch.empty_like(ref_rs)
                    ret_rs = lamport_reduce_scatter(x_rs, buf, out=out_rs_pre)
                    assert ret_rs.data_ptr() == out_rs_pre.data_ptr()
                    _assert_rs_parity(out_rs_pre, ref_rs, f"RS_out mc={use_mc} {dtype} {rs_shape}")

            # Non-negative int32 metadata reuse via .view(torch.float32)
            meta = torch.randint(0, 1_000_000, (16, 64), dtype=torch.int32, device=dev) + rank
            ref_meta = _ref_all_gather(meta.view(torch.float32), world_size).view(torch.int32)
            out_meta = lamport_all_gather(meta.view(torch.float32), buf).view(torch.int32)
            assert torch.equal(out_meta, ref_meta), "non-negative int32 view(fp32) must be bit-exact"

            # Sentinel torture test: -0.0, 0x80000000U, (-0.0, +0.0), (-0.0, -0.0), negative subnormals
            patterns = torch.tensor(
                [
                    -0x80000000,  # 0x80000000: sentinel (-0.0f / (+0.0, -0.0))
                    0x00008000,   # (-0.0, +0.0) in 16-bit
                    -0x7FFF8000,  # 0x80008000: (-0.0, -0.0) in 16-bit
                    -0x7FFFFFFF,  # 0x80000001: negative subnormal in fp32
                    0x00008001,   # negative subnormal in 16-bit
                    0x3F800000,   # +1.0f
                    -0x40800000,  # -1.0f
                    0x00000000,   # +0.0
                ],
                dtype=torch.int32,
                device=dev,
            )
            raw_u32 = patterns.repeat(128)
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                x_sent = raw_u32.view(dtype).view(16, -1).contiguous()
                ref_ag = _ref_all_gather(x_sent, world_size)
                out_ag = lamport_all_gather(x_sent, buf)
                _assert_ag_exact(out_ag, ref_ag, f"AG_sentinel mc={use_mc} {dtype}")

                x_sent_rs = x_sent.repeat(world_size, 1).contiguous()
                ref_rs = _ref_reduce_scatter_fp32(x_sent_rs, rank, world_size)
                out_rs = lamport_reduce_scatter(x_sent_rs, buf)
                _assert_rs_parity(out_rs, ref_rs, f"RS_sentinel mc={use_mc} {dtype}")

            # 2. 150 consecutive interleaved AG + RS rounds with varying sizes (3-stage wraparound)
            t_cycle = [8, 128, 16, 256, 4, 64, 1, 32]
            for it in range(150):
                t_ep = t_cycle[it % len(t_cycle)]
                torch.manual_seed(5000 + it * 13 + rank)
                if it % 2 == 0:
                    x = torch.randn((t_ep, 7168), dtype=torch.bfloat16, device=dev)
                    out = lamport_all_gather(x, buf)
                    if it in (0, 1, 2, 3, 50, 148):
                        _assert_ag_exact(out, _ref_all_gather(x, world_size), f"wrap AG it={it}")
                else:
                    x = torch.randn((world_size * t_ep, 7168), dtype=torch.bfloat16, device=dev) * 0.25
                    out = lamport_reduce_scatter(x, buf)
                    if it in (1, 3, 51, 149):
                        _assert_rs_parity(
                            out, _ref_reduce_scatter_fp32(x, rank, world_size), f"wrap RS it={it}"
                        )

            # 3. Large Prefill paths (512..1536) + Direct <-> Large & AG <-> RS transitions
            if use_mc:
                large_t_list = (
                    [512, 768, 1024, 1152, 1536]
                    if world_size == 8
                    else [5120 // world_size, 9216 // world_size]
                )
                for t_big in large_t_list:
                    x_big_ag = torch.randn((t_big, 7168), dtype=torch.bfloat16, device=dev)
                    _assert_ag_exact(
                        lamport_all_gather(x_big_ag, buf),
                        _ref_all_gather(x_big_ag, world_size),
                        f"AG large t_ep={t_big}",
                    )
                    x_big_rs = torch.randn((world_size * t_big, 7168), dtype=torch.bfloat16, device=dev) * 0.25
                    _assert_rs_parity(
                        lamport_reduce_scatter(x_big_rs, buf),
                        _ref_reduce_scatter_fp32(x_big_rs, rank, world_size),
                        f"RS large t_ep={t_big}",
                    )
                    # Interleave Direct (both tiny 1-CTA metadata AG and role-specialized RS)
                    # immediately after Large to exercise stage-0 gate & stage-2 recovery.
                    x_meta_sm = torch.randint(0, 10000, (4,), dtype=torch.int32, device=dev).view(torch.float32)
                    _assert_ag_exact(
                        lamport_all_gather(x_meta_sm, buf),
                        _ref_all_gather(x_meta_sm, world_size),
                        f"AG meta(4) after large t_ep={t_big}",
                    )
                    x_big_rs2 = torch.randn((world_size * t_big, 7168), dtype=torch.bfloat16, device=dev) * 0.25
                    _assert_rs_parity(
                        lamport_reduce_scatter(x_big_rs2, buf),
                        _ref_reduce_scatter_fp32(x_big_rs2, rank, world_size),
                        f"RS large-2 t_ep={t_big}",
                    )
                    x_sm_rs = torch.randn((world_size * 16, 7168), dtype=torch.bfloat16, device=dev) * 0.25
                    _assert_rs_parity(
                        lamport_reduce_scatter(x_sm_rs, buf),
                        _ref_reduce_scatter_fp32(x_sm_rs, rank, world_size),
                        f"RS small directly after large t_ep={t_big}",
                    )
                    x_sm_ag = torch.randn((16, 7168), dtype=torch.bfloat16, device=dev)
                    _assert_ag_exact(
                        lamport_all_gather(x_sm_ag, buf),
                        _ref_all_gather(x_sm_ag, world_size),
                        f"AG small after RS t_ep={t_big}",
                    )

                # Rapid alternating Large AG <-> Large RS with varying sizes (verifies CTA-major isolation)
                alt_sizes = (
                    [1152, 768, 1024, 512, 1152, 16, 1024, 32, 768, 1152]
                    if world_size == 8
                    else [9216 // world_size, 32, 5120 // world_size, 16]
                )
                for idx_a, t_a in enumerate(alt_sizes):
                    torch.manual_seed(7700 + idx_a * 29 + rank)
                    if idx_a % 2 == 0:
                        xa = torch.randn((t_a, 7168), dtype=torch.bfloat16, device=dev)
                        _assert_ag_exact(
                            lamport_all_gather(xa, buf), _ref_all_gather(xa, world_size), f"alt AG {idx_a} t={t_a}"
                        )
                    else:
                        xr = torch.randn((world_size * t_a, 7168), dtype=torch.bfloat16, device=dev) * 0.25
                        _assert_rs_parity(
                            lamport_reduce_scatter(xr, buf),
                            _ref_reduce_scatter_fp32(xr, rank, world_size),
                            f"alt RS {idx_a} t={t_a}",
                        )

            del buf
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

        # 4. Aggressive multi-chunk test with tiny stage_bytes=4096 (forces >15 chunks)
        small_buf = create_lamport_comm_buffer(group, stage_bytes=4096, device=dev, use_multicast=True)
        for shape in ((64, 64), (200, 4)):  # (200, 4) has row_bytes=8 (not div by 16!)
            x_ag = torch.randn(shape, dtype=torch.bfloat16, device=dev)
            _assert_ag_exact(
                lamport_all_gather(x_ag, small_buf),
                _ref_all_gather(x_ag, world_size),
                f"tiny-stage multi-chunk AG {shape}",
            )
            x_rs = torch.randn((world_size * shape[0], *shape[1:]), dtype=torch.bfloat16, device=dev) * 0.25
            _assert_rs_parity(
                lamport_reduce_scatter(x_rs, small_buf),
                _ref_reduce_scatter_fp32(x_rs, rank, world_size),
                f"tiny-stage multi-chunk RS {shape}",
            )

        # 5. Full CUDA Graph capture + 100 replays (interleaved AG + RS + chunked + 2 graphs sharing buf)
        cg_buf = create_lamport_comm_buffer(group, stage_bytes=64 * 1024 * 1024, device=dev)
        x_ag_in = torch.randn((32, 7168), dtype=torch.bfloat16, device=dev)
        x_rs_in = torch.randn((world_size * 32, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        out_ag_1 = torch.empty((world_size * 32, 7168), dtype=torch.bfloat16, device=dev)
        out_rs_1 = torch.empty((32, 7168), dtype=torch.bfloat16, device=dev)
        out_ag_2 = torch.empty_like(out_ag_1)
        out_rs_2 = torch.empty_like(out_rs_1)

        # Warmup outside capture
        lamport_all_gather(x_ag_in, cg_buf, out=out_ag_1)
        lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_1)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            lamport_all_gather(x_ag_in, cg_buf, out=out_ag_1)
            lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_1)

        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            lamport_all_gather(x_ag_in, cg_buf, out=out_ag_2)
            lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_2)

        for it in range(100):
            torch.manual_seed(9000 + it * 17 + rank)
            x_ag_in.copy_(torch.randn_like(x_ag_in))
            x_rs_in.copy_(torch.randn_like(x_rs_in) * 0.25)
            if it % 2 == 0:
                g1.replay()
                if it in (0, 50, 98):
                    _assert_ag_exact(out_ag_1, _ref_all_gather(x_ag_in, world_size), f"CG1 AG it={it}")
                    _assert_rs_parity(
                        out_rs_1, _ref_reduce_scatter_fp32(x_rs_in, rank, world_size), f"CG1 RS it={it}"
                    )
            else:
                g2.replay()
                if it in (1, 51, 99):
                    _assert_ag_exact(out_ag_2, _ref_all_gather(x_ag_in, world_size), f"CG2 AG it={it}")
                    _assert_rs_parity(
                        out_rs_2, _ref_reduce_scatter_fp32(x_rs_in, rank, world_size), f"CG2 RS it={it}"
                    )

        # 5b. CUDA Graph capture + 20 replays mixing Direct + Large (t_ep=1024) AG & RS
        t_cg_big = 8192 // world_size
        x_big_ag_cg = torch.randn((t_cg_big, 7168), dtype=torch.bfloat16, device=dev)
        x_big_rs_cg = torch.randn((world_size * t_cg_big, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        out_big_ag_cg = torch.empty((world_size * t_cg_big, 7168), dtype=torch.bfloat16, device=dev)
        out_big_rs_cg = torch.empty((t_cg_big, 7168), dtype=torch.bfloat16, device=dev)
        lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_ag_cg)
        lamport_reduce_scatter(x_big_rs_cg, cg_buf, out=out_big_rs_cg)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mix):
            lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_ag_cg)
            lamport_reduce_scatter(x_big_rs_cg, cg_buf, out=out_big_rs_cg)
            lamport_all_gather(x_ag_in, cg_buf, out=out_ag_1)
            lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_1)

        for it in range(20):
            torch.manual_seed(12000 + it * 19 + rank)
            x_big_ag_cg.copy_(torch.randn_like(x_big_ag_cg))
            x_big_rs_cg.copy_(torch.randn_like(x_big_rs_cg) * 0.25)
            x_ag_in.copy_(torch.randn_like(x_ag_in))
            x_rs_in.copy_(torch.randn_like(x_rs_in) * 0.25)
            g_mix.replay()
            if it in (0, 10, 19):
                _assert_ag_exact(out_big_ag_cg, _ref_all_gather(x_big_ag_cg, world_size), f"CG_mix big AG it={it}")
                _assert_rs_parity(
                    out_big_rs_cg, _ref_reduce_scatter_fp32(x_big_rs_cg, rank, world_size), f"CG_mix big RS it={it}"
                )
                _assert_ag_exact(out_ag_1, _ref_all_gather(x_ag_in, world_size), f"CG_mix sm AG it={it}")
                _assert_rs_parity(
                    out_rs_1, _ref_reduce_scatter_fp32(x_rs_in, rank, world_size), f"CG_mix sm RS it={it}"
                )

        # 6. Dual-stream concurrent GEMM + Lamport AG/RS stress (zero deadlock, exact output)
        gemm_stream = torch.cuda.Stream(device=dev)
        comm_stream = torch.cuda.Stream(device=dev)
        a_mat = torch.randn((256, 7168), dtype=torch.bfloat16, device=dev)
        b_mat = torch.randn((7168, 7168), dtype=torch.bfloat16, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        for it in range(60):
            with torch.cuda.stream(gemm_stream):
                _ = torch.matmul(a_mat, b_mat)
                _ = torch.matmul(a_mat, b_mat)
            with torch.cuda.stream(comm_stream):
                out_ag_c = lamport_all_gather(x_ag_in, cg_buf, out=out_ag_1)
                out_rs_c = lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_1)
        torch.cuda.synchronize(dev)
        _assert_ag_exact(out_ag_c, _ref_all_gather(x_ag_in, world_size), "dual-stream AG")
        _assert_rs_parity(
            out_rs_c, _ref_reduce_scatter_fp32(x_rs_in, rank, world_size), "dual-stream RS"
        )

        assert "cutlass" not in sys.modules
        dist.barrier(group=group)
        if rank == 0:
            print(
                f"[PASS] Lamport AG/RS distributed suite (world_size={world_size}, "
                f"mc={cg_buf.use_multicast}, 150-round wrap, multi-chunk, 100x CUDA Graph, "
                f"60x dual-stream GEMM overlap)!"
            )
    finally:
        dist.destroy_process_group()


def _bench_cuda_graph(fn, warmup: int, iters: int, dev: torch.device, group: dist.ProcessGroup) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    # Capture 10 calls per graph to amortize launch overhead accurately (30-call LCM of 3 stages)
    unroll = 12
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(unroll):
            fn()
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    for _ in range(5):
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
    # Take max across ranks (collective wall time)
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
        h = 7168
        buf = create_lamport_comm_buffer(group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=True)

        if rank == 0:
            print(
                f"\n=== MNNVL Lamport AG / RS vs NCCL (world_size={world_size}, H={h} BF16, "
                f"mc={buf.use_multicast}, CUDA Graph median, 8-rank MAX) ==="
            )
            print(
                f"{'t_ep':>5} | {'AG/rk':>8} | {'Lamport AG':>11} | {'NCCL AG':>9} | {'AG Spd':>7} | "
                f"{'Lamport RS':>11} | {'NCCL RS':>9} | {'RS Spd':>7}"
            )
            print("-" * 86)

        for t_ep in (6, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1152):
            x_ag = torch.randn((t_ep, h), dtype=torch.bfloat16, device=dev)
            out_ag = torch.empty((world_size * t_ep, h), dtype=torch.bfloat16, device=dev)
            x_rs = torch.randn((world_size * t_ep, h), dtype=torch.bfloat16, device=dev)
            out_rs = torch.empty((t_ep, h), dtype=torch.bfloat16, device=dev)

            # Warmup NCCL first outside graph
            _ALL_GATHER_FN(out_ag, x_ag, group=group)
            _REDUCE_SCATTER_FN(out_rs, x_rs, group=group)
            torch.cuda.synchronize(dev)

            iters = 30 if t_ep <= 256 else 15
            t_lamp_ag = _bench_cuda_graph(
                lambda: lamport_all_gather(x_ag, buf, out=out_ag), 6, iters, dev, group
            )
            t_nccl_ag = _bench_cuda_graph(
                lambda: _ALL_GATHER_FN(out_ag, x_ag, group=group), 6, iters, dev, group
            )
            t_lamp_rs = _bench_cuda_graph(
                lambda: lamport_reduce_scatter(x_rs, buf, out=out_rs), 6, iters, dev, group
            )
            t_nccl_rs = _bench_cuda_graph(
                lambda: _REDUCE_SCATTER_FN(out_rs, x_rs, group=group), 6, iters, dev, group
            )

            if rank == 0:
                ag_kib = x_ag.nbytes / 1024.0
                sz_str = f"{ag_kib:.0f} KiB" if ag_kib < 1024 else f"{ag_kib/1024:.2f} MiB"
                print(
                    f"{t_ep:>5} | {sz_str:>8} | {t_lamp_ag:>8.2f} us | {t_nccl_ag:>6.2f} us | "
                    f"{t_nccl_ag/t_lamp_ag:>6.2f}x | {t_lamp_rs:>8.2f} us | {t_nccl_rs:>6.2f} us | "
                    f"{t_nccl_rs/t_lamp_rs:>6.2f}x"
                )

        # Dual-stream overlap benchmark: heavy GEMM on main_stream + AG+RS on comm_stream
        gemm_stream = torch.cuda.Stream(device=dev)
        comm_stream = torch.cuda.Stream(device=dev)
        a_mat = torch.randn((256, 7168), dtype=torch.bfloat16, device=dev)
        b_mat = torch.randn((7168, 3584), dtype=torch.bfloat16, device=dev)
        c_mat = torch.empty((256, 3584), dtype=torch.bfloat16, device=dev)
        if rank == 0:
            print(
                f"\n=== Dual-Stream Overlap: GEMM [256,7168]x[7168,3584] + (AG + RS) ==="
            )
            print(
                f"{'t_ep':>5} | {'GEMM alone':>10} | {'GEMM+Lamport':>13} | {'GEMM+NCCL':>10} | {'Saved/L':>9}"
            )
            print("-" * 60)

        t_gemm = _bench_cuda_graph(
            lambda: torch.matmul(a_mat, b_mat, out=c_mat), 6, 30, dev, group
        )
        for t_ep in (32, 128, 256):
            x_ag = torch.randn((t_ep, h), dtype=torch.bfloat16, device=dev)
            out_ag = torch.empty((world_size * t_ep, h), dtype=torch.bfloat16, device=dev)
            x_rs = torch.randn((world_size * t_ep, h), dtype=torch.bfloat16, device=dev)
            out_rs = torch.empty((t_ep, h), dtype=torch.bfloat16, device=dev)
            ev_s = torch.cuda.Event()
            ev_g = torch.cuda.Event()
            ev_c = torch.cuda.Event()

            def _run_dual(use_lamport: bool) -> None:
                cur = torch.cuda.current_stream(dev)
                ev_s.record(cur)
                gemm_stream.wait_event(ev_s)
                comm_stream.wait_event(ev_s)
                with torch.cuda.stream(gemm_stream):
                    torch.matmul(a_mat, b_mat, out=c_mat)
                    ev_g.record(gemm_stream)
                with torch.cuda.stream(comm_stream):
                    if use_lamport:
                        lamport_all_gather(x_ag, buf, out=out_ag)
                        lamport_reduce_scatter(x_rs, buf, out=out_rs)
                    else:
                        _ALL_GATHER_FN(out_ag, x_ag, group=group)
                        _REDUCE_SCATTER_FN(out_rs, x_rs, group=group)
                    ev_c.record(comm_stream)
                cur.wait_event(ev_g)
                cur.wait_event(ev_c)

            t_dual_lamp = _bench_cuda_graph(lambda: _run_dual(True), 6, 30, dev, group)
            t_dual_nccl = _bench_cuda_graph(lambda: _run_dual(False), 6, 30, dev, group)
            if rank == 0:
                print(
                    f"{t_ep:>5} | {t_gemm:>7.2f} us | {t_dual_lamp:>10.2f} us | "
                    f"{t_dual_nccl:>7.2f} us | {t_dual_nccl - t_dual_lamp:>+6.2f} us"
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
