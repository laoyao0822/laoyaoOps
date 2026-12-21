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


def _dummy_buf(
    dev: torch.device,
    world_size: int = 8,
    stage_bytes: int = 64 * 1024,
    *,
    num_stages: int = 3,
    mc_base: int = 0,
) -> LamportCommBuffer:
    raw = torch.zeros((num_stages * stage_bytes + 96 * 24 * 128 + 16384 * 4 + 256,), dtype=torch.uint8, device=dev)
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
        for bad_ns in (0, 1, 4, True):
            with pytest.raises(ValueError, match="num_stages"):
                create_lamport_comm_buffer(fake_group, num_stages=bad_ns)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="use_multicast=True"):
            create_lamport_comm_buffer(fake_group, use_multicast=False, num_stages=2)  # type: ignore[arg-type]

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

    # Bad out shape / dtype
    x_ag = torch.zeros((4, 16), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="out must be"):
        lamport_all_gather(x_ag, buf, out=torch.empty((16, 16), dtype=torch.bfloat16, device=dev))
    with pytest.raises(ValueError, match="out must be"):
        lamport_all_gather(x_ag, buf, out=torch.empty((32, 16), dtype=torch.float16, device=dev))

    # Empty M=0 early return (still checks AOT presence)
    empty_ag = lamport_all_gather(torch.empty((0, 64), dtype=torch.bfloat16, device=dev), buf)
    assert empty_ag.shape == (0, 64) and empty_ag.dtype == torch.bfloat16
    empty_rs = lamport_reduce_scatter(torch.empty((0, 64), dtype=torch.bfloat16, device=dev), buf)
    assert empty_rs.shape == (0, 64) and empty_rs.dtype == torch.bfloat16

    # Direct-Scatter (dst_row_indices) fail-fast contracts
    with pytest.raises(ValueError, match="CUDA"):
        lamport_all_gather(x_ag, buf, dst_row_indices=torch.arange(32, dtype=torch.int32))
    with pytest.raises(ValueError, match="int32 or int64"):
        lamport_all_gather(
            x_ag, buf, dst_row_indices=torch.arange(32, dtype=torch.float32, device=dev)
        )
    with pytest.raises(ValueError, match="contiguous"):
        lamport_all_gather(
            x_ag, buf, dst_row_indices=torch.arange(64, dtype=torch.int32, device=dev)[::2]
        )
    with pytest.raises(ValueError, match="shape"):
        lamport_all_gather(
            x_ag, buf, dst_row_indices=torch.arange(16, dtype=torch.int32, device=dev)
        )
    with pytest.raises(ValueError, match="row_nbytes"):
        lamport_all_gather(
            torch.zeros((8, 4), dtype=torch.bfloat16, device=dev),  # 8B/row, not div by 16
            buf,
            dst_row_indices=torch.arange(64, dtype=torch.int32, device=dev),
        )

    # Empty M=0 with dst_row_indices (global and local shapes, int32 and int64)
    for idx_dt in (torch.int32, torch.int64):
        for idx_sh in ((0,), (8, 0)):
            empty_sc = lamport_all_gather(
                torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
                buf,
                dst_row_indices=torch.empty(idx_sh, dtype=idx_dt, device=dev),
            )
            assert empty_sc.shape == (0, 64) and empty_sc.dtype == torch.bfloat16

    # num_stages=2 & out_mc_ptr fail-fast contracts
    buf_2s = _dummy_buf(dev, world_size=8, num_stages=2, mc_base=0x10000)
    assert buf_2s.total_bytes == 2 * buf_2s.stage_bytes
    with pytest.raises(ValueError, match="num_stages == 3"):
        lamport_all_gather(x_ag, buf_2s)
    with pytest.raises(ValueError, match="num_stages == 3"):
        lamport_reduce_scatter(torch.zeros((32, 16), dtype=torch.bfloat16, device=dev), buf_2s)
    out_mc_t = torch.empty((32, 16), dtype=torch.bfloat16, device=dev)
    for bad_ptr in (0, -16, True, 0x10004):
        with pytest.raises(ValueError, match="out_mc_ptr"):
            lamport_all_gather(x_ag, buf_2s, out=out_mc_t, out_mc_ptr=bad_ptr)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out must be provided"):
        lamport_all_gather(x_ag, buf_2s, out_mc_ptr=0x20000)
    with pytest.raises(ValueError, match="mc_base != 0"):
        lamport_all_gather(x_ag, buf, out=out_mc_t, out_mc_ptr=0x20000)
    empty_mc_out = torch.empty((0, 64), dtype=torch.bfloat16, device=dev)
    empty_mc = lamport_all_gather(
        torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
        buf_2s,
        out=empty_mc_out,
        out_mc_ptr=0x20000,
        max_ctas=24,
    )
    assert empty_mc.shape == (0, 64) and empty_mc.data_ptr() == empty_mc_out.data_ptr()

    # max_ctas & barrier_slot fail-fast contracts
    for bad_mcta in (0, -1, -32, True, False, 1.5, "24"):
        with pytest.raises(ValueError, match="max_ctas"):
            lamport_all_gather(x_ag, buf, max_ctas=bad_mcta)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_ctas"):
            lamport_all_gather(
                x_ag, buf_2s, out=out_mc_t, out_mc_ptr=0x20000, max_ctas=bad_mcta  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_ctas"):
            lamport_reduce_scatter(
                torch.zeros((32, 16), dtype=torch.bfloat16, device=dev), buf, max_ctas=bad_mcta  # type: ignore[arg-type]
            )
    for bad_slot in (-1, 8, 16, True, False, 1.0, "0"):
        with pytest.raises(ValueError, match="barrier_slot"):
            lamport_all_gather(
                x_ag, buf_2s, out=out_mc_t, out_mc_ptr=0x20000, barrier_slot=bad_slot  # type: ignore[arg-type]
            )
    empty_mcta = lamport_all_gather(
        torch.empty((0, 64), dtype=torch.bfloat16, device=dev), buf, max_ctas=16, barrier_slot=7
    )
    assert empty_mcta.shape == (0, 64)
    empty_rs_mcta = lamport_reduce_scatter(
        torch.empty((0, 64), dtype=torch.bfloat16, device=dev), buf, max_ctas=16
    )
    assert empty_rs_mcta.shape == (0, 64)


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
        # Check <= 1 ULP in target 16-bit format (treating -0.0 and +0.0 as equal, and allowing
        # FP32 summation non-associativity under catastrophic near-zero cancellation <= 1e-6).
        diff_mask = (actual != ref) & ((actual.float() - ref.float()).abs() > 1e-6)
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


def _make_zigzag_pcp_perm(
    m_local: int, world_size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Build a 2-segment Zigzag / PCP permutation of `[0, W * M)` matching context-parallel load balance.

    Rank r owns segment `r` (first half of its shard) and segment `2*W - 1 - r` (second half,
    reversed order), so `perm[r * M + i]` maps rank r's local row i to its restored sequence index.
    """
    half = m_local // 2
    rem = m_local - half
    seg_len = half
    perm = torch.empty((world_size, m_local), dtype=torch.int64, device="cpu")
    for r in range(world_size):
        if half > 0:
            perm[r, :half] = torch.arange(r * seg_len, (r + 1) * seg_len, dtype=torch.int64)
        # Second segment assigned in mirrored order across ranks
        base2 = world_size * seg_len + (world_size - 1 - r) * rem
        perm[r, half:] = torch.arange(base2, base2 + rem, dtype=torch.int64)
    return perm.view(-1).to(device=device, dtype=dtype).contiguous()


def _ref_scatter_ag(
    x: torch.Tensor, dst_row_indices: torch.Tensor, world_size: int, is_local: bool
) -> torch.Tensor:
    ref_ag = _ref_all_gather(x, world_size)
    if is_local:
        full_idx = torch.empty(
            (world_size * dst_row_indices.shape[0],),
            dtype=dst_row_indices.dtype,
            device=dst_row_indices.device,
        )
        _ALL_GATHER_FN(full_idx, dst_row_indices)
    else:
        full_idx = dst_row_indices.reshape(-1)
    out = torch.empty_like(ref_ag)
    out[full_idx.to(torch.int64)] = ref_ag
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

            # 3. Large Prefill paths (1-Hop Latin-Square TMA AG / Ring2Lane AG + 1-Hop Burst RS)
            # & Direct <-> Large transitions tested for BOTH use_multicast=True/False across W in {2,4,6,8}!
            large_t_list = (
                [512, 768, 1024, 1152, 1536, 2048, 2304, 4096]
                if (world_size == 8 and use_mc)
                else ([1024, 4096] if world_size == 8 else [5120 // world_size, 9216 // world_size])
            )
            for t_big in large_t_list:
                x_big_ag = torch.randn((t_big, 7168), dtype=torch.bfloat16, device=dev)
                _assert_ag_exact(
                    lamport_all_gather(x_big_ag, buf),
                    _ref_all_gather(x_big_ag, world_size),
                    f"AG large mc={use_mc} t_ep={t_big}",
                )
                # Large Direct-Scatter (both global [W*M] & per-rank local [M], zigzag & random)
                if t_big in (1024, 4096) or world_size != 8:
                    zz_i32 = _make_zigzag_pcp_perm(t_big, world_size, dev, torch.int32)
                    _assert_ag_exact(
                        lamport_all_gather(x_big_ag, buf, dst_row_indices=zz_i32),
                        _ref_scatter_ag(x_big_ag, zz_i32, world_size, is_local=False),
                        f"AG large scatter global zigzag i32 mc={use_mc} t={t_big}",
                    )
                    gen_b = torch.Generator(device=dev)
                    gen_b.manual_seed(31337 + t_big)
                    rp_i64 = torch.randperm(
                        world_size * t_big, generator=gen_b, device=dev, dtype=torch.int64
                    )
                    _assert_ag_exact(
                        lamport_all_gather(x_big_ag, buf, dst_row_indices=rp_i64.view(world_size, t_big)),
                        _ref_scatter_ag(x_big_ag, rp_i64, world_size, is_local=False),
                        f"AG large scatter global 2D rand i64 mc={use_mc} t={t_big}",
                    )
                    loc_i32 = rp_i64.view(world_size, t_big)[rank].to(torch.int32).contiguous()
                    _assert_ag_exact(
                        lamport_all_gather(x_big_ag, buf, dst_row_indices=loc_i32),
                        _ref_scatter_ag(x_big_ag, loc_i32, world_size, is_local=True),
                        f"AG large scatter local rand i32 mc={use_mc} t={t_big}",
                    )
                    loc_i64 = zz_i32.view(world_size, t_big)[rank].to(torch.int64).contiguous()
                    _assert_ag_exact(
                        lamport_all_gather(x_big_ag, buf, dst_row_indices=loc_i64),
                        _ref_scatter_ag(x_big_ag, loc_i64, world_size, is_local=True),
                        f"AG large scatter local zigzag i64 mc={use_mc} t={t_big}",
                    )

                x_big_rs = (
                    torch.randn((world_size * t_big, 7168), dtype=torch.bfloat16, device=dev)
                    * 0.25
                )
                _assert_rs_parity(
                    lamport_reduce_scatter(x_big_rs, buf),
                    _ref_reduce_scatter_fp32(x_big_rs, rank, world_size),
                    f"RS large mc={use_mc} t_ep={t_big}",
                )
                # Interleave Direct (both tiny 1-CTA metadata AG and Direct RS)
                # immediately after Large to exercise stage-0 gate & stage-2 recovery.
                x_meta_sm = torch.randint(0, 10000, (4,), dtype=torch.int32, device=dev).view(
                    torch.float32
                )
                _assert_ag_exact(
                    lamport_all_gather(x_meta_sm, buf),
                    _ref_all_gather(x_meta_sm, world_size),
                    f"AG meta(4) after large mc={use_mc} t_ep={t_big}",
                )
                x_big_rs2 = (
                    torch.randn((world_size * t_big, 7168), dtype=torch.bfloat16, device=dev)
                    * 0.25
                )
                _assert_rs_parity(
                    lamport_reduce_scatter(x_big_rs2, buf),
                    _ref_reduce_scatter_fp32(x_big_rs2, rank, world_size),
                    f"RS large-2 mc={use_mc} t_ep={t_big}",
                )
                x_sm_rs = (
                    torch.randn((world_size * 16, 7168), dtype=torch.bfloat16, device=dev)
                    * 0.25
                )
                _assert_rs_parity(
                    lamport_reduce_scatter(x_sm_rs, buf),
                    _ref_reduce_scatter_fp32(x_sm_rs, rank, world_size),
                    f"RS small directly after large mc={use_mc} t_ep={t_big}",
                )
                x_sm_ag = torch.randn((16, 7168), dtype=torch.bfloat16, device=dev)
                _assert_ag_exact(
                    lamport_all_gather(x_sm_ag, buf),
                    _ref_all_gather(x_sm_ag, world_size),
                    f"AG small after RS mc={use_mc} t_ep={t_big}",
                )

            # 3b. Direct-Scatter comprehensive matrix (Direct path, dtypes, 3D, odd row_packs, tiny M=3)
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                # Shapes: 2D normal, 2D odd row_packs (144B = 9 packs for bf16/fp16, 144B for fp32),
                # 3D shape, and tiny M=3 (non-16B-aligned local index count!)
                odd_d = 72 if dtype != torch.float32 else 36  # 144 B/row (div by 16, not by 32)
                for shape in ((16, 7168), (32, odd_d), (8, 4, 128), (3, 64)):
                    m_sc = shape[0]
                    torch.manual_seed(6200 + rank * 41 + m_sc)
                    x_sc = torch.randn(shape, dtype=dtype, device=dev) * 0.5
                    gen_s = torch.Generator(device=dev)
                    gen_s.manual_seed(8080 + m_sc)
                    perm_rand = torch.randperm(
                        world_size * m_sc, generator=gen_s, device=dev, dtype=torch.int64
                    )
                    perm_zz = _make_zigzag_pcp_perm(m_sc, world_size, dev, torch.int32)
                    for idx_dt, perm in ((torch.int32, perm_zz), (torch.int64, perm_rand)):
                        # Global 1D
                        _assert_ag_exact(
                            lamport_all_gather(x_sc, buf, dst_row_indices=perm),
                            _ref_scatter_ag(x_sc, perm, world_size, is_local=False),
                            f"AG direct scatter global mc={use_mc} {dtype} {idx_dt} {shape}",
                        )
                        # Per-rank local 1D
                        loc_p = perm.view(world_size, m_sc)[rank].contiguous()
                        out_sc_pre = torch.empty(
                            (world_size * m_sc, *shape[1:]), dtype=dtype, device=dev
                        )
                        ret_sc = lamport_all_gather(
                            x_sc, buf, out=out_sc_pre, dst_row_indices=loc_p
                        )
                        assert ret_sc.data_ptr() == out_sc_pre.data_ptr()
                        _assert_ag_exact(
                            out_sc_pre,
                            _ref_scatter_ag(x_sc, loc_p, world_size, is_local=True),
                            f"AG direct scatter local mc={use_mc} {dtype} {idx_dt} {shape}",
                        )

            if use_mc:
                # Large AG strict bitwise exactness including -0.0 (0x80000000U, zero sanitization!)
                m_sent_big = (70 * 1024 * 1024) // (world_size * 7168 * 2) + 1
                sent_u32 = patterns.repeat((m_sent_big * 3584 + patterns.numel() - 1) // patterns.numel())
                x_sent_big = sent_u32[: m_sent_big * 3584].view(torch.bfloat16).view(m_sent_big, 7168).contiguous()
                ref_sent_big = _ref_all_gather(x_sent_big, world_size)
                out_sent_big = lamport_all_gather(x_sent_big, buf)
                assert torch.equal(
                    out_sent_big.view(torch.int16), ref_sent_big.view(torch.int16)
                ), "Large AG must preserve -0.0 (0x80000000) bitwise exactly"
                loc_sent = _make_zigzag_pcp_perm(m_sent_big, world_size, dev, torch.int32).view(
                    world_size, m_sent_big
                )[rank].contiguous()
                out_sent_sc = lamport_all_gather(x_sent_big, buf, dst_row_indices=loc_sent)
                ref_sent_sc = _ref_scatter_ag(x_sent_big, loc_sent, world_size, is_local=True)
                assert torch.equal(
                    out_sent_sc.view(torch.int16), ref_sent_sc.view(torch.int16)
                ), "Large AG local scatter must preserve -0.0 bitwise exactly"

                # Weight-AG shape [4608, 3584] (264 MB at W=8) contiguous + global/local scatter
                m_wag = 36864 // world_size
                x_wag = torch.randn((m_wag, 3584), dtype=torch.bfloat16, device=dev)
                _assert_ag_exact(
                    lamport_all_gather(x_wag, buf),
                    _ref_all_gather(x_wag, world_size),
                    f"AG large weight-AG contiguous M={m_wag}",
                )
                zz_wag = _make_zigzag_pcp_perm(m_wag, world_size, dev, torch.int32)
                _assert_ag_exact(
                    lamport_all_gather(x_wag, buf, dst_row_indices=zz_wag),
                    _ref_scatter_ag(x_wag, zz_wag, world_size, is_local=False),
                    f"AG large weight-AG global scatter M={m_wag}",
                )
                loc_wag = zz_wag.view(world_size, m_wag)[rank].contiguous()
                _assert_ag_exact(
                    lamport_all_gather(x_wag, buf, dst_row_indices=loc_wag),
                    _ref_scatter_ag(x_wag, loc_wag, world_size, is_local=True),
                    f"AG large weight-AG local scatter M={m_wag}",
                )

                # Large odd-row-packs (non-32B-aligned row_bytes) test (144 B/row)
                m_odd_big = (70 * 1024 * 1024) // (world_size * 144) + 1
                x_odd_big = torch.randn((m_odd_big, 72), dtype=torch.bfloat16, device=dev)
                _assert_ag_exact(
                    lamport_all_gather(x_odd_big, buf),
                    _ref_all_gather(x_odd_big, world_size),
                    f"AG large odd-rowpacks contiguous M={m_odd_big}",
                )
                zz_odd = _make_zigzag_pcp_perm(m_odd_big, world_size, dev, torch.int32)
                _assert_ag_exact(
                    lamport_all_gather(x_odd_big, buf, dst_row_indices=zz_odd),
                    _ref_scatter_ag(x_odd_big, zz_odd, world_size, is_local=False),
                    f"AG large odd-rowpacks scatter M={m_odd_big}",
                )

                # Rapid alternating Large AG (contig & scatter) <-> Large RS with varying sizes
                alt_sizes = (
                    [1152, 768, 1024, 512, 1152, 16, 1024, 32, 768, 1152]
                    if world_size == 8
                    else [9216 // world_size, 32, 5120 // world_size, 16]
                )
                for idx_a, t_a in enumerate(alt_sizes):
                    torch.manual_seed(7700 + idx_a * 29 + rank)
                    if idx_a % 2 == 0:
                        xa = torch.randn((t_a, 7168), dtype=torch.bfloat16, device=dev)
                        if idx_a % 4 == 0:
                            pa = _make_zigzag_pcp_perm(t_a, world_size, dev, torch.int32)
                            loc_pa = pa.view(world_size, t_a)[rank].contiguous()
                            _assert_ag_exact(
                                lamport_all_gather(xa, buf, dst_row_indices=loc_pa),
                                _ref_scatter_ag(xa, loc_pa, world_size, is_local=True),
                                f"alt AG local-scatter {idx_a} t={t_a}",
                            )
                        else:
                            _assert_ag_exact(
                                lamport_all_gather(xa, buf),
                                _ref_all_gather(xa, world_size),
                                f"alt AG {idx_a} t={t_a}",
                            )
                    else:
                        xr = torch.randn((world_size * t_a, 7168), dtype=torch.bfloat16, device=dev) * 0.25
                        _assert_rs_parity(
                            lamport_reduce_scatter(xr, buf),
                            _ref_reduce_scatter_fp32(xr, rank, world_size),
                            f"alt RS {idx_a} t={t_a}",
                        )

            # 3c. Alternating Large-Direct (~6 MiB) -> Tiny-Direct (192 B) on shared 64 MiB buffer
            #     (exercises multi-CTA 256-bit dirty-stage clear on 1-pack-CTA tiny payloads, Eager).
            t_big_dir = max(1, 448 // world_size)  # ~6.1 MiB total (< 64 MiB Direct)
            for it in range(12):
                torch.manual_seed(8500 + it * 31 + rank)
                x_big_ag_d = torch.randn((t_big_dir, 7168), dtype=torch.bfloat16, device=dev)
                x_tiny_ag_d = torch.randn((1, 96), dtype=torch.bfloat16, device=dev)  # 192 B/rank
                x_big_rs_d = (
                    torch.randn((world_size * t_big_dir, 7168), dtype=torch.bfloat16, device=dev)
                    * 0.25
                )
                x_tiny_rs_d = (
                    torch.randn((world_size, 96), dtype=torch.bfloat16, device=dev) * 0.25
                )  # 192 B shard/rank
                out_big_ag_d = lamport_all_gather(x_big_ag_d, buf)
                out_tiny_ag_d = lamport_all_gather(x_tiny_ag_d, buf)
                out_big_rs_d = lamport_reduce_scatter(x_big_rs_d, buf)
                out_tiny_rs_d = lamport_reduce_scatter(x_tiny_rs_d, buf)
                if it in (0, 5, 11):
                    _assert_ag_exact(
                        out_big_ag_d,
                        _ref_all_gather(x_big_ag_d, world_size),
                        f"alt_dir6M->192B big AG mc={use_mc} it={it}",
                    )
                    _assert_ag_exact(
                        out_tiny_ag_d,
                        _ref_all_gather(x_tiny_ag_d, world_size),
                        f"alt_dir6M->192B tiny AG mc={use_mc} it={it}",
                    )
                    _assert_rs_parity(
                        out_big_rs_d,
                        _ref_reduce_scatter_fp32(x_big_rs_d, rank, world_size),
                        f"alt_dir6M->192B big RS mc={use_mc} it={it}",
                    )
                    _assert_rs_parity(
                        out_tiny_rs_d,
                        _ref_reduce_scatter_fp32(x_tiny_rs_d, rank, world_size),
                        f"alt_dir6M->192B tiny RS mc={use_mc} it={it}",
                    )
            # Also verify local Direct-Scatter tiny (M=1, 192 B) right after 6 MiB Direct AG
            gen_t = torch.Generator(device=dev)
            gen_t.manual_seed(8899)
            perm_tiny = torch.randperm(world_size, generator=gen_t, device=dev, dtype=torch.int32)
            loc_tiny = perm_tiny[rank : rank + 1].contiguous()
            x_big_ag_d = torch.randn((t_big_dir, 7168), dtype=torch.bfloat16, device=dev)
            x_tiny_ag_d = torch.randn((1, 96), dtype=torch.bfloat16, device=dev)
            _ = lamport_all_gather(x_big_ag_d, buf)
            _assert_ag_exact(
                lamport_all_gather(x_tiny_ag_d, buf, dst_row_indices=loc_tiny),
                _ref_scatter_ag(x_tiny_ag_d, loc_tiny, world_size, is_local=True),
                f"alt_dir6M->192B tiny AG local scatter mc={use_mc}",
            )

            del buf
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

        # 4. Aggressive multi-chunk test with tiny stage_bytes=4096 (forces >15 chunks, incl. Direct-Scatter)
        small_buf = create_lamport_comm_buffer(group, stage_bytes=4096, device=dev, use_multicast=True)
        for shape in ((64, 64), (200, 4)):  # (200, 4) has row_bytes=8 (not div by 16!)
            x_ag = torch.randn(shape, dtype=torch.bfloat16, device=dev)
            _assert_ag_exact(
                lamport_all_gather(x_ag, small_buf),
                _ref_all_gather(x_ag, world_size),
                f"tiny-stage multi-chunk AG {shape}",
            )
            if shape == (64, 64):
                # Multi-chunk Direct-Scatter (both global & local, row_bytes=128 div by 16)
                g_sm = torch.Generator(device=dev)
                g_sm.manual_seed(4096)
                p_sm = torch.randperm(world_size * 64, generator=g_sm, device=dev, dtype=torch.int32)
                _assert_ag_exact(
                    lamport_all_gather(x_ag, small_buf, dst_row_indices=p_sm),
                    _ref_scatter_ag(x_ag, p_sm, world_size, is_local=False),
                    "tiny-stage multi-chunk AG global scatter",
                )
                lp_sm = p_sm.view(world_size, 64)[rank].contiguous()
                _assert_ag_exact(
                    lamport_all_gather(x_ag, small_buf, dst_row_indices=lp_sm),
                    _ref_scatter_ag(x_ag, lp_sm, world_size, is_local=True),
                    "tiny-stage multi-chunk AG local scatter",
                )
            x_rs = torch.randn((world_size * shape[0], *shape[1:]), dtype=torch.bfloat16, device=dev) * 0.25
            _assert_rs_parity(
                lamport_reduce_scatter(x_rs, small_buf),
                _ref_reduce_scatter_fp32(x_rs, rank, world_size),
                f"tiny-stage multi-chunk RS {shape}",
            )
        del small_buf

        # 4b. Odd stage_packs (stage_bytes=4112 -> stage 1 is 16B-aligned, not 32B-aligned)
        odd_stage_buf = create_lamport_comm_buffer(group, stage_bytes=4112, device=dev, use_multicast=True)
        for it in range(6):
            x_odd_ag = torch.randn((2, 64), dtype=torch.bfloat16, device=dev)
            _assert_ag_exact(
                lamport_all_gather(x_odd_ag, odd_stage_buf),
                _ref_all_gather(x_odd_ag, world_size),
                f"odd-stage AG it={it}",
            )
            x_odd_rs = torch.randn((world_size * 2, 64), dtype=torch.bfloat16, device=dev) * 0.25
            _assert_rs_parity(
                lamport_reduce_scatter(x_odd_rs, odd_stage_buf),
                _ref_reduce_scatter_fp32(x_odd_rs, rank, world_size),
                f"odd-stage RS it={it}",
            )
        del odd_stage_buf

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

        # 5b. CUDA Graph capture + 20 replays mixing Direct + Large AG (contig & mutated scatter) & RS
        t_cg_big = 8192 // world_size
        x_big_ag_cg = torch.randn((t_cg_big, 7168), dtype=torch.bfloat16, device=dev)
        x_big_rs_cg = torch.randn((world_size * t_cg_big, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        out_big_ag_cg = torch.empty((world_size * t_cg_big, 7168), dtype=torch.bfloat16, device=dev)
        out_big_sc_g_cg = torch.empty_like(out_big_ag_cg)
        out_big_sc_l_cg = torch.empty_like(out_big_ag_cg)
        out_big_rs_cg = torch.empty((t_cg_big, 7168), dtype=torch.bfloat16, device=dev)
        out_sm_sc_cg = torch.empty_like(out_ag_1)
        idx_big_g_cg = _make_zigzag_pcp_perm(t_cg_big, world_size, dev, torch.int32)
        idx_big_l_cg = idx_big_g_cg.view(world_size, t_cg_big)[rank].to(torch.int64).contiguous()
        idx_sm_g_cg = _make_zigzag_pcp_perm(32, world_size, dev, torch.int32)

        lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_ag_cg)
        lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_sc_g_cg, dst_row_indices=idx_big_g_cg)
        lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_sc_l_cg, dst_row_indices=idx_big_l_cg)
        lamport_reduce_scatter(x_big_rs_cg, cg_buf, out=out_big_rs_cg)
        lamport_all_gather(x_ag_in, cg_buf, out=out_sm_sc_cg, dst_row_indices=idx_sm_g_cg)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mix):
            lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_ag_cg)
            lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_sc_g_cg, dst_row_indices=idx_big_g_cg)
            lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_sc_l_cg, dst_row_indices=idx_big_l_cg)
            lamport_reduce_scatter(x_big_rs_cg, cg_buf, out=out_big_rs_cg)
            lamport_all_gather(x_ag_in, cg_buf, out=out_ag_1)
            lamport_all_gather(x_ag_in, cg_buf, out=out_sm_sc_cg, dst_row_indices=idx_sm_g_cg)
            lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_1)

        for it in range(20):
            torch.manual_seed(12000 + it * 19 + rank)
            x_big_ag_cg.copy_(torch.randn_like(x_big_ag_cg))
            x_big_rs_cg.copy_(torch.randn_like(x_big_rs_cg) * 0.25)
            x_ag_in.copy_(torch.randn_like(x_ag_in))
            x_rs_in.copy_(torch.randn_like(x_rs_in) * 0.25)
            # Mutate dst_row_indices in-place between graph replays to verify zero baked indices!
            gen_cg = torch.Generator(device=dev)
            gen_cg.manual_seed(55000 + it)
            new_big_p = torch.randperm(
                world_size * t_cg_big, generator=gen_cg, device=dev, dtype=torch.int32
            )
            idx_big_g_cg.copy_(new_big_p)
            idx_big_l_cg.copy_(new_big_p.view(world_size, t_cg_big)[rank].to(torch.int64))
            idx_sm_g_cg.copy_(
                torch.randperm(world_size * 32, generator=gen_cg, device=dev, dtype=torch.int32)
            )
            g_mix.replay()
            if it in (0, 10, 19):
                _assert_ag_exact(out_big_ag_cg, _ref_all_gather(x_big_ag_cg, world_size), f"CG_mix big AG it={it}")
                _assert_ag_exact(
                    out_big_sc_g_cg,
                    _ref_scatter_ag(x_big_ag_cg, idx_big_g_cg, world_size, is_local=False),
                    f"CG_mix big AG scatter-global it={it}",
                )
                _assert_ag_exact(
                    out_big_sc_l_cg,
                    _ref_scatter_ag(x_big_ag_cg, idx_big_l_cg, world_size, is_local=True),
                    f"CG_mix big AG scatter-local it={it}",
                )
                _assert_rs_parity(
                    out_big_rs_cg, _ref_reduce_scatter_fp32(x_big_rs_cg, rank, world_size), f"CG_mix big RS it={it}"
                )
                _assert_ag_exact(out_ag_1, _ref_all_gather(x_ag_in, world_size), f"CG_mix sm AG it={it}")
                _assert_ag_exact(
                    out_sm_sc_cg,
                    _ref_scatter_ag(x_ag_in, idx_sm_g_cg, world_size, is_local=False),
                    f"CG_mix sm AG scatter-global it={it}",
                )
                _assert_rs_parity(
                    out_rs_1, _ref_reduce_scatter_fp32(x_rs_in, rank, world_size), f"CG_mix sm RS it={it}"
                )

        # 5c. CUDA Graph capture + 20 replays alternating Large-Direct (~6 MiB) -> Tiny-Direct (192 B)
        t_dir6m = max(1, 448 // world_size)
        x_d6m_ag = torch.randn((t_dir6m, 7168), dtype=torch.bfloat16, device=dev)
        o_d6m_ag = torch.empty((world_size * t_dir6m, 7168), dtype=torch.bfloat16, device=dev)
        x_192b_ag = torch.randn((1, 96), dtype=torch.bfloat16, device=dev)
        o_192b_ag = torch.empty((world_size, 96), dtype=torch.bfloat16, device=dev)
        o_192b_sc = torch.empty_like(o_192b_ag)
        x_d6m_rs = torch.randn((world_size * t_dir6m, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        o_d6m_rs = torch.empty((t_dir6m, 7168), dtype=torch.bfloat16, device=dev)
        x_192b_rs = torch.randn((world_size, 96), dtype=torch.bfloat16, device=dev) * 0.25
        o_192b_rs = torch.empty((1, 96), dtype=torch.bfloat16, device=dev)
        idx_192b_g = torch.arange(world_size, dtype=torch.int32, device=dev).flip(0).contiguous()

        # Warmup outside capture
        lamport_all_gather(x_d6m_ag, cg_buf, out=o_d6m_ag)
        lamport_all_gather(x_192b_ag, cg_buf, out=o_192b_ag)
        lamport_reduce_scatter(x_d6m_rs, cg_buf, out=o_d6m_rs)
        lamport_reduce_scatter(x_192b_rs, cg_buf, out=o_192b_rs)
        lamport_all_gather(x_d6m_ag, cg_buf, out=o_d6m_ag)
        lamport_all_gather(x_192b_ag, cg_buf, out=o_192b_sc, dst_row_indices=idx_192b_g)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_dir_alt = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dir_alt):
            lamport_all_gather(x_d6m_ag, cg_buf, out=o_d6m_ag)
            lamport_all_gather(x_192b_ag, cg_buf, out=o_192b_ag)
            lamport_reduce_scatter(x_d6m_rs, cg_buf, out=o_d6m_rs)
            lamport_reduce_scatter(x_192b_rs, cg_buf, out=o_192b_rs)
            lamport_all_gather(x_d6m_ag, cg_buf, out=o_d6m_ag)
            lamport_all_gather(x_192b_ag, cg_buf, out=o_192b_sc, dst_row_indices=idx_192b_g)

        for it in range(20):
            torch.manual_seed(13500 + it * 23 + rank)
            x_d6m_ag.copy_(torch.randn_like(x_d6m_ag))
            x_192b_ag.copy_(torch.randn_like(x_192b_ag))
            x_d6m_rs.copy_(torch.randn_like(x_d6m_rs) * 0.25)
            x_192b_rs.copy_(torch.randn_like(x_192b_rs) * 0.25)
            gen_da = torch.Generator(device=dev)
            gen_da.manual_seed(66000 + it)
            idx_192b_g.copy_(torch.randperm(world_size, generator=gen_da, device=dev, dtype=torch.int32))
            g_dir_alt.replay()
            if it in (0, 10, 19):
                _assert_ag_exact(o_d6m_ag, _ref_all_gather(x_d6m_ag, world_size), f"CG_dir6M->192B big AG it={it}")
                _assert_ag_exact(o_192b_ag, _ref_all_gather(x_192b_ag, world_size), f"CG_dir6M->192B tiny AG it={it}")
                _assert_rs_parity(
                    o_d6m_rs, _ref_reduce_scatter_fp32(x_d6m_rs, rank, world_size), f"CG_dir6M->192B big RS it={it}"
                )
                _assert_rs_parity(
                    o_192b_rs, _ref_reduce_scatter_fp32(x_192b_rs, rank, world_size), f"CG_dir6M->192B tiny RS it={it}"
                )
                _assert_ag_exact(
                    o_192b_sc,
                    _ref_scatter_ag(x_192b_ag, idx_192b_g, world_size, is_local=False),
                    f"CG_dir6M->192B tiny AG scatter it={it}",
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

        # 7. Path A: Direct Symmetric Output Hardware Multicast (`out_mc_ptr != 0`)
        #    Tests contiguous, global [W*M], local [M] (int32/int64), -0.0 bitwise exactness,
        #    ping-pong 2-slot symmetric output, CUDA Graph capture/replay, num_stages=2 & 3,
        #    and interleaving with Direct/Large AG/RS & gemm_reduce_scatter!
        if cg_buf.use_multicast:
            import torch.distributed._symmetric_memory as symm_mem
            from laoyao_ops import gemm_reduce_scatter

            buf_2s = create_lamport_comm_buffer(
                group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            assert buf_2s.num_stages == 2 and buf_2s.total_bytes == 2 * 32 * 1024 * 1024
            with pytest.raises(ValueError, match="num_stages == 3"):
                lamport_all_gather(x_ag_in, buf_2s)
            with pytest.raises(ValueError, match="num_stages == 3"):
                lamport_reduce_scatter(x_rs_in, buf_2s)

            max_m_mc = 8192 // world_size  # 1024 for W=8, 4096 for W=2
            max_elems_mc = world_size * max_m_mc * 7168
            symm_o0 = symm_mem.empty((max_elems_mc,), dtype=torch.bfloat16, device=dev)
            hdl_o0 = symm_mem.rendezvous(symm_o0, group=group)
            symm_o1 = symm_mem.empty((max_elems_mc,), dtype=torch.bfloat16, device=dev)
            hdl_o1 = symm_mem.rendezvous(symm_o1, group=group)
            mc_p0 = int(hdl_o0.multicast_ptr)
            mc_p1 = int(hdl_o1.multicast_ptr)
            assert mc_p0 != 0 and mc_p1 != 0

            # Shapes: tiny M=3, odd row_packs (144B = 9 packs), 3D, medium, large
            for use_buf, tag_b in ((buf_2s, "2s"), (cg_buf, "3s")):
                for shape in ((3, 64), (32, 72), (8, 4, 128), (64, 7168), (max_m_mc, 7168)):
                    m_mc = shape[0]
                    torch.manual_seed(14000 + rank * 23 + m_mc)
                    x_mc = torch.randn(shape, dtype=torch.bfloat16, device=dev)
                    out_sh = (world_size * m_mc, *shape[1:])
                    ne = x_mc.numel() * world_size
                    o0_v = symm_o0[:ne].view(out_sh)
                    o1_v = symm_o1[:ne].view(out_sh)

                    ref_c = _ref_all_gather(x_mc, world_size)
                    ret0 = lamport_all_gather(x_mc, use_buf, out=o0_v, out_mc_ptr=mc_p0)
                    assert ret0.data_ptr() == o0_v.data_ptr()
                    assert torch.equal(o0_v.view(torch.int16), ref_c.view(torch.int16)), (
                        f"DirectMC contig {tag_b} {shape}"
                    )

                    zz32 = _make_zigzag_pcp_perm(m_mc, world_size, dev, torch.int32)
                    lamport_all_gather(x_mc, use_buf, out=o1_v, dst_row_indices=zz32, out_mc_ptr=mc_p1)
                    assert torch.equal(
                        o1_v.view(torch.int16),
                        _ref_scatter_ag(x_mc, zz32, world_size, is_local=False).view(torch.int16),
                    ), f"DirectMC global i32 {tag_b} {shape}"

                    loc32 = zz32.view(world_size, m_mc)[rank].contiguous()
                    lamport_all_gather(x_mc, use_buf, out=o0_v, dst_row_indices=loc32, out_mc_ptr=mc_p0)
                    assert torch.equal(
                        o0_v.view(torch.int16),
                        _ref_scatter_ag(x_mc, loc32, world_size, is_local=True).view(torch.int16),
                    ), f"DirectMC local i32 {tag_b} {shape}"

                    gen_m = torch.Generator(device=dev)
                    gen_m.manual_seed(7777 + m_mc)
                    rp64 = torch.randperm(world_size * m_mc, generator=gen_m, device=dev, dtype=torch.int64)
                    loc64 = rp64.view(world_size, m_mc)[rank].contiguous()
                    lamport_all_gather(x_mc, use_buf, out=o1_v, dst_row_indices=loc64, out_mc_ptr=mc_p1)
                    assert torch.equal(
                        o1_v.view(torch.int16),
                        _ref_scatter_ag(x_mc, loc64, world_size, is_local=True).view(torch.int16),
                    ), f"DirectMC local i64 {tag_b} {shape}"

            # Strict -0.0 (0x80000000U) bitwise exactness on Path A
            m_sn = 128
            pat_sn = torch.tensor(
                [-0x80000000, 0x00008000, -0x7FFF8000, -0x7FFFFFFF, 0x3F800000, 0x00000000],
                dtype=torch.int32, device=dev,
            )
            sn_u32 = pat_sn.repeat((m_sn * 3584 + pat_sn.numel() - 1) // pat_sn.numel())[: m_sn * 3584]
            x_sn = sn_u32.view(torch.bfloat16).view(m_sn, 7168).contiguous()
            o0_sn = symm_o0[: world_size * m_sn * 7168].view(world_size * m_sn, 7168)
            o1_sn = symm_o1[: world_size * m_sn * 7168].view(world_size * m_sn, 7168)
            lamport_all_gather(x_sn, buf_2s, out=o0_sn, out_mc_ptr=mc_p0)
            assert torch.equal(o0_sn.view(torch.int16), _ref_all_gather(x_sn, world_size).view(torch.int16))
            loc_sn = _make_zigzag_pcp_perm(m_sn, world_size, dev, torch.int32).view(world_size, m_sn)[rank].contiguous()
            lamport_all_gather(x_sn, buf_2s, out=o1_sn, dst_row_indices=loc_sn, out_mc_ptr=mc_p1)
            assert torch.equal(
                o1_sn.view(torch.int16),
                _ref_scatter_ag(x_sn, loc_sn, world_size, is_local=True).view(torch.int16),
            )

            # 30-round ping-pong + CUDA Graph capture/replay interleaving Path A, gemm_rs, Direct & Large AG/RS
            x_pp = torch.randn((max_m_mc, 7168), dtype=torch.bfloat16, device=dev)
            o0_pp = symm_o0[: world_size * max_m_mc * 7168].view(world_size * max_m_mc, 7168)
            o1_pp = symm_o1[: world_size * max_m_mc * 7168].view(world_size * max_m_mc, 7168)
            loc_pp = _make_zigzag_pcp_perm(max_m_mc, world_size, dev, torch.int32).view(world_size, max_m_mc)[rank].contiguous()
            a_grs = torch.randn((world_size * 48, 1536), dtype=torch.bfloat16, device=dev) * (1.0 / (1536 ** 0.5))
            b_grs = torch.randn((7168, 1536), dtype=torch.bfloat16, device=dev)
            out_grs = torch.empty((48, 7168), dtype=torch.bfloat16, device=dev)

            for it in range(30):
                if (it & 1) == 0:
                    lamport_all_gather(x_pp, buf_2s, out=o0_pp, out_mc_ptr=mc_p0)
                else:
                    lamport_all_gather(x_pp, buf_2s, out=o1_pp, dst_row_indices=loc_pp, out_mc_ptr=mc_p1)
            assert torch.equal(o0_pp, _ref_all_gather(x_pp, world_size))
            assert torch.equal(o1_pp, _ref_scatter_ag(x_pp, loc_pp, world_size, is_local=True))

            # Warmup & capture mixed CUDA Graph (Path A ping-pong + gemm_rs on 2s + Direct/Large on 3s)
            lamport_all_gather(x_pp, buf_2s, out=o0_pp, out_mc_ptr=mc_p0)
            gemm_reduce_scatter(a_grs, b_grs, buf_2s, out=out_grs)
            lamport_all_gather(x_pp, cg_buf, out=o1_pp, dst_row_indices=loc_pp, out_mc_ptr=mc_p1)
            lamport_all_gather(x_ag_in, cg_buf, out=out_ag_1)
            lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_1)
            lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_ag_cg)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

            g_mc = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_mc):
                lamport_all_gather(x_pp, buf_2s, out=o0_pp, out_mc_ptr=mc_p0)
                gemm_reduce_scatter(a_grs, b_grs, buf_2s, out=out_grs)
                lamport_all_gather(x_pp, cg_buf, out=o1_pp, dst_row_indices=loc_pp, out_mc_ptr=mc_p1)
                lamport_all_gather(x_ag_in, cg_buf, out=out_ag_1)
                lamport_reduce_scatter(x_rs_in, cg_buf, out=out_rs_1)
                lamport_all_gather(x_big_ag_cg, cg_buf, out=out_big_ag_cg)

            for it in range(20):
                torch.manual_seed(18000 + it * 13 + rank)
                x_pp.copy_(torch.randn_like(x_pp))
                x_ag_in.copy_(torch.randn_like(x_ag_in))
                x_rs_in.copy_(torch.randn_like(x_rs_in) * 0.25)
                x_big_ag_cg.copy_(torch.randn_like(x_big_ag_cg))
                gen_pp = torch.Generator(device=dev)
                gen_pp.manual_seed(22000 + it)
                loc_pp.copy_(
                    torch.randperm(world_size * max_m_mc, generator=gen_pp, device=dev, dtype=torch.int32)
                    .view(world_size, max_m_mc)[rank]
                )
                g_mc.replay()
                if it in (0, 10, 19):
                    assert torch.equal(o0_pp, _ref_all_gather(x_pp, world_size)), f"CG DirectMC contig it={it}"
                    assert torch.equal(
                        o1_pp, _ref_scatter_ag(x_pp, loc_pp, world_size, is_local=True)
                    ), f"CG DirectMC local scatter it={it}"
                    _assert_ag_exact(out_ag_1, _ref_all_gather(x_ag_in, world_size), f"CG DirectMC+DirectAG it={it}")
                    _assert_rs_parity(out_rs_1, _ref_reduce_scatter_fp32(x_rs_in, rank, world_size), f"CG DirectMC+DirectRS it={it}")
                    _assert_ag_exact(out_big_ag_cg, _ref_all_gather(x_big_ag_cg, world_size), f"CG DirectMC+LargeAG it={it}")

            del buf_2s, symm_o0, symm_o1, hdl_o0, hdl_o1

        # 8. max_ctas Eager + CUDA Graph matrix across Direct, Large, and Direct MC paths
        #    (exercises grid-stride Direct AG, local idx gather, Large CTA-count switching + RS
        #    interop, and Direct MC with max_ctas=1/24/32/None).
        x_dir_mc = torch.randn((192, 7168), dtype=torch.bfloat16, device=dev)
        zz_dir = _make_zigzag_pcp_perm(192, world_size, dev, torch.int32)
        loc_dir = zz_dir.view(world_size, 192)[rank].contiguous()
        ref_dir_c = _ref_all_gather(x_dir_mc, world_size)
        ref_dir_g = _ref_scatter_ag(x_dir_mc, zz_dir, world_size, is_local=False)
        ref_dir_l = _ref_scatter_ag(x_dir_mc, loc_dir, world_size, is_local=True)
        for mc in (1, 16, 48):
            _assert_ag_exact(
                lamport_all_gather(x_dir_mc, cg_buf, max_ctas=mc),
                ref_dir_c,
                f"Direct AG max_ctas={mc}",
            )
            _assert_ag_exact(
                lamport_all_gather(x_dir_mc, cg_buf, dst_row_indices=zz_dir, max_ctas=mc),
                ref_dir_g,
                f"Direct AG global scatter max_ctas={mc}",
            )
            _assert_ag_exact(
                lamport_all_gather(x_dir_mc, cg_buf, dst_row_indices=loc_dir, max_ctas=mc),
                ref_dir_l,
                f"Direct AG local scatter max_ctas={mc}",
            )

        # Large AG with max_ctas=24 -> max_ctas=None (96) -> Large RS interop
        t_lg_mcta = 8192 // world_size
        x_lg_mcta = torch.randn((t_lg_mcta, 7168), dtype=torch.bfloat16, device=dev)
        loc_lg_mcta = _make_zigzag_pcp_perm(t_lg_mcta, world_size, dev, torch.int32).view(
            world_size, t_lg_mcta
        )[rank].contiguous()
        for mc in (24, None, 32):
            _assert_ag_exact(
                lamport_all_gather(x_lg_mcta, cg_buf, max_ctas=mc),
                _ref_all_gather(x_lg_mcta, world_size),
                f"Large AG max_ctas={mc}",
            )
            _assert_ag_exact(
                lamport_all_gather(x_lg_mcta, cg_buf, dst_row_indices=loc_lg_mcta, max_ctas=mc),
                _ref_scatter_ag(x_lg_mcta, loc_lg_mcta, world_size, is_local=True),
                f"Large AG local scatter max_ctas={mc}",
            )
        x_rs_after = torch.randn((world_size * t_lg_mcta, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        _assert_rs_parity(
            lamport_reduce_scatter(x_rs_after, cg_buf),
            _ref_reduce_scatter_fp32(x_rs_after, rank, world_size),
            "Large RS after Large AG max_ctas=32",
        )

        if cg_buf.use_multicast:
            import torch.distributed._symmetric_memory as symm_mem

            m_dm = 8192 // world_size
            symm_dm0 = symm_mem.empty((world_size * m_dm * 7168,), dtype=torch.bfloat16, device=dev)
            hdl_dm0 = symm_mem.rendezvous(symm_dm0, group=group)
            symm_dm1 = symm_mem.empty((world_size * m_dm * 7168,), dtype=torch.bfloat16, device=dev)
            hdl_dm1 = symm_mem.rendezvous(symm_dm1, group=group)
            mc_dm0, mc_dm1 = int(hdl_dm0.multicast_ptr), int(hdl_dm1.multicast_ptr)
            o_dm0 = symm_dm0.view(world_size * m_dm, 7168)
            o_dm1 = symm_dm1.view(world_size * m_dm, 7168)
            for mc in (1, 24, 32, None):
                lamport_all_gather(x_lg_mcta, cg_buf, out=o_dm0, out_mc_ptr=mc_dm0, max_ctas=mc)
                assert torch.equal(o_dm0, _ref_all_gather(x_lg_mcta, world_size)), f"DirectMC max_ctas={mc}"
                lamport_all_gather(
                    x_lg_mcta, cg_buf, out=o_dm1, dst_row_indices=loc_lg_mcta, out_mc_ptr=mc_dm1, max_ctas=mc
                )
                assert torch.equal(
                    o_dm1, _ref_scatter_ag(x_lg_mcta, loc_lg_mcta, world_size, is_local=True)
                ), f"DirectMC local scatter max_ctas={mc}"

            # CUDA Graph mixing max_ctas across Direct MC (24), Direct (32), Large (32), and default
            o_dir_cg = torch.empty((world_size * 192, 7168), dtype=torch.bfloat16, device=dev)
            o_lg_cg = torch.empty((world_size * m_dm, 7168), dtype=torch.bfloat16, device=dev)
            lamport_all_gather(x_lg_mcta, cg_buf, out=o_dm0, out_mc_ptr=mc_dm0, max_ctas=24)
            lamport_all_gather(x_dir_mc, cg_buf, out=o_dir_cg, max_ctas=32)
            lamport_all_gather(x_lg_mcta, cg_buf, out=o_lg_cg, max_ctas=32)
            lamport_all_gather(x_lg_mcta, cg_buf, out=o_dm1, dst_row_indices=loc_lg_mcta, out_mc_ptr=mc_dm1, max_ctas=24)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

            g_mcta = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_mcta):
                lamport_all_gather(x_lg_mcta, cg_buf, out=o_dm0, out_mc_ptr=mc_dm0, max_ctas=24)
                lamport_all_gather(x_dir_mc, cg_buf, out=o_dir_cg, max_ctas=32)
                lamport_all_gather(x_lg_mcta, cg_buf, out=o_lg_cg, max_ctas=32)
                lamport_all_gather(
                    x_lg_mcta, cg_buf, out=o_dm1, dst_row_indices=loc_lg_mcta, out_mc_ptr=mc_dm1, max_ctas=24
                )

            for it in range(10):
                torch.manual_seed(29000 + it * 11 + rank)
                x_lg_mcta.copy_(torch.randn_like(x_lg_mcta))
                x_dir_mc.copy_(torch.randn_like(x_dir_mc))
                g_mcta.replay()
                if it in (0, 9):
                    ref_l = _ref_all_gather(x_lg_mcta, world_size)
                    assert torch.equal(o_dm0, ref_l), f"CG max_ctas DirectMC it={it}"
                    _assert_ag_exact(o_dir_cg, _ref_all_gather(x_dir_mc, world_size), f"CG max_ctas Direct it={it}")
                    _assert_ag_exact(o_lg_cg, ref_l, f"CG max_ctas Large it={it}")
                    assert torch.equal(
                        o_dm1, _ref_scatter_ag(x_lg_mcta, loc_lg_mcta, world_size, is_local=True)
                    ), f"CG max_ctas DirectMC scatter it={it}"
            del symm_dm0, symm_dm1, hdl_dm0, hdl_dm1

        # 8b. P0-2 regression: skewed Large -> Direct RS (next_dirty_packs > 0) -> Direct AG/RS
        #     with zero host sync and concurrent GEMM load (previously delayed s>=2 CTAs could
        #     clobber next_local after s=1 let a peer advance into Call 2).
        t_lg_r = 8192 // world_size
        x_lg_rs_r = torch.randn((world_size * t_lg_r, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        o_lg_rs_r = torch.empty((t_lg_r, 7168), dtype=torch.bfloat16, device=dev)
        x_dr_rs_1 = torch.randn((world_size * 128, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        o_dr_rs_1 = torch.empty((128, 7168), dtype=torch.bfloat16, device=dev)
        x_dr_rs_2 = torch.randn((world_size * 128, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        o_dr_rs_2 = torch.empty((128, 7168), dtype=torch.bfloat16, device=dev)
        x_dr_ag_2 = torch.randn((128, 7168), dtype=torch.bfloat16, device=dev)
        o_dr_ag_2 = torch.empty((world_size * 128, 7168), dtype=torch.bfloat16, device=dev)
        ref_dr_rs_1 = _ref_reduce_scatter_fp32(x_dr_rs_1, rank, world_size)
        ref_dr_rs_2 = _ref_reduce_scatter_fp32(x_dr_rs_2, rank, world_size)
        ref_dr_ag_2 = _ref_all_gather(x_dr_ag_2, world_size)
        skew_m = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for it in range(20):
            with torch.cuda.stream(gemm_stream):
                _ = torch.matmul(a_mat, b_mat)
            for _ in range((rank + it) % world_size):
                torch.mm(skew_m, skew_m)
            lamport_reduce_scatter(x_lg_rs_r, cg_buf, out=o_lg_rs_r)
            lamport_reduce_scatter(x_dr_rs_1, cg_buf, out=o_dr_rs_1)
            if (it & 1) == 0:
                lamport_reduce_scatter(x_dr_rs_2, cg_buf, out=o_dr_rs_2)
            else:
                lamport_all_gather(x_dr_ag_2, cg_buf, out=o_dr_ag_2)
        torch.cuda.synchronize(dev)
        _assert_rs_parity(o_dr_rs_1, ref_dr_rs_1, "P0-2 Large->DirectRS Call1")
        _assert_rs_parity(o_dr_rs_2, ref_dr_rs_2, "P0-2 Large->DirectRS->DirectRS Call2")
        _assert_ag_exact(o_dr_ag_2, ref_dr_ag_2, "P0-2 Large->DirectRS->DirectAG Call2")

        # 9. Non-divisible / prime P & non-power-of-2 K matrix (AG, Direct-Scatter, RS + max_ctas)
        for p_pr in (1, 3, 7, 13, 31, 63, 65, 127, 193, 257):
            for k_np2 in (24, 56, 72, 136):  # BF16 row_bytes = 48, 112, 144, 272 (div by 16)
                torch.manual_seed(31000 + p_pr * 19 + k_np2 + rank * 7)
                xp = torch.randn((p_pr, k_np2), dtype=torch.bfloat16, device=dev)
                _assert_ag_exact(
                    lamport_all_gather(xp, cg_buf),
                    _ref_all_gather(xp, world_size),
                    f"prime AG ({p_pr},{k_np2})",
                )
                if p_pr in (1, 7, 63, 193) and k_np2 in (24, 72):
                    g_pr = torch.Generator(device=dev).manual_seed(32000 + p_pr)
                    perm_pr = torch.randperm(world_size * p_pr, generator=g_pr, device=dev, dtype=torch.int32)
                    loc_pr = perm_pr.view(world_size, p_pr)[rank].contiguous()
                    _assert_ag_exact(
                        lamport_all_gather(xp, cg_buf, dst_row_indices=loc_pr),
                        _ref_scatter_ag(xp, loc_pr, world_size, is_local=True),
                        f"prime AG local scatter ({p_pr},{k_np2})",
                    )
                xrs_p = torch.randn((world_size * p_pr, k_np2), dtype=torch.bfloat16, device=dev) * 0.25
                _assert_rs_parity(
                    lamport_reduce_scatter(xrs_p, cg_buf),
                    _ref_reduce_scatter_fp32(xrs_p, rank, world_size),
                    f"prime RS ({p_pr},{k_np2})",
                )

        # 9b. lamport_reduce_scatter max_ctas (Direct & Large) + mismatched 16B/32B alignment across ranks
        x_rs_mcta = torch.randn((world_size * 192, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        ref_rs_mcta = _ref_reduce_scatter_fp32(x_rs_mcta, rank, world_size)
        for mc in (1, 16, 48, None):
            _assert_rs_parity(
                lamport_reduce_scatter(x_rs_mcta, cg_buf, max_ctas=mc),
                ref_rs_mcta,
                f"Direct RS max_ctas={mc}",
            )
        t_rs_lg = 8192 // world_size
        x_rs_lg_m = torch.randn((world_size * t_rs_lg, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        ref_rs_lg_m = _ref_reduce_scatter_fp32(x_rs_lg_m, rank, world_size)
        for mc in (16, 32, None):
            _assert_rs_parity(
                lamport_reduce_scatter(x_rs_lg_m, cg_buf, max_ctas=mc),
                ref_rs_lg_m,
                f"Large RS max_ctas={mc}",
            )
        # Mismatched 16B vs 32B pointer alignment across ranks for Direct RS
        raw_rs = torch.randn((world_size * 64 * 7168 + 64,), dtype=torch.bfloat16, device=dev) * 0.25
        rs_off = ((16 - (raw_rs.data_ptr() % 32)) % 32) // 2 if (rank % 2 == 0) else ((32 - (raw_rs.data_ptr() % 32)) % 32) // 2
        x_rs_al = raw_rs[rs_off : rs_off + world_size * 64 * 7168].view(world_size * 64, 7168)
        _assert_rs_parity(
            lamport_reduce_scatter(x_rs_al, cg_buf, max_ctas=16),
            _ref_reduce_scatter_fp32(x_rs_al, rank, world_size),
            "Direct RS mismatched 16B/32B alignment",
        )

        # 9c. Direct(stage 2) -> Large MC (num_rows < 96 and >= 96) -> Direct(stage 2) stress (Bug 1)
        #     Also verifies immediate non-default stream use right after create_lamport_comm_buffer (Bug 6).
        s2_stream = torch.cuda.Stream(device=dev)
        s2_buf = create_lamport_comm_buffer(group, stage_bytes=2 * 1024 * 1024, device=dev, use_multicast=True)
        x_d_s2 = torch.randn((16, 7168), dtype=torch.bfloat16, device=dev)  # 1.75 MiB <= 2 MiB (Direct)
        x_l_lt96 = torch.randn((48, 7168), dtype=torch.bfloat16, device=dev)  # 5.25 MiB > 2 MiB, num_rows=48 < 96
        x_l_ge96 = torch.randn((128, 7168), dtype=torch.bfloat16, device=dev)  # 14 MiB > 2 MiB, num_rows=128 >= 96
        p_lt96 = _make_zigzag_pcp_perm(48, world_size, dev, torch.int32)
        p_ge96 = _make_zigzag_pcp_perm(128, world_size, dev, torch.int32)
        ref_d_s2 = _ref_all_gather(x_d_s2, world_size)
        ref_lt96 = _ref_scatter_ag(x_l_lt96, p_lt96, world_size, is_local=False)
        ref_ge96 = _ref_scatter_ag(x_l_ge96, p_ge96, world_size, is_local=False)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        with torch.cuda.stream(s2_stream):
            for it in range(25):
                # 3 Direct calls ensure stage 2 is dirtied right before Large MC
                _ = lamport_all_gather(x_d_s2, s2_buf)
                _ = lamport_all_gather(x_d_s2, s2_buf)
                _ = lamport_all_gather(x_d_s2, s2_buf)
                if (it & 1) == 0:
                    o_lg_chk = lamport_all_gather(x_l_lt96, s2_buf, dst_row_indices=p_lt96)
                else:
                    o_lg_chk = lamport_all_gather(x_l_ge96, s2_buf, dst_row_indices=p_ge96)
                o_d_after = lamport_all_gather(x_d_s2, s2_buf)
        torch.cuda.synchronize(dev)
        _assert_ag_exact(o_lg_chk, ref_lt96, "Direct(s2)->LargeMC(num_rows<96)")
        _assert_ag_exact(o_d_after, ref_d_s2, "Direct(s2)->LargeMC->Direct(s2)")
        del s2_buf

        # 9d. Multi-slot Direct MC AG barrier_slot in 0..7 + concurrent 2-stream Direct MC (Bug 5)
        if cg_buf.use_multicast:
            import torch.distributed._symmetric_memory as symm_mem

            m_bs = 64
            s_bs0 = symm_mem.empty((world_size * m_bs * 7168,), dtype=torch.bfloat16, device=dev)
            h_bs0 = symm_mem.rendezvous(s_bs0, group=group)
            s_bs1 = symm_mem.empty((world_size * m_bs * 7168,), dtype=torch.bfloat16, device=dev)
            h_bs1 = symm_mem.rendezvous(s_bs1, group=group)
            mc_bs0, mc_bs1 = int(h_bs0.multicast_ptr), int(h_bs1.multicast_ptr)
            o_bs0 = s_bs0.view(world_size * m_bs, 7168)
            o_bs1 = s_bs1.view(world_size * m_bs, 7168)
            x_bs0 = torch.randn((m_bs, 7168), dtype=torch.bfloat16, device=dev)
            x_bs1 = torch.randn((m_bs, 7168), dtype=torch.bfloat16, device=dev)
            ref_bs0 = _ref_all_gather(x_bs0, world_size)
            ref_bs1 = _ref_all_gather(x_bs1, world_size)
            for slot in range(8):
                o_bs0.zero_()
                torch.cuda.synchronize(dev)
                dist.barrier(group=group)
                lamport_all_gather(x_bs0, cg_buf, out=o_bs0, out_mc_ptr=mc_bs0, barrier_slot=slot)
                assert torch.equal(o_bs0, ref_bs0), f"DirectMC barrier_slot={slot}"
            st_a = torch.cuda.Stream(device=dev)
            st_b = torch.cuda.Stream(device=dev)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            for _ in range(15):
                with torch.cuda.stream(st_a):
                    lamport_all_gather(x_bs0, cg_buf, out=o_bs0, out_mc_ptr=mc_bs0, max_ctas=32, barrier_slot=1)
                with torch.cuda.stream(st_b):
                    lamport_all_gather(x_bs1, cg_buf, out=o_bs1, out_mc_ptr=mc_bs1, max_ctas=32, barrier_slot=2)
            torch.cuda.synchronize(dev)
            assert torch.equal(o_bs0, ref_bs0), "Concurrent DirectMC slot=1"
            assert torch.equal(o_bs1, ref_bs1), "Concurrent DirectMC slot=2"
            del s_bs0, s_bs1, h_bs0, h_bs1

        # 9e. High-priority aux_stream (priority=-1) SM-contention hang stress for Direct RS (Bug 3):
        #     (a) Throttled Direct RS (max_ctas=32) + cooperative mxfp8_gemm_rs (max_ctas=112) with
        #         opposite rank skew (sum <= SM count, zero deadlock).
        #     (b) Unthrottled Direct RS (P=512/1024) + heavy GEMM + mxfp8_gemm_rs (max_ctas=112) on hi_stream.
        from laoyao_ops import mxfp8_gemm_reduce_scatter, mxfp8_quant

        hi_stream = torch.cuda.Stream(device=dev, priority=-1)
        main_stream = torch.cuda.current_stream(dev)
        ev_hi_s, ev_hi_e = torch.cuda.Event(), torch.cuda.Event()
        aux_rs_buf = create_lamport_comm_buffer(group, stage_bytes=32 * 1024 * 1024, device=dev)
        a_hi_q, a_hi_sf = mxfp8_quant(
            torch.randn((world_size * 192, 2048), dtype=torch.bfloat16, device=dev) * 0.05, swizzled=True
        )
        b_hi_q, b_hi_sf = mxfp8_quant(
            torch.randn((7168, 2048), dtype=torch.bfloat16, device=dev) * 0.05, swizzled=True
        )
        out_hi_aux = torch.empty((192, 7168), dtype=torch.bfloat16, device=dev)
        big_a_hi = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        big_b_hi = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        big_c_hi = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
        p_rs_hi = 512 if world_size == 8 else 1024
        x_rs_hi = torch.randn((world_size * p_rs_hi, 7168), dtype=torch.bfloat16, device=dev) * 0.1
        out_rs_hi = torch.empty((p_rs_hi, 7168), dtype=torch.bfloat16, device=dev)
        ref_rs_hi = _ref_reduce_scatter_fp32(x_rs_hi, rank, world_size)
        lamport_reduce_scatter(x_rs_hi, cg_buf, out=out_rs_hi, max_ctas=32)
        mxfp8_gemm_reduce_scatter(a_hi_q, a_hi_sf, b_hi_q, b_hi_sf, aux_rs_buf, out=out_hi_aux, max_ctas=112)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for _ in range(15):
            ev_hi_s.record(main_stream)
            hi_stream.wait_event(ev_hi_s)
            with torch.cuda.stream(hi_stream):
                if (rank % 2) == 0:
                    torch.cuda._sleep(250_000)
                mxfp8_gemm_reduce_scatter(a_hi_q, a_hi_sf, b_hi_q, b_hi_sf, aux_rs_buf, out=out_hi_aux, max_ctas=112)
                ev_hi_e.record(hi_stream)
            if (rank % 2) == 1:
                torch.cuda._sleep(250_000)
            lamport_reduce_scatter(x_rs_hi, cg_buf, out=out_rs_hi, max_ctas=32)
            main_stream.wait_event(ev_hi_e)
        for _ in range(15):
            ev_hi_s.record(main_stream)
            hi_stream.wait_event(ev_hi_s)
            with torch.cuda.stream(hi_stream):
                torch.mm(big_a_hi, big_b_hi, out=big_c_hi)
                torch.mm(big_a_hi, big_b_hi, out=big_c_hi)
                ev_hi_e.record(hi_stream)
            lamport_reduce_scatter(x_rs_hi, cg_buf, out=out_rs_hi)
            main_stream.wait_event(ev_hi_e)
        torch.cuda.synchronize(dev)
        _assert_rs_parity(out_rs_hi, ref_rs_hi, "Direct RS high-priority aux_stream SM-contention")
        del aux_rs_buf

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

        for t_ep in (6, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1152, 2304, 4096):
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

        # Direct-Scatter AG vs AG + index_select (KDA PCP 469MB & Weight-AG 264MB & Medium)
        if rank == 0:
            print(
                f"\n=== Fused Direct-Scatter AG vs (AG + index_select) (world_size={world_size}, H={h} BF16) ==="
            )
            print(
                f"{'t_ep':>5} | {'Total MB':>8} | {'Fused [W*P]':>11} | {'Fused [P]':>10} | "
                f"{'AG+idxSel':>10} | {'NCCL+idxSel':>11} | {'vs NCCL+idx':>11}"
            )
            print("-" * 82)
        for t_sc in (128, 512, 1024, 2048, 2304, 4096):
            x_sc = torch.randn((t_sc, h), dtype=torch.bfloat16, device=dev)
            out_sc = torch.empty((world_size * t_sc, h), dtype=torch.bfloat16, device=dev)
            out_sc2 = torch.empty_like(out_sc)
            perm_g = _make_zigzag_pcp_perm(t_sc, world_size, dev, torch.int32)
            perm_l = perm_g.view(world_size, t_sc)[rank].contiguous()
            restore_i64 = perm_g.to(torch.int64)
            _ALL_GATHER_FN(out_sc, x_sc, group=group)
            torch.cuda.synchronize(dev)
            iters = 20 if t_sc <= 512 else 15
            t_fused_g = _bench_cuda_graph(
                lambda: lamport_all_gather(x_sc, buf, out=out_sc, dst_row_indices=perm_g),
                6, iters, dev, group,
            )
            t_fused_l = _bench_cuda_graph(
                lambda: lamport_all_gather(x_sc, buf, out=out_sc, dst_row_indices=perm_l),
                6, iters, dev, group,
            )
            t_ag_idx = _bench_cuda_graph(
                lambda: (
                    lamport_all_gather(x_sc, buf, out=out_sc),
                    torch.index_select(out_sc, 0, restore_i64, out=out_sc2),
                ),
                6, iters, dev, group,
            )
            t_nccl_idx = _bench_cuda_graph(
                lambda: (
                    _ALL_GATHER_FN(out_sc, x_sc, group=group),
                    torch.index_select(out_sc, 0, restore_i64, out=out_sc2),
                ),
                6, iters, dev, group,
            )
            if rank == 0:
                tot_mb = out_sc.nbytes / 1e6
                print(
                    f"{t_sc:>5} | {tot_mb:>8.2f} | {t_fused_g:>8.2f} us | {t_fused_l:>7.2f} us | "
                    f"{t_ag_idx:>7.2f} us | {t_nccl_idx:>8.2f} us | {t_nccl_idx/t_fused_g:>10.2f}x"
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
