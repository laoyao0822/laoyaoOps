"""Tests & benchmarks for Blackwell SM100/SM103 Native Joint MXFP8 AllGather.

Run single-GPU contract tests via pytest:
    pytest -v tests/test_lamport_ag_mxfp8.py

Run multi-GPU distributed correctness tests (world_size in {2, 4, 6, 8}):
    torchrun --nproc_per_node=8 tests/test_lamport_ag_mxfp8.py --distributed

Run 8-GPU head-to-head benchmark vs BF16 lamport_all_gather + mxfp8_quant (K=7168):
    torchrun --nproc_per_node=8 tests/test_lamport_ag_mxfp8.py --bench
"""

from __future__ import annotations

import argparse
import os
import sys

import pytest
import torch
import torch.distributed as dist

from laoyao_ops import (
    LamportCommBuffer,
    create_lamport_comm_buffer,
    gemm_reduce_scatter,
    lamport_all_gather,
    lamport_reduce_scatter,
    mxfp8_gemm_reduce_scatter,
    mxfp8_quant,
    mxfp8_swizzled_scale_shape,
)
from laoyao_ops.api._lamport_mxfp8 import lamport_all_gather_mxfp8
from laoyao_ops.kernels.ref.basic import _swizzle_ue8m0_32_4_4_ref


def _dummy_buf(
    dev: torch.device,
    world_size: int = 8,
    stage_bytes: int = 1024 * 1024,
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


def test_lamport_ag_mxfp8_zero_cutlass() -> None:
    assert callable(lamport_all_gather_mxfp8)
    assert "cutlass" not in sys.modules


def test_lamport_ag_mxfp8_fail_fast_contracts() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda", torch.cuda.current_device())
    buf = _dummy_buf(dev, world_size=8, stage_bytes=1024 * 1024)

    x_q = torch.zeros((4, 128), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    x_sf = torch.zeros((4, 4), dtype=torch.uint8, device=dev)

    # Bad comm_buf / swizzled
    with pytest.raises(ValueError, match="LamportCommBuffer"):
        lamport_all_gather_mxfp8(x_q, x_sf, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="swizzled"):
        lamport_all_gather_mxfp8(x_q, x_sf, buf, swizzled=1)  # type: ignore[arg-type]

    # Bad x_q: CPU, wrong dtype, wrong ndim, non-contiguous, K%32!=0, unaligned
    with pytest.raises(ValueError, match="CUDA float8_e4m3fn"):
        lamport_all_gather_mxfp8(x_q.cpu(), x_sf, buf)
    with pytest.raises(ValueError, match="CUDA float8_e4m3fn"):
        lamport_all_gather_mxfp8(torch.zeros((4, 128), dtype=torch.bfloat16, device=dev), x_sf, buf)
    with pytest.raises(ValueError, match="contiguous 2D"):
        lamport_all_gather_mxfp8(x_q.view(2, 2, 128), x_sf, buf)
    with pytest.raises(ValueError, match="contiguous 2D"):
        lamport_all_gather_mxfp8(
            torch.zeros((128, 4), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn).t(),
            x_sf,
            buf,
        )
    with pytest.raises(ValueError, match="multiple of 32"):
        lamport_all_gather_mxfp8(
            torch.zeros((4, 48), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),
            torch.zeros((4, 1), dtype=torch.uint8, device=dev),
            buf,
        )
    unaligned_q = torch.zeros((4 * 128 + 16,), dtype=torch.uint8, device=dev)[1 : 1 + 4 * 128].view(
        4, 128
    ).view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="16-byte aligned"):
        lamport_all_gather_mxfp8(unaligned_q, x_sf, buf)

    # Bad x_sf: CPU, wrong dtype, wrong shape, non-contiguous
    with pytest.raises(ValueError, match="x_sf must be"):
        lamport_all_gather_mxfp8(x_q, x_sf.cpu(), buf)
    with pytest.raises(ValueError, match="x_sf must be"):
        lamport_all_gather_mxfp8(x_q, torch.zeros((4, 4), dtype=torch.float32, device=dev), buf)
    with pytest.raises(ValueError, match="x_sf must be contiguous 2D"):
        lamport_all_gather_mxfp8(x_q, torch.zeros((4, 8), dtype=torch.uint8, device=dev), buf)
    with pytest.raises(ValueError, match="x_sf must be contiguous 2D"):
        lamport_all_gather_mxfp8(x_q, torch.zeros((4, 4), dtype=torch.uint8, device=dev).t(), buf)

    # Bad out_q / out_sf / alignment / overlap
    with pytest.raises(ValueError, match="out_q must be"):
        lamport_all_gather_mxfp8(
            x_q,
            x_sf,
            buf,
            out_q=torch.empty((16, 128), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),
        )
    with pytest.raises(ValueError, match="out_sf must be"):
        lamport_all_gather_mxfp8(
            x_q,
            x_sf,
            buf,
            swizzled=True,
            out_sf=torch.empty((32, 4), dtype=torch.uint8, device=dev),
        )
    with pytest.raises(ValueError, match="out_sf must be"):
        lamport_all_gather_mxfp8(
            x_q,
            x_sf,
            buf,
            swizzled=False,
            out_sf=torch.empty((128, 4), dtype=torch.uint8, device=dev),
        )
    unaligned_sf = torch.zeros((128 * 4 + 16,), dtype=torch.uint8, device=dev)[1 : 1 + 128 * 4]
    with pytest.raises(ValueError, match="16-byte aligned"):
        lamport_all_gather_mxfp8(x_q, x_sf, buf, swizzled=True, out_sf=unaligned_sf)

    # Bad dst_row_indices
    with pytest.raises(ValueError, match="CUDA tensor"):
        lamport_all_gather_mxfp8(x_q, x_sf, buf, dst_row_indices=torch.arange(32, dtype=torch.int32))
    with pytest.raises(ValueError, match="int32 or int64"):
        lamport_all_gather_mxfp8(
            x_q, x_sf, buf, dst_row_indices=torch.arange(32, dtype=torch.float32, device=dev)
        )
    with pytest.raises(ValueError, match="contiguous"):
        lamport_all_gather_mxfp8(
            x_q, x_sf, buf, dst_row_indices=torch.arange(64, dtype=torch.int32, device=dev)[::2]
        )
    with pytest.raises(ValueError, match="shape"):
        lamport_all_gather_mxfp8(
            x_q, x_sf, buf, dst_row_indices=torch.arange(16, dtype=torch.int32, device=dev)
        )

    # Tiny stage_bytes too small to hold 1 MXFP8 row per rank
    tiny_buf = _dummy_buf(dev, world_size=8, stage_bytes=256)
    with pytest.raises(ValueError, match="stage_bytes"):
        lamport_all_gather_mxfp8(x_q, x_sf, tiny_buf)

    # num_stages=2 & Path A (out_q_mc_ptr / out_sf_mc_ptr) fail-fast contracts
    buf_2s = _dummy_buf(dev, world_size=8, stage_bytes=1024 * 1024, num_stages=2, mc_base=0x10000)
    out_q_mc_t = torch.empty((32, 128), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    out_sf_mc_t = torch.empty((128, 4), dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="num_stages == 3"):
        lamport_all_gather_mxfp8(x_q, x_sf, buf_2s)
    with pytest.raises(ValueError, match="both be provided"):
        lamport_all_gather_mxfp8(
            x_q, x_sf, buf_2s, out_q=out_q_mc_t, out_sf=out_sf_mc_t, out_q_mc_ptr=0x20000
        )
    with pytest.raises(ValueError, match="both be provided"):
        lamport_all_gather_mxfp8(
            x_q, x_sf, buf_2s, out_q=out_q_mc_t, out_sf=out_sf_mc_t, out_sf_mc_ptr=0x30000
        )
    for bad_ptr in (True, 0, -16, 0x20008, "0x20000"):
        with pytest.raises(ValueError, match="out_q_mc_ptr"):
            lamport_all_gather_mxfp8(
                x_q, x_sf, buf_2s, out_q=out_q_mc_t, out_sf=out_sf_mc_t,
                out_q_mc_ptr=bad_ptr, out_sf_mc_ptr=0x30000,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="out_sf_mc_ptr"):
            lamport_all_gather_mxfp8(
                x_q, x_sf, buf_2s, out_q=out_q_mc_t, out_sf=out_sf_mc_t,
                out_q_mc_ptr=0x20000, out_sf_mc_ptr=bad_ptr,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="out_q and out_sf must both be provided"):
        lamport_all_gather_mxfp8(
            x_q, x_sf, buf_2s, out_q=out_q_mc_t, out_q_mc_ptr=0x20000, out_sf_mc_ptr=0x30000
        )
    with pytest.raises(ValueError, match="mc_base != 0"):
        lamport_all_gather_mxfp8(
            x_q, x_sf, buf, out_q=out_q_mc_t, out_sf=out_sf_mc_t,
            out_q_mc_ptr=0x20000, out_sf_mc_ptr=0x30000,
        )

    # Empty P=0 early return (Path B & Path A on num_stages=2, swizzled=True/False, dst_row_indices)
    eq = torch.empty((0, 128), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    esf = torch.empty((0, 4), dtype=torch.uint8, device=dev)
    oq_s, osf_s = lamport_all_gather_mxfp8(eq, esf, buf, swizzled=True)
    assert oq_s.shape == (0, 128) and oq_s.dtype == torch.float8_e4m3fn
    assert osf_s.shape == (0, 4) and osf_s.dtype == torch.uint8
    oq_l, osf_l = lamport_all_gather_mxfp8(eq, esf, buf, swizzled=False)
    assert oq_l.shape == (0, 128) and osf_l.shape == (0, 4)
    oq_mc0, osf_mc0 = lamport_all_gather_mxfp8(
        eq, esf, buf_2s, swizzled=True, out_q=oq_s, out_sf=osf_s,
        out_q_mc_ptr=0x20000, out_sf_mc_ptr=0x30000, max_ctas=24,
    )
    assert oq_mc0.shape == (0, 128) and osf_mc0.shape == (0, 4)

    # max_ctas & barrier_slot fail-fast contracts
    for bad_mcta in (0, -1, -16, True, False, 2.5, "32"):
        with pytest.raises(ValueError, match="max_ctas"):
            lamport_all_gather_mxfp8(x_q, x_sf, buf, max_ctas=bad_mcta)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_ctas"):
            lamport_all_gather_mxfp8(
                x_q, x_sf, buf_2s, out_q=out_q_mc_t, out_sf=out_sf_mc_t,
                out_q_mc_ptr=0x20000, out_sf_mc_ptr=0x30000, max_ctas=bad_mcta,  # type: ignore[arg-type]
            )
    for bad_slot in (-1, 8, 16, True, False, 1.0, "0"):
        with pytest.raises(ValueError, match="barrier_slot"):
            lamport_all_gather_mxfp8(
                x_q, x_sf, buf_2s, out_q=out_q_mc_t, out_sf=out_sf_mc_t,
                out_q_mc_ptr=0x20000, out_sf_mc_ptr=0x30000, barrier_slot=bad_slot,  # type: ignore[arg-type]
            )
    oq_m0, osf_m0 = lamport_all_gather_mxfp8(eq, esf, buf, swizzled=True, max_ctas=16, barrier_slot=7)
    assert oq_m0.shape == (0, 128) and osf_m0.shape == (0, 4)
    for idx_dt in (torch.int32, torch.int64):
        for idx_sh in ((0,), (8, 0)):
            oq_i, osf_i = lamport_all_gather_mxfp8(
                eq, esf, buf, dst_row_indices=torch.empty(idx_sh, dtype=idx_dt, device=dev)
            )
            assert oq_i.shape == (0, 128) and osf_i.shape == (0, 4)


# ---------------------------------------------------------------------------
# Distributed Multi-GPU Tests & Benchmarks (torchrun --nproc_per_node=2/4/6/8)
# ---------------------------------------------------------------------------

_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)


def _make_zigzag_pcp_perm(
    m_local: int, world_size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    half = m_local // 2
    rem = m_local - half
    perm = torch.empty((world_size, m_local), dtype=torch.int64, device="cpu")
    for r in range(world_size):
        if half > 0:
            perm[r, :half] = torch.arange(r * half, (r + 1) * half, dtype=torch.int64)
        base2 = world_size * half + (world_size - 1 - r) * rem
        perm[r, half:] = torch.arange(base2, base2 + rem, dtype=torch.int64)
    return perm.view(-1).to(device=device, dtype=dtype).contiguous()


def _ref_ag_mxfp8(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    world_size: int,
    *,
    swizzled: bool,
    dst_row_indices: torch.Tensor | None = None,
    is_local_idx: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    p, k = x_q.shape
    g = x_sf.shape[1]
    dev = x_q.device
    q_all = torch.empty((world_size * p, k), dtype=torch.uint8, device=dev)
    sf_all = torch.empty((world_size * p, g), dtype=torch.uint8, device=dev)
    _ALL_GATHER_FN(q_all, x_q.view(torch.uint8))
    _ALL_GATHER_FN(sf_all, x_sf.view(torch.uint8))

    if dst_row_indices is not None:
        if is_local_idx:
            full_idx = torch.empty(
                (world_size * p,), dtype=dst_row_indices.dtype, device=dev
            )
            _ALL_GATHER_FN(full_idx, dst_row_indices)
        else:
            full_idx = dst_row_indices.reshape(-1)
        idx64 = full_idx.to(torch.int64)
        q_sc = torch.empty_like(q_all)
        sf_sc = torch.empty_like(sf_all)
        q_sc[idx64] = q_all
        sf_sc[idx64] = sf_all
        q_all, sf_all = q_sc, sf_sc

    out_sf = _swizzle_ue8m0_32_4_4_ref(sf_all) if swizzled else sf_all
    return q_all.view(torch.float8_e4m3fn), out_sf


def _assert_mxfp8_exact(
    got_q: torch.Tensor,
    got_sf: torch.Tensor,
    ref_q: torch.Tensor,
    ref_sf: torch.Tensor,
    label: str,
) -> None:
    assert got_q.dtype == torch.float8_e4m3fn and got_q.shape == ref_q.shape, (
        f"{label}: out_q meta mismatch {got_q.shape}/{got_q.dtype} vs {ref_q.shape}"
    )
    assert got_sf.shape == ref_sf.shape, (
        f"{label}: out_sf shape mismatch {got_sf.shape} vs {ref_sf.shape}"
    )
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)), (
        f"{label}: out_q bit mismatch "
        f"({(got_q.view(torch.uint8) != ref_q.view(torch.uint8)).sum().item()} bytes)"
    )
    assert torch.equal(got_sf.view(torch.uint8), ref_sf.view(torch.uint8)), (
        f"{label}: out_sf bit mismatch "
        f"({(got_sf.view(torch.uint8) != ref_sf.view(torch.uint8)).sum().item()} bytes)"
    )


def _make_mxfp8_inputs(
    p: int, k: int, rank: int, seed: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed + rank * 97)
    x_bf16 = torch.randn((p, k), dtype=torch.bfloat16, device=dev) * 2.5
    if p > 0:
        x_bf16[0, :32] = 0.0  # ensure sf == 0 group is exercised
    return mxfp8_quant(x_bf16, swizzled=False)


def _run_distributed_tests() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD
        e8m0_dt = getattr(torch, "float8_e8m0fnu", None)

        for use_mc in (True, False):
            buf = create_lamport_comm_buffer(
                group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=use_mc
            )

            # 1. Direct path: diverse (P, K) covering G not div by 4/16, W*P not div by 128, Decode shapes
            direct_shapes = [
                (1, 32),
                (3, 64),
                (5, 96),
                (7, 160),
                (6, 7168),
                (19, 3072),
                (48, 7168),
                (96, 3584),
                (212, 7168),
                (288, 7168),
            ]
            for p, k in direct_shapes:
                x_q, x_sf = _make_mxfp8_inputs(p, k, rank, 1000 + p * 17 + k, dev)
                for sw in (True, False):
                    ref_q, ref_sf = _ref_ag_mxfp8(x_q, x_sf, world_size, swizzled=sw)
                    # Auto-allocated outputs
                    got_q, got_sf = lamport_all_gather_mxfp8(x_q, x_sf, buf, swizzled=sw)
                    _assert_mxfp8_exact(got_q, got_sf, ref_q, ref_sf, f"direct mc={use_mc} sw={sw} ({p},{k})")

                    # Pre-allocated poisoned out_sf (0xAB) to prove in-kernel padding zeroing
                    out_q_pre = torch.full((world_size * p, k), 0xCD, dtype=torch.uint8, device=dev).view(
                        torch.float8_e4m3fn
                    )
                    if sw:
                        pm, pg = mxfp8_swizzled_scale_shape(world_size * p, k)
                        out_sf_pre = torch.full((pm, pg), 0xAB, dtype=torch.uint8, device=dev)
                    else:
                        out_sf_pre = torch.full((world_size * p, k // 32), 0xAB, dtype=torch.uint8, device=dev)
                    rq, rsf = lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=sw, out_q=out_q_pre, out_sf=out_sf_pre
                    )
                    assert rq.data_ptr() == out_q_pre.data_ptr() and rsf.data_ptr() == out_sf_pre.data_ptr()
                    _assert_mxfp8_exact(
                        out_q_pre, out_sf_pre, ref_q, ref_sf, f"direct_pre mc={use_mc} sw={sw} ({p},{k})"
                    )

                # 1D flat swizzled out_sf + float8_e8m0fnu dtype test
                if p in (7, 212) and e8m0_dt is not None:
                    pm, pg = mxfp8_swizzled_scale_shape(world_size * p, k)
                    out_sf_1d = torch.full((pm * pg,), 0xAB, dtype=e8m0_dt, device=dev)
                    ref_q, ref_sf = _ref_ag_mxfp8(x_q, x_sf, world_size, swizzled=True)
                    got_q, got_sf = lamport_all_gather_mxfp8(
                        x_q, x_sf.view(e8m0_dt), buf, swizzled=True, out_sf=out_sf_1d
                    )
                    assert got_sf.dtype == e8m0_dt and got_sf.shape == (pm * pg,)
                    _assert_mxfp8_exact(
                        got_q, got_sf.view(pm, pg), ref_q, ref_sf, f"e8m0_1d mc={use_mc} ({p},{k})"
                    )
                    # Auto-alloc preserves float8_e8m0fnu
                    got_q2, got_sf2 = lamport_all_gather_mxfp8(
                        x_q, x_sf.view(e8m0_dt), buf, swizzled=True
                    )
                    assert got_sf2.dtype == e8m0_dt
                    _assert_mxfp8_exact(
                        got_q2, got_sf2, ref_q, ref_sf, f"e8m0_auto mc={use_mc} ({p},{k})"
                    )

            # 2. Sentinel & UE8M0 torture test (Direct path):
            #    0x80000000 in BOTH x_q ([+0,+0,+0,-0]) AND x_sf ([0,0,0,128]), plus all values 0..254!
            p_st, k_st = 16, 256
            g_st = k_st // 32
            q_pat = torch.tensor(
                [
                    0x00, 0x00, 0x00, 0x80,  # 0x80000000: [+0,+0,+0,-0]
                    0x80, 0x00, 0x00, 0x00,
                    0x80, 0x80, 0x80, 0x80,
                    0x00, 0x00, 0x00, 0x00,
                    0x7E, 0xFE, 0x7E, 0xFE,  # +-448.0
                    0x01, 0x81, 0x7E, 0x00,
                    0xFF, 0xFF, 0xFF, 0x7F,  # 0x7FFFFFFF (partial NaN)
                    0x00, 0x00, 0x00, 0xFF,  # 0xFF000000
                ],
                dtype=torch.uint8,
                device=dev,
            )
            x_q_st = q_pat.repeat((p_st * k_st) // q_pat.numel()).view(p_st, k_st).contiguous()
            x_q_st = x_q_st.view(torch.float8_e4m3fn)
            sf_vals = torch.arange(p_st * g_st, dtype=torch.int64, device=dev) % 255
            sf_vals = sf_vals.to(torch.uint8).view(p_st, g_st).contiguous()
            # Explicitly inject [0, 0, 0, 128] (0x80000000U!), [0, 0, 0, 0], [254, 254, 254, 254]
            sf_vals[0, 0:4] = torch.tensor([0, 0, 0, 128], dtype=torch.uint8, device=dev)
            sf_vals[1, 0:4] = torch.tensor([128, 0, 0, 0], dtype=torch.uint8, device=dev)
            sf_vals[2, 0:4] = torch.tensor([254, 254, 254, 254], dtype=torch.uint8, device=dev)
            sf_vals[3, 0:4] = torch.tensor([0, 0, 0, 0], dtype=torch.uint8, device=dev)
            sf_vals[4, 4:8] = torch.tensor([0, 0, 0, 128], dtype=torch.uint8, device=dev)
            if rank % 2 == 1:
                sf_vals = sf_vals.flip(0).contiguous()
            for sw in (True, False):
                ref_q, ref_sf = _ref_ag_mxfp8(x_q_st, sf_vals, world_size, swizzled=sw)
                got_q, got_sf = lamport_all_gather_mxfp8(x_q_st, sf_vals, buf, swizzled=sw)
                _assert_mxfp8_exact(
                    got_q, got_sf, ref_q, ref_sf, f"sentinel_torture mc={use_mc} sw={sw}"
                )

            # All-NaN word (0xFFFFFFFF) safety & exact value/scale check (Direct encodes 0xFFFFFFFF ->
            # 0x7FFFFFFF across peers while preserving FP8 NaN semantics, own rank stays 0xFFFFFFFF;
            # G=2 sf packs have upper bytes 0x0000 so sf stays bit-exact 0xFF).
            nan_q = torch.full((4, 64), 0xFF, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            nan_sf = torch.full((4, 2), 0xFF, dtype=torch.uint8, device=dev)
            got_nq, got_nsf = lamport_all_gather_mxfp8(nan_q, nan_sf, buf, swizzled=False)
            assert got_nq.shape == (world_size * 4, 64) and got_nsf.shape == (world_size * 4, 2)
            assert torch.isnan(got_nq.float()).all(), f"All-NaN Q must remain NaN everywhere (mc={use_mc})"
            got_nq_u32 = got_nq.view(torch.uint8).view(world_size, 4, 16, 4)
            exp_nq_u8 = torch.tensor([0xFF, 0xFF, 0xFF, 0x7F], dtype=torch.uint8, device=dev).expand(
                world_size, 4, 16, 4
            ).clone()
            exp_nq_u8[rank, :, :, 3] = 0xFF
            assert torch.equal(got_nq_u32, exp_nq_u8), f"All-NaN Q exact bytes mismatch (mc={use_mc})"
            assert torch.equal(got_nsf, torch.full_like(got_nsf, 0xFF)), (
                f"All-NaN SF (G=2) exact bytes mismatch (mc={use_mc})"
            )

            # 3. Direct-Scatter (Direct path): global 1D/2D & local 1D, int32 & int64, swizzled True/False
            #    (48, 32) also exercises >16 rows/CTA (non-SMEM fused local-idx path) and G=1!
            for p_sc, k_sc in ((3, 64), (48, 32), (17, 160), (48, 7168), (212, 7168)):
                x_q, x_sf = _make_mxfp8_inputs(p_sc, k_sc, rank, 3000 + p_sc, dev)
                gen = torch.Generator(device=dev)
                gen.manual_seed(4200 + p_sc)
                perm_rand = torch.randperm(world_size * p_sc, generator=gen, device=dev, dtype=torch.int64)
                perm_zz = _make_zigzag_pcp_perm(p_sc, world_size, dev, torch.int32)
                for sw in (True, False):
                    for idx_dt, perm in ((torch.int32, perm_zz), (torch.int64, perm_rand)):
                        # Global 1D / 2D
                        perm_arg = perm.view(world_size, p_sc) if idx_dt == torch.int64 else perm
                        ref_q, ref_sf = _ref_ag_mxfp8(
                            x_q, x_sf, world_size, swizzled=sw, dst_row_indices=perm_arg, is_local_idx=False
                        )
                        pm, pg = mxfp8_swizzled_scale_shape(world_size * p_sc, k_sc)
                        out_sf_p = torch.full(
                            (pm, pg) if sw else (world_size * p_sc, k_sc // 32),
                            0xAB,
                            dtype=torch.uint8,
                            device=dev,
                        )
                        got_q, got_sf = lamport_all_gather_mxfp8(
                            x_q, x_sf, buf, swizzled=sw, out_sf=out_sf_p, dst_row_indices=perm_arg
                        )
                        _assert_mxfp8_exact(
                            got_q, got_sf, ref_q, ref_sf,
                            f"direct_sc_glob mc={use_mc} sw={sw} {idx_dt} ({p_sc},{k_sc})",
                        )
                        # Per-rank local 1D
                        loc = perm.view(world_size, p_sc)[rank].contiguous()
                        ref_ql, ref_sfl = _ref_ag_mxfp8(
                            x_q, x_sf, world_size, swizzled=sw, dst_row_indices=loc, is_local_idx=True
                        )
                        out_sf_p.fill_(0xAB)
                        got_ql, got_sfl = lamport_all_gather_mxfp8(
                            x_q, x_sf, buf, swizzled=sw, out_sf=out_sf_p, dst_row_indices=loc
                        )
                        _assert_mxfp8_exact(
                            got_ql, got_sfl, ref_ql, ref_sfl,
                            f"direct_sc_loc mc={use_mc} sw={sw} {idx_dt} ({p_sc},{k_sc})",
                        )

            # 4. Large path (> 64 MiB): Prefill P=4096 (W=8), non-128-multiple M_total, AND G%16!=0!
            large_cases = (
                [(1501, 7168), (4096, 7168)]
                if world_size == 8
                else [(11000 // world_size + 1, 7168), (16384 // world_size, 7168)]
            )
            # Also exercise warp_stage_sf_tma_push (!sf_tma_fast) on Large path (K=160, G=5)
            p_large_odd_g = (68 * 1024 * 1024) // (world_size * 176) + 1
            large_cases.append((p_large_odd_g, 160))

            for p_big, k_big in large_cases:
                x_q, x_sf = _make_mxfp8_inputs(p_big, k_big, rank, 7000 + p_big, dev)
                for sw in (True, False):
                    ref_q, ref_sf = _ref_ag_mxfp8(x_q, x_sf, world_size, swizzled=sw)
                    pm, pg = mxfp8_swizzled_scale_shape(world_size * p_big, k_big)
                    out_sf_p = torch.full(
                        (pm, pg) if sw else (world_size * p_big, k_big // 32),
                        0xAB,
                        dtype=torch.uint8,
                        device=dev,
                    )
                    got_q, got_sf = lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=sw, out_sf=out_sf_p
                    )
                    _assert_mxfp8_exact(
                        got_q, got_sf, ref_q, ref_sf,
                        f"large_contig mc={use_mc} sw={sw} ({p_big},{k_big})",
                    )

                # Large Direct-Scatter (global i32/i64 & local i32/i64, swizzled=True/False)
                zz_i32 = _make_zigzag_pcp_perm(p_big, world_size, dev, torch.int32)
                gen_b = torch.Generator(device=dev)
                gen_b.manual_seed(9900 + p_big)
                rp_i64 = torch.randperm(world_size * p_big, generator=gen_b, device=dev, dtype=torch.int64)
                for sw in (True, False):
                    pm, pg = mxfp8_swizzled_scale_shape(world_size * p_big, k_big)
                    out_sf_p = torch.full(
                        (pm, pg) if sw else (world_size * p_big, k_big // 32),
                        0xAB,
                        dtype=torch.uint8,
                        device=dev,
                    )
                    # Global i32 zigzag
                    ref_q, ref_sf = _ref_ag_mxfp8(
                        x_q, x_sf, world_size, swizzled=sw, dst_row_indices=zz_i32, is_local_idx=False
                    )
                    got_q, got_sf = lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=sw, out_sf=out_sf_p, dst_row_indices=zz_i32
                    )
                    _assert_mxfp8_exact(
                        got_q, got_sf, ref_q, ref_sf,
                        f"large_sc_glob_i32 mc={use_mc} sw={sw} ({p_big},{k_big})",
                    )
                    # Local i64 random
                    loc_i64 = rp_i64.view(world_size, p_big)[rank].contiguous()
                    out_sf_p.fill_(0xAB)
                    ref_ql, ref_sfl = _ref_ag_mxfp8(
                        x_q, x_sf, world_size, swizzled=sw, dst_row_indices=loc_i64, is_local_idx=True
                    )
                    got_ql, got_sfl = lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=sw, out_sf=out_sf_p, dst_row_indices=loc_i64
                    )
                    _assert_mxfp8_exact(
                        got_ql, got_sfl, ref_ql, ref_sfl,
                        f"large_sc_loc_i64 mc={use_mc} sw={sw} ({p_big},{k_big})",
                    )
                    # Local i32 zigzag
                    loc_i32 = zz_i32.view(world_size, p_big)[rank].contiguous()
                    out_sf_p.fill_(0xAB)
                    ref_ql2, ref_sfl2 = _ref_ag_mxfp8(
                        x_q, x_sf, world_size, swizzled=sw, dst_row_indices=loc_i32, is_local_idx=True
                    )
                    got_ql2, got_sfl2 = lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=sw, out_sf=out_sf_p, dst_row_indices=loc_i32
                    )
                    _assert_mxfp8_exact(
                        got_ql2, got_sfl2, ref_ql2, ref_sfl2,
                        f"large_sc_loc_i32 mc={use_mc} sw={sw} ({p_big},{k_big})",
                    )

            # 5. Full LamportCommBuffer Interoperability:
            #    Interleave lamport_all_gather_mxfp8 (Direct & Large) with lamport_all_gather,
            #    lamport_reduce_scatter, and gemm_reduce_scatter on the SAME buffer!
            p_sm = 32
            p_lg = 12288 // world_size
            xq_sm, xsf_sm = _make_mxfp8_inputs(p_sm, 7168, rank, 11000, dev)
            xq_lg, xsf_lg = _make_mxfp8_inputs(p_lg, 7168, rank, 12000, dev)
            bf_ag = torch.randn((p_sm, 7168), dtype=torch.bfloat16, device=dev)
            bf_rs = torch.randn((world_size * p_sm, 7168), dtype=torch.bfloat16, device=dev) * 0.25
            a_grs = torch.randn((world_size * 128, 256), dtype=torch.bfloat16, device=dev) * 0.1
            b_grs = torch.randn((7168, 256), dtype=torch.bfloat16, device=dev) * 0.1

            # Sequence exercises: gemm_rs (sets mc_async_active!) -> mxfp8 Direct -> mxfp8 Large ->
            # gemm_rs -> mxfp8 Large -> lamport_ag -> lamport_rs -> mxfp8 Direct -> gemm_rs!
            _ = gemm_reduce_scatter(a_grs, b_grs, buf)
            gq1, gsf1 = lamport_all_gather_mxfp8(xq_sm, xsf_sm, buf, swizzled=True)
            rq1, rsf1 = _ref_ag_mxfp8(xq_sm, xsf_sm, world_size, swizzled=True)
            _assert_mxfp8_exact(gq1, gsf1, rq1, rsf1, f"interop gemm_rs->mxfp8_direct mc={use_mc}")

            gq2, gsf2 = lamport_all_gather_mxfp8(xq_lg, xsf_lg, buf, swizzled=True)
            rq2, rsf2 = _ref_ag_mxfp8(xq_lg, xsf_lg, world_size, swizzled=True)
            _assert_mxfp8_exact(gq2, gsf2, rq2, rsf2, f"interop direct->mxfp8_large mc={use_mc}")

            _ = gemm_reduce_scatter(a_grs, b_grs, buf)
            gq3, gsf3 = lamport_all_gather_mxfp8(xq_lg, xsf_lg, buf, swizzled=True)
            _assert_mxfp8_exact(gq3, gsf3, rq2, rsf2, f"interop gemm_rs->mxfp8_large mc={use_mc}")

            ag_out = lamport_all_gather(bf_ag, buf)
            ag_ref = torch.empty_like(ag_out)
            _ALL_GATHER_FN(ag_ref, bf_ag)
            assert torch.allclose(ag_out, ag_ref, atol=0.0, rtol=0.0), f"interop bf16 AG mismatch mc={use_mc}"

            _ = lamport_reduce_scatter(bf_rs, buf)
            gq4, gsf4 = lamport_all_gather_mxfp8(xq_sm, xsf_sm, buf, swizzled=True)
            _assert_mxfp8_exact(gq4, gsf4, rq1, rsf1, f"interop rs->mxfp8_direct mc={use_mc}")

            # Verify gemm_reduce_scatter output after mxfp8 AG
            grs_out = gemm_reduce_scatter(a_grs, b_grs, buf)
            grs_full = torch.empty((world_size, world_size * 128, 7168), dtype=torch.float32, device=dev)
            _ALL_GATHER_FN(grs_full, (a_grs.float() @ b_grs.float().T))
            grs_ref = grs_full[:, rank * 128 : (rank + 1) * 128].sum(dim=0).to(torch.bfloat16)
            assert torch.allclose(grs_out, grs_ref, atol=2e-2, rtol=2e-2), (
                f"interop mxfp8->gemm_rs mismatch mc={use_mc}"
            )

            # 5b. Alternating Large-Direct (~6 MiB) -> Tiny-Direct (192 B) on shared 64 MiB buffer (Eager)
            p_big_dir = max(1, 864 // world_size)  # ~6.1 MiB packed (< 64 MiB Direct)
            gen_da = torch.Generator(device=dev)
            gen_da.manual_seed(14500)
            perm_tiny = torch.randperm(world_size, generator=gen_da, device=dev, dtype=torch.int32)
            loc_tiny = perm_tiny[rank : rank + 1].contiguous()
            pm_t, pg_t = mxfp8_swizzled_scale_shape(world_size, 192)
            for it in range(12):
                xq_bd, xsf_bd = _make_mxfp8_inputs(p_big_dir, 7168, rank, 14600 + it * 17, dev)
                xq_td, xsf_td = _make_mxfp8_inputs(1, 192, rank, 14700 + it * 19, dev)
                sw = (it % 2) == 0
                gq_b, gsf_b = lamport_all_gather_mxfp8(xq_bd, xsf_bd, buf, swizzled=sw)
                out_sf_t = torch.full(
                    (pm_t, pg_t) if sw else (world_size, 192 // 32), 0xAB, dtype=torch.uint8, device=dev
                )
                use_loc = (it % 3) == 2
                gq_t, gsf_t = lamport_all_gather_mxfp8(
                    xq_td,
                    xsf_td,
                    buf,
                    swizzled=sw,
                    out_sf=out_sf_t,
                    dst_row_indices=loc_tiny if use_loc else None,
                )
                if it in (0, 5, 8, 11):
                    rq_b, rsf_b = _ref_ag_mxfp8(xq_bd, xsf_bd, world_size, swizzled=sw)
                    _assert_mxfp8_exact(
                        gq_b, gsf_b, rq_b, rsf_b, f"alt_dir6M->192B big mc={use_mc} sw={sw} it={it}"
                    )
                    rq_t, rsf_t = _ref_ag_mxfp8(
                        xq_td,
                        xsf_td,
                        world_size,
                        swizzled=sw,
                        dst_row_indices=loc_tiny if use_loc else None,
                        is_local_idx=use_loc,
                    )
                    _assert_mxfp8_exact(
                        gq_t, gsf_t, rq_t, rsf_t,
                        f"alt_dir6M->192B tiny mc={use_mc} sw={sw} loc={use_loc} it={it}",
                    )

            del buf
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

        # 6. Multi-chunk Direct test with tiny stage_bytes=4096 (K=64 & K=96)
        small_buf = create_lamport_comm_buffer(group, stage_bytes=4096, device=dev, use_multicast=True)
        for p_mc, k_mc in ((64, 64), (45, 96)):
            x_q, x_sf = _make_mxfp8_inputs(p_mc, k_mc, rank, 15000 + p_mc, dev)
            gen_s = torch.Generator(device=dev)
            gen_s.manual_seed(16000 + p_mc)
            perm = torch.randperm(world_size * p_mc, generator=gen_s, device=dev, dtype=torch.int32)
            loc = perm.view(world_size, p_mc)[rank].contiguous()
            for sw in (True, False):
                ref_q, ref_sf = _ref_ag_mxfp8(x_q, x_sf, world_size, swizzled=sw)
                got_q, got_sf = lamport_all_gather_mxfp8(x_q, x_sf, small_buf, swizzled=sw)
                _assert_mxfp8_exact(got_q, got_sf, ref_q, ref_sf, f"tiny_stage contig sw={sw} ({p_mc},{k_mc})")

                ref_ql, ref_sfl = _ref_ag_mxfp8(
                    x_q, x_sf, world_size, swizzled=sw, dst_row_indices=loc, is_local_idx=True
                )
                got_ql, got_sfl = lamport_all_gather_mxfp8(
                    x_q, x_sf, small_buf, swizzled=sw, dst_row_indices=loc
                )
                _assert_mxfp8_exact(got_ql, got_sfl, ref_ql, ref_sfl, f"tiny_stage local sw={sw} ({p_mc},{k_mc})")
        del small_buf

        # 6b. Odd stage_packs (stage_bytes=4112 -> stage 1 is 16B-aligned, not 32B-aligned)
        odd_buf = create_lamport_comm_buffer(group, stage_bytes=4112, device=dev, use_multicast=True)
        for it in range(6):
            xq_o, xsf_o = _make_mxfp8_inputs(2, 160, rank, 16500 + it * 11, dev)
            rq_o, rsf_o = _ref_ag_mxfp8(xq_o, xsf_o, world_size, swizzled=(it % 2 == 0))
            gq_o, gsf_o = lamport_all_gather_mxfp8(xq_o, xsf_o, odd_buf, swizzled=(it % 2 == 0))
            _assert_mxfp8_exact(gq_o, gsf_o, rq_o, rsf_o, f"odd_stage it={it}")
        del odd_buf
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        # 7. Full CUDA Graph capture + 20 mutated replays mixing Direct + Large MXFP8 AG + BF16 AG/RS + GEMM-RS
        cg_buf = create_lamport_comm_buffer(group, stage_bytes=64 * 1024 * 1024, device=dev)
        p_cg_sm = 48
        p_cg_big = 12288 // world_size
        k_cg = 7168
        g_cg = k_cg // 32

        xq_sm_cg, xsf_sm_cg = _make_mxfp8_inputs(p_cg_sm, k_cg, rank, 20000, dev)
        xq_big_cg, xsf_big_cg = _make_mxfp8_inputs(p_cg_big, k_cg, rank, 21000, dev)
        pm_sm, pg_sm = mxfp8_swizzled_scale_shape(world_size * p_cg_sm, k_cg)
        pm_big, pg_big = mxfp8_swizzled_scale_shape(world_size * p_cg_big, k_cg)

        oq_sm_cg = torch.empty((world_size * p_cg_sm, k_cg), dtype=torch.float8_e4m3fn, device=dev)
        osf_sm_cg = torch.empty((pm_sm, pg_sm), dtype=torch.uint8, device=dev)
        oq_sm_sc = torch.empty_like(oq_sm_cg)
        osf_sm_sc = torch.empty_like(osf_sm_cg)
        oq_big_cg = torch.empty((world_size * p_cg_big, k_cg), dtype=torch.float8_e4m3fn, device=dev)
        osf_big_cg = torch.empty((pm_big, pg_big), dtype=torch.uint8, device=dev)
        oq_big_sc = torch.empty_like(oq_big_cg)
        osf_big_sc = torch.empty_like(osf_big_cg)
        idx_sm_cg = _make_zigzag_pcp_perm(p_cg_sm, world_size, dev, torch.int32)
        idx_big_loc_cg = _make_zigzag_pcp_perm(p_cg_big, world_size, dev, torch.int32).view(
            world_size, p_cg_big
        )[rank].contiguous()
        a_cg = torch.randn((world_size * 64, 256), dtype=torch.bfloat16, device=dev) * 0.1
        b_cg = torch.randn((7168, 256), dtype=torch.bfloat16, device=dev) * 0.1
        out_grs_cg = torch.empty((64, 7168), dtype=torch.bfloat16, device=dev)

        # Warmup outside capture
        lamport_all_gather_mxfp8(xq_sm_cg, xsf_sm_cg, cg_buf, swizzled=True, out_q=oq_sm_cg, out_sf=osf_sm_cg)
        lamport_all_gather_mxfp8(
            xq_sm_cg, xsf_sm_cg, cg_buf, swizzled=True, out_q=oq_sm_sc, out_sf=osf_sm_sc, dst_row_indices=idx_sm_cg
        )
        lamport_all_gather_mxfp8(xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_cg, out_sf=osf_big_cg)
        lamport_all_gather_mxfp8(
            xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_sc, out_sf=osf_big_sc, dst_row_indices=idx_big_loc_cg
        )
        gemm_reduce_scatter(a_cg, b_cg, cg_buf, out=out_grs_cg)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mix):
            lamport_all_gather_mxfp8(xq_sm_cg, xsf_sm_cg, cg_buf, swizzled=True, out_q=oq_sm_cg, out_sf=osf_sm_cg)
            lamport_all_gather_mxfp8(
                xq_sm_cg, xsf_sm_cg, cg_buf, swizzled=True, out_q=oq_sm_sc, out_sf=osf_sm_sc, dst_row_indices=idx_sm_cg
            )
            gemm_reduce_scatter(a_cg, b_cg, cg_buf, out=out_grs_cg)
            lamport_all_gather_mxfp8(xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_cg, out_sf=osf_big_cg)
            lamport_all_gather_mxfp8(
                xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_sc, out_sf=osf_big_sc, dst_row_indices=idx_big_loc_cg
            )

        grs_full_cg = torch.empty((world_size, world_size * 64, 7168), dtype=torch.float32, device=dev)
        _ALL_GATHER_FN(grs_full_cg, a_cg.float() @ b_cg.float().T)
        grs_ref_cg = grs_full_cg[:, rank * 64 : (rank + 1) * 64].sum(dim=0).to(torch.bfloat16)

        for it in range(20):
            nq_sm, nsf_sm = _make_mxfp8_inputs(p_cg_sm, k_cg, rank, 30000 + it * 13, dev)
            nq_big, nsf_big = _make_mxfp8_inputs(p_cg_big, k_cg, rank, 40000 + it * 17, dev)
            xq_sm_cg.copy_(nq_sm)
            xsf_sm_cg.copy_(nsf_sm)
            xq_big_cg.copy_(nq_big)
            xsf_big_cg.copy_(nsf_big)
            gen_cg = torch.Generator(device=dev)
            gen_cg.manual_seed(50000 + it)
            idx_sm_cg.copy_(torch.randperm(world_size * p_cg_sm, generator=gen_cg, device=dev, dtype=torch.int32))
            new_big_p = torch.randperm(world_size * p_cg_big, generator=gen_cg, device=dev, dtype=torch.int32)
            idx_big_loc_cg.copy_(new_big_p.view(world_size, p_cg_big)[rank])
            osf_sm_cg.fill_(0xAB)
            osf_sm_sc.fill_(0xAB)
            osf_big_cg.fill_(0xAB)
            osf_big_sc.fill_(0xAB)
            out_grs_cg.zero_()

            g_mix.replay()
            if it in (0, 10, 19):
                rq, rsf = _ref_ag_mxfp8(xq_sm_cg, xsf_sm_cg, world_size, swizzled=True)
                _assert_mxfp8_exact(oq_sm_cg, osf_sm_cg, rq, rsf, f"CG sm contig it={it}")
                rq, rsf = _ref_ag_mxfp8(
                    xq_sm_cg, xsf_sm_cg, world_size, swizzled=True, dst_row_indices=idx_sm_cg, is_local_idx=False
                )
                _assert_mxfp8_exact(oq_sm_sc, osf_sm_sc, rq, rsf, f"CG sm scatter it={it}")
                assert torch.allclose(out_grs_cg, grs_ref_cg, atol=2e-2, rtol=2e-2), (
                    f"CG g_mix out_grs_cg accuracy mismatch it={it}"
                )
                rq, rsf = _ref_ag_mxfp8(xq_big_cg, xsf_big_cg, world_size, swizzled=True)
                _assert_mxfp8_exact(oq_big_cg, osf_big_cg, rq, rsf, f"CG big contig it={it}")
                rq, rsf = _ref_ag_mxfp8(
                    xq_big_cg, xsf_big_cg, world_size, swizzled=True, dst_row_indices=idx_big_loc_cg, is_local_idx=True
                )
                _assert_mxfp8_exact(oq_big_sc, osf_big_sc, rq, rsf, f"CG big local scatter it={it}")

        # 7b. CUDA Graph capture + 20 replays alternating Large-Direct (~6 MiB) -> Tiny-Direct (192 B)
        p_d6m = max(1, 864 // world_size)
        xq_d6m, xsf_d6m = _make_mxfp8_inputs(p_d6m, k_cg, rank, 51000, dev)
        xq_t192, xsf_t192 = _make_mxfp8_inputs(1, 192, rank, 52000, dev)
        pm_d6m, pg_d6m = mxfp8_swizzled_scale_shape(world_size * p_d6m, k_cg)
        pm_t192, pg_t192 = mxfp8_swizzled_scale_shape(world_size, 192)
        oq_d6m = torch.empty((world_size * p_d6m, k_cg), dtype=torch.float8_e4m3fn, device=dev)
        osf_d6m = torch.empty((pm_d6m, pg_d6m), dtype=torch.uint8, device=dev)
        oq_t192 = torch.empty((world_size, 192), dtype=torch.float8_e4m3fn, device=dev)
        osf_t192 = torch.empty((pm_t192, pg_t192), dtype=torch.uint8, device=dev)
        oq_t192_sc = torch.empty_like(oq_t192)
        osf_t192_sc = torch.empty_like(osf_t192)
        idx_t192_loc = torch.tensor([world_size - 1 - rank], dtype=torch.int32, device=dev)

        lamport_all_gather_mxfp8(xq_d6m, xsf_d6m, cg_buf, swizzled=True, out_q=oq_d6m, out_sf=osf_d6m)
        lamport_all_gather_mxfp8(xq_t192, xsf_t192, cg_buf, swizzled=True, out_q=oq_t192, out_sf=osf_t192)
        lamport_all_gather_mxfp8(xq_d6m, xsf_d6m, cg_buf, swizzled=True, out_q=oq_d6m, out_sf=osf_d6m)
        lamport_all_gather_mxfp8(
            xq_t192, xsf_t192, cg_buf, swizzled=True, out_q=oq_t192_sc, out_sf=osf_t192_sc, dst_row_indices=idx_t192_loc
        )
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_dir_alt = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dir_alt):
            lamport_all_gather_mxfp8(xq_d6m, xsf_d6m, cg_buf, swizzled=True, out_q=oq_d6m, out_sf=osf_d6m)
            lamport_all_gather_mxfp8(xq_t192, xsf_t192, cg_buf, swizzled=True, out_q=oq_t192, out_sf=osf_t192)
            lamport_all_gather_mxfp8(xq_d6m, xsf_d6m, cg_buf, swizzled=True, out_q=oq_d6m, out_sf=osf_d6m)
            lamport_all_gather_mxfp8(
                xq_t192,
                xsf_t192,
                cg_buf,
                swizzled=True,
                out_q=oq_t192_sc,
                out_sf=osf_t192_sc,
                dst_row_indices=idx_t192_loc,
            )

        for it in range(20):
            nq_d6m, nsf_d6m = _make_mxfp8_inputs(p_d6m, k_cg, rank, 53000 + it * 13, dev)
            nq_t192, nsf_t192 = _make_mxfp8_inputs(1, 192, rank, 54000 + it * 17, dev)
            xq_d6m.copy_(nq_d6m)
            xsf_d6m.copy_(nsf_d6m)
            xq_t192.copy_(nq_t192)
            xsf_t192.copy_(nsf_t192)
            gen_da = torch.Generator(device=dev)
            gen_da.manual_seed(55000 + it)
            p_da = torch.randperm(world_size, generator=gen_da, device=dev, dtype=torch.int32)
            idx_t192_loc.copy_(p_da[rank : rank + 1])
            osf_d6m.fill_(0xAB)
            osf_t192.fill_(0xAB)
            osf_t192_sc.fill_(0xAB)
            g_dir_alt.replay()
            if it in (0, 10, 19):
                rq, rsf = _ref_ag_mxfp8(xq_d6m, xsf_d6m, world_size, swizzled=True)
                _assert_mxfp8_exact(oq_d6m, osf_d6m, rq, rsf, f"CG dir6M->192B big it={it}")
                rq, rsf = _ref_ag_mxfp8(xq_t192, xsf_t192, world_size, swizzled=True)
                _assert_mxfp8_exact(oq_t192, osf_t192, rq, rsf, f"CG dir6M->192B tiny contig it={it}")
                rq, rsf = _ref_ag_mxfp8(
                    xq_t192, xsf_t192, world_size, swizzled=True, dst_row_indices=idx_t192_loc, is_local_idx=True
                )
                _assert_mxfp8_exact(oq_t192_sc, osf_t192_sc, rq, rsf, f"CG dir6M->192B tiny local scatter it={it}")

        # 8. Path A: 1-Pass Direct Symmetric Output Hardware Multicast (`out_q_mc_ptr` + `out_sf_mc_ptr`)
        #    Tests num_stages=2 & 3, swizzled=True/False, 0xAB padding zeroing, 256-bit 128-row
        #    tiles (contiguous & Zigzag PCP), arbitrary random scatter, G%4!=0 (G=1,3,5),
        #    0xFFFFFFFF all-NaN bitwise exactness, ping-pong 2-slot, and mixed CUDA Graph interop!
        if cg_buf.use_multicast:
            import torch.distributed._symmetric_memory as symm_mem

            buf_2s = create_lamport_comm_buffer(
                group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            assert buf_2s.num_stages == 2 and buf_2s.total_bytes == 2 * 32 * 1024 * 1024
            with pytest.raises(ValueError, match="num_stages == 3"):
                lamport_all_gather_mxfp8(xq_sm_cg, xsf_sm_cg, buf_2s)

            max_p_mc = 8192 // world_size  # 1024 for W=8, 4096 for W=2 (multiple of 128!)
            max_q_bytes = world_size * max_p_mc * 7168
            pm_max, pg_max = mxfp8_swizzled_scale_shape(world_size * max_p_mc, 7168)
            max_sf_bytes = pm_max * pg_max

            symm_q0 = symm_mem.empty((max_q_bytes,), dtype=torch.uint8, device=dev)
            hdl_q0 = symm_mem.rendezvous(symm_q0, group=group)
            symm_q1 = symm_mem.empty((max_q_bytes,), dtype=torch.uint8, device=dev)
            hdl_q1 = symm_mem.rendezvous(symm_q1, group=group)
            symm_sf0 = symm_mem.empty((max_sf_bytes,), dtype=torch.uint8, device=dev)
            hdl_sf0 = symm_mem.rendezvous(symm_sf0, group=group)
            symm_sf1 = symm_mem.empty((max_sf_bytes,), dtype=torch.uint8, device=dev)
            hdl_sf1 = symm_mem.rendezvous(symm_sf1, group=group)

            mc_q0, mc_q1 = int(hdl_q0.multicast_ptr), int(hdl_q1.multicast_ptr)
            mc_sf0, mc_sf1 = int(hdl_sf0.multicast_ptr), int(hdl_sf1.multicast_ptr)
            assert mc_q0 != 0 and mc_q1 != 0 and mc_sf0 != 0 and mc_sf1 != 0

            # Shapes cover: G=1/3/5 (non-4B/16B), tiny P, Decode, non-128-aligned M_total (212),
            # and full 128-row tiles (max_p_mc -> 256-bit v8.b32 SWIZZLE_32_4_4 fast path!)
            mc_shapes = [(1, 32), (5, 96), (7, 160), (48, 7168), (212, 7168), (max_p_mc, 7168)]
            for use_buf, tag_b in ((buf_2s, "2s"), (cg_buf, "3s")):
                for p_m, k_m in mc_shapes:
                    g_m = k_m // 32
                    x_q_m, x_sf_m = _make_mxfp8_inputs(p_m, k_m, rank, 61000 + p_m * 7 + k_m, dev)
                    pm_m, pg_m = mxfp8_swizzled_scale_shape(world_size * p_m, k_m)
                    oq0 = symm_q0[: world_size * p_m * k_m].view(world_size * p_m, k_m).view(torch.float8_e4m3fn)
                    oq1 = symm_q1[: world_size * p_m * k_m].view(world_size * p_m, k_m).view(torch.float8_e4m3fn)

                    zz32 = _make_zigzag_pcp_perm(p_m, world_size, dev, torch.int32)
                    loc32 = zz32.view(world_size, p_m)[rank].contiguous()
                    gen_m = torch.Generator(device=dev)
                    gen_m.manual_seed(62000 + p_m)
                    rp64 = torch.randperm(world_size * p_m, generator=gen_m, device=dev, dtype=torch.int64)
                    loc64 = rp64.view(world_size, p_m)[rank].contiguous()

                    for sw in (True, False):
                        sf_sh = (pm_m, pg_m) if sw else (world_size * p_m, g_m)
                        sf_nb = pm_m * pg_m if sw else world_size * p_m * g_m
                        osf0 = symm_sf0[:sf_nb].view(sf_sh)
                        osf1 = symm_sf1[:sf_nb].view(sf_sh)

                        # Poison both symmetric scale buffers before each sub-test (+ barrier so
                        # no rank races with another rank's fill_ before zero-entry-barrier MC!)
                        osf0.fill_(0xAB)
                        osf1.fill_(0xAB)
                        torch.cuda.synchronize(dev)
                        dist.barrier(group=group)

                        # 1) Contiguous -> slot 0
                        rq, rsf = _ref_ag_mxfp8(x_q_m, x_sf_m, world_size, swizzled=sw)
                        ret_q, ret_sf = lamport_all_gather_mxfp8(
                            x_q_m, x_sf_m, use_buf, swizzled=sw, out_q=oq0, out_sf=osf0,
                            out_q_mc_ptr=mc_q0, out_sf_mc_ptr=mc_sf0,
                        )
                        assert ret_q.data_ptr() == oq0.data_ptr() and ret_sf.data_ptr() == osf0.data_ptr()
                        _assert_mxfp8_exact(
                            oq0, osf0, rq, rsf, f"DirectMC contig {tag_b} sw={sw} ({p_m},{k_m})"
                        )

                        # 2) Global i32 zigzag -> slot 1
                        rq, rsf = _ref_ag_mxfp8(
                            x_q_m, x_sf_m, world_size, swizzled=sw, dst_row_indices=zz32, is_local_idx=False
                        )
                        lamport_all_gather_mxfp8(
                            x_q_m, x_sf_m, use_buf, swizzled=sw, out_q=oq1, out_sf=osf1,
                            dst_row_indices=zz32, out_q_mc_ptr=mc_q1, out_sf_mc_ptr=mc_sf1,
                        )
                        _assert_mxfp8_exact(
                            oq1, osf1, rq, rsf, f"DirectMC global_zz_i32 {tag_b} sw={sw} ({p_m},{k_m})"
                        )

                        # 3) Local i32 zigzag -> slot 0 (poison slot 0 first)
                        osf0.fill_(0xAB)
                        torch.cuda.synchronize(dev)
                        dist.barrier(group=group)
                        rq, rsf = _ref_ag_mxfp8(
                            x_q_m, x_sf_m, world_size, swizzled=sw, dst_row_indices=loc32, is_local_idx=True
                        )
                        lamport_all_gather_mxfp8(
                            x_q_m, x_sf_m, use_buf, swizzled=sw, out_q=oq0, out_sf=osf0,
                            dst_row_indices=loc32, out_q_mc_ptr=mc_q0, out_sf_mc_ptr=mc_sf0,
                        )
                        _assert_mxfp8_exact(
                            oq0, osf0, rq, rsf, f"DirectMC local_zz_i32 {tag_b} sw={sw} ({p_m},{k_m})"
                        )

                        # 4) Local i64 random -> slot 1 (poison slot 1 first)
                        osf1.fill_(0xAB)
                        torch.cuda.synchronize(dev)
                        dist.barrier(group=group)
                        rq, rsf = _ref_ag_mxfp8(
                            x_q_m, x_sf_m, world_size, swizzled=sw, dst_row_indices=loc64, is_local_idx=True
                        )
                        lamport_all_gather_mxfp8(
                            x_q_m, x_sf_m, use_buf, swizzled=sw, out_q=oq1, out_sf=osf1,
                            dst_row_indices=loc64, out_q_mc_ptr=mc_q1, out_sf_mc_ptr=mc_sf1,
                        )
                        _assert_mxfp8_exact(
                            oq1, osf1, rq, rsf, f"DirectMC local_rand_i64 {tag_b} sw={sw} ({p_m},{k_m})"
                        )

            # Strict bitwise exactness including 0x80000000 & 0xFFFFFFFF (all-NaN) on Path A
            p_ex = 128
            xq_ex = torch.full((p_ex, 256), 0xFF, dtype=torch.uint8, device=dev)
            xq_ex[:, :4] = torch.tensor([0x00, 0x00, 0x00, 0x80], dtype=torch.uint8, device=dev)
            xq_ex = xq_ex.view(torch.float8_e4m3fn)
            xsf_ex = torch.full((p_ex, 8), 0xFF, dtype=torch.uint8, device=dev)
            xsf_ex[:, :4] = torch.tensor([0, 0, 0, 128], dtype=torch.uint8, device=dev)
            oq_ex = symm_q0[: world_size * p_ex * 256].view(world_size * p_ex, 256).view(torch.float8_e4m3fn)
            pm_ex, pg_ex = mxfp8_swizzled_scale_shape(world_size * p_ex, 256)
            osf_ex = symm_sf0[: pm_ex * pg_ex].view(pm_ex, pg_ex)
            lamport_all_gather_mxfp8(
                xq_ex, xsf_ex, buf_2s, swizzled=True, out_q=oq_ex, out_sf=osf_ex,
                out_q_mc_ptr=mc_q0, out_sf_mc_ptr=mc_sf0,
            )
            rq_ex, rsf_ex = _ref_ag_mxfp8(xq_ex, xsf_ex, world_size, swizzled=True)
            _assert_mxfp8_exact(oq_ex, osf_ex, rq_ex, rsf_ex, "DirectMC bitwise 0x80000000+0xFFFFFFFF")

            # Ping-pong 20 rounds + Mixed CUDA Graph (Path A MXFP8 on 2s & 3s + BF16 DirectMC +
            # gemm_reduce_scatter on 2s + Path B Direct & Large MXFP8 on 3s)
            xq_pp, xsf_pp = _make_mxfp8_inputs(max_p_mc, 7168, rank, 65000, dev)
            oq_pp0 = symm_q0[: world_size * max_p_mc * 7168].view(world_size * max_p_mc, 7168).view(torch.float8_e4m3fn)
            oq_pp1 = symm_q1[: world_size * max_p_mc * 7168].view(world_size * max_p_mc, 7168).view(torch.float8_e4m3fn)
            osf_pp0 = symm_sf0[: pm_max * pg_max].view(pm_max, pg_max)
            osf_pp1 = symm_sf1[: pm_max * pg_max].view(pm_max, pg_max)
            loc_pp = _make_zigzag_pcp_perm(max_p_mc, world_size, dev, torch.int32).view(world_size, max_p_mc)[rank].contiguous()

            # Reuse symm_q0 slice for BF16 DirectMC interop test on same buf_2s
            bf_pp = torch.randn((32, 7168), dtype=torch.bfloat16, device=dev)
            bf_symm_out = symm_q1[: world_size * 32 * 7168 * 2].view(torch.bfloat16).view(world_size * 32, 7168)
            for it in range(20):
                if (it & 1) == 0:
                    lamport_all_gather_mxfp8(
                        xq_pp, xsf_pp, buf_2s, swizzled=True, out_q=oq_pp0, out_sf=osf_pp0,
                        out_q_mc_ptr=mc_q0, out_sf_mc_ptr=mc_sf0,
                    )
                else:
                    lamport_all_gather_mxfp8(
                        xq_pp, xsf_pp, buf_2s, swizzled=True, out_q=oq_pp1, out_sf=osf_pp1,
                        dst_row_indices=loc_pp, out_q_mc_ptr=mc_q1, out_sf_mc_ptr=mc_sf1,
                    )
            _assert_mxfp8_exact(oq_pp0, osf_pp0, *_ref_ag_mxfp8(xq_pp, xsf_pp, world_size, swizzled=True), "DirectMC pp0")
            _assert_mxfp8_exact(
                oq_pp1, osf_pp1,
                *_ref_ag_mxfp8(xq_pp, xsf_pp, world_size, swizzled=True, dst_row_indices=loc_pp, is_local_idx=True),
                "DirectMC pp1",
            )

            # Warmup & capture mixed CUDA Graph
            lamport_all_gather_mxfp8(
                xq_pp, xsf_pp, buf_2s, swizzled=True, out_q=oq_pp0, out_sf=osf_pp0,
                out_q_mc_ptr=mc_q0, out_sf_mc_ptr=mc_sf0,
            )
            lamport_all_gather(bf_pp, buf_2s, out=bf_symm_out, out_mc_ptr=mc_q1)
            gemm_reduce_scatter(a_cg, b_cg, buf_2s, out=out_grs_cg)
            lamport_all_gather_mxfp8(
                xq_pp, xsf_pp, cg_buf, swizzled=True, out_q=oq_pp1, out_sf=osf_pp1,
                dst_row_indices=loc_pp, out_q_mc_ptr=mc_q1, out_sf_mc_ptr=mc_sf1,
            )
            lamport_all_gather_mxfp8(xq_sm_cg, xsf_sm_cg, cg_buf, swizzled=True, out_q=oq_sm_cg, out_sf=osf_sm_cg)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

            g_mc = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_mc):
                lamport_all_gather_mxfp8(
                    xq_pp, xsf_pp, buf_2s, swizzled=True, out_q=oq_pp0, out_sf=osf_pp0,
                    out_q_mc_ptr=mc_q0, out_sf_mc_ptr=mc_sf0,
                )
                gemm_reduce_scatter(a_cg, b_cg, buf_2s, out=out_grs_cg)
                lamport_all_gather_mxfp8(
                    xq_pp, xsf_pp, cg_buf, swizzled=True, out_q=oq_pp1, out_sf=osf_pp1,
                    dst_row_indices=loc_pp, out_q_mc_ptr=mc_q1, out_sf_mc_ptr=mc_sf1,
                )
                lamport_all_gather_mxfp8(xq_sm_cg, xsf_sm_cg, cg_buf, swizzled=True, out_q=oq_sm_cg, out_sf=osf_sm_cg)

            for it in range(20):
                nq_pp, nsf_pp = _make_mxfp8_inputs(max_p_mc, 7168, rank, 70000 + it * 11, dev)
                nq_sm, nsf_sm = _make_mxfp8_inputs(p_cg_sm, k_cg, rank, 80000 + it * 13, dev)
                xq_pp.copy_(nq_pp)
                xsf_pp.copy_(nsf_pp)
                xq_sm_cg.copy_(nq_sm)
                xsf_sm_cg.copy_(nsf_sm)
                gen_p = torch.Generator(device=dev)
                gen_p.manual_seed(90000 + it)
                loc_pp.copy_(
                    torch.randperm(world_size * max_p_mc, generator=gen_p, device=dev, dtype=torch.int32)
                    .view(world_size, max_p_mc)[rank]
                )
                out_grs_cg.zero_()
                g_mc.replay()
                if it in (0, 10, 19):
                    _assert_mxfp8_exact(
                        oq_pp0, osf_pp0, *_ref_ag_mxfp8(xq_pp, xsf_pp, world_size, swizzled=True),
                        f"CG DirectMC contig it={it}",
                    )
                    assert torch.allclose(out_grs_cg, grs_ref_cg, atol=2e-2, rtol=2e-2), (
                        f"CG g_mc out_grs_cg accuracy mismatch it={it}"
                    )
                    _assert_mxfp8_exact(
                        oq_pp1, osf_pp1,
                        *_ref_ag_mxfp8(xq_pp, xsf_pp, world_size, swizzled=True, dst_row_indices=loc_pp, is_local_idx=True),
                        f"CG DirectMC local scatter it={it}",
                    )
                    _assert_mxfp8_exact(
                        oq_sm_cg, osf_sm_cg, *_ref_ag_mxfp8(xq_sm_cg, xsf_sm_cg, world_size, swizzled=True),
                        f"CG DirectMC+PathB it={it}",
                    )

            del buf_2s, symm_q0, symm_q1, symm_sf0, symm_sf1, hdl_q0, hdl_q1, hdl_sf0, hdl_sf1

        # 9. max_ctas Eager + CUDA Graph matrix across Direct Decode, Large, and Direct MC paths
        for p_mcta, k_mcta in ((192, 7168), (288, 7168), (17, 160)):
            xq_m, xsf_m = _make_mxfp8_inputs(p_mcta, k_mcta, rank, 91000 + p_mcta, dev)
            zz_m = _make_zigzag_pcp_perm(p_mcta, world_size, dev, torch.int32)
            loc_m = zz_m.view(world_size, p_mcta)[rank].contiguous()
            pm_m, pg_m = mxfp8_swizzled_scale_shape(world_size * p_mcta, k_mcta)
            for sw in (True, False):
                rq_c, rsf_c = _ref_ag_mxfp8(xq_m, xsf_m, world_size, swizzled=sw)
                rq_g, rsf_g = _ref_ag_mxfp8(
                    xq_m, xsf_m, world_size, swizzled=sw, dst_row_indices=zz_m, is_local_idx=False
                )
                rq_l, rsf_l = _ref_ag_mxfp8(
                    xq_m, xsf_m, world_size, swizzled=sw, dst_row_indices=loc_m, is_local_idx=True
                )
                for mc in (1, 16, 48, 64, 96):
                    osf_p = torch.full(
                        (pm_m, pg_m) if sw else (world_size * p_mcta, k_mcta // 32),
                        0xAB, dtype=torch.uint8, device=dev,
                    )
                    gq, gsf = lamport_all_gather_mxfp8(
                        xq_m, xsf_m, cg_buf, swizzled=sw, out_sf=osf_p, max_ctas=mc
                    )
                    _assert_mxfp8_exact(gq, gsf, rq_c, rsf_c, f"Direct MXFP8 contig ({p_mcta},{k_mcta}) sw={sw} max_ctas={mc}")
                    osf_p.fill_(0xAB)
                    gq, gsf = lamport_all_gather_mxfp8(
                        xq_m, xsf_m, cg_buf, swizzled=sw, out_sf=osf_p, dst_row_indices=zz_m, max_ctas=mc
                    )
                    _assert_mxfp8_exact(gq, gsf, rq_g, rsf_g, f"Direct MXFP8 glob ({p_mcta},{k_mcta}) sw={sw} max_ctas={mc}")
                    osf_p.fill_(0xAB)
                    gq, gsf = lamport_all_gather_mxfp8(
                        xq_m, xsf_m, cg_buf, swizzled=sw, out_sf=osf_p, dst_row_indices=loc_m, max_ctas=mc
                    )
                    _assert_mxfp8_exact(gq, gsf, rq_l, rsf_l, f"Direct MXFP8 loc ({p_mcta},{k_mcta}) sw={sw} max_ctas={mc}")

        # Large MXFP8 AG max_ctas switching + gemm_reduce_scatter interop
        for mc in (24, None, 32):
            osf_big_cg.fill_(0xAB)
            gq, gsf = lamport_all_gather_mxfp8(
                xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_cg, out_sf=osf_big_cg, max_ctas=mc
            )
            rq, rsf = _ref_ag_mxfp8(xq_big_cg, xsf_big_cg, world_size, swizzled=True)
            _assert_mxfp8_exact(gq, gsf, rq, rsf, f"Large MXFP8 contig max_ctas={mc}")
            osf_big_sc.fill_(0xAB)
            gq, gsf = lamport_all_gather_mxfp8(
                xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_sc, out_sf=osf_big_sc,
                dst_row_indices=idx_big_loc_cg, max_ctas=mc,
            )
            rq, rsf = _ref_ag_mxfp8(
                xq_big_cg, xsf_big_cg, world_size, swizzled=True, dst_row_indices=idx_big_loc_cg, is_local_idx=True
            )
            _assert_mxfp8_exact(gq, gsf, rq, rsf, f"Large MXFP8 local scatter max_ctas={mc}")
        _ = gemm_reduce_scatter(a_cg, b_cg, cg_buf, out=out_grs_cg)

        if cg_buf.use_multicast:
            import torch.distributed._symmetric_memory as symm_mem

            p_dm = 8192 // world_size
            pm_dm, pg_dm = mxfp8_swizzled_scale_shape(world_size * p_dm, 7168)
            sq0 = symm_mem.empty((world_size * p_dm * 7168,), dtype=torch.uint8, device=dev)
            hq0 = symm_mem.rendezvous(sq0, group=group)
            sq1 = symm_mem.empty((world_size * p_dm * 7168,), dtype=torch.uint8, device=dev)
            hq1 = symm_mem.rendezvous(sq1, group=group)
            ssf0 = symm_mem.empty((pm_dm * pg_dm,), dtype=torch.uint8, device=dev)
            hsf0 = symm_mem.rendezvous(ssf0, group=group)
            ssf1 = symm_mem.empty((pm_dm * pg_dm,), dtype=torch.uint8, device=dev)
            hsf1 = symm_mem.rendezvous(ssf1, group=group)
            mcq0, mcq1 = int(hq0.multicast_ptr), int(hq1.multicast_ptr)
            mcsf0, mcsf1 = int(hsf0.multicast_ptr), int(hsf1.multicast_ptr)

            xq_dm, xsf_dm = _make_mxfp8_inputs(p_dm, 7168, rank, 95000, dev)
            loc_dm = _make_zigzag_pcp_perm(p_dm, world_size, dev, torch.int32).view(world_size, p_dm)[rank].contiguous()
            oq0_dm = sq0.view(world_size * p_dm, 7168).view(torch.float8_e4m3fn)
            oq1_dm = sq1.view(world_size * p_dm, 7168).view(torch.float8_e4m3fn)
            osf0_dm = ssf0.view(pm_dm, pg_dm)
            osf1_dm = ssf1.view(pm_dm, pg_dm)

            for mc in (1, 24, 32, None):
                lamport_all_gather_mxfp8(
                    xq_dm, xsf_dm, cg_buf, swizzled=True, out_q=oq0_dm, out_sf=osf0_dm,
                    out_q_mc_ptr=mcq0, out_sf_mc_ptr=mcsf0, max_ctas=mc,
                )
                _assert_mxfp8_exact(
                    oq0_dm, osf0_dm, *_ref_ag_mxfp8(xq_dm, xsf_dm, world_size, swizzled=True),
                    f"DirectMC MXFP8 contig max_ctas={mc}",
                )
                lamport_all_gather_mxfp8(
                    xq_dm, xsf_dm, cg_buf, swizzled=True, out_q=oq1_dm, out_sf=osf1_dm,
                    dst_row_indices=loc_dm, out_q_mc_ptr=mcq1, out_sf_mc_ptr=mcsf1, max_ctas=mc,
                )
                _assert_mxfp8_exact(
                    oq1_dm, osf1_dm,
                    *_ref_ag_mxfp8(xq_dm, xsf_dm, world_size, swizzled=True, dst_row_indices=loc_dm, is_local_idx=True),
                    f"DirectMC MXFP8 local scatter max_ctas={mc}",
                )

            # CUDA Graph mixing Direct Decode (max_ctas=48), Direct MC (max_ctas=24), Large (max_ctas=32)
            xq_d192, xsf_d192 = _make_mxfp8_inputs(192, 7168, rank, 96000, dev)
            pm_192, pg_192 = mxfp8_swizzled_scale_shape(world_size * 192, 7168)
            oq_d192 = torch.empty((world_size * 192, 7168), dtype=torch.float8_e4m3fn, device=dev)
            osf_d192 = torch.empty((pm_192, pg_192), dtype=torch.uint8, device=dev)
            lamport_all_gather_mxfp8(xq_d192, xsf_d192, cg_buf, swizzled=True, out_q=oq_d192, out_sf=osf_d192, max_ctas=48)
            lamport_all_gather_mxfp8(
                xq_dm, xsf_dm, cg_buf, swizzled=True, out_q=oq0_dm, out_sf=osf0_dm,
                out_q_mc_ptr=mcq0, out_sf_mc_ptr=mcsf0, max_ctas=24,
            )
            lamport_all_gather_mxfp8(
                xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_cg, out_sf=osf_big_cg, max_ctas=32
            )
            lamport_all_gather_mxfp8(
                xq_dm, xsf_dm, cg_buf, swizzled=True, out_q=oq1_dm, out_sf=osf1_dm,
                dst_row_indices=loc_dm, out_q_mc_ptr=mcq1, out_sf_mc_ptr=mcsf1, max_ctas=24,
            )
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

            g_mcta = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_mcta):
                lamport_all_gather_mxfp8(
                    xq_d192, xsf_d192, cg_buf, swizzled=True, out_q=oq_d192, out_sf=osf_d192, max_ctas=48
                )
                lamport_all_gather_mxfp8(
                    xq_dm, xsf_dm, cg_buf, swizzled=True, out_q=oq0_dm, out_sf=osf0_dm,
                    out_q_mc_ptr=mcq0, out_sf_mc_ptr=mcsf0, max_ctas=24,
                )
                lamport_all_gather_mxfp8(
                    xq_big_cg, xsf_big_cg, cg_buf, swizzled=True, out_q=oq_big_cg, out_sf=osf_big_cg, max_ctas=32
                )
                lamport_all_gather_mxfp8(
                    xq_dm, xsf_dm, cg_buf, swizzled=True, out_q=oq1_dm, out_sf=osf1_dm,
                    dst_row_indices=loc_dm, out_q_mc_ptr=mcq1, out_sf_mc_ptr=mcsf1, max_ctas=24,
                )

            for it in range(10):
                nq_192, nsf_192 = _make_mxfp8_inputs(192, 7168, rank, 97000 + it * 7, dev)
                nq_dm, nsf_dm = _make_mxfp8_inputs(p_dm, 7168, rank, 98000 + it * 11, dev)
                xq_d192.copy_(nq_192)
                xsf_d192.copy_(nsf_192)
                xq_dm.copy_(nq_dm)
                xsf_dm.copy_(nsf_dm)
                osf_d192.fill_(0xAB)
                g_mcta.replay()
                if it in (0, 9):
                    _assert_mxfp8_exact(
                        oq_d192, osf_d192, *_ref_ag_mxfp8(xq_d192, xsf_d192, world_size, swizzled=True),
                        f"CG max_ctas Direct Decode it={it}",
                    )
                    _assert_mxfp8_exact(
                        oq0_dm, osf0_dm, *_ref_ag_mxfp8(xq_dm, xsf_dm, world_size, swizzled=True),
                        f"CG max_ctas DirectMC contig it={it}",
                    )
                    _assert_mxfp8_exact(
                        oq1_dm, osf1_dm,
                        *_ref_ag_mxfp8(xq_dm, xsf_dm, world_size, swizzled=True, dst_row_indices=loc_dm, is_local_idx=True),
                        f"CG max_ctas DirectMC local scatter it={it}",
                    )
            del sq0, sq1, ssf0, ssf1, hq0, hq1, hsf0, hsf1

        # 10. Bug 2 regression: unthrottled Direct MXFP8 AG (P=288 contig + local idx_mode=2)
        #     concurrent with heavy GEMM + 112-CTA cooperative mxfp8_gemm_reduce_scatter on aux_stream.
        xq_c2, xsf_c2 = _make_mxfp8_inputs(288, 7168, rank, 99100, dev)
        loc_c2 = _make_zigzag_pcp_perm(288, world_size, dev, torch.int32).view(world_size, 288)[rank].contiguous()
        rq_c2, rsf_c2 = _ref_ag_mxfp8(xq_c2, xsf_c2, world_size, swizzled=True)
        rq_c2l, rsf_c2l = _ref_ag_mxfp8(
            xq_c2, xsf_c2, world_size, swizzled=True, dst_row_indices=loc_c2, is_local_idx=True
        )
        pm_c2, pg_c2 = mxfp8_swizzled_scale_shape(world_size * 288, 7168)
        oq_c2 = torch.empty((world_size * 288, 7168), dtype=torch.float8_e4m3fn, device=dev)
        osf_c2 = torch.empty((pm_c2, pg_c2), dtype=torch.uint8, device=dev)
        oq_c2l = torch.empty_like(oq_c2)
        osf_c2l = torch.empty_like(osf_c2)
        big_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        big_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        big_c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
        aux_rs_buf = create_lamport_comm_buffer(group, stage_bytes=32 * 1024 * 1024, device=dev)
        a_rs_bf = torch.randn((world_size * 192, 768), dtype=torch.bfloat16, device=dev) * 0.05
        b_rs_bf = torch.randn((7168, 768), dtype=torch.bfloat16, device=dev) * 0.05
        a_rs_q, a_rs_sf = mxfp8_quant(a_rs_bf, swizzled=True)
        b_rs_q, b_rs_sf = mxfp8_quant(b_rs_bf, swizzled=True)
        out_rs_aux = torch.empty((192, 7168), dtype=torch.bfloat16, device=dev)
        aux_stream = torch.cuda.Stream(device=dev)
        main_stream = torch.cuda.current_stream(dev)
        ev_s, ev_e = torch.cuda.Event(), torch.cuda.Event()

        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for step in range(20):
            ev_s.record(main_stream)
            aux_stream.wait_event(ev_s)
            with torch.cuda.stream(aux_stream):
                torch.mm(big_a, big_b, out=big_c)
                mxfp8_gemm_reduce_scatter(
                    a_rs_q, a_rs_sf, b_rs_q, b_rs_sf, aux_rs_buf, out=out_rs_aux, max_ctas=112
                )
                ev_e.record(aux_stream)
            lamport_all_gather_mxfp8(xq_c2, xsf_c2, cg_buf, swizzled=True, out_q=oq_c2, out_sf=osf_c2)
            lamport_all_gather_mxfp8(
                xq_c2, xsf_c2, cg_buf, swizzled=True, dst_row_indices=loc_c2, out_q=oq_c2l, out_sf=osf_c2l
            )
            main_stream.wait_event(ev_e)
        torch.cuda.synchronize(dev)
        _assert_mxfp8_exact(oq_c2, osf_c2, rq_c2, rsf_c2, "concurrent Direct MXFP8 AG contig")
        _assert_mxfp8_exact(oq_c2l, osf_c2l, rq_c2l, rsf_c2l, "concurrent Direct MXFP8 AG local")

        # 10b. P0-3 regression: throttled Direct MXFP8 AG with swizzled=True & local idx_mode=2
        #      at P=640 > kDirectMedThreads=512 (total_units > gstride, col_pack >= 1 on iter >= 1)
        #      concurrent with aux_stream heavy GEMM + 112-CTA cooperative RS.
        p_p03 = 640
        xq_p03, xsf_p03 = _make_mxfp8_inputs(p_p03, 7168, rank, 99500, dev)
        loc_p03 = _make_zigzag_pcp_perm(p_p03, world_size, dev, torch.int32).view(world_size, p_p03)[rank].contiguous()
        rq_p03, rsf_p03 = _ref_ag_mxfp8(
            xq_p03, xsf_p03, world_size, swizzled=True, dst_row_indices=loc_p03, is_local_idx=True
        )
        pm_p03, pg_p03 = mxfp8_swizzled_scale_shape(world_size * p_p03, 7168)
        oq_p03 = torch.empty((world_size * p_p03, 7168), dtype=torch.float8_e4m3fn, device=dev)
        osf_p03 = torch.empty((pm_p03, pg_p03), dtype=torch.uint8, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for step in range(15):
            ev_s.record(main_stream)
            aux_stream.wait_event(ev_s)
            with torch.cuda.stream(aux_stream):
                torch.mm(big_a, big_b, out=big_c)
                mxfp8_gemm_reduce_scatter(
                    a_rs_q, a_rs_sf, b_rs_q, b_rs_sf, aux_rs_buf, out=out_rs_aux, max_ctas=112
                )
                ev_e.record(aux_stream)
            osf_p03.fill_(0xAB)
            lamport_all_gather_mxfp8(
                xq_p03, xsf_p03, cg_buf, swizzled=True, dst_row_indices=loc_p03,
                out_q=oq_p03, out_sf=osf_p03, max_ctas=8,
            )
            main_stream.wait_event(ev_e)
        torch.cuda.synchronize(dev)
        _assert_mxfp8_exact(oq_p03, osf_p03, rq_p03, rsf_p03, "P0-3 throttled swizzled local idx P=640")

        # 11. Non-divisible / prime P & non-power-of-2 K matrix (G in {1, 3, 5, 7, 11})
        for p_pr in (1, 3, 7, 13, 31, 63, 65, 127, 193, 257):
            for k_np2 in (32, 96, 160, 224, 352):
                xq_p, xsf_p = _make_mxfp8_inputs(p_pr, k_np2, rank, 101000 + p_pr * 23 + k_np2, dev)
                sw_p = (p_pr + k_np2) % 2 == 0
                rq_p, rsf_p = _ref_ag_mxfp8(xq_p, xsf_p, world_size, swizzled=sw_p)
                gq_p, gsf_p = lamport_all_gather_mxfp8(xq_p, xsf_p, cg_buf, swizzled=sw_p)
                _assert_mxfp8_exact(gq_p, gsf_p, rq_p, rsf_p, f"prime MXFP8 ({p_pr},{k_np2}) sw={sw_p}")
                if p_pr in (1, 13, 65, 193) and k_np2 in (96, 352):
                    g_pr = torch.Generator(device=dev).manual_seed(102000 + p_pr)
                    loc_pr = torch.randperm(world_size * p_pr, generator=g_pr, device=dev, dtype=torch.int32).view(
                        world_size, p_pr
                    )[rank].contiguous()
                    rq_pl, rsf_pl = _ref_ag_mxfp8(
                        xq_p, xsf_p, world_size, swizzled=True, dst_row_indices=loc_pr, is_local_idx=True
                    )
                    gq_pl, gsf_pl = lamport_all_gather_mxfp8(
                        xq_p, xsf_p, cg_buf, swizzled=True, dst_row_indices=loc_pr
                    )
                    _assert_mxfp8_exact(gq_pl, gsf_pl, rq_pl, rsf_pl, f"prime MXFP8 loc ({p_pr},{k_np2})")

        # 12. Direct(stage 2) -> Large MC (num_rows < 96 and >= 96) -> Direct(stage 2) stress (Bug 1)
        s2_buf = create_lamport_comm_buffer(group, stage_bytes=2 * 1024 * 1024, device=dev, use_multicast=True)
        xq_d2, xsf_d2 = _make_mxfp8_inputs(24, 7168, rank, 103000, dev)   # ~1.4 MiB <= 2 MiB (Direct)
        xq_l48, xsf_l48 = _make_mxfp8_inputs(48, 7168, rank, 103100, dev) # ~2.8 MiB > 2 MiB, num_rows=48 < 96
        xq_l128, xsf_l128 = _make_mxfp8_inputs(128, 7168, rank, 103200, dev) # ~7.5 MiB > 2 MiB, num_rows=128 >= 96
        rq_d2, rsf_d2 = _ref_ag_mxfp8(xq_d2, xsf_d2, world_size, swizzled=True)
        rq_l48, rsf_l48 = _ref_ag_mxfp8(xq_l48, xsf_l48, world_size, swizzled=True)
        rq_l128, rsf_l128 = _ref_ag_mxfp8(xq_l128, xsf_l128, world_size, swizzled=True)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for it in range(25):
            _ = lamport_all_gather_mxfp8(xq_d2, xsf_d2, s2_buf, swizzled=True)
            _ = lamport_all_gather_mxfp8(xq_d2, xsf_d2, s2_buf, swizzled=True)
            _ = lamport_all_gather_mxfp8(xq_d2, xsf_d2, s2_buf, swizzled=True)
            if (it & 1) == 0:
                gq_l, gsf_l = lamport_all_gather_mxfp8(xq_l48, xsf_l48, s2_buf, swizzled=True)
            else:
                gq_l, gsf_l = lamport_all_gather_mxfp8(xq_l128, xsf_l128, s2_buf, swizzled=True)
            gq_after, gsf_after = lamport_all_gather_mxfp8(xq_d2, xsf_d2, s2_buf, swizzled=True)
        torch.cuda.synchronize(dev)
        _assert_mxfp8_exact(gq_l, gsf_l, rq_l48, rsf_l48, "MXFP8 Direct(s2)->LargeMC(num_rows<96)")
        _assert_mxfp8_exact(gq_after, gsf_after, rq_d2, rsf_d2, "MXFP8 Direct(s2)->LargeMC->Direct(s2)")
        del s2_buf

        # 13. Bug 2 & Bug 4 regressions under high-priority aux_stream (priority=-1) partial SM residency:
        #     (a) Back-to-back idx_mode=2 stress with mutated local indices (strictly 1 writer/r_rel)
        #     (b) Mismatched 16B vs 32B pointer alignment across ranks (zero q_al32 divergence deadlock!)
        hi_stream = torch.cuda.Stream(device=dev, priority=-1)
        locs_b2 = []
        for s in range(4):
            g_b2 = torch.Generator(device=dev).manual_seed(104000 + s)
            locs_b2.append(
                torch.randperm(world_size * 288, generator=g_b2, device=dev, dtype=torch.int32)
                .view(world_size, 288)[rank].contiguous()
            )
        raw_q_mis = torch.randint(0, 120, (288 * 7168 + 64,), dtype=torch.uint8, device=dev)
        q_off_mis = (
            (16 - (raw_q_mis.data_ptr() % 32)) % 32
            if (rank % 2 == 0)
            else ((32 - (raw_q_mis.data_ptr() % 32)) % 32)
        )
        xq_mis = raw_q_mis[q_off_mis : q_off_mis + 288 * 7168].view(288, 7168).view(torch.float8_e4m3fn)
        assert (xq_mis.data_ptr() & 15) == 0
        assert ((xq_mis.data_ptr() & 31) == 16) == (rank % 2 == 0)
        xsf_mis = torch.randint(1, 200, (288, 7168 // 32), dtype=torch.uint8, device=dev)
        rq_mis, rsf_mis = _ref_ag_mxfp8(xq_mis, xsf_mis, world_size, swizzled=True)
        rq_b2_last, rsf_b2_last = _ref_ag_mxfp8(
            xq_c2, xsf_c2, world_size, swizzled=True, dst_row_indices=locs_b2[3], is_local_idx=True
        )
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for step in range(20):
            ev_s.record(main_stream)
            hi_stream.wait_event(ev_s)
            with torch.cuda.stream(hi_stream):
                if (rank % 2) == 0:
                    torch.cuda._sleep(200_000)
                mxfp8_gemm_reduce_scatter(
                    a_rs_q, a_rs_sf, b_rs_q, b_rs_sf, aux_rs_buf, out=out_rs_aux, max_ctas=112
                )
                ev_e.record(hi_stream)
            if (rank % 2) == 1:
                torch.cuda._sleep(200_000)
            # (a) Back-to-back idx_mode=2 (4 consecutive calls covering full 3-stage wraparound!)
            for k_b2 in range(4):
                lamport_all_gather_mxfp8(
                    xq_c2, xsf_c2, cg_buf, swizzled=True, dst_row_indices=locs_b2[k_b2],
                    out_q=oq_c2l, out_sf=osf_c2l, max_ctas=16,
                )
            # (b) Mismatched 16B vs 32B pointer alignment across ranks (sum <= SM count with cooperative GEMM-RS)
            lamport_all_gather_mxfp8(
                xq_mis, xsf_mis, cg_buf, swizzled=True, out_q=oq_c2, out_sf=osf_c2, max_ctas=32
            )
            main_stream.wait_event(ev_e)
        # Also test unthrottled mismatched 16B/32B alignment under high-priority heavy GEMM SM contention
        for step in range(15):
            ev_s.record(main_stream)
            hi_stream.wait_event(ev_s)
            with torch.cuda.stream(hi_stream):
                torch.mm(big_a, big_b, out=big_c)
                torch.mm(big_a, big_b, out=big_c)
                ev_e.record(hi_stream)
            lamport_all_gather_mxfp8(xq_mis, xsf_mis, cg_buf, swizzled=True, out_q=oq_c2, out_sf=osf_c2)
            main_stream.wait_event(ev_e)
        torch.cuda.synchronize(dev)
        _assert_mxfp8_exact(oq_c2l, osf_c2l, rq_b2_last, rsf_b2_last, "Bug 2 back-to-back idx_mode=2 hi_stream")
        _assert_mxfp8_exact(oq_c2, osf_c2, rq_mis, rsf_mis, "Bug 4 mismatched 16B/32B q_al32 hi_stream")
        del aux_rs_buf

        # 14. Multi-slot Path A Direct MC barrier_slot in 0..7 + concurrent 2-stream Direct MC (Bug 5)
        if cg_buf.use_multicast:
            import torch.distributed._symmetric_memory as symm_mem

            p_bs = 64
            pm_bs, pg_bs = mxfp8_swizzled_scale_shape(world_size * p_bs, 7168)
            sq_b0 = symm_mem.empty((world_size * p_bs * 7168,), dtype=torch.uint8, device=dev)
            hq_b0 = symm_mem.rendezvous(sq_b0, group=group)
            sq_b1 = symm_mem.empty((world_size * p_bs * 7168,), dtype=torch.uint8, device=dev)
            hq_b1 = symm_mem.rendezvous(sq_b1, group=group)
            ssf_b0 = symm_mem.empty((pm_bs * pg_bs,), dtype=torch.uint8, device=dev)
            hsf_b0 = symm_mem.rendezvous(ssf_b0, group=group)
            ssf_b1 = symm_mem.empty((pm_bs * pg_bs,), dtype=torch.uint8, device=dev)
            hsf_b1 = symm_mem.rendezvous(ssf_b1, group=group)
            mcq_b0, mcq_b1 = int(hq_b0.multicast_ptr), int(hq_b1.multicast_ptr)
            mcsf_b0, mcsf_b1 = int(hsf_b0.multicast_ptr), int(hsf_b1.multicast_ptr)
            oq_b0 = sq_b0.view(world_size * p_bs, 7168).view(torch.float8_e4m3fn)
            oq_b1 = sq_b1.view(world_size * p_bs, 7168).view(torch.float8_e4m3fn)
            osf_b0 = ssf_b0.view(pm_bs, pg_bs)
            osf_b1 = ssf_b1.view(pm_bs, pg_bs)
            xq_b0, xsf_b0 = _make_mxfp8_inputs(p_bs, 7168, rank, 105000, dev)
            xq_b1, xsf_b1 = _make_mxfp8_inputs(p_bs, 7168, rank, 106000, dev)
            rq_b0, rsf_b0 = _ref_ag_mxfp8(xq_b0, xsf_b0, world_size, swizzled=True)
            rq_b1, rsf_b1 = _ref_ag_mxfp8(xq_b1, xsf_b1, world_size, swizzled=True)
            for slot in range(8):
                osf_b0.fill_(0xAB)
                torch.cuda.synchronize(dev)
                dist.barrier(group=group)
                lamport_all_gather_mxfp8(
                    xq_b0, xsf_b0, cg_buf, swizzled=True, out_q=oq_b0, out_sf=osf_b0,
                    out_q_mc_ptr=mcq_b0, out_sf_mc_ptr=mcsf_b0, barrier_slot=slot,
                )
                _assert_mxfp8_exact(oq_b0, osf_b0, rq_b0, rsf_b0, f"MXFP8 DirectMC barrier_slot={slot}")
            st_a = torch.cuda.Stream(device=dev)
            st_b = torch.cuda.Stream(device=dev)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            for _ in range(15):
                with torch.cuda.stream(st_a):
                    lamport_all_gather_mxfp8(
                        xq_b0, xsf_b0, cg_buf, swizzled=True, out_q=oq_b0, out_sf=osf_b0,
                        out_q_mc_ptr=mcq_b0, out_sf_mc_ptr=mcsf_b0, max_ctas=32, barrier_slot=3,
                    )
                with torch.cuda.stream(st_b):
                    lamport_all_gather_mxfp8(
                        xq_b1, xsf_b1, cg_buf, swizzled=True, out_q=oq_b1, out_sf=osf_b1,
                        out_q_mc_ptr=mcq_b1, out_sf_mc_ptr=mcsf_b1, max_ctas=32, barrier_slot=4,
                    )
            torch.cuda.synchronize(dev)
            _assert_mxfp8_exact(oq_b0, osf_b0, rq_b0, rsf_b0, "MXFP8 Concurrent DirectMC slot=3")
            _assert_mxfp8_exact(oq_b1, osf_b1, rq_b1, rsf_b1, "MXFP8 Concurrent DirectMC slot=4")
            del sq_b0, sq_b1, ssf_b0, ssf_b1, hq_b0, hq_b1, hsf_b0, hsf_b1

        assert "cutlass" not in sys.modules
        dist.barrier(group=group)
        if rank == 0:
            print(
                f"[PASS] lamport_all_gather_mxfp8 distributed suite (world_size={world_size}, "
                f"Path A DirectMC num_stages=2&3 + Path B mc=True/False, swizzled=True/False, "
                f"0xAB zero-pad, sentinel torture, Direct+Large global/local scatter, tiny-stage, "
                f"full interop, 20x CUDA Graph, concurrent aux_stream stress)!"
            )
    finally:
        dist.destroy_process_group()


def _bench_cuda_graph(
    fn, warmup: int, iters: int, dev: torch.device, group: dist.ProcessGroup, *, unroll: int = 12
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
    t_tensor = torch.tensor([t_med], dtype=torch.float32, device=dev)
    dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX, group=group)
    return float(t_tensor.item())


def _calibrate_sleep_cycles(target_us: float, dev: torch.device) -> int:
    if target_us <= 0.0:
        return 0
    # Calibrate torch.cuda._sleep cycles empirically on active GPU
    probe_cycles = 50_000
    torch.cuda._sleep(probe_cycles)
    torch.cuda.synchronize(dev)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20):
        torch.cuda._sleep(probe_cycles)
    e.record()
    torch.cuda.synchronize(dev)
    us_per_probe = s.elapsed_time(e) * 1000.0 / 20.0
    return max(1, int(round(probe_cycles * (target_us / us_per_probe))))


def _run_benchmarks() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        import torch.distributed._symmetric_memory as symm_mem

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD
        k = 7168
        g = k // 32
        buf = create_lamport_comm_buffer(group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=True)

        # Allocate 2 ping-pong symmetric output pairs for Path A DirectMC benchmarking up to P=4096
        max_p = 4096
        pm_max, pg_max = mxfp8_swizzled_scale_shape(world_size * max_p, k)
        symm_q = [symm_mem.empty((world_size * max_p * k,), dtype=torch.uint8, device=dev) for _ in range(2)]
        hdl_q = [symm_mem.rendezvous(t, group=group) for t in symm_q]
        mc_q = [int(h.multicast_ptr) for h in hdl_q]
        symm_sf = [symm_mem.empty((pm_max * pg_max,), dtype=torch.uint8, device=dev) for _ in range(2)]
        hdl_sf = [symm_mem.rendezvous(t, group=group) for t in symm_sf]
        mc_sf = [int(h.multicast_ptr) for h in hdl_sf]

        if rank == 0:
            print(
                f"\n=== Native Joint MXFP8 AllGather: Path A (DirectMC) vs Path B (Staging) vs BF16+Q "
                f"(W={world_size}, K={k}, CUDA Graph median, {world_size}-rank MAX) ==="
            )
            print(
                f"{'P':>5} | {'MX8 Tot':>9} | {'PathA Swz':>10} | {'PathA Lin':>10} | {'A BusBW':>9} | "
                f"{'PathB Swz':>10} | {'PathB Lin':>10} | {'BF16+Q':>10} | {'A vs BF16+Q':>11}"
            )
            print("-" * 109)

        for p in (6, 48, 96, 192, 212, 288, 1024, 4096):
            x_bf16 = torch.randn((p, k), dtype=torch.bfloat16, device=dev)
            x_q, x_sf = mxfp8_quant(x_bf16, swizzled=False)
            pm, pg = mxfp8_swizzled_scale_shape(world_size * p, k)
            out_q = torch.empty((world_size * p, k), dtype=torch.float8_e4m3fn, device=dev)
            out_sf_sw = torch.empty((pm, pg), dtype=torch.uint8, device=dev)
            out_sf_lin = torch.empty((world_size * p, g), dtype=torch.uint8, device=dev)
            out_bf16 = torch.empty((world_size * p, k), dtype=torch.bfloat16, device=dev)

            oq_mc = [t[: world_size * p * k].view(world_size * p, k).view(torch.float8_e4m3fn) for t in symm_q]
            osf_mc_sw = [t[: pm * pg].view(pm, pg) for t in symm_sf]
            osf_mc_lin = [t[: world_size * p * g].view(world_size * p, g) for t in symm_sf]

            iters = 30 if p <= 288 else 15
            # Ping-pong 2 symmetric slots per unrolled call (2 calls per fn() -> unroll=6 => 12 calls)
            t_mc_sw = _bench_cuda_graph(
                lambda: (
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[0], out_sf=osf_mc_sw[0],
                        out_q_mc_ptr=mc_q[0], out_sf_mc_ptr=mc_sf[0],
                    ),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[1], out_sf=osf_mc_sw[1],
                        out_q_mc_ptr=mc_q[1], out_sf_mc_ptr=mc_sf[1],
                    ),
                ),
                4, iters, dev, group, unroll=6,
            ) / 2.0
            t_mc_lin = _bench_cuda_graph(
                lambda: (
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=False, out_q=oq_mc[0], out_sf=osf_mc_lin[0],
                        out_q_mc_ptr=mc_q[0], out_sf_mc_ptr=mc_sf[0],
                    ),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=False, out_q=oq_mc[1], out_sf=osf_mc_lin[1],
                        out_q_mc_ptr=mc_q[1], out_sf_mc_ptr=mc_sf[1],
                    ),
                ),
                4, iters, dev, group, unroll=6,
            ) / 2.0
            t_mx_sw = _bench_cuda_graph(
                lambda: lamport_all_gather_mxfp8(x_q, x_sf, buf, swizzled=True, out_q=out_q, out_sf=out_sf_sw),
                6, iters, dev, group,
            )
            t_mx_lin = _bench_cuda_graph(
                lambda: lamport_all_gather_mxfp8(x_q, x_sf, buf, swizzled=False, out_q=out_q, out_sf=out_sf_lin),
                6, iters, dev, group,
            )
            t_bf16_q = _bench_cuda_graph(
                lambda: (
                    lamport_all_gather(x_bf16, buf, out=out_bf16),
                    mxfp8_quant(out_bf16, swizzled=True, out_q=out_q, out_scale=out_sf_sw),
                ),
                6, iters, dev, group,
            )

            if rank == 0:
                tot_bytes = world_size * p * (k + g)
                bus_a = (tot_bytes * (world_size - 1) / world_size) / (t_mc_sw * 1e3)
                sz_str = (
                    f"{tot_bytes / 1024:.0f} KiB"
                    if tot_bytes < 1024 * 1024
                    else f"{tot_bytes / (1024 * 1024):.1f} MiB"
                )
                print(
                    f"{p:>5} | {sz_str:>9} | {t_mc_sw:>7.2f} us | {t_mc_lin:>7.2f} us | "
                    f"{bus_a:>6.1f} GB/s | {t_mx_sw:>7.2f} us | {t_mx_lin:>7.2f} us | "
                    f"{t_bf16_q:>7.2f} us | {t_bf16_q / t_mc_sw:>10.2f}x"
                )

        # Direct-Scatter MXFP8 AG (swizzled=True): Path A vs Path B vs BF16 Scatter-AG + Q
        if rank == 0:
            print(
                f"\n=== Fused Direct-Scatter MXFP8 AG (swizzled=True, Zigzag PCP, W={world_size}, K={k}) ==="
            )
            print(
                f"{'P':>5} | {'MX8 Tot':>9} | {'PathA [W*P]':>11} | {'PathA [P]':>10} | "
                f"{'PathB [W*P]':>11} | {'PathB [P]':>10} | {'BF16Sc+Q':>10} | {'A vs BF16':>9}"
            )
            print("-" * 96)

        for p in (48, 192, 212, 288, 1024, 4096):
            x_bf16 = torch.randn((p, k), dtype=torch.bfloat16, device=dev)
            x_q, x_sf = mxfp8_quant(x_bf16, swizzled=False)
            pm, pg = mxfp8_swizzled_scale_shape(world_size * p, k)
            out_q = torch.empty((world_size * p, k), dtype=torch.float8_e4m3fn, device=dev)
            out_sf_sw = torch.empty((pm, pg), dtype=torch.uint8, device=dev)
            out_bf16 = torch.empty((world_size * p, k), dtype=torch.bfloat16, device=dev)
            oq_mc = [t[: world_size * p * k].view(world_size * p, k).view(torch.float8_e4m3fn) for t in symm_q]
            osf_mc_sw = [t[: pm * pg].view(pm, pg) for t in symm_sf]
            perm_g = _make_zigzag_pcp_perm(p, world_size, dev, torch.int32)
            perm_l = perm_g.view(world_size, p)[rank].contiguous()

            iters = 30 if p <= 288 else 15
            t_a_g = _bench_cuda_graph(
                lambda: (
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[0], out_sf=osf_mc_sw[0],
                        dst_row_indices=perm_g, out_q_mc_ptr=mc_q[0], out_sf_mc_ptr=mc_sf[0],
                    ),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[1], out_sf=osf_mc_sw[1],
                        dst_row_indices=perm_g, out_q_mc_ptr=mc_q[1], out_sf_mc_ptr=mc_sf[1],
                    ),
                ),
                4, iters, dev, group, unroll=6,
            ) / 2.0
            t_a_l = _bench_cuda_graph(
                lambda: (
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[0], out_sf=osf_mc_sw[0],
                        dst_row_indices=perm_l, out_q_mc_ptr=mc_q[0], out_sf_mc_ptr=mc_sf[0],
                    ),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[1], out_sf=osf_mc_sw[1],
                        dst_row_indices=perm_l, out_q_mc_ptr=mc_q[1], out_sf_mc_ptr=mc_sf[1],
                    ),
                ),
                4, iters, dev, group, unroll=6,
            ) / 2.0
            t_b_g = _bench_cuda_graph(
                lambda: lamport_all_gather_mxfp8(
                    x_q, x_sf, buf, swizzled=True, out_q=out_q, out_sf=out_sf_sw, dst_row_indices=perm_g
                ),
                6, iters, dev, group,
            )
            t_b_l = _bench_cuda_graph(
                lambda: lamport_all_gather_mxfp8(
                    x_q, x_sf, buf, swizzled=True, out_q=out_q, out_sf=out_sf_sw, dst_row_indices=perm_l
                ),
                6, iters, dev, group,
            )
            t_bf16_sc_q = _bench_cuda_graph(
                lambda: (
                    lamport_all_gather(x_bf16, buf, out=out_bf16, dst_row_indices=perm_g),
                    mxfp8_quant(out_bf16, swizzled=True, out_q=out_q, out_scale=out_sf_sw),
                ),
                6, iters, dev, group,
            )
            if rank == 0:
                tot_bytes = world_size * p * (k + g)
                sz_str = (
                    f"{tot_bytes / 1024:.0f} KiB"
                    if tot_bytes < 1024 * 1024
                    else f"{tot_bytes / (1024 * 1024):.1f} MiB"
                )
                print(
                    f"{p:>5} | {sz_str:>9} | {t_a_g:>8.2f} us | {t_a_l:>7.2f} us | "
                    f"{t_b_g:>8.2f} us | {t_b_l:>7.2f} us | {t_bf16_sc_q:>7.2f} us | "
                    f"{t_bf16_sc_q / t_a_l:>8.2f}x"
                )

        # MoE Rank-Skew Resilience Benchmark (P=4096, K=7168, rank 0 straggler delayed by 0/30/50 us)
        p_sk = 4096
        x_bf16 = torch.randn((p_sk, k), dtype=torch.bfloat16, device=dev)
        x_q, x_sf = mxfp8_quant(x_bf16, swizzled=False)
        pm, pg = mxfp8_swizzled_scale_shape(world_size * p_sk, k)
        out_q = torch.empty((world_size * p_sk, k), dtype=torch.float8_e4m3fn, device=dev)
        out_sf_sw = torch.empty((pm, pg), dtype=torch.uint8, device=dev)
        oq_mc = [t[: world_size * p_sk * k].view(world_size * p_sk, k).view(torch.float8_e4m3fn) for t in symm_q]
        osf_mc_sw = [t[: pm * pg].view(pm, pg) for t in symm_sf]
        perm_l = _make_zigzag_pcp_perm(p_sk, world_size, dev, torch.int32).view(world_size, p_sk)[rank].contiguous()

        if rank == 0:
            print(
                f"\n=== MoE Rank-Skew Resilience (P={p_sk}, K={k}, swizzled=True, rank 0 delayed) ==="
            )
            print(
                f"{'Skew':>6} | {'PathA Contig':>12} | {'PathA Loc[P]':>12} | "
                f"{'PathB Contig':>12} | {'PathB Loc[P]':>12} | {'A Absorbed':>11}"
            )
            print("-" * 80)

        t_a_base = 0.0
        for skew_us in (0.0, 30.0, 50.0):
            sleep_cyc = _calibrate_sleep_cycles(skew_us, dev) if rank == 0 else 0

            def _maybe_skew() -> None:
                if sleep_cyc > 0:
                    torch.cuda._sleep(sleep_cyc)

            t_ac = _bench_cuda_graph(
                lambda: (
                    _maybe_skew(),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[0], out_sf=osf_mc_sw[0],
                        out_q_mc_ptr=mc_q[0], out_sf_mc_ptr=mc_sf[0],
                    ),
                    _maybe_skew(),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[1], out_sf=osf_mc_sw[1],
                        out_q_mc_ptr=mc_q[1], out_sf_mc_ptr=mc_sf[1],
                    ),
                ),
                4, 15, dev, group, unroll=6,
            ) / 2.0
            t_al = _bench_cuda_graph(
                lambda: (
                    _maybe_skew(),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[0], out_sf=osf_mc_sw[0],
                        dst_row_indices=perm_l, out_q_mc_ptr=mc_q[0], out_sf_mc_ptr=mc_sf[0],
                    ),
                    _maybe_skew(),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=oq_mc[1], out_sf=osf_mc_sw[1],
                        dst_row_indices=perm_l, out_q_mc_ptr=mc_q[1], out_sf_mc_ptr=mc_sf[1],
                    ),
                ),
                4, 15, dev, group, unroll=6,
            ) / 2.0
            t_bc = _bench_cuda_graph(
                lambda: (
                    _maybe_skew(),
                    lamport_all_gather_mxfp8(x_q, x_sf, buf, swizzled=True, out_q=out_q, out_sf=out_sf_sw),
                ),
                6, 15, dev, group,
            )
            t_bl = _bench_cuda_graph(
                lambda: (
                    _maybe_skew(),
                    lamport_all_gather_mxfp8(
                        x_q, x_sf, buf, swizzled=True, out_q=out_q, out_sf=out_sf_sw, dst_row_indices=perm_l
                    ),
                ),
                6, 15, dev, group,
            )
            if skew_us == 0.0:
                t_a_base = t_al
            if rank == 0:
                abs_str = "baseline" if skew_us == 0.0 else f"{max(0.0, (1.0 - (t_al - t_a_base) / skew_us) * 100.0):5.1f}%"
                print(
                    f"{skew_us:>4.0f}us | {t_ac:>9.2f} us | {t_al:>9.2f} us | "
                    f"{t_bc:>9.2f} us | {t_bl:>9.2f} us | {abs_str:>11}"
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
