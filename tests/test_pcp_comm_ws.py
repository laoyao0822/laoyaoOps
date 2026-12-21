"""Tests & benchmarks for Track 6 PCP Prefill SM103 AOT Operators:
  - Track 6a: `lamport_all_gather_2d_batch` (Persistent Batched 2D-Strided NVSwitch MC AllGather)
  - Track 6b: `pcp_dsa_ws_scatter_persist`  (Fused PCP DSA Workspace Scatter + Owned-Page Persist)

Run single-GPU tests (6a contracts + full 6b correctness):
    pytest -v tests/test_pcp_comm_ws.py

Run single-GPU 6b benchmark (32K chunk vs 6 PyTorch ops):
    python3 tests/test_pcp_comm_ws.py --bench-ws

Run multi-GPU 6a distributed correctness (W in {2, 4, 6, 8}):
    torchrun --nproc_per_node=4 tests/test_pcp_comm_ws.py --distributed

Run multi-GPU 6a bandwidth benchmark (W in {2, 4, 6, 8}):
    torchrun --nproc_per_node=4 tests/test_pcp_comm_ws.py --bench-comm
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import pytest
import torch
import torch.distributed as dist

from laoyao_ops._core.loader import load_arch_bundle
from laoyao_ops.api._lamport_ag_2d_batch import lamport_all_gather_2d_batch
from laoyao_ops.api._pcp_dsa_ws import pcp_dsa_ws_scatter_persist
from laoyao_ops.api.comm import (
    LamportCommBuffer,
    create_lamport_comm_buffer,
    lamport_all_gather,
)
from laoyao_ops.api.quant import mxfp8_quant

_EXTRA_TVM_MODULES: list[object] = []


def _maybe_load_standalone_so() -> None:
    """Optional test-only hook injecting standalone `.so` kernels before AOT bundle integration.

    Format: `LAOYAO_TEST_EXTRA_SO="op1=/path/a.so:sym1;op2=/path/b.so:sym2"`
    """
    spec = os.environ.get("LAOYAO_TEST_EXTRA_SO", "").strip()
    if not spec or not torch.cuda.is_available():
        return
    import tvm_ffi

    bundle = load_arch_bundle()
    if bundle is None:
        raise RuntimeError("Base AOT bundle not found while injecting LAOYAO_TEST_EXTRA_SO")
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        mkey, rhs = item.split("=", 1)
        so_path, sym = rhs.rsplit(":", 1)
        if mkey not in bundle.symbols:
            mod = tvm_ffi.load_module(so_path, keep_module_alive=True)
            _EXTRA_TVM_MODULES.append(mod)
            bundle.symbols[mkey] = mod.get_function(sym)


# ===========================================================================
# Helpers
# ===========================================================================


def _dummy_buf(
    dev: torch.device,
    world_size: int = 8,
    stage_bytes: int = 1024 * 1024,
    *,
    num_stages: int = 3,
    mc_base: int = 0x10000,
) -> LamportCommBuffer:
    raw = torch.zeros(
        (num_stages * stage_bytes + 96 * 24 * 128 + 16384 * 4 + 256,),
        dtype=torch.uint8,
        device=dev,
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


def _ref_pcp_dsa_ws_scatter_persist(
    global_packed: torch.Tensor,
    ws_raw: torch.Tensor,
    new_ws_pages: torch.Tensor,
    new_tok_offsets: torch.Tensor,
    *,
    page_size: int,
    mla_row_bytes: int,
    idx_data_bytes: int = 0,
    idx_scale_bytes: int = 0,
    mla_raw_pool: Optional[torch.Tensor] = None,
    idx_raw_pool: Optional[torch.Tensor] = None,
    persist_src_ws: Optional[torch.Tensor] = None,
    persist_dst_phys: Optional[torch.Tensor] = None,
    persist_dst_idx_phys: Optional[torch.Tensor] = None,
) -> None:
    """Bit-exact PyTorch reference matching `pcp_mla_dsa.py:328-355` (plus `<0` skip)."""
    mla_page_bytes = page_size * mla_row_bytes
    idx_row_bytes = idx_data_bytes + idx_scale_bytes
    idx_page_bytes = page_size * idx_row_bytes
    ws_stride = ws_raw.stride(0)
    w_slots = ws_raw.shape[0]

    if global_packed.shape[0] > 0:
        pages_l = new_ws_pages.long()
        offs_l = new_tok_offsets.long()
        valid = pages_l >= 0
        if not bool(valid.all().item()):
            pages_l = pages_l[valid]
            offs_l = offs_l[valid]
            gp = global_packed[valid]
        else:
            gp = global_packed

        if pages_l.numel() > 0:
            ws_mla_u8 = torch.as_strided(
                ws_raw, (w_slots, page_size, mla_row_bytes), (ws_stride, mla_row_bytes, 1)
            )
            ws_mla_u8[pages_l, offs_l] = gp[:, :mla_row_bytes]
            if idx_data_bytes > 0:
                ws_idx_data = torch.as_strided(
                    ws_raw,
                    (w_slots, page_size, idx_data_bytes),
                    (ws_stride, idx_data_bytes, 1),
                    storage_offset=mla_page_bytes,
                )
                ws_idx_data[pages_l, offs_l] = gp[:, mla_row_bytes : mla_row_bytes + idx_data_bytes]
            if idx_scale_bytes > 0:
                ws_idx_scale = torch.as_strided(
                    ws_raw,
                    (w_slots, page_size, idx_scale_bytes),
                    (ws_stride, idx_scale_bytes, 1),
                    storage_offset=mla_page_bytes + page_size * idx_data_bytes,
                )
                ws_idx_scale[pages_l, offs_l] = gp[
                    :, mla_row_bytes + idx_data_bytes : mla_row_bytes + idx_row_bytes
                ]

    if persist_src_ws is not None and persist_src_ws.numel() > 0:
        assert persist_dst_phys is not None and mla_raw_pool is not None
        owned_ws = ws_raw.index_select(0, persist_src_ws.long())
        mla_raw_pool[persist_dst_phys.long(), :mla_page_bytes] = owned_ws[:, :mla_page_bytes]
        if idx_raw_pool is not None and persist_dst_idx_phys is not None and idx_page_bytes > 0:
            idx_raw_pool[persist_dst_idx_phys.long(), :idx_page_bytes] = owned_ws[
                :, mla_page_bytes : mla_page_bytes + idx_page_bytes
            ]


def _pcp_mla_dsa_6ops_baseline(
    global_packed: torch.Tensor,
    ws_raw: torch.Tensor,
    new_ws_pages: torch.Tensor,
    new_tok_offsets: torch.Tensor,
    *,
    page_size: int,
    mla_row_bytes: int,
    idx_data_bytes: int,
    idx_scale_bytes: int,
    mla_raw_pool: torch.Tensor,
    idx_raw_pool: Optional[torch.Tensor],
    persist_src_ws: torch.Tensor,
    persist_dst_phys: torch.Tensor,
    persist_dst_idx_phys: Optional[torch.Tensor],
) -> None:
    """Exact 6-op PyTorch baseline from `pcp_mla_dsa.py:328-355` for benchmarking."""
    w_slots = ws_raw.shape[0]
    mla_page_bytes = page_size * mla_row_bytes
    idx_row_bytes = idx_data_bytes + idx_scale_bytes
    page_stride = mla_page_bytes + page_size * idx_row_bytes

    ws_mla_u8 = torch.as_strided(
        ws_raw, (w_slots, page_size, mla_row_bytes), (page_stride, mla_row_bytes, 1)
    )
    ws_mla_u8[new_ws_pages, new_tok_offsets] = global_packed[:, :mla_row_bytes]
    if idx_row_bytes > 0:
        ws_idx_data = torch.as_strided(
            ws_raw,
            (w_slots, page_size, idx_data_bytes),
            (page_stride, idx_data_bytes, 1),
            storage_offset=mla_page_bytes,
        )
        ws_idx_scale = torch.as_strided(
            ws_raw,
            (w_slots, page_size, idx_scale_bytes),
            (page_stride, idx_scale_bytes, 1),
            storage_offset=mla_page_bytes + page_size * idx_data_bytes,
        )
        ws_idx_data[new_ws_pages, new_tok_offsets] = global_packed[
            :, mla_row_bytes : mla_row_bytes + idx_data_bytes
        ]
        ws_idx_scale[new_ws_pages, new_tok_offsets] = global_packed[
            :, mla_row_bytes + idx_data_bytes : mla_row_bytes + idx_row_bytes
        ]

    if persist_dst_phys.numel() > 0:
        owned_ws = ws_raw.index_select(0, persist_src_ws)
        mla_raw_pool.index_copy_(0, persist_dst_phys, owned_ws[:, :mla_page_bytes])
        if idx_raw_pool is not None and persist_dst_idx_phys is not None and idx_row_bytes > 0:
            idx_raw_pool.index_copy_(0, persist_dst_idx_phys, owned_ws[:, mla_page_bytes:])


# ===========================================================================
# Track 6a Single-GPU Contract Tests
# ===========================================================================


def test_track6_zero_cutlass() -> None:
    assert callable(lamport_all_gather_2d_batch)
    assert callable(pcp_dsa_ws_scatter_persist)
    assert "cutlass" not in sys.modules


def test_lamport_ag_2d_batch_fail_fast_contracts() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    _maybe_load_standalone_so()
    dev = torch.device("cuda", torch.cuda.current_device())
    buf = _dummy_buf(dev, world_size=4, stage_bytes=1024 * 1024, num_stages=2, mc_base=0x10000)
    buf_no_mc = _dummy_buf(dev, world_size=4, stage_bytes=1024 * 1024, num_stages=3, mc_base=0)

    s0 = torch.zeros((4, 32), dtype=torch.bfloat16, device=dev)
    o0 = torch.zeros((16, 32), dtype=torch.bfloat16, device=dev)
    o0_d1 = torch.zeros((4, 128), dtype=torch.bfloat16, device=dev)

    # Bad comm_buf / mc_base / max_ctas
    with pytest.raises(ValueError, match="LamportCommBuffer"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mc_base != 0"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf_no_mc)
    for bad_cta in (0, -4, True, False, 1.5, "24"):
        with pytest.raises(ValueError, match="max_ctas"):
            lamport_all_gather_2d_batch(
                [s0], [o0], [0x20000], buf, max_ctas=bad_cta  # type: ignore[arg-type]
            )

    # Bad sequence counts & mismatches
    with pytest.raises(ValueError, match="1..8"):
        lamport_all_gather_2d_batch([], [], [], buf)
    with pytest.raises(ValueError, match="1..8"):
        lamport_all_gather_2d_batch([s0] * 9, [o0] * 9, [0x20000] * 9, buf)
    with pytest.raises(ValueError, match="equal length"):
        lamport_all_gather_2d_batch([s0, s0], [o0], [0x20000, 0x30000], buf)
    with pytest.raises(ValueError, match="gather_dims length"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf, gather_dims=[0, 1])
    with pytest.raises(ValueError, match="gather_dims"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf, gather_dims=[2])
    with pytest.raises(ValueError, match="gather_dims"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf, gather_dims=[True])  # type: ignore[list-item]

    # Bad out_mc_ptrs
    for bad_ptr in (0, -16, 0x20008, True, "0x20000"):
        with pytest.raises(ValueError, match="out_mc_ptrs"):
            lamport_all_gather_2d_batch(
                [s0], [o0], [bad_ptr], buf  # type: ignore[list-item]
            )

    # Bad devices / dtypes / contiguity / shapes / alignment
    with pytest.raises(ValueError, match="CUDA tensor"):
        lamport_all_gather_2d_batch([s0.cpu()], [o0], [0x20000], buf)
    with pytest.raises(ValueError, match="dtype mismatch"):
        lamport_all_gather_2d_batch([s0], [o0.to(torch.float16)], [0x20000], buf)
    with pytest.raises(ValueError, match="contiguous"):
        lamport_all_gather_2d_batch([s0.t()], [o0], [0x20000], buf)
    with pytest.raises(ValueError, match="expected out.shape"):
        lamport_all_gather_2d_batch([s0], [o0_d1], [0x20000], buf, gather_dims=[0])
    with pytest.raises(ValueError, match="expected out.shape"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf, gather_dims=[1])
    with pytest.raises(ValueError, match="requires 2D"):
        lamport_all_gather_2d_batch(
            [torch.zeros((2, 2, 16), dtype=torch.uint8, device=dev)],
            [torch.zeros((2, 8, 16), dtype=torch.uint8, device=dev)],
            [0x20000],
            buf,
            gather_dims=[1],
        )
    with pytest.raises(ValueError, match="divisible by 16"):
        lamport_all_gather_2d_batch(
            [torch.zeros((1, 8), dtype=torch.uint8, device=dev)],
            [torch.zeros((4, 8), dtype=torch.uint8, device=dev)],
            [0x20000],
            buf,
            gather_dims=[0],
        )
    with pytest.raises(ValueError, match="row bytes.*divisible by 16"):
        lamport_all_gather_2d_batch(
            [torch.zeros((4, 8), dtype=torch.uint8, device=dev)],
            [torch.zeros((4, 32), dtype=torch.uint8, device=dev)],
            [0x20000],
            buf,
            gather_dims=[1],
        )
    unaligned = torch.zeros((4 * 64 + 16,), dtype=torch.uint8, device=dev)[1 : 1 + 4 * 64].view(4, 64)
    with pytest.raises(ValueError, match="16-byte aligned"):
        lamport_all_gather_2d_batch(
            [unaligned], [torch.zeros((16, 64), dtype=torch.uint8, device=dev)], [0x20000], buf
        )

    # barrier_slot validation (0..5)
    with pytest.raises(ValueError, match="barrier_slot"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf, barrier_slot=-1)
    with pytest.raises(ValueError, match="barrier_slot"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf, barrier_slot=6)
    with pytest.raises(ValueError, match="barrier_slot"):
        lamport_all_gather_2d_batch([s0], [o0], [0x20000], buf, barrier_slot=True)

    # Empty 0-row early return works without touching multicast memory
    es0 = torch.empty((0, 64), dtype=torch.float8_e4m3fn, device=dev)
    eo0 = torch.empty((0, 64), dtype=torch.float8_e4m3fn, device=dev)
    es1 = torch.empty((0, 32), dtype=torch.uint8, device=dev)
    eo1 = torch.empty((0, 128), dtype=torch.uint8, device=dev)
    res = lamport_all_gather_2d_batch(
        [es0, es1], [eo0, eo1], [0x20000, 0x30000], buf, gather_dims=[0, 1], max_ctas=24
    )
    assert len(res) == 2 and res[0] is eo0 and res[1] is eo1


# ===========================================================================
# Track 6b Single-GPU Contract, Correctness & CUDA Graph Tests
# ===========================================================================


def test_pcp_dsa_ws_fail_fast_contracts() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    _maybe_load_standalone_so()
    dev = torch.device("cuda", torch.cuda.current_device())

    page_size = 64
    mla_b, idx_d, idx_s = 576, 64, 4
    packed_b = 656
    mla_pb = page_size * mla_b
    idx_pb = page_size * (idx_d + idx_s)
    page_stride = mla_pb + idx_pb

    gp = torch.zeros((8, packed_b), dtype=torch.uint8, device=dev)
    ws = torch.zeros((4, page_stride), dtype=torch.uint8, device=dev)
    pages = torch.zeros((8,), dtype=torch.int32, device=dev)
    offs = torch.arange(8, dtype=torch.int32, device=dev)
    mla_pool = torch.zeros((4, mla_pb), dtype=torch.uint8, device=dev)
    idx_pool = torch.zeros((4, idx_pb), dtype=torch.uint8, device=dev)
    p_src = torch.tensor([1], dtype=torch.int32, device=dev)
    p_dst = torch.tensor([0], dtype=torch.int32, device=dev)

    with pytest.raises(ValueError, match="page_size"):
        pcp_dsa_ws_scatter_persist(gp, ws, pages, offs, page_size=0, mla_row_bytes=mla_b)
    with pytest.raises(ValueError, match="mla_row_bytes"):
        pcp_dsa_ws_scatter_persist(gp, ws, pages, offs, page_size=page_size, mla_row_bytes=0)
    with pytest.raises(ValueError, match="idx_data_bytes"):
        pcp_dsa_ws_scatter_persist(
            gp, ws, pages, offs, page_size=page_size, mla_row_bytes=mla_b, idx_data_bytes=-1
        )
    with pytest.raises(ValueError, match="uint8"):
        pcp_dsa_ws_scatter_persist(
            gp.to(torch.int8), ws, pages, offs, page_size=page_size, mla_row_bytes=mla_b
        )
    with pytest.raises(ValueError, match="int32/int64"):
        pcp_dsa_ws_scatter_persist(
            gp, ws, pages.float(), offs, page_size=page_size, mla_row_bytes=mla_b
        )
    with pytest.raises(ValueError, match="length"):
        pcp_dsa_ws_scatter_persist(
            gp, ws, pages[:4], offs, page_size=page_size, mla_row_bytes=mla_b
        )
    with pytest.raises(ValueError, match="invalid 2D layout"):
        pcp_dsa_ws_scatter_persist(
            gp[:, :500],
            ws,
            pages,
            offs,
            page_size=page_size,
            mla_row_bytes=mla_b,
            idx_data_bytes=idx_d,
            idx_scale_bytes=idx_s,
        )
    with pytest.raises(ValueError, match="both be provided"):
        pcp_dsa_ws_scatter_persist(
            gp, ws, pages, offs, page_size=page_size, mla_row_bytes=mla_b, persist_src_ws=p_src
        )
    with pytest.raises(ValueError, match="mla_raw_pool must be provided"):
        pcp_dsa_ws_scatter_persist(
            gp,
            ws,
            pages,
            offs,
            page_size=page_size,
            mla_row_bytes=mla_b,
            persist_src_ws=p_src,
            persist_dst_phys=p_dst,
        )


@pytest.mark.parametrize(
    "fmt_name,mla_b,idx_d,idx_s,page_size,t_global,n_persist",
    [
        ("fp8_e4m3_mxfp4", 576, 64, 4, 64, 4096, 16),
        ("fp8_e4m3_fp8", 576, 128, 4, 64, 4096, 16),
        ("fp8_e4m3_nodsa", 576, 0, 0, 64, 4096, 16),
        ("fp8_ds_mla_mxfp4", 656, 64, 4, 64, 3072, 12),
        ("fp8_ds_mla_fp8", 656, 128, 4, 64, 3072, 12),
        ("fp8_ds_mla_nodsa", 656, 0, 0, 64, 3072, 12),
        ("bf16_mxfp4", 1152, 64, 4, 64, 2048, 8),
        ("bf16_fp8", 1152, 128, 4, 64, 2048, 8),
        ("bf16_nodsa", 1152, 0, 0, 64, 2048, 8),
        # Unaligned arbitrary byte widths + odd page_size + small T
        ("unaligned_odd", 579, 67, 3, 13, 173, 5),
        ("tiny_1tok_1page", 576, 64, 4, 64, 1, 1),
        ("large_32k_chunk", 576, 64, 4, 64, 32768, 64),
    ],
)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_pcp_dsa_ws_bit_exact_formats(
    fmt_name: str,
    mla_b: int,
    idx_d: int,
    idx_s: int,
    page_size: int,
    t_global: int,
    n_persist: int,
    idx_dtype: torch.dtype,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    _maybe_load_standalone_so()
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(1234 + t_global + mla_b)

    idx_row_b = idx_d + idx_s
    packed_b = ((mla_b + idx_row_b + 15) & ~15) if fmt_name != "unaligned_odd" else (mla_b + idx_row_b + 5)
    mla_pb = page_size * mla_b
    idx_pb = page_size * idx_row_b
    page_stride = mla_pb + idx_pb

    # Build multi-request history-straddling partial pages + full pages + negative skip tokens
    num_pages_needed = max(n_persist + 4, (t_global + page_size - 1) // page_size + 4)
    w_slots = num_pages_needed + 2

    # Start at offset 19 inside ws slot 1 (straddling history tokens 0..18!)
    start_off = min(19, page_size - 1)
    pos = torch.arange(t_global, dtype=torch.int64, device=dev) + start_off
    new_ws_pages = (1 + torch.div(pos, page_size, rounding_mode="floor")).to(idx_dtype)
    new_tok_offsets = torch.remainder(pos, page_size).to(idx_dtype)

    # Mark a few tokens as skipped (< 0) when t_global >= 16
    if t_global >= 16:
        new_ws_pages[0] = -1
        new_ws_pages[t_global // 2] = -7
        new_ws_pages[-1] = -1

    global_packed = torch.randint(0, 256, (t_global, packed_b), dtype=torch.uint8, device=dev, generator=gen)
    # Pre-fill ws_raw with deterministic history pattern (verifies history bytes stay intact!)
    ws_init = torch.randint(0, 256, (w_slots, page_stride), dtype=torch.uint8, device=dev, generator=gen)
    ws_got = ws_init.clone()
    ws_ref = ws_init.clone()

    num_pool_pages = n_persist * 3 + 5
    mla_pool_init = torch.randint(
        0, 256, (num_pool_pages, mla_pb), dtype=torch.uint8, device=dev, generator=gen
    )
    mla_got = mla_pool_init.clone()
    mla_ref = mla_pool_init.clone()

    if idx_pb > 0:
        idx_pool_init = torch.randint(
            0, 256, (num_pool_pages, idx_pb), dtype=torch.uint8, device=dev, generator=gen
        )
        idx_got: Optional[torch.Tensor] = idx_pool_init.clone()
        idx_ref: Optional[torch.Tensor] = idx_pool_init.clone()
    else:
        idx_got = None
        idx_ref = None

    # Include the history-straddling page (slot 1) in persist_src_ws!
    used_ws = torch.arange(1, 1 + n_persist, dtype=idx_dtype, device=dev)
    perm_mla = torch.randperm(num_pool_pages, device=dev, generator=gen)[:n_persist].to(idx_dtype)
    perm_idx = (
        torch.randperm(num_pool_pages, device=dev, generator=gen)[:n_persist].to(idx_dtype)
        if idx_pb > 0
        else None
    )

    pcp_dsa_ws_scatter_persist(
        global_packed,
        ws_got,
        new_ws_pages,
        new_tok_offsets,
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
        mla_raw_pool=mla_got,
        idx_raw_pool=idx_got,
        persist_src_ws=used_ws,
        persist_dst_phys=perm_mla,
        persist_dst_idx_phys=perm_idx,
    )
    _ref_pcp_dsa_ws_scatter_persist(
        global_packed,
        ws_ref,
        new_ws_pages,
        new_tok_offsets,
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
        mla_raw_pool=mla_ref,
        idx_raw_pool=idx_ref,
        persist_src_ws=used_ws,
        persist_dst_phys=perm_mla,
        persist_dst_idx_phys=perm_idx,
    )

    assert torch.equal(ws_got, ws_ref), f"{fmt_name} ({idx_dtype}): ws_raw mismatch"
    assert torch.equal(mla_got, mla_ref), f"{fmt_name} ({idx_dtype}): mla_raw_pool mismatch"
    if idx_got is not None and idx_ref is not None:
        assert torch.equal(idx_got, idx_ref), f"{fmt_name} ({idx_dtype}): idx_raw_pool mismatch"


def test_pcp_dsa_ws_edge_cases_strided_and_cuda_graph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    _maybe_load_standalone_so()
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(7777)

    page_size = 64
    mla_b, idx_d, idx_s = 656, 64, 4
    mla_pb = page_size * mla_b
    idx_pb = page_size * (idx_d + idx_s)
    page_stride = mla_pb + idx_pb

    # 1. T_global == 0, n_persist == 0
    ws0 = torch.randint(0, 256, (4, page_stride), dtype=torch.uint8, device=dev, generator=gen)
    ws0_ref = ws0.clone()
    pcp_dsa_ws_scatter_persist(
        torch.empty((0, 736), dtype=torch.uint8, device=dev),
        ws0,
        torch.empty((0,), dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int64, device=dev),
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
    )
    assert torch.equal(ws0, ws0_ref)

    # 2. T_global == 0, n_persist > 0 (persist-only)
    mla_pool_full = torch.randint(0, 256, (6, mla_pb + 128), dtype=torch.uint8, device=dev, generator=gen)
    idx_pool_full = torch.randint(0, 256, (6, idx_pb + 64), dtype=torch.uint8, device=dev, generator=gen)
    mla_pool_got = mla_pool_full[:, :mla_pb].clone()
    mla_pool_ref = mla_pool_got.clone()
    # Row-strided pools!
    mla_strided_got = mla_pool_full.clone()[:, :mla_pb]
    mla_strided_ref = mla_pool_full.clone()[:, :mla_pb]
    idx_strided_got = idx_pool_full.clone()[:, :idx_pb]
    idx_strided_ref = idx_pool_full.clone()[:, :idx_pb]
    p_src = torch.tensor([1, 3], dtype=torch.int32, device=dev)
    p_dst_m = torch.tensor([4, 0], dtype=torch.int64, device=dev)
    p_dst_i = torch.tensor([2, 5], dtype=torch.int32, device=dev)

    pcp_dsa_ws_scatter_persist(
        torch.empty((0, 736), dtype=torch.uint8, device=dev),
        ws0,
        torch.empty((0,), dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev),
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
        mla_raw_pool=mla_strided_got,
        idx_raw_pool=idx_strided_got,
        persist_src_ws=p_src,
        persist_dst_phys=p_dst_m,
        persist_dst_idx_phys=p_dst_i,
    )
    _ref_pcp_dsa_ws_scatter_persist(
        torch.empty((0, 736), dtype=torch.uint8, device=dev),
        ws0,
        torch.empty((0,), dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev),
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
        mla_raw_pool=mla_strided_ref,
        idx_raw_pool=idx_strided_ref,
        persist_src_ws=p_src,
        persist_dst_phys=p_dst_m,
        persist_dst_idx_phys=p_dst_i,
    )
    assert torch.equal(mla_strided_got, mla_strided_ref)
    assert torch.equal(idx_strided_got, idx_strided_ref)
    assert torch.equal(mla_pool_got, mla_pool_ref)

    # 3. T_global > 0, n_persist == 0 (scatter-only, mixed i32/i64, row-strided global_packed & ws_raw)
    t = 256
    gp_backing = torch.randint(0, 256, (t, 768), dtype=torch.uint8, device=dev, generator=gen)
    gp_strided = gp_backing[:, :736]
    ws_backing = torch.randint(0, 256, (8, page_stride + 256), dtype=torch.uint8, device=dev, generator=gen)
    ws_s_got = ws_backing.clone()[:, :page_stride]
    ws_s_ref = ws_backing.clone()[:, :page_stride]
    pages_i32 = (1 + torch.arange(t, device=dev) // page_size).to(torch.int32)
    offs_i64 = (torch.arange(t, device=dev) % page_size).to(torch.int64)
    pcp_dsa_ws_scatter_persist(
        gp_strided,
        ws_s_got,
        pages_i32,
        offs_i64,
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
        persist_src_ws=torch.empty((0,), dtype=torch.int64, device=dev),
        persist_dst_phys=torch.empty((0,), dtype=torch.int32, device=dev),
    )
    _ref_pcp_dsa_ws_scatter_persist(
        gp_strided,
        ws_s_ref,
        pages_i32,
        offs_i64,
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
    )
    assert torch.equal(ws_s_got, ws_s_ref)

    # 4. CUDA Graph capture & mutated replay (10 replays)
    t_cg = 1024
    n_p = 8
    gp_cg = torch.randint(0, 256, (t_cg, 736), dtype=torch.uint8, device=dev, generator=gen)
    ws_cg = torch.zeros((20, page_stride), dtype=torch.uint8, device=dev)
    mla_cg = torch.zeros((20, mla_pb), dtype=torch.uint8, device=dev)
    idx_cg = torch.zeros((20, idx_pb), dtype=torch.uint8, device=dev)
    pages_cg = (1 + torch.arange(t_cg, device=dev) // page_size).to(torch.int64)
    offs_cg = (torch.arange(t_cg, device=dev) % page_size).to(torch.int64)
    psrc_cg = torch.arange(1, 1 + n_p, dtype=torch.int64, device=dev)
    pdst_m_cg = torch.arange(2, 2 + n_p, dtype=torch.int64, device=dev)
    pdst_i_cg = torch.arange(5, 5 + n_p, dtype=torch.int64, device=dev)

    # Warmup once on default stream
    pcp_dsa_ws_scatter_persist(
        gp_cg,
        ws_cg,
        pages_cg,
        offs_cg,
        page_size=page_size,
        mla_row_bytes=mla_b,
        idx_data_bytes=idx_d,
        idx_scale_bytes=idx_s,
        mla_raw_pool=mla_cg,
        idx_raw_pool=idx_cg,
        persist_src_ws=psrc_cg,
        persist_dst_phys=pdst_m_cg,
        persist_dst_idx_phys=pdst_i_cg,
    )
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pcp_dsa_ws_scatter_persist(
            gp_cg,
            ws_cg,
            pages_cg,
            offs_cg,
            page_size=page_size,
            mla_row_bytes=mla_b,
            idx_data_bytes=idx_d,
            idx_scale_bytes=idx_s,
            mla_raw_pool=mla_cg,
            idx_raw_pool=idx_cg,
            persist_src_ws=psrc_cg,
            persist_dst_phys=pdst_m_cg,
            persist_dst_idx_phys=pdst_i_cg,
        )
    torch.cuda.synchronize(dev)

    for it in range(10):
        gp_new = torch.randint(0, 256, (t_cg, 736), dtype=torch.uint8, device=dev, generator=gen)
        ws_init = torch.randint(0, 256, (20, page_stride), dtype=torch.uint8, device=dev, generator=gen)
        mla_init = torch.randint(0, 256, (20, mla_pb), dtype=torch.uint8, device=dev, generator=gen)
        idx_init = torch.randint(0, 256, (20, idx_pb), dtype=torch.uint8, device=dev, generator=gen)
        gp_cg.copy_(gp_new)
        ws_cg.copy_(ws_init)
        mla_cg.copy_(mla_init)
        idx_cg.copy_(idx_init)
        g.replay()
        torch.cuda.synchronize(dev)

        ws_r = ws_init.clone()
        mla_r = mla_init.clone()
        idx_r = idx_init.clone()
        _ref_pcp_dsa_ws_scatter_persist(
            gp_new,
            ws_r,
            pages_cg,
            offs_cg,
            page_size=page_size,
            mla_row_bytes=mla_b,
            idx_data_bytes=idx_d,
            idx_scale_bytes=idx_s,
            mla_raw_pool=mla_r,
            idx_raw_pool=idx_r,
            persist_src_ws=psrc_cg,
            persist_dst_phys=pdst_m_cg,
            persist_dst_idx_phys=pdst_i_cg,
        )
        assert torch.equal(ws_cg, ws_r), f"CG replay it={it}: ws_raw mismatch"
        assert torch.equal(mla_cg, mla_r), f"CG replay it={it}: mla_raw_pool mismatch"
        assert torch.equal(idx_cg, idx_r), f"CG replay it={it}: idx_raw_pool mismatch"

    # 5. PDL-chained t_global == 0 persist-only test: preceding GPU kernel mutates index arrays
    #    immediately before pcp_dsa_ws_scatter_persist (verifies pdl_wait() happens before index loads).
    p_src_dyn = torch.zeros((n_p,), dtype=torch.int32, device=dev)
    p_dst_m_dyn = torch.zeros((n_p,), dtype=torch.int32, device=dev)
    p_dst_i_dyn = torch.zeros((n_p,), dtype=torch.int32, device=dev)
    empty_gp = torch.empty((0, 736), dtype=torch.uint8, device=dev)
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
    for it in range(10):
        src_vals = torch.randperm(20, device=dev, generator=gen)[:n_p].to(torch.int32)
        dst_m_vals = torch.randperm(20, device=dev, generator=gen)[:n_p].to(torch.int32)
        dst_i_vals = torch.randperm(20, device=dev, generator=gen)[:n_p].to(torch.int32)
        ws_pdl = torch.randint(0, 256, (20, page_stride), dtype=torch.uint8, device=dev, generator=gen)
        mla_pdl = torch.randint(0, 256, (20, mla_pb), dtype=torch.uint8, device=dev, generator=gen)
        idx_pdl = torch.randint(0, 256, (20, idx_pb), dtype=torch.uint8, device=dev, generator=gen)
        mla_pdl_ref = mla_pdl.clone()
        idx_pdl_ref = idx_pdl.clone()
        # GPU-side producer writes index tensors immediately before persist-only launch (no host sync!)
        torch.add(src_vals, 0, out=p_src_dyn)
        torch.add(dst_m_vals, 0, out=p_dst_m_dyn)
        torch.add(dst_i_vals, 0, out=p_dst_i_dyn)
        pcp_dsa_ws_scatter_persist(
            empty_gp,
            ws_pdl,
            empty_i32,
            empty_i32,
            page_size=page_size,
            mla_row_bytes=mla_b,
            idx_data_bytes=idx_d,
            idx_scale_bytes=idx_s,
            mla_raw_pool=mla_pdl,
            idx_raw_pool=idx_pdl,
            persist_src_ws=p_src_dyn,
            persist_dst_phys=p_dst_m_dyn,
            persist_dst_idx_phys=p_dst_i_dyn,
        )
        _ref_pcp_dsa_ws_scatter_persist(
            empty_gp,
            ws_pdl,
            empty_i32,
            empty_i32,
            page_size=page_size,
            mla_row_bytes=mla_b,
            idx_data_bytes=idx_d,
            idx_scale_bytes=idx_s,
            mla_raw_pool=mla_pdl_ref,
            idx_raw_pool=idx_pdl_ref,
            persist_src_ws=src_vals,
            persist_dst_phys=dst_m_vals,
            persist_dst_idx_phys=dst_i_vals,
        )
        assert torch.equal(mla_pdl, mla_pdl_ref), f"PDL persist-only it={it}: mla_raw_pool mismatch"
        assert torch.equal(idx_pdl, idx_pdl_ref), f"PDL persist-only it={it}: idx_raw_pool mismatch"


# ===========================================================================
# Track 6b Single-GPU Latency Benchmark (32K chunk vs 6 PyTorch Ops)
# ===========================================================================


def _bench_single_gpu_fn(fn, *, warmup: int = 10, iters: int = 50, unroll: int = 10, dev: torch.device) -> tuple[float, float]:
    """Return `(eager_us, cudagraph_us)` median latency per call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)

    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    eager_samples = []
    for _ in range(iters):
        s.record()
        for _ in range(unroll):
            fn()
        e.record()
        torch.cuda.synchronize(dev)
        eager_samples.append(s.elapsed_time(e) * 1000.0 / unroll)
    eager_med = sorted(eager_samples)[len(eager_samples) // 2]

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(unroll):
            fn()
    torch.cuda.synchronize(dev)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize(dev)

    cg_samples = []
    for _ in range(iters):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize(dev)
        cg_samples.append(s.elapsed_time(e) * 1000.0 / unroll)
    cg_med = sorted(cg_samples)[len(cg_samples) // 2]
    return eager_med, cg_med


def _run_ws_benchmarks() -> None:
    _maybe_load_standalone_so()
    dev = torch.device("cuda", torch.cuda.current_device())
    t_global = 32768
    page_size = 64
    n_persist = 64  # CP8: 512 total pages / 8 = 64 owned pages/rank
    w_slots = t_global // page_size + 4

    print(
        f"\n=== Track 6b: pcp_dsa_ws_scatter_persist vs 6 PyTorch ops "
        f"(T={t_global}, page_size={page_size}, n_persist={n_persist}, B300) ==="
    )
    print(
        f"{'Config':<20} | {'Traffic':>8} | {'Fused CG':>9} | {'Eff BW':>9} | "
        f"{'6-Op CG':>9} | {'Fused Eg':>9} | {'6-Op Eg':>9} | {'CG Spdup':>8}"
    )
    print("-" * 102)

    configs = [
        ("FP8_E4M3 + MXFP4", 576, 64, 4),
        ("FP8_E4M3 + FP8", 576, 128, 4),
        ("FP8_DS_MLA + MXFP4", 656, 64, 4),
        ("BF16 + MXFP4", 1152, 64, 4),
        ("FP8_E4M3 (no-DSA)", 576, 0, 0),
    ]
    for name, mla_b, idx_d, idx_s in configs:
        idx_row_b = idx_d + idx_s
        packed_b = (mla_b + idx_row_b + 15) & ~15
        mla_pb = page_size * mla_b
        idx_pb = page_size * idx_row_b
        page_stride = mla_pb + idx_pb

        gp = torch.randint(0, 256, (t_global, packed_b), dtype=torch.uint8, device=dev)
        ws = torch.empty((w_slots, page_stride), dtype=torch.uint8, device=dev)
        mla_pool = torch.empty((n_persist * 4, mla_pb), dtype=torch.uint8, device=dev)
        idx_pool = torch.empty((n_persist * 4, idx_pb), dtype=torch.uint8, device=dev) if idx_pb > 0 else None

        pos = torch.arange(t_global, dtype=torch.int64, device=dev)
        pages = 1 + torch.div(pos, page_size, rounding_mode="floor")
        offs = torch.remainder(pos, page_size)
        p_src = torch.arange(1, 1 + n_persist * 8, 8, dtype=torch.int64, device=dev)
        p_dst_m = torch.arange(n_persist, dtype=torch.int64, device=dev)
        p_dst_i = torch.arange(n_persist, dtype=torch.int64, device=dev) if idx_pb > 0 else None

        eg_fused, cg_fused = _bench_single_gpu_fn(
            lambda: pcp_dsa_ws_scatter_persist(
                gp,
                ws,
                pages,
                offs,
                page_size=page_size,
                mla_row_bytes=mla_b,
                idx_data_bytes=idx_d,
                idx_scale_bytes=idx_s,
                mla_raw_pool=mla_pool,
                idx_raw_pool=idx_pool,
                persist_src_ws=p_src,
                persist_dst_phys=p_dst_m,
                persist_dst_idx_phys=p_dst_i,
            ),
            dev=dev,
        )
        eg_ref, cg_ref = _bench_single_gpu_fn(
            lambda: _pcp_mla_dsa_6ops_baseline(
                gp,
                ws,
                pages,
                offs,
                page_size=page_size,
                mla_row_bytes=mla_b,
                idx_data_bytes=idx_d,
                idx_scale_bytes=idx_s,
                mla_raw_pool=mla_pool,
                idx_raw_pool=idx_pool,
                persist_src_ws=p_src,
                persist_dst_phys=p_dst_m,
                persist_dst_idx_phys=p_dst_i,
            ),
            dev=dev,
        )
        # HBM traffic lower bound: read global_packed + write ws_raw + write persisted pools (ws_raw persist read hits L2)
        hbm_bytes = 2 * t_global * (mla_b + idx_row_b) + n_persist * page_stride
        eff_bw_tb = (hbm_bytes / (cg_fused * 1e-6)) / 1e12
        print(
            f"{name:<20} | {hbm_bytes / 1e6:>5.1f} MB | {cg_fused:>6.2f} us | {eff_bw_tb:>6.2f} TB/s | "
            f"{cg_ref:>6.2f} us | {eg_fused:>6.2f} us | {eg_ref:>6.2f} us | {cg_ref / cg_fused:>7.2f}x"
        )


# ===========================================================================
# Track 6a Multi-GPU Distributed Tests & Benchmarks (W in {2, 4, 6, 8})
# ===========================================================================


class _TestPingPongMcPool:
    """2-slot 256B-aligned NVSwitch multicast symmetric buffer for multi-tensor outputs."""

    def __init__(self, group: dist.ProcessGroup, slot_bytes: int, device: torch.device) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        aligned_slot = (slot_bytes + 255) & ~255
        raw = symm_mem.empty((2 * aligned_slot + 256,), dtype=torch.uint8, device=device)
        hdl = symm_mem.rendezvous(raw, group=group)
        pad = (256 - (int(hdl.buffer_ptrs[0]) & 255)) & 255
        raw_mc = int(hdl.multicast_ptr)
        assert raw_mc != 0 and ((raw_mc + pad) & 255) == 0
        self._raw = raw
        self._hdl = hdl
        self._slots = (
            raw[pad : pad + aligned_slot],
            raw[pad + aligned_slot : pad + 2 * aligned_slot],
        )
        self._mc_ptrs = (raw_mc + pad, raw_mc + pad + aligned_slot)
        self._idx = 0

    def next_views(
        self,
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        *,
        align_bytes: int = 256,
    ) -> tuple[list[torch.Tensor], list[int]]:
        slot = self._slots[self._idx]
        mc_base = self._mc_ptrs[self._idx]
        self._idx ^= 1
        outs: list[torch.Tensor] = []
        ptrs: list[int] = []
        off = 0
        for shape, dtype in specs:
            off = (off + align_bytes - 1) & ~(align_bytes - 1)
            nbytes = 1
            for d in shape:
                nbytes *= d
            nbytes *= dtype.itemsize
            view = slot[off : off + nbytes].view(dtype).view(shape)
            outs.append(view)
            ptrs.append(mc_base + off)
            off += nbytes
        return outs, ptrs


def _ref_dist_ag_tensor(x: torch.Tensor, world_size: int, gdim: int, group: dist.ProcessGroup) -> torch.Tensor:
    parts = [torch.empty_like(x.view(torch.uint8)) for _ in range(world_size)]
    dist.all_gather(parts, x.view(torch.uint8).contiguous(), group=group)
    u8 = torch.cat(parts, dim=gdim).contiguous()
    return u8.view(x.dtype)


def _assert_bit_exact(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    g_u8 = got.view(torch.uint8).reshape(-1)
    r_u8 = ref.view(torch.uint8).reshape(-1)
    if not torch.equal(g_u8, r_u8):
        diff = (g_u8 != r_u8).nonzero(as_tuple=False)
        first = int(diff[0].item())
        raise AssertionError(
            f"{label}: {diff.numel()} mismatched bytes, first at {first} "
            f"(got={int(g_u8[first].item())}, ref={int(r_u8[first].item())})"
        )


def _run_distributed_tests() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        _maybe_load_standalone_so()
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD
        h = 7168
        g_h = h // 32  # 224

        buf_3s = create_lamport_comm_buffer(
            group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=True, num_stages=3
        )
        buf_2s = create_lamport_comm_buffer(
            group, stage_bytes=16 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
        )
        assert buf_3s.mc_base != 0 and buf_2s.mc_base != 0

        # Allocate 2-slot PingPong MC pool large enough for K3.1-Pro MXFP8 SE bundle (W<=8 -> ~140 MiB)
        slot_bytes = world_size * (1536 * h + 1536 * g_h + h * 768 + 56 * 3072) + 64 * 1024
        pool = _TestPingPongMcPool(group, slot_bytes, dev)

        # 1. Exact K3.1-Pro MXFP8 Shared-Expert 4-tensor bundle + E2E torch._scaled_mm parity!
        for i_local in (768, 384):
            g_loc = i_local // 32
            sf_tile_b = (g_loc // 4) * 512

            # Deterministic full BF16 weights identical across all ranks, then slice & quantize per rank!
            gen_full = torch.Generator(device=dev).manual_seed(55500 + i_local)
            w_gu_bf16_full = torch.randn((world_size * 2 * i_local, h), dtype=torch.bfloat16, device=dev, generator=gen_full) * 0.25
            w_dn_bf16_full = torch.randn((h, world_size * i_local), dtype=torch.bfloat16, device=dev, generator=gen_full) * 0.25

            # Reference full quantization (unsharded)
            w_gu_q_ref, w_gu_sf_ref = mxfp8_quant(w_gu_bf16_full, swizzled=True)
            w_dn_q_ref, w_dn_sf_ref = mxfp8_quant(w_dn_bf16_full, swizzled=True)

            # Local shard quantization (rank's own slice)
            w_gu_local_bf16 = w_gu_bf16_full[rank * 2 * i_local : (rank + 1) * 2 * i_local].contiguous()
            w_dn_local_bf16 = w_dn_bf16_full[:, rank * i_local : (rank + 1) * i_local].contiguous()
            w_gu_q_loc, w_gu_sf_loc = mxfp8_quant(w_gu_local_bf16, swizzled=True)
            w_dn_q_loc, w_dn_sf_loc = mxfp8_quant(w_dn_local_bf16, swizzled=True)
            w_dn_sf_loc_2d = w_dn_sf_loc.view(h // 128, sf_tile_b)

            for num_stages, cbuf in ((2, buf_2s), (3, buf_3s)):
                epochs_before = cbuf.epochs.clone()
                for max_ctas in (24, None):
                    outs, mc_ptrs = pool.next_views([
                        ((world_size * 2 * i_local, h), torch.float8_e4m3fn),
                        ((world_size * 2 * i_local, g_h), torch.uint8),
                        ((h, world_size * i_local), torch.float8_e4m3fn),
                        ((h // 128, world_size * sf_tile_b), torch.uint8),
                    ])
                    res = lamport_all_gather_2d_batch(
                        [w_gu_q_loc, w_gu_sf_loc, w_dn_q_loc, w_dn_sf_loc_2d],
                        outs,
                        mc_ptrs,
                        cbuf,
                        gather_dims=[0, 0, 1, 1],
                        max_ctas=max_ctas,
                    )
                    tag = f"SE_MXFP8 I={i_local} s={num_stages} ctas={max_ctas}"
                    _assert_bit_exact(res[0], w_gu_q_ref, f"{tag} w_gu_q")
                    _assert_bit_exact(res[1], w_gu_sf_ref, f"{tag} w_gu_sf")
                    _assert_bit_exact(res[2], w_dn_q_ref, f"{tag} w_down_q")
                    _assert_bit_exact(
                        res[3].view(h, world_size * g_loc), w_dn_sf_ref, f"{tag} w_down_sf"
                    )
                    # Verify against dist.all_gather too
                    _assert_bit_exact(res[0], _ref_dist_ag_tensor(w_gu_q_loc, world_size, 0, group), f"{tag} dist gu_q")
                    _assert_bit_exact(res[2], _ref_dist_ag_tensor(w_dn_q_loc, world_size, 1, group), f"{tag} dist dn_q")

                    # E2E torch._scaled_mm verification!
                    if max_ctas == 24 and num_stages == 2:
                        gen_act = torch.Generator(device=dev).manual_seed(99900 + i_local)
                        x_bf16 = torch.randn((256, h), dtype=torch.bfloat16, device=dev, generator=gen_act)
                        x_q, x_sf = mxfp8_quant(x_bf16, swizzled=True)
                        gu_got = torch._scaled_mm(
                            x_q,
                            res[0].t(),
                            scale_a=x_sf.view(torch.float8_e8m0fnu),
                            scale_b=res[1].view(torch.float8_e8m0fnu),
                            out_dtype=torch.bfloat16,
                        )
                        gu_ref = torch._scaled_mm(
                            x_q,
                            w_gu_q_ref.t(),
                            scale_a=x_sf.view(torch.float8_e8m0fnu),
                            scale_b=w_gu_sf_ref.view(torch.float8_e8m0fnu),
                            out_dtype=torch.bfloat16,
                        )
                        assert torch.equal(gu_got, gu_ref), f"{tag}: torch._scaled_mm gate_up mismatch"

                        mid_bf16 = torch.randn(
                            (256, world_size * i_local), dtype=torch.bfloat16, device=dev, generator=gen_act
                        )
                        mid_q, mid_sf = mxfp8_quant(mid_bf16, swizzled=True)
                        dn_got = torch._scaled_mm(
                            mid_q,
                            res[2].t(),
                            scale_a=mid_sf.view(torch.float8_e8m0fnu),
                            scale_b=res[3].view(h, world_size * g_loc).view(torch.float8_e8m0fnu),
                            out_dtype=torch.bfloat16,
                        )
                        dn_ref = torch._scaled_mm(
                            mid_q,
                            w_dn_q_ref.t(),
                            scale_a=mid_sf.view(torch.float8_e8m0fnu),
                            scale_b=w_dn_sf_ref.view(torch.float8_e8m0fnu),
                            out_dtype=torch.bfloat16,
                        )
                        assert torch.equal(dn_got, dn_ref), f"{tag}: torch._scaled_mm down mismatch"

                # Verify epochs[0..6] was NOT mutated at all!
                assert torch.equal(cbuf.epochs, epochs_before), f"epochs mutated on num_stages={num_stages}"

        # 2. 8-segment mixed dtypes, odd row_packs (16B-only v4 path), 16B-only alignment, tiny + empty segs
        gen_r = torch.Generator(device=dev).manual_seed(70000 + rank * 97)
        e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
        srcs_8 = [
            torch.randn((17, 16), dtype=torch.bfloat16, device=dev, generator=gen_r),       # dim=0, 544B (odd packs=34 -> even)
            torch.randn((3, 8), dtype=torch.float16, device=dev, generator=gen_r),          # dim=0, 48B (odd packs=3 -> v4 tail!)
            torch.randn((65, 12), dtype=torch.float32, device=dev, generator=gen_r),        # dim=1, row=48B (odd row_packs=3 -> v4!)
            torch.randint(0, 256, (128, 16), dtype=torch.uint8, device=dev, generator=gen_r).view(torch.float8_e4m3fn),  # dim=1, row=16B (row_packs=1!)
            torch.randint(0, 250, (32, 64), dtype=torch.uint8, device=dev, generator=gen_r).view(e8m0),  # dim=1, row=64B (v8)
            torch.randint(0, 256, (2, 2048), dtype=torch.uint8, device=dev, generator=gen_r),  # dim=1, few rows wide col (rows=2 < ctas)
            torch.empty((0, 64), dtype=torch.uint8, device=dev),                            # dim=0, empty segment mixed in!
            torch.randn((5, 7, 16), dtype=torch.bfloat16, device=dev, generator=gen_r),     # dim=0, 3D tensor
        ]
        dims_8 = [0, 0, 1, 1, 1, 1, 0, 0]
        # Use 16B alignment stride (not 32B!) to explicitly exercise 16B-only unaligned-32B paths
        out_specs_8 = [
            ((world_size * s.shape[0], *s.shape[1:]) if d == 0 else (s.shape[0], world_size * s.shape[1]), s.dtype)
            for s, d in zip(srcs_8, dims_8)
        ]
        outs_8, ptrs_8 = pool.next_views(out_specs_8, align_bytes=16)
        res_8 = lamport_all_gather_2d_batch(
            srcs_8, outs_8, ptrs_8, buf_3s, gather_dims=dims_8, max_ctas=24
        )
        for i, (s, o, d) in enumerate(zip(srcs_8, res_8, dims_8)):
            if s.numel() == 0:
                continue
            ref = _ref_dist_ag_tensor(s, world_size, d, group)
            _assert_bit_exact(o, ref, f"8-seg mix idx={i} dim={d} shape={tuple(s.shape)}")

        # 2b. Regression: 2D gather_dim=1 with rows == 1 (previously crashed on dst_gap_packs check).
        r1_srcs = [
            torch.randn((1, 8), dtype=torch.bfloat16, device=dev),
            torch.randn((1, 16), dtype=torch.bfloat16, device=dev),
            torch.randn((1, 128), dtype=torch.float32, device=dev),
            torch.randn((3, 16), dtype=torch.bfloat16, device=dev),
        ]
        r1_dims = [1, 1, 1, 1]
        r1_specs = [((s.shape[0], world_size * s.shape[1]), s.dtype) for s in r1_srcs]
        r1_outs, r1_ptrs = pool.next_views(r1_specs)
        r1_got = lamport_all_gather_2d_batch(
            r1_srcs, r1_outs, r1_ptrs, buf_2s, gather_dims=r1_dims, max_ctas=12
        )
        for i, (s, o, d) in enumerate(zip(r1_srcs, r1_got, r1_dims)):
            _assert_bit_exact(o, _ref_dist_ag_tensor(s, world_size, d, group), f"rows=1 dim=1 seg={i}")

        # 3. Interleave freely with `lamport_all_gather` on BOTH num_stages=2 and num_stages=3!
        for num_stages, cbuf in ((2, buf_2s), (3, buf_3s)):
            for it in range(6):
                x_ag = torch.randn((128, 256), dtype=torch.bfloat16, device=dev)
                # Direct MC lamport_all_gather (same disjoint MC AG barrier flags!)
                o_ag_l, p_ag_l = pool.next_views([((world_size * 128, 256), torch.bfloat16)])
                got_ag_mc = lamport_all_gather(x_ag, cbuf, out=o_ag_l[0], out_mc_ptr=p_ag_l[0], max_ctas=24)
                _assert_bit_exact(got_ag_mc, _ref_dist_ag_tensor(x_ag, world_size, 0, group), f"interleave s={num_stages} ag_mc it={it}")

                # Batched 2D AG
                s_a = torch.randn((64, 128), dtype=torch.bfloat16, device=dev)
                s_b = torch.randn((128, 64), dtype=torch.bfloat16, device=dev)
                o_2d, p_2d = pool.next_views([
                    ((world_size * 64, 128), torch.bfloat16),
                    ((128, world_size * 64), torch.bfloat16),
                ])
                r_2d = lamport_all_gather_2d_batch([s_a, s_b], o_2d, p_2d, cbuf, gather_dims=[0, 1], max_ctas=12)
                _assert_bit_exact(r_2d[0], _ref_dist_ag_tensor(s_a, world_size, 0, group), f"interleave s={num_stages} 2d[0] it={it}")
                _assert_bit_exact(r_2d[1], _ref_dist_ag_tensor(s_b, world_size, 1, group), f"interleave s={num_stages} 2d[1] it={it}")

                # On num_stages=3, also interleave Path B Direct 3-stage Lamport AG!
                if num_stages == 3:
                    got_ag_b = lamport_all_gather(x_ag, cbuf)
                    _assert_bit_exact(got_ag_b, _ref_dist_ag_tensor(x_ag, world_size, 0, group), f"interleave s=3 ag_direct it={it}")

        # 4. Concurrent dual-stream execution over the SAME LamportCommBuffer:
        #    aux_stream runs 24-CTA lamport_all_gather_2d_batch (barrier_slot=0) concurrently with
        #    main_stream running direct MC lamport_all_gather (16224..16288) and barrier_slot=1!
        aux_stream = torch.cuda.Stream(device=dev)
        aux_s0 = torch.randint(0, 256, (768, h), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        aux_s1 = torch.randint(0, 256, (h, 384), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        main_s0 = torch.randn((256, 512), dtype=torch.bfloat16, device=dev)
        main_s1 = torch.randint(0, 256, (256, 1024), dtype=torch.uint8, device=dev)
        aux_o, aux_p = pool.next_views([
            ((world_size * 768, h), torch.float8_e4m3fn),
            ((h, world_size * 384), torch.float8_e4m3fn),
            ((world_size * 256, 512), torch.bfloat16),
            ((256, world_size * 1024), torch.uint8),
        ])
        aux_ready = torch.cuda.Event()
        torch.cuda.current_stream(dev).synchronize()
        for _ in range(4):
            with torch.cuda.stream(aux_stream):
                lamport_all_gather_2d_batch(
                    [aux_s0, aux_s1], aux_o[:2], aux_p[:2], buf_2s,
                    gather_dims=[0, 1], max_ctas=24, barrier_slot=0,
                )
                aux_ready.record(aux_stream)
            # Launch concurrently on main stream over the EXACT SAME buf_2s!
            lamport_all_gather(main_s0, buf_2s, out=aux_o[2], out_mc_ptr=aux_p[2], max_ctas=24)
            lamport_all_gather_2d_batch(
                [main_s1], [aux_o[3]], [aux_p[3]], buf_2s,
                gather_dims=[1], max_ctas=16, barrier_slot=1,
            )
            torch.cuda.current_stream(dev).wait_event(aux_ready)
            torch.cuda.synchronize(dev)
        _assert_bit_exact(aux_o[0], _ref_dist_ag_tensor(aux_s0, world_size, 0, group), "aux_stream seg0")
        _assert_bit_exact(aux_o[1], _ref_dist_ag_tensor(aux_s1, world_size, 1, group), "aux_stream seg1")
        _assert_bit_exact(aux_o[2], _ref_dist_ag_tensor(main_s0, world_size, 0, group), "main_stream mc_ag")
        _assert_bit_exact(aux_o[3], _ref_dist_ag_tensor(main_s1, world_size, 1, group), "main_stream slot1")

        # 5. CUDA Graph capture & mutated replay (ping-pong 2 slots + interleaved lamport_all_gather)
        cg_s0 = torch.randint(0, 256, (768, h), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        cg_s1 = torch.randint(0, 250, (768, g_h), dtype=torch.uint8, device=dev)
        cg_s2 = torch.randint(0, 256, (h, 384), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        cg_s3 = torch.randint(0, 250, (56, 1536), dtype=torch.uint8, device=dev)
        cg_bf16 = torch.randn((64, 512), dtype=torch.bfloat16, device=dev)

        cg_specs = [
            ((world_size * 768, h), torch.float8_e4m3fn),
            ((world_size * 768, g_h), torch.uint8),
            ((h, world_size * 384), torch.float8_e4m3fn),
            ((56, world_size * 1536), torch.uint8),
            ((world_size * 64, 512), torch.bfloat16),
        ]
        cg_o0, cg_p0 = pool.next_views(cg_specs)
        cg_o1, cg_p1 = pool.next_views(cg_specs)

        # Warmup
        lamport_all_gather_2d_batch(
            [cg_s0, cg_s1, cg_s2, cg_s3], cg_o0[:4], cg_p0[:4], buf_2s, gather_dims=[0, 0, 1, 1], max_ctas=24
        )
        lamport_all_gather(cg_bf16, buf_2s, out=cg_o0[4], out_mc_ptr=cg_p0[4], max_ctas=24)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_comm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_comm):
            lamport_all_gather_2d_batch(
                [cg_s0, cg_s1, cg_s2, cg_s3], cg_o0[:4], cg_p0[:4], buf_2s, gather_dims=[0, 0, 1, 1], max_ctas=24
            )
            lamport_all_gather(cg_bf16, buf_2s, out=cg_o0[4], out_mc_ptr=cg_p0[4], max_ctas=24)
            lamport_all_gather_2d_batch(
                [cg_s0, cg_s1, cg_s2, cg_s3], cg_o1[:4], cg_p1[:4], buf_2s, gather_dims=[0, 0, 1, 1], max_ctas=24
            )
            lamport_all_gather(cg_bf16, buf_2s, out=cg_o1[4], out_mc_ptr=cg_p1[4], max_ctas=24)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        for it in range(10):
            gen_it = torch.Generator(device=dev).manual_seed(88000 + it * 31 + rank * 13)
            cg_s0.view(torch.uint8).copy_(torch.randint(0, 256, cg_s0.shape, dtype=torch.uint8, device=dev, generator=gen_it))
            cg_s1.copy_(torch.randint(0, 250, cg_s1.shape, dtype=torch.uint8, device=dev, generator=gen_it))
            cg_s2.view(torch.uint8).copy_(torch.randint(0, 256, cg_s2.shape, dtype=torch.uint8, device=dev, generator=gen_it))
            cg_s3.copy_(torch.randint(0, 250, cg_s3.shape, dtype=torch.uint8, device=dev, generator=gen_it))
            cg_bf16.copy_(torch.randn(cg_bf16.shape, dtype=torch.bfloat16, device=dev, generator=gen_it))
            g_comm.replay()
            if it in (0, 9):
                torch.cuda.synchronize(dev)
                for idx_s, (s, d) in enumerate(zip([cg_s0, cg_s1, cg_s2, cg_s3], [0, 0, 1, 1])):
                    ref = _ref_dist_ag_tensor(s, world_size, d, group)
                    _assert_bit_exact(cg_o0[idx_s], ref, f"CG slot0 seg={idx_s} it={it}")
                    _assert_bit_exact(cg_o1[idx_s], ref, f"CG slot1 seg={idx_s} it={it}")
                ref_bf = _ref_dist_ag_tensor(cg_bf16, world_size, 0, group)
                _assert_bit_exact(cg_o0[4], ref_bf, f"CG slot0 ag it={it}")
                _assert_bit_exact(cg_o1[4], ref_bf, f"CG slot1 ag it={it}")

        assert "cutlass" not in sys.modules
        dist.barrier(group=group)
        if rank == 0:
            print(
                f"[PASS] lamport_all_gather_2d_batch distributed suite (W={world_size}: "
                f"K3.1-Pro MXFP8 SE I=768 & 384 + E2E torch._scaled_mm bit-exact, "
                f"8-seg mixed/odd-v4/16B-align/empty, num_stages=2&3 interleave, 10x CUDA Graph)!"
            )
    finally:
        dist.destroy_process_group()


def _bench_dist_cuda_graph(
    fn, warmup: int, iters: int, dev: torch.device, group: dist.ProcessGroup, *, unroll: int = 6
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

    for _ in range(4):
        g.replay()
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    samples = []
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize(dev)
        samples.append(s.elapsed_time(e) * 1000.0 / unroll)
    t_med = sorted(samples)[len(samples) // 2]
    t_tensor = torch.tensor([t_med], dtype=torch.float32, device=dev)
    dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX, group=group)
    return float(t_tensor.item())


def _run_comm_benchmarks() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        _maybe_load_standalone_so()
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD
        h = 7168
        g_h = h // 32

        buf = create_lamport_comm_buffer(
            group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
        )
        slot_bytes = world_size * (1536 * h + 1536 * g_h + h * 768 + 56 * 3072) + 64 * 1024
        pool = _TestPingPongMcPool(group, slot_bytes, dev)

        if rank == 0:
            print(
                f"\n=== Track 6a: lamport_all_gather_2d_batch K3.1-Pro MXFP8 SE 4-Tensor Bundle "
                f"(W={world_size}, CUDA Graph median, {world_size}-rank MAX) ==="
            )
            print(
                f"{'I_local':>7} | {'Total AG':>9} | {'24-CTA':>9} | {'24 BusBW':>10} | "
                f"{'Full-SM':>9} | {'Full BusBW':>10} | {'4x NCCL':>9} | {'24 vs NCCL':>10}"
            )
            print("-" * 92)

        for i_local in (384, 768):
            g_loc = i_local // 32
            sf_tile_b = (g_loc // 4) * 512
            srcs = [
                torch.randint(0, 256, (2 * i_local, h), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),
                torch.randint(0, 250, (2 * i_local, g_h), dtype=torch.uint8, device=dev),
                torch.randint(0, 256, (h, i_local), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),
                torch.randint(0, 250, (h // 128, sf_tile_b), dtype=torch.uint8, device=dev),
            ]
            specs = [
                ((world_size * 2 * i_local, h), torch.float8_e4m3fn),
                ((world_size * 2 * i_local, g_h), torch.uint8),
                ((h, world_size * i_local), torch.float8_e4m3fn),
                ((h // 128, world_size * sf_tile_b), torch.uint8),
            ]
            o0, p0 = pool.next_views(specs)
            o1, p1 = pool.next_views(specs)

            t_24 = (
                _bench_dist_cuda_graph(
                    lambda: (
                        lamport_all_gather_2d_batch(
                            srcs, o0, p0, buf, gather_dims=[0, 0, 1, 1], max_ctas=24
                        ),
                        lamport_all_gather_2d_batch(
                            srcs, o1, p1, buf, gather_dims=[0, 0, 1, 1], max_ctas=24
                        ),
                    ),
                    4,
                    20,
                    dev,
                    group,
                    unroll=4,
                )
                / 2.0
            )
            t_full = (
                _bench_dist_cuda_graph(
                    lambda: (
                        lamport_all_gather_2d_batch(
                            srcs, o0, p0, buf, gather_dims=[0, 0, 1, 1], max_ctas=None
                        ),
                        lamport_all_gather_2d_batch(
                            srcs, o1, p1, buf, gather_dims=[0, 0, 1, 1], max_ctas=None
                        ),
                    ),
                    4,
                    20,
                    dev,
                    group,
                    unroll=4,
                )
                / 2.0
            )

            # 4x NCCL all_gather + dim=1 transpose/permute baseline
            _ag_fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            nccl_outs = [torch.empty((world_size, *s.shape), dtype=torch.uint8, device=dev) for s in srcs]
            srcs_u8 = [s.view(torch.uint8) for s in srcs]

            def _nccl_4x() -> None:
                for s_u8, o_u8 in zip(srcs_u8, nccl_outs):
                    _ag_fn(o_u8, s_u8, group=group)
                # Dim-1 interleave copy for w_down_q and w_down_sf
                o0[2].view(torch.uint8).copy_(nccl_outs[2].permute(1, 0, 2).reshape(h, world_size * i_local))
                o0[3].copy_(nccl_outs[3].permute(1, 0, 2).reshape(h // 128, world_size * sf_tile_b))

            t_nccl = _bench_dist_cuda_graph(_nccl_4x, 4, 20, dev, group, unroll=4)

            if rank == 0:
                per_rank_b = sum(s.nbytes for s in srcs)
                tot_b = world_size * per_rank_b
                alg_bus_b = tot_b * (world_size - 1) / world_size
                bw_24 = alg_bus_b / (t_24 * 1e3)
                bw_full = alg_bus_b / (t_full * 1e3)
                print(
                    f"{i_local:>7} | {tot_b / (1024 * 1024):>5.1f} MiB | {t_24:>6.2f} us | "
                    f"{bw_24:>6.1f} GB/s | {t_full:>6.2f} us | {bw_full:>6.1f} GB/s | "
                    f"{t_nccl:>6.2f} us | {t_nccl / t_24:>9.2f}x"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--bench-comm", action="store_true")
    parser.add_argument("--bench-ws", action="store_true")
    args = parser.parse_args()
    if args.distributed:
        _run_distributed_tests()
    elif args.bench_comm:
        _run_comm_benchmarks()
    elif args.bench_ws:
        _run_ws_benchmarks()
    else:
        pytest.main([__file__, "-v"])
