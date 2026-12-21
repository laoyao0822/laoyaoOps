"""Tests & benchmarks for SM100/SM103 fused `mxfp8_gemm_reduce_scatter`.

Run single-GPU contract tests via pytest:
    pytest -v tests/test_mxfp8_gemm_rs.py

Run multi-GPU distributed correctness tests (world_size in {2, 4, 6, 8}):
    torchrun --nproc_per_node=8 tests/test_mxfp8_gemm_rs.py --distributed

Run 8-GPU head-to-head benchmark (Decode K=1536 & K=768 + Prefill K=1536, N=7168 MXFP8):
    torchrun --nproc_per_node=8 tests/test_mxfp8_gemm_rs.py --bench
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
    lamport_all_gather_mxfp8,
    lamport_reduce_scatter,
    mxfp8_gemm_reduce_scatter,
    mxfp8_quant,
    mxfp8_swizzled_scale_shape,
)


def _dummy_buf(
    dev: torch.device,
    world_size: int = 8,
    stage_bytes: int = 64 * 1024,
    *,
    mc_base: int = 0,
) -> LamportCommBuffer:
    raw = torch.zeros(
        (3 * stage_bytes + 96 * 24 * 128 + 16384 * 4 + 256,), dtype=torch.uint8, device=dev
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
    )


def _swizzle_ue8m0_32_4_4(scale_2d: torch.Tensor) -> torch.Tensor:
    m, g = scale_2d.shape
    padded_m, padded_g = mxfp8_swizzled_scale_shape(m, g * 32)
    out = torch.zeros((padded_m * padded_g,), dtype=torch.uint8, device=scale_2d.device)
    if m == 0:
        return out.view(padded_m, padded_g)
    r = torch.arange(m, device=scale_2d.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=scale_2d.device, dtype=torch.int64)[None, :]
    n_col_blocks = padded_g // 4
    off = ((r // 128) * n_col_blocks + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)
    out[off] = scale_2d
    return out.view(padded_m, padded_g)


def _dequant_mxfp8_swizzled(q: torch.Tensor, sf_swizzled: torch.Tensor) -> torch.Tensor:
    r, k = q.shape
    g = k // 32
    _, padded_g = mxfp8_swizzled_scale_shape(r, k)
    n_col_blocks = padded_g // 4
    sf_u8 = sf_swizzled.view(torch.uint8).view(-1)
    rr = torch.arange(r, device=q.device, dtype=torch.int64)[:, None]
    cc = torch.arange(g, device=q.device, dtype=torch.int64)[None, :]
    off = ((rr // 128) * n_col_blocks + (cc // 4)) * 512 + (rr % 32) * 16 + ((rr % 128) // 32) * 4 + (cc % 4)
    sf_lin = sf_u8[off].to(torch.int32)
    scale_bits = torch.where(sf_lin == 0, torch.full_like(sf_lin, 0x00400000), sf_lin << 23)
    scale_f32 = scale_bits.view(torch.float32)
    return (q.float().view(r, g, 32) * scale_f32.unsqueeze(-1)).view(r, k)


def test_mxfp8_gemm_rs_exports_and_zero_cutlass() -> None:
    assert hasattr(laoyao_ops, "mxfp8_gemm_reduce_scatter")
    assert "cutlass" not in sys.modules


def test_mxfp8_gemm_rs_fail_fast_contracts() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda", torch.cuda.current_device())
    buf = _dummy_buf(dev, world_size=8, stage_bytes=1024 * 1024)

    a_q = torch.zeros((8 * 16, 128), dtype=torch.float8_e4m3fn, device=dev)
    a_sf = torch.full(mxfp8_swizzled_scale_shape(8 * 16, 128), 127, dtype=torch.uint8, device=dev)
    b_q = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device=dev)
    b_sf = torch.full(mxfp8_swizzled_scale_shape(128, 128), 127, dtype=torch.uint8, device=dev)

    # Bad comm_buf / device / dtype / rank / contiguity
    with pytest.raises(ValueError, match="LamportCommBuffer"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        mxfp8_gemm_reduce_scatter(torch.zeros((8 * 16, 128), dtype=torch.float8_e4m3fn), a_sf, b_q, b_sf, buf)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        mxfp8_gemm_reduce_scatter(a_q.to(torch.bfloat16), a_sf, b_q, b_sf, buf)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q.to(torch.bfloat16), b_sf, buf)
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf.to(torch.int32), b_q, b_sf, buf)
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf.to(torch.float32), buf)
    with pytest.raises(ValueError, match="contiguous 2D"):
        mxfp8_gemm_reduce_scatter(a_q.view(8, 16, 128), a_sf, b_q, b_sf, buf)
    with pytest.raises(ValueError, match="contiguous 2D"):
        mxfp8_gemm_reduce_scatter(a_q.t(), a_sf, b_q, b_sf, buf)
    with pytest.raises(ValueError, match="contiguous"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf.t(), b_q, b_sf, buf)

    # Bad shapes / divisibility
    with pytest.raises(ValueError, match="divisible by world_size"):
        mxfp8_gemm_reduce_scatter(
            torch.zeros((15, 128), dtype=torch.float8_e4m3fn, device=dev), a_sf, b_q, b_sf, buf
        )
    with pytest.raises(ValueError, match="K mismatch"):
        mxfp8_gemm_reduce_scatter(
            a_q, a_sf, torch.zeros((128, 64), dtype=torch.float8_e4m3fn, device=dev), b_sf, buf
        )
    with pytest.raises(ValueError, match="K must be a multiple of 32"):
        mxfp8_gemm_reduce_scatter(
            torch.zeros((8 * 4, 48), dtype=torch.float8_e4m3fn, device=dev),
            a_sf,
            torch.zeros((32, 48), dtype=torch.float8_e4m3fn, device=dev),
            b_sf,
            buf,
        )
    with pytest.raises(ValueError, match="N must be a multiple of 16"):
        mxfp8_gemm_reduce_scatter(
            torch.zeros((8 * 4, 128), dtype=torch.float8_e4m3fn, device=dev),
            a_sf,
            torch.zeros((24, 128), dtype=torch.float8_e4m3fn, device=dev),
            b_sf,
            buf,
        )
    with pytest.raises(ValueError, match="SWIZZLE_32_4_4 shape"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf[:-1].contiguous(), b_q, b_sf, buf)
    with pytest.raises(ValueError, match="SWIZZLE_32_4_4 shape"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf[:-1].contiguous(), buf)

    # Unaligned pointers
    unaligned_a = torch.zeros((8 * 16 * 128 + 16,), dtype=torch.uint8, device=dev)[1:]
    with pytest.raises(ValueError, match="16-byte aligned"):
        mxfp8_gemm_reduce_scatter(
            unaligned_a[: 8 * 16 * 128].view(torch.float8_e4m3fn).view(8 * 16, 128),
            a_sf,
            b_q,
            b_sf,
            buf,
        )
    unaligned_sf = torch.zeros((a_sf.numel() + 16,), dtype=torch.uint8, device=dev)[1:]
    with pytest.raises(ValueError, match="16-byte aligned"):
        mxfp8_gemm_reduce_scatter(a_q, unaligned_sf[: a_sf.numel()], b_q, b_sf, buf)

    # Bad out shape / dtype
    with pytest.raises(ValueError, match="out must be"):
        mxfp8_gemm_reduce_scatter(
            a_q, a_sf, b_q, b_sf, buf, out=torch.empty((8, 128), dtype=torch.bfloat16, device=dev)
        )
    with pytest.raises(ValueError, match="bfloat16"):
        mxfp8_gemm_reduce_scatter(
            a_q, a_sf, b_q, b_sf, buf, out=torch.empty((16, 128), dtype=torch.float16, device=dev)
        )

    # stage_bytes too small (including odd stage_packs forcing P2P even with mc_base != 0)
    tiny_buf = _dummy_buf(dev, world_size=8, stage_bytes=1024)
    with pytest.raises(ValueError, match="too small"):
        mxfp8_gemm_reduce_scatter(
            torch.zeros((8 * 4, 128), dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros(mxfp8_swizzled_scale_shape(8 * 4, 128), dtype=torch.uint8, device=dev),
            torch.zeros((7168, 128), dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros(mxfp8_swizzled_scale_shape(7168, 128), dtype=torch.uint8, device=dev),
            tiny_buf,
        )
    odd_mc_buf = _dummy_buf(dev, world_size=8, stage_bytes=272, mc_base=4096)
    with pytest.raises(ValueError, match="too small"):
        mxfp8_gemm_reduce_scatter(
            torch.zeros((8 * 4, 128), dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros(mxfp8_swizzled_scale_shape(8 * 4, 128), dtype=torch.uint8, device=dev),
            torch.zeros((16, 128), dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros(mxfp8_swizzled_scale_shape(16, 128), dtype=torch.uint8, device=dev),
            odd_mc_buf,
        )

    # Bad max_ctas / num_stages
    for bad_ctas in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_ctas"):
            mxfp8_gemm_reduce_scatter(
                a_q, a_sf, b_q, b_sf, buf, max_ctas=bad_ctas  # type: ignore[arg-type]
            )
    bad_ns_buf = _dummy_buf(dev, world_size=8)
    bad_ns_buf.num_stages = 4
    with pytest.raises(ValueError, match="num_stages"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, bad_ns_buf)
    mc_only_no_mc = _dummy_buf(dev, world_size=8)
    mc_only_no_mc.num_stages = 2
    with pytest.raises(ValueError, match="mc_base != 0"):
        mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, mc_only_no_mc)

    # Empty P=0 early return (verifies AOT bundle presence, 1D & float8_e8m0fnu SF support)
    empty_a = torch.empty((0, 128), dtype=torch.float8_e4m3fn, device=dev)
    empty_sf = torch.empty((0, 4), dtype=torch.uint8, device=dev)
    empty_out = mxfp8_gemm_reduce_scatter(
        empty_a, empty_sf.view(-1), b_q, b_sf.view(torch.float8_e8m0fnu), buf
    )
    assert empty_out.shape == (0, 128) and empty_out.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Distributed Multi-GPU Tests & Benchmarks (torchrun --nproc_per_node=2/4/6/8)
# ---------------------------------------------------------------------------

_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
_REDUCE_SCATTER_FN = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)


def _ref_mxfp8_gemm_rs_fp32(
    a_q: torch.Tensor,
    a_sf: torch.Tensor,
    b_q: torch.Tensor,
    b_sf: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (exact_fp32_sum_bf16, bf16_gemm_then_fp32_rs_bf16)."""
    p = a_q.shape[0] // world_size
    n = b_q.shape[0]
    a_f32 = _dequant_mxfp8_swizzled(a_q, a_sf)
    b_f32 = _dequant_mxfp8_swizzled(b_q, b_sf)
    local_fp32 = torch.mm(a_f32, b_f32.t())
    local_bf16 = local_fp32.to(torch.bfloat16)

    ref_exact_fp32 = torch.empty((p, n), dtype=torch.float32, device=a_q.device)
    _REDUCE_SCATTER_FN(ref_exact_fp32, local_fp32)

    ref_staged_fp32 = torch.empty((p, n), dtype=torch.float32, device=a_q.device)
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

    abs_err_exact = (a_f - re_f).abs()
    max_err_exact = abs_err_exact.max().item()
    rms_ref = re_f.pow(2).mean().sqrt().item()
    rms_err = abs_err_exact.pow(2).mean().sqrt().item()
    rel_rms = rms_err / max(rms_ref, 1e-6)
    cos = torch.nn.functional.cosine_similarity(
        a_f.flatten().unsqueeze(0), re_f.flatten().unsqueeze(0)
    ).item()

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


def _ref_bf16_gemm_rs(a: torch.Tensor, b: torch.Tensor, world_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    p = a.shape[0] // world_size
    n = b.shape[0]
    local_fp32 = torch.mm(a.float(), b.float().t())
    ref_e = torch.empty((p, n), dtype=torch.float32, device=a.device)
    _REDUCE_SCATTER_FN(ref_e, local_fp32)
    ref_s = torch.empty((p, n), dtype=torch.float32, device=a.device)
    _REDUCE_SCATTER_FN(ref_s, local_fp32.to(torch.bfloat16).float())
    return ref_e.to(torch.bfloat16), ref_s.to(torch.bfloat16)


def _make_random_mxfp8(
    m_total: int, n: int, k: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = 1.0 / (k**0.5)
    a_bf = (torch.randn((m_total, k), dtype=torch.bfloat16, device=dev) * scale).contiguous()
    b_bf = torch.randn((n, k), dtype=torch.bfloat16, device=dev)
    a_q, a_sf = mxfp8_quant(a_bf, swizzled=True)
    b_q, b_sf = mxfp8_quant(b_bf, swizzled=True)
    return a_q, a_sf, b_q, b_sf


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

        # 1. Bit-exact integer + power-of-2 scale MXFP8 tests across ALL kernel regimes & K%32/N%16
        exact_cases = [
            (1, 32, 16),
            (6, 128, 128),
            (7, 96, 144),
            (16, 160, 128),
            (37, 256, 256),
            (64, 128, 512),
            (128, 160, 304),
            (131, 256, 304),
            (256, 128, 128),
            (257, 256, 512),
            (512, 128, 768),
        ]
        if rank == 0:
            print(f"[W={world_size}] 1/6 exact integer/pow2 MXFP8 tests ...", flush=True)
        for p, k, n in exact_cases:
            torch.manual_seed(100 + rank * 19 + p + k + n)
            m_tot = world_size * p
            # Keep exact integer sums in [-256, 256] (exact in BF16) while exercising all 4 ks
            # sub-steps (0, 32, 64, 96) and multiple K-tiles with varying UE8M0 scales!
            a_int = torch.zeros((m_tot, k), device=dev, dtype=torch.float32)
            b_int = torch.zeros((n, k), device=dev, dtype=torch.float32)
            for col in (0, 32, 64, 96, 128):
                if col < k:
                    a_int[:, col] = torch.randint(-1, 2, (m_tot,), device=dev).to(torch.float32)
                    b_int[:, col] = torch.randint(-1, 2, (n,), device=dev).to(torch.float32)
            a_q = a_int.to(torch.float8_e4m3fn)
            b_q = b_int.to(torch.float8_e4m3fn)
            # Vary UE8M0 power-of-2 integer scales in {2^0, 2^1} (127, 128) to test exact SF indexing!
            a_sf_lin = torch.randint(127, 129, (m_tot, k // 32), device=dev, dtype=torch.uint8)
            b_sf_lin = torch.randint(127, 129, (n, k // 32), device=dev, dtype=torch.uint8)
            a_sf = _swizzle_ue8m0_32_4_4(a_sf_lin)
            b_sf = _swizzle_ue8m0_32_4_4(b_sf_lin)

            ref_e, ref_s = _ref_mxfp8_gemm_rs_fp32(a_q, a_sf, b_q, b_sf, world_size)
            out = mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf)
            _assert_gemm_rs_close(
                out, ref_e, ref_s, f"exact P={p} K={k} N={n}", exact_zero_err=True
            )

        # 2. Comprehensive random MXFP8 sweep covering Decode & Prefill production, prime/non-divisible + edge shapes
        sweep_cases = [
            (1, 128, 128),
            (3, 128, 256),
            (6, 768, 7168),
            (6, 1536, 7168),
            (7, 160, 144),
            (13, 256, 512),
            (16, 1536, 7168),
            (31, 256, 512),
            (32, 1536, 7168),
            (48, 768, 7168),
            (48, 1536, 7168),
            (63, 256, 512),
            (64, 1536, 7168),
            (65, 256, 512),
            (96, 768, 7168),
            (96, 1024, 7168),
            (96, 1536, 7168),
            (127, 256, 512),
            (128, 1536, 7168),
            (192, 768, 7168),
            (192, 1024, 7168),
            (192, 1536, 7168),
            (193, 256, 512),
            (257, 1536, 7168),
            (288, 768, 7168),
            (288, 1024, 7168),
            (288, 1536, 7168),
            (512, 1536, 7168),
            (1024, 1536, 7168),
            (2048, 1536, 7168),
            (4096, 1536, 7168),
            (512, 3584, 7168),
            (300, 160, 144),
        ]
        if rank == 0:
            print(f"[W={world_size}] 2/6 MXFP8 random sweep tests ...", flush=True)
        for p, k, n in sweep_cases:
            torch.manual_seed(1000 + rank * 37 + p + k + n)
            a_q, a_sf, b_q, b_sf = _make_random_mxfp8(world_size * p, n, k, dev)
            ref_e, ref_s = _ref_mxfp8_gemm_rs_fp32(a_q, a_sf, b_q, b_sf, world_size)
            # Also exercise float8_e8m0fnu + 1D SF view on alternating cases
            a_sf_in = a_sf.view(torch.float8_e8m0fnu).view(-1) if (p % 2 == 0) else a_sf
            b_sf_in = b_sf.view(torch.float8_e8m0fnu).view(-1) if (p % 2 == 0) else b_sf
            out = mxfp8_gemm_reduce_scatter(a_q, a_sf_in, b_q, b_sf_in, buf)
            _assert_gemm_rs_close(out, ref_e, ref_s, f"sweep P={p} K={k} N={n}")

            if p in (6, 48, 96, 192, 288, 1024) and k in (768, 1024, 1536):
                out_pre = torch.empty((p, n), dtype=torch.bfloat16, device=dev)
                ret = mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf, out=out_pre, max_ctas=112)
                assert ret.data_ptr() == out_pre.data_ptr()
                _assert_gemm_rs_close(out_pre, ref_e, ref_s, f"out=/max_ctas=112 P={p} K={k} N={n}")
            if p in (6, 48, 192, 1024) and k == 1536:
                out_cap = mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf, max_ctas=16)
                _assert_gemm_rs_close(out_cap, ref_e, ref_s, f"max_ctas=16 P={p} K={k} N={n}")

        # 3. 60x consecutive calls wraparound with varying P
        p_cycle = [6, 256, 48, 512, 7, 128, 300, 1024]
        if rank == 0:
            print(f"[W={world_size}] 3/6 60x consecutive wraparound ...", flush=True)
        for it in range(60):
            p = p_cycle[it % len(p_cycle)]
            k, n = 1536, 7168
            torch.manual_seed(4000 + it * 17 + rank)
            a_q, a_sf, b_q, b_sf = _make_random_mxfp8(world_size * p, n, k, dev)
            out = mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf)
            if it in (0, 1, 7, 15, 31, 59):
                ref_e, ref_s = _ref_mxfp8_gemm_rs_fp32(a_q, a_sf, b_q, b_sf, world_size)
                _assert_gemm_rs_close(out, ref_e, ref_s, f"consec it={it} P={p}")

        # 4. Aggressive multi-chunk test on small LamportCommBuffer (stage_bytes = 256 KiB)
        #    explicitly tests non-128-aligned P and non-128-aligned p_chunk!
        small_buf = create_lamport_comm_buffer(
            group, stage_bytes=256 * 1024, device=dev, use_multicast=True
        )
        if rank == 0:
            print(f"[W={world_size}] 4/6 small_buf multi-chunk (aligned & unaligned P) ...", flush=True)
        for p, k, n in ((257, 128, 128), (128, 160, 512), (45, 128, 1024), (300, 256, 512)):
            torch.manual_seed(6000 + rank * 23 + p + n)
            a_q, a_sf, b_q, b_sf = _make_random_mxfp8(world_size * p, n, k, dev)
            ref_e, ref_s = _ref_mxfp8_gemm_rs_fp32(a_q, a_sf, b_q, b_sf, world_size)
            out = mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, small_buf)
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
        for p, k, n in ((6, 128, 256), (48, 128, 512), (128, 256, 512), (257, 160, 512)):
            torch.manual_seed(6500 + rank * 29 + p)
            a_q, a_sf, b_q, b_sf = _make_random_mxfp8(world_size * p, n, k, dev)
            ref_e, ref_s = _ref_mxfp8_gemm_rs_fp32(a_q, a_sf, b_q, b_sf, world_size)
            out = mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, p2p_buf)
            _assert_gemm_rs_close(out, ref_e, ref_s, f"p2p_buf P={p} K={k} N={n}")
        del p2p_buf
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        # 4c. 2-Stage MC-only buffer (`num_stages=2`, saves 1/3 symmetric memory):
        #     exercises small/direct 2-slot (`P=6..288`), SHARP `mc_chunked` (`P=512..1024`),
        #     BF16<->MXFP8 interop, and mixed Decode+Prefill CUDA Graph replay (`kMcSlotClean` reset)!
        if buf.mc_base != 0:
            mc2_buf = create_lamport_comm_buffer(
                group, stage_bytes=2 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            if rank == 0:
                print(
                    f"[W={world_size}] 4c/6 2-stage MC-only buffer (eager + mixed CUDA Graph) ...",
                    flush=True,
                )
            for p, k, n, cap in (
                (6, 128, 256, None),
                (48, 128, 512, None),
                (96, 256, 512, 112),
                (192, 128, 512, None),
                (512, 256, 1024, None),
                (48, 128, 512, None),  # post-SHARP re-init of 2-slot Lamport sentinels
            ):
                torch.manual_seed(6800 + rank * 37 + p)
                a_q, a_sf, b_q, b_sf = _make_random_mxfp8(world_size * p, n, k, dev)
                ref_e, ref_s = _ref_mxfp8_gemm_rs_fp32(a_q, a_sf, b_q, b_sf, world_size)
                out = mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, mc2_buf, max_ctas=cap)
                _assert_gemm_rs_close(out, ref_e, ref_s, f"mc2_buf P={p} K={k} N={n} cap={cap}")
            del mc2_buf
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

            mc2_big = create_lamport_comm_buffer(
                group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
            )
            k2, n2 = 1536, 7168
            a2_sm, asf2_sm, b2_q, b2_sf = _make_random_mxfp8(world_size * 6, n2, k2, dev)
            a2_dec, asf2_dec, _, _ = _make_random_mxfp8(world_size * 288, n2, k2, dev)
            a2_pre, asf2_pre, _, _ = _make_random_mxfp8(world_size * 1024, n2, k2, dev)
            a2_bf = torch.randn((world_size * 192, k2), dtype=torch.bfloat16, device=dev) * (1.0 / (k2**0.5))
            b2_bf = torch.randn((n2, k2), dtype=torch.bfloat16, device=dev)
            o2_sm = torch.empty((6, n2), dtype=torch.bfloat16, device=dev)
            o2_dec = torch.empty((288, n2), dtype=torch.bfloat16, device=dev)
            o2_pre = torch.empty((1024, n2), dtype=torch.bfloat16, device=dev)
            o2_bf = torch.empty((192, n2), dtype=torch.bfloat16, device=dev)

            # Warmup outside capture
            mxfp8_gemm_reduce_scatter(a2_sm, asf2_sm, b2_q, b2_sf, mc2_big, out=o2_sm)
            mxfp8_gemm_reduce_scatter(a2_dec, asf2_dec, b2_q, b2_sf, mc2_big, out=o2_dec, max_ctas=112)
            mxfp8_gemm_reduce_scatter(a2_pre, asf2_pre, b2_q, b2_sf, mc2_big, out=o2_pre)
            gemm_reduce_scatter(a2_bf, b2_bf, mc2_big, out=o2_bf, max_ctas=112)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

            g_2s = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_2s):
                mxfp8_gemm_reduce_scatter(a2_sm, asf2_sm, b2_q, b2_sf, mc2_big, out=o2_sm)
                mxfp8_gemm_reduce_scatter(a2_dec, asf2_dec, b2_q, b2_sf, mc2_big, out=o2_dec, max_ctas=112)
                mxfp8_gemm_reduce_scatter(a2_pre, asf2_pre, b2_q, b2_sf, mc2_big, out=o2_pre)
                gemm_reduce_scatter(a2_bf, b2_bf, mc2_big, out=o2_bf, max_ctas=112)

            for it in range(10):
                torch.manual_seed(16800 + it * 13 + rank)
                n_sm, nsf_sm, nb, nbsf = _make_random_mxfp8(world_size * 6, n2, k2, dev)
                n_dec, nsf_dec, _, _ = _make_random_mxfp8(world_size * 288, n2, k2, dev)
                n_pre, nsf_pre, _, _ = _make_random_mxfp8(world_size * 1024, n2, k2, dev)
                a2_sm.copy_(n_sm)
                asf2_sm.copy_(nsf_sm)
                a2_dec.copy_(n_dec)
                asf2_dec.copy_(nsf_dec)
                a2_pre.copy_(n_pre)
                asf2_pre.copy_(nsf_pre)
                b2_q.copy_(nb)
                b2_sf.copy_(nbsf)
                a2_bf.copy_(torch.randn_like(a2_bf) * (1.0 / (k2**0.5)))
                b2_bf.copy_(torch.randn_like(b2_bf))
                g_2s.replay()
                if it in (0, 5, 9):
                    r_e, r_s = _ref_mxfp8_gemm_rs_fp32(a2_sm, asf2_sm, b2_q, b2_sf, world_size)
                    _assert_gemm_rs_close(o2_sm, r_e, r_s, f"mc2_CG sm it={it}")
                    r_e, r_s = _ref_mxfp8_gemm_rs_fp32(a2_dec, asf2_dec, b2_q, b2_sf, world_size)
                    _assert_gemm_rs_close(o2_dec, r_e, r_s, f"mc2_CG dec288 it={it}")
                    r_e, r_s = _ref_mxfp8_gemm_rs_fp32(a2_pre, asf2_pre, b2_q, b2_sf, world_size)
                    _assert_gemm_rs_close(o2_pre, r_e, r_s, f"mc2_CG pre1024 it={it}")
                    r_e, r_s = _ref_bf16_gemm_rs(a2_bf, b2_bf, world_size)
                    _assert_gemm_rs_close(o2_bf, r_e, r_s, f"mc2_CG bf192 it={it}")
            del mc2_big
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)

        # 5. Interleaving mxfp8_gemm_rs <-> bf16 gemm_rs <-> lamport_ag <-> lamport_rs
        #    (Direct & Large) on the SAME LamportCommBuffer!
        t_large = 8192 // world_size
        if rank == 0:
            print(f"[W={world_size}] 5/6 Full Lamport AG/RS + BF16 GemmRS interop ...", flush=True)
        for rep in range(5):
            torch.manual_seed(7000 + rep * 31 + rank)
            x_sm_ag = torch.randn((16, 7168), dtype=torch.bfloat16, device=dev)
            x_sm_rs = torch.randn((world_size * 16, 7168), dtype=torch.bfloat16, device=dev) * 0.25
            _assert_ag_exact(lamport_all_gather(x_sm_ag, buf), _ref_ag(x_sm_ag, world_size), f"int DirectAG r={rep}")
            _assert_rs_parity(lamport_reduce_scatter(x_sm_rs, buf), _ref_rs(x_sm_rs, world_size), f"int DirectRS r={rep}")

            # Direct -> MXFP8 Chunked -> BF16 Single -> MXFP8 Single -> MXFP8 Small
            a_ch, asf_ch, b_q, b_sf = _make_random_mxfp8(world_size * 1024, 7168, 1536, dev)
            ref_ch_e, ref_ch_s = _ref_mxfp8_gemm_rs_fp32(a_ch, asf_ch, b_q, b_sf, world_size)
            _assert_gemm_rs_close(
                mxfp8_gemm_reduce_scatter(a_ch, asf_ch, b_q, b_sf, buf),
                ref_ch_e, ref_ch_s, f"int Direct->MxChunked r={rep}",
            )

            a_bf = torch.randn((world_size * 96, 1536), dtype=torch.bfloat16, device=dev) * (1.0 / (1536**0.5))
            b_bf = torch.randn((7168, 1536), dtype=torch.bfloat16, device=dev)
            ref_bf_e, ref_bf_s = _ref_bf16_gemm_rs(a_bf, b_bf, world_size)
            _assert_gemm_rs_close(
                gemm_reduce_scatter(a_bf, b_bf, buf), ref_bf_e, ref_bf_s, f"int Mx->Bf16Single r={rep}"
            )

            a_sg, asf_sg, _, _ = _make_random_mxfp8(world_size * 96, 7168, 1536, dev)
            ref_sg_e, ref_sg_s = _ref_mxfp8_gemm_rs_fp32(a_sg, asf_sg, b_q, b_sf, world_size)
            _assert_gemm_rs_close(
                mxfp8_gemm_reduce_scatter(a_sg, asf_sg, b_q, b_sf, buf),
                ref_sg_e, ref_sg_s, f"int Bf16->MxSingle r={rep}",
            )

            a_sm, asf_sm, _, _ = _make_random_mxfp8(world_size * 6, 7168, 1536, dev)
            ref_sm_e, ref_sm_s = _ref_mxfp8_gemm_rs_fp32(a_sm, asf_sm, b_q, b_sf, world_size)
            _assert_gemm_rs_close(
                mxfp8_gemm_reduce_scatter(a_sm, asf_sm, b_q, b_sf, buf),
                ref_sm_e, ref_sm_s, f"int MxSingle->MxSmall r={rep}",
            )

            # Direct -> Large AG -> MXFP8 -> Large RS -> MXFP8 -> Direct AG/RS
            x_lg_ag = torch.randn((t_large, 7168), dtype=torch.bfloat16, device=dev)
            _assert_ag_exact(lamport_all_gather(x_lg_ag, buf), _ref_ag(x_lg_ag, world_size), f"int LargeAG r={rep}")
            _assert_gemm_rs_close(
                mxfp8_gemm_reduce_scatter(a_sg, asf_sg, b_q, b_sf, buf),
                ref_sg_e, ref_sg_s, f"int LargeAG->MxSingle r={rep}",
            )
            x_lg_rs = torch.randn((world_size * t_large, 7168), dtype=torch.bfloat16, device=dev) * 0.25
            _assert_rs_parity(lamport_reduce_scatter(x_lg_rs, buf), _ref_rs(x_lg_rs, world_size), f"int LargeRS r={rep}")
            _assert_gemm_rs_close(
                mxfp8_gemm_reduce_scatter(a_ch, asf_ch, b_q, b_sf, buf),
                ref_ch_e, ref_ch_s, f"int LargeRS->MxChunked r={rep}",
            )
            _assert_ag_exact(lamport_all_gather(x_sm_ag, buf), _ref_ag(x_sm_ag, world_size), f"int Mx->DirectAG r={rep}")
            _assert_rs_parity(lamport_reduce_scatter(x_sm_rs, buf), _ref_rs(x_sm_rs, world_size), f"int Mx->DirectRS r={rep}")

        # 6. Full CUDA Graph capture & 20x replay (MXFP8 Chunked + Single + Small + BF16 + AG + RS)
        k_cg, n_cg = 1536, 7168
        a_ch_cg, asf_ch_cg, b_cg, bsf_cg = _make_random_mxfp8(world_size * 1024, n_cg, k_cg, dev)
        a_sg_cg, asf_sg_cg, _, _ = _make_random_mxfp8(world_size * 96, n_cg, k_cg, dev)
        a_sm_cg, asf_sm_cg, _, _ = _make_random_mxfp8(world_size * 6, n_cg, k_cg, dev)
        a_bf_cg = torch.randn((world_size * 48, k_cg), dtype=torch.bfloat16, device=dev) * (1.0 / (k_cg**0.5))
        b_bf_cg = torch.randn((n_cg, k_cg), dtype=torch.bfloat16, device=dev)
        out_ch_cg = torch.empty((1024, n_cg), dtype=torch.bfloat16, device=dev)
        out_sg_cg = torch.empty((96, n_cg), dtype=torch.bfloat16, device=dev)
        out_sm_cg = torch.empty((6, n_cg), dtype=torch.bfloat16, device=dev)
        out_bf_cg = torch.empty((48, n_cg), dtype=torch.bfloat16, device=dev)
        x_ag_cg = torch.randn((32, n_cg), dtype=torch.bfloat16, device=dev)
        out_ag_cg = torch.empty((world_size * 32, n_cg), dtype=torch.bfloat16, device=dev)
        x_rs_cg = torch.randn((world_size * 32, n_cg), dtype=torch.bfloat16, device=dev) * 0.25
        out_rs_cg = torch.empty((32, n_cg), dtype=torch.bfloat16, device=dev)

        # Warmup outside capture
        mxfp8_gemm_reduce_scatter(a_ch_cg, asf_ch_cg, b_cg, bsf_cg, buf, out=out_ch_cg)
        mxfp8_gemm_reduce_scatter(a_sg_cg, asf_sg_cg, b_cg, bsf_cg, buf, out=out_sg_cg)
        mxfp8_gemm_reduce_scatter(a_sm_cg, asf_sm_cg, b_cg, bsf_cg, buf, out=out_sm_cg)
        gemm_reduce_scatter(a_bf_cg, b_bf_cg, buf, out=out_bf_cg)
        lamport_all_gather(x_ag_cg, buf, out=out_ag_cg)
        lamport_reduce_scatter(x_rs_cg, buf, out=out_rs_cg)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)

        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mix):
            mxfp8_gemm_reduce_scatter(a_ch_cg, asf_ch_cg, b_cg, bsf_cg, buf, out=out_ch_cg)
            mxfp8_gemm_reduce_scatter(a_sg_cg, asf_sg_cg, b_cg, bsf_cg, buf, out=out_sg_cg)
            mxfp8_gemm_reduce_scatter(a_sm_cg, asf_sm_cg, b_cg, bsf_cg, buf, out=out_sm_cg)
            gemm_reduce_scatter(a_bf_cg, b_bf_cg, buf, out=out_bf_cg)
            lamport_all_gather(x_ag_cg, buf, out=out_ag_cg)
            lamport_reduce_scatter(x_rs_cg, buf, out=out_rs_cg)

        if rank == 0:
            print(f"[W={world_size}] 6/6 mixed CUDA Graph 20x replay ...", flush=True)
        for it in range(20):
            torch.manual_seed(9000 + it * 29 + rank)
            nq_ch, nsf_ch, nb, nbsf = _make_random_mxfp8(world_size * 1024, n_cg, k_cg, dev)
            nq_sg, nsf_sg, _, _ = _make_random_mxfp8(world_size * 96, n_cg, k_cg, dev)
            nq_sm, nsf_sm, _, _ = _make_random_mxfp8(world_size * 6, n_cg, k_cg, dev)
            a_ch_cg.copy_(nq_ch)
            asf_ch_cg.copy_(nsf_ch)
            a_sg_cg.copy_(nq_sg)
            asf_sg_cg.copy_(nsf_sg)
            a_sm_cg.copy_(nq_sm)
            asf_sm_cg.copy_(nsf_sm)
            b_cg.copy_(nb)
            bsf_cg.copy_(nbsf)
            a_bf_cg.copy_(torch.randn_like(a_bf_cg) * (1.0 / (k_cg**0.5)))
            b_bf_cg.copy_(torch.randn_like(b_bf_cg))
            x_ag_cg.copy_(torch.randn_like(x_ag_cg))
            x_rs_cg.copy_(torch.randn_like(x_rs_cg) * 0.25)
            g_mix.replay()
            if it in (0, 10, 19):
                ref_ch_e, ref_ch_s = _ref_mxfp8_gemm_rs_fp32(a_ch_cg, asf_ch_cg, b_cg, bsf_cg, world_size)
                _assert_gemm_rs_close(out_ch_cg, ref_ch_e, ref_ch_s, f"CG_mix MxChunked it={it}")
                ref_sg_e, ref_sg_s = _ref_mxfp8_gemm_rs_fp32(a_sg_cg, asf_sg_cg, b_cg, bsf_cg, world_size)
                _assert_gemm_rs_close(out_sg_cg, ref_sg_e, ref_sg_s, f"CG_mix MxSingle it={it}")
                ref_sm_e, ref_sm_s = _ref_mxfp8_gemm_rs_fp32(a_sm_cg, asf_sm_cg, b_cg, bsf_cg, world_size)
                _assert_gemm_rs_close(out_sm_cg, ref_sm_e, ref_sm_s, f"CG_mix MxSmall it={it}")
                ref_bf_e, ref_bf_s = _ref_bf16_gemm_rs(a_bf_cg, b_bf_cg, world_size)
                _assert_gemm_rs_close(out_bf_cg, ref_bf_e, ref_bf_s, f"CG_mix Bf16 it={it}")
                _assert_ag_exact(out_ag_cg, _ref_ag(x_ag_cg, world_size), f"CG_mix AG it={it}")
                _assert_rs_parity(out_rs_cg, _ref_rs(x_rs_cg, world_size), f"CG_mix RS it={it}")

        # 7. Bug 1 & Bug 2 regression: async skewed P=4096 mc_chunked (ns=3 & ns=2, zero host sync),
        #    drain_mc_async_slots interleave, and concurrent aux_stream 24-CTA AG2D + heavy GEMM
        #    with inverted per-rank launch order (AB-BA deadlock-freedom test).
        if rank == 0:
            print(f"[W={world_size}] 7/7 async skewed P=4096 + concurrent aux_stream stress ...", flush=True)
        p_st, k_st, n_st = 4096, 1536, 7168
        torch.manual_seed(21000 + rank * 37)
        a_st0, asf_st0, b_st, bsf_st = _make_random_mxfp8(world_size * p_st, n_st, k_st, dev)
        a_st1, asf_st1, _, _ = _make_random_mxfp8(world_size * p_st, n_st, k_st, dev)
        out_st0 = torch.empty((p_st, n_st), dtype=torch.bfloat16, device=dev)
        out_st1 = torch.empty((p_st, n_st), dtype=torch.bfloat16, device=dev)
        ref_st0_e, ref_st0_s = _ref_mxfp8_gemm_rs_fp32(a_st0, asf_st0, b_st, bsf_st, world_size)
        ref_st1_e, ref_st1_s = _ref_mxfp8_gemm_rs_fp32(a_st1, asf_st1, b_st, bsf_st, world_size)
        skew_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
        skew_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)

        def _skew_delay(step: int) -> None:
            for _ in range((rank + step) % world_size):
                torch.mm(skew_a, skew_b)

        # 7a. Async skewed P=4096 mc_chunked on both 3-stage (64 MiB) and 2-stage (32 MiB)
        st_bufs = [("ns3", buf)]
        if buf.use_multicast:
            st_bufs.append(
                (
                    "ns2",
                    create_lamport_comm_buffer(
                        group, stage_bytes=32 * 1024 * 1024, device=dev, use_multicast=True, num_stages=2
                    ),
                )
            )
        for tag, sbuf in st_bufs:
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            for step in range(30):
                _skew_delay(step)
                if (step & 1) == 0:
                    mxfp8_gemm_reduce_scatter(a_st0, asf_st0, b_st, bsf_st, sbuf, out=out_st0)
                else:
                    mxfp8_gemm_reduce_scatter(a_st1, asf_st1, b_st, bsf_st, sbuf, out=out_st1)
            torch.cuda.synchronize(dev)
            _assert_gemm_rs_close(out_st0, ref_st0_e, ref_st0_s, f"skewed P=4096 {tag} even")
            _assert_gemm_rs_close(out_st1, ref_st1_e, ref_st1_s, f"skewed P=4096 {tag} odd")

        # 7b. Async skewed drain_mc_async_slots interleave (mc_chunked <-> Direct AG/RS/MXFP8 AG)
        xq_il = torch.randn((64, 7168), dtype=torch.bfloat16, device=dev)
        xq_il_q, xq_il_sf = mxfp8_quant(xq_il, swizzled=False)
        x_rs_il = torch.randn((world_size * 96, 7168), dtype=torch.bfloat16, device=dev) * 0.25
        pm_il, pg_il = mxfp8_swizzled_scale_shape(world_size * 64, 7168)
        oq_il = torch.empty((world_size * 64, 7168), dtype=torch.float8_e4m3fn, device=dev)
        osf_il = torch.empty((pm_il, pg_il), dtype=torch.uint8, device=dev)
        oag_il = torch.empty((world_size * 64, 7168), dtype=torch.bfloat16, device=dev)
        ors_il = torch.empty((96, 7168), dtype=torch.bfloat16, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for step in range(20):
            _skew_delay(step)
            mxfp8_gemm_reduce_scatter(a_st0, asf_st0, b_st, bsf_st, buf, out=out_st0)
            _skew_delay(step + 3)
            if (step % 3) == 0:
                lamport_all_gather_mxfp8(xq_il_q, xq_il_sf, buf, swizzled=True, out_q=oq_il, out_sf=osf_il)
            elif (step % 3) == 1:
                lamport_all_gather(xq_il, buf, out=oag_il)
            else:
                lamport_reduce_scatter(x_rs_il, buf, out=ors_il)
        torch.cuda.synchronize(dev)
        _assert_gemm_rs_close(out_st0, ref_st0_e, ref_st0_s, "skewed drain_mc interleave")
        _assert_ag_exact(oag_il, _ref_ag(xq_il, world_size), "skewed drain_mc Direct AG")
        _assert_rs_parity(ors_il, _ref_rs(x_rs_il, world_size), "skewed drain_mc Direct RS (P=96)")

        # 7c. Concurrent mc_chunked (default max_ctas=None) || aux_stream 24-CTA AG2D + heavy GEMM
        if buf.use_multicast:
            import torch.distributed._symmetric_memory as symm_mem

            sbuf_2s = st_bufs[1][1]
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

            big_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
            big_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
            big_c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
            aux_stream = torch.cuda.Stream(device=dev, priority=-1)
            main_stream = torch.cuda.current_stream(dev)
            ev_s, ev_e = torch.cuda.Event(), torch.cuda.Event()

            a_d288, asf_d288, _, _ = _make_random_mxfp8(world_size * 288, n_st, k_st, dev)
            out_d288 = torch.empty((288, n_st), dtype=torch.bfloat16, device=dev)
            ref_d288_e, ref_d288_s = _ref_mxfp8_gemm_rs_fp32(a_d288, asf_d288, b_st, bsf_st, world_size)
            huge_cap = (1 << 32) + 1

            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            for step in range(20):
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
                        mxfp8_gemm_reduce_scatter(
                            a_d288, asf_d288, b_st, bsf_st, buf, out=out_d288, max_ctas=cap_s
                        )
                    else:
                        mxfp8_gemm_reduce_scatter(
                            a_st0, asf_st0, b_st, bsf_st, sbuf_2s, out=out_st0, max_ctas=cap_s
                        )
                else:
                    if use_direct:
                        mxfp8_gemm_reduce_scatter(
                            a_d288, asf_d288, b_st, bsf_st, buf, out=out_d288, max_ctas=cap_s
                        )
                    else:
                        mxfp8_gemm_reduce_scatter(
                            a_st0, asf_st0, b_st, bsf_st, sbuf_2s, out=out_st0, max_ctas=cap_s
                        )
                    with torch.cuda.stream(aux_stream):
                        torch.mm(big_a, big_b, out=big_c)
                        lamport_all_gather_2d_batch(
                            [src_2d], [symm_2d], [mc_2d], aux_buf, max_ctas=24, barrier_slot=1
                        )
                        ev_e.record(aux_stream)
                main_stream.wait_event(ev_e)
            torch.cuda.synchronize(dev)
            _assert_gemm_rs_close(out_d288, ref_d288_e, ref_d288_s, "concurrent Direct288 || hi-prio AG2D")
            _assert_gemm_rs_close(out_st0, ref_st0_e, ref_st0_s, "concurrent mc_chunked || hi-prio AG2D")
            assert torch.equal(symm_2d, ref_2d), "concurrent aux_stream AG2D mismatch"

            # 7d. P0-1 regression: mc_chunked & AG2D (barrier_slot=0 & 1) sharing the SAME buffer
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            for step in range(15):
                _skew_delay(step)
                mxfp8_gemm_reduce_scatter(a_st0, asf_st0, b_st, bsf_st, sbuf_2s, out=out_st0)
                lamport_all_gather_2d_batch(
                    [src_2d], [symm_2d], [mc_2d], sbuf_2s, max_ctas=24, barrier_slot=(step & 1)
                )
            torch.cuda.synchronize(dev)
            _assert_gemm_rs_close(out_st0, ref_st0_e, ref_st0_s, "shared-buf mc_chunked + AG2D")
            assert torch.equal(symm_2d, ref_2d), "shared-buf AG2D slot 0/1 mismatch"

            # 7e. Occupancy & >UINT32_MAX clamp regression on Direct & Chunked (MXFP8 + BF16)
            for ov_cap in (512, (1 << 32) + 1):
                mxfp8_gemm_reduce_scatter(
                    a_st0, asf_st0, b_st, bsf_st, sbuf_2s, out=out_st0, max_ctas=ov_cap
                )
                _assert_gemm_rs_close(out_st0, ref_st0_e, ref_st0_s, f"max_ctas={ov_cap} MXFP8 chunked")
            a_ov, asf_ov, _, _ = _make_random_mxfp8(world_size * 192, n_st, k_st, dev)
            ref_ov_e, ref_ov_s = _ref_mxfp8_gemm_rs_fp32(a_ov, asf_ov, b_st, bsf_st, world_size)
            for ov_cap in (512, (1 << 32) + 1):
                _assert_gemm_rs_close(
                    mxfp8_gemm_reduce_scatter(a_ov, asf_ov, b_st, bsf_st, sbuf_2s, max_ctas=ov_cap),
                    ref_ov_e, ref_ov_s, f"max_ctas={ov_cap} MXFP8 direct",
                )
            a_bov = torch.randn((world_size * 192, k_st), dtype=torch.bfloat16, device=dev) * (1.0 / (k_st**0.5))
            b_bov = torch.randn((n_st, k_st), dtype=torch.bfloat16, device=dev)
            ref_bov_e, ref_bov_s = _ref_bf16_gemm_rs(a_bov, b_bov, world_size)
            for ov_cap in (512, (1 << 32) + 1):
                _assert_gemm_rs_close(
                    gemm_reduce_scatter(a_bov, b_bov, sbuf_2s, max_ctas=ov_cap),
                    ref_bov_e, ref_bov_s, f"max_ctas={ov_cap} BF16 direct",
                )
            del symm_2d, hdl_2d, aux_buf, sbuf_2s
        del st_bufs

        # 7f. P1-5 P2P credit_free regression: gridDim.x > kLargeCtas (max_ctas=128) on skewed P2P
        p2p_buf = create_lamport_comm_buffer(
            group, stage_bytes=16 * 1024 * 1024, device=dev, use_multicast=False
        )
        a_p2p, asf_p2p, b_p2p, bsf_p2p = _make_random_mxfp8(world_size * 256, 7168, 1536, dev)
        ref_p2p_e, ref_p2p_s = _ref_mxfp8_gemm_rs_fp32(a_p2p, asf_p2p, b_p2p, bsf_p2p, world_size)
        out_p2p = torch.empty((256, 7168), dtype=torch.bfloat16, device=dev)
        a_bp2p = torch.randn((world_size * 256, 1536), dtype=torch.bfloat16, device=dev) * (1.0 / (1536**0.5))
        b_bp2p = torch.randn((7168, 1536), dtype=torch.bfloat16, device=dev)
        ref_bp2p_e, ref_bp2p_s = _ref_bf16_gemm_rs(a_bp2p, b_bp2p, world_size)
        out_bp2p = torch.empty((256, 7168), dtype=torch.bfloat16, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group)
        for step in range(10):
            _skew_delay(step)
            mxfp8_gemm_reduce_scatter(a_p2p, asf_p2p, b_p2p, bsf_p2p, p2p_buf, out=out_p2p, max_ctas=128)
            gemm_reduce_scatter(a_bp2p, b_bp2p, p2p_buf, out=out_bp2p, max_ctas=128)
        torch.cuda.synchronize(dev)
        _assert_gemm_rs_close(out_p2p, ref_p2p_e, ref_p2p_s, "P2P credit_free max_ctas=128 MXFP8")
        _assert_gemm_rs_close(out_bp2p, ref_bp2p_e, ref_bp2p_s, "P2P credit_free max_ctas=128 BF16")
        del p2p_buf

        # 7g. Deterministic P2P local-CTA barrier regression (`tiles_per_chunk < cta_cap`, odd stage_packs,
        #     poison-filled out & rank-0 high-priority aux_stream skew -> triggers Bug 1 deterministically).
        p2p_odd_buf = create_lamport_comm_buffer(
            group, stage_bytes=2 * 1024 * 1024 + 16, device=dev, use_multicast=False
        )
        p_odd, k_odd, n_odd = 512, 16384, 256
        torch.manual_seed(24000 + rank * 17)
        a_odd, asf_odd, b_odd, bsf_odd = _make_random_mxfp8(world_size * p_odd, n_odd, k_odd, dev)
        ref_odd_fp32 = torch.empty((p_odd, n_odd), dtype=torch.float32, device=dev)
        _REDUCE_SCATTER_FN(
            ref_odd_fp32,
            torch.mm(_dequant_mxfp8_swizzled(a_odd, asf_odd), _dequant_mxfp8_swizzled(b_odd, bsf_odd).t()),
        )
        ref_odd_e, ref_odd_s = _ref_mxfp8_gemm_rs_fp32(a_odd, asf_odd, b_odd, bsf_odd, world_size)
        out_odd = torch.empty((p_odd, n_odd), dtype=torch.bfloat16, device=dev)
        hi_aux = torch.cuda.Stream(device=dev, priority=-1)
        cur_s = torch.cuda.current_stream(dev)
        ev_o0, ev_o1 = torch.cuda.Event(), torch.cuda.Event()
        sk_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        sk_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        sk_c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
        for rep in range(8):
            out_odd.fill_(77.0)
            torch.cuda.synchronize(dev)
            dist.barrier(group=group)
            if rank == 0:
                ev_o0.record(cur_s)
                hi_aux.wait_event(ev_o0)
                with torch.cuda.stream(hi_aux):
                    for _ in range(6):
                        torch.mm(sk_a, sk_b, out=sk_c)
                    ev_o1.record(hi_aux)
            # tiles_per_chunk = world_size * 2 (16 for W=8) < 24 -> CTAs 16..21 idle during GEMM & reduce p.out!
            cap_odd = ((1 << 32) + 1) if rep == 7 else max(24, world_size * 2 + 8)
            mxfp8_gemm_reduce_scatter(a_odd, asf_odd, b_odd, bsf_odd, p2p_odd_buf, out=out_odd, max_ctas=cap_odd)
            if rank == 0:
                cur_s.wait_event(ev_o1)
            torch.cuda.synchronize(dev)
            diff = (out_odd.float() - ref_odd_fp32).abs()
            max_abs = diff.max().item()
            rel_l2 = (diff.pow(2).sum().sqrt() / ref_odd_fp32.pow(2).sum().sqrt().clamp_min(1e-6)).item()
            assert max_abs < 0.25 and rel_l2 < 0.01, (
                f"mxfp8 P2P odd_stage rep={rep}: max_abs={max_abs:.4f}, rel_l2={rel_l2:.6f}"
            )
            _assert_gemm_rs_close(out_odd, ref_odd_e, ref_odd_s, f"mxfp8 P2P odd_stage rep={rep}")
        del p2p_odd_buf

        assert "cutlass" not in sys.modules
        dist.barrier(group=group)
        if rank == 0:
            print(
                f"[PASS] mxfp8_gemm_reduce_scatter distributed suite (world_size={world_size}, "
                f"exact int/pow2, P=1..4096 sweep, 60x consec, small_buf multi-chunk, P2P fallback, "
                f"Direct+Large AG/RS + BF16 GemmRS interop, 20x mixed CUDA Graph, async skewed + aux stress)!"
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


def _maybe_init_ref_sm100(
    ref_dir: str | None, rank: int, world_size: int, max_m: int, n: int, dev: torch.device, group
):
    if not ref_dir or not os.path.isdir(ref_dir):
        return None
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import torch.distributed._symmetric_memory as symm_mem
    from cutlass import BFloat16, Int32, Int64, cute
    from cutlass.cute.runtime import make_ptr
    from ref_gemm_rs import Sm100GemmRsAr

    partial = symm_mem.empty((max_m, n), dtype=torch.bfloat16, device=dev)
    partial_hdl = symm_mem.rendezvous(partial, group)
    partial_mc_ptr = make_ptr(
        BFloat16, partial_hdl.multicast_ptr, cute.AddressSpace.gmem, assumed_align=32
    )
    grid_m_max = ((max_m + 127) // 128 + 1) // 2 * 2
    num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    flags = symm_mem.empty(grid_m_max * (n // 128) + num_sms, dtype=torch.int32, device=dev)
    flags_hdl = symm_mem.rendezvous(flags, group)
    flags.zero_()
    flags_mc_ptr = make_ptr(Int32, flags_hdl.multicast_ptr, cute.AddressSpace.gmem, assumed_align=16)
    peer_flag_ptr = make_ptr(Int64, flags_hdl.buffer_ptrs_dev, cute.AddressSpace.gmem, assumed_align=8)
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    compiled = {
        cg: Sm100GemmRsAr.compile(rank, world_size, cg, False, dtype="mxfp8")
        for cg in (1, 2)
    }

    def run_sm100(a_q, a_sf, b_q, b_sf, out_buf):
        m = a_q.shape[0]
        grid_m = (m + 127) // 128
        cg = 2 if (m >= 1024 or grid_m % 2 == 0) else 1
        grid_m = (grid_m + cg - 1) // cg * cg
        num_tiles = grid_m * (n // 128)
        num_ctas = (min(num_tiles, num_sms) // cg) * cg
        compiled[cg](
            a_q,
            b_q,
            a_sf.view(torch.float8_e8m0fnu).view(-1),
            b_sf.view(torch.float8_e8m0fnu).view(-1),
            partial[:m],
            partial_mc_ptr,
            out_buf,
            flags,
            flags_mc_ptr,
            peer_flag_ptr,
            num_ctas,
        )

    return run_sm100


def _run_benchmarks(ref_sm100_dir: str | None = None) -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        group = dist.group.WORLD
        n = 7168
        buf = create_lamport_comm_buffer(
            group, stage_bytes=64 * 1024 * 1024, device=dev, use_multicast=True
        )
        run_sm100 = _maybe_init_ref_sm100(
            ref_sm100_dir, rank, world_size, world_size * 4096, n, dev, group
        )

        # Part A: Decode KDA o_proj (K=1536, N=7168, CUDA Graph)
        if rank == 0:
            print(f"\n=== Part A: Decode KDA o_proj MXFP8 (W={world_size}, K=1536, N={n}, CUDA Graph) ===")
            hdr = f"{'P':>5} | {'M':>5} | {'_scMM':>8} | {'scMM+Lamp':>9} | {'Ours(CG)':>9}"
            if run_sm100 is not None:
                hdr += f" | {'Sm100(CG)':>9} | {'vs Sm100':>8}"
            hdr += f" | {'vs Lamp':>8}"
            print(hdr)
            print("-" * len(hdr))

        for p in (6, 48, 96, 192, 288):
            k = 1536
            m_tot = world_size * p
            a_q, a_sf, b_q, b_sf = _make_random_mxfp8(m_tot, n, k, dev)
            b_qt = b_q.t()
            a_sf_e8 = a_sf.view(torch.float8_e8m0fnu)
            b_sf_e8 = b_sf.view(torch.float8_e8m0fnu)
            mm_out = torch.empty((m_tot, n), dtype=torch.bfloat16, device=dev)
            rs_out = torch.empty((p, n), dtype=torch.bfloat16, device=dev)

            unroll = 10 if p <= 96 else 6
            iters = 25

            def _scmm():
                torch._scaled_mm(a_q, b_qt, scale_a=a_sf_e8, scale_b=b_sf_e8, out_dtype=torch.bfloat16, out=mm_out)

            def _scmm_lamp():
                torch._scaled_mm(a_q, b_qt, scale_a=a_sf_e8, scale_b=b_sf_e8, out_dtype=torch.bfloat16, out=mm_out)
                lamport_reduce_scatter(mm_out, buf, out=rs_out)

            def _ours():
                mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf, out=rs_out)

            t_mm = _bench_cuda_graph(_scmm, 4, iters, unroll, dev, group)
            t_lamp = _bench_cuda_graph(_scmm_lamp, 4, iters, unroll, dev, group)
            t_ours = _bench_cuda_graph(_ours, 4, iters, unroll, dev, group)
            t_sm100 = None
            if run_sm100 is not None:
                t_sm100 = _bench_cuda_graph(
                    lambda: run_sm100(a_q, a_sf, b_q, b_sf, rs_out), 4, iters, unroll, dev, group
                )
            if rank == 0:
                line = f"{p:>5} | {m_tot:>5} | {t_mm:>5.1f} us | {t_lamp:>6.1f} us | {t_ours:>6.1f} us"
                if t_sm100 is not None:
                    line += f" | {t_sm100:>6.1f} us | {t_sm100/t_ours:>7.2f}x"
                line += f" | {t_lamp/t_ours:>7.2f}x"
                print(line, flush=True)

        # Part B: Decode SE down_proj (K=768, N=7168, default & max_ctas=112, solo & || up)
        if rank == 0:
            print(f"\n=== Part B: Decode SE down_proj MXFP8 (W={world_size}, K=768, N={n}, CUDA Graph) ===")
            hdr = (
                f"{'P':>5} | {'scMM+Lamp':>9} | {'Ours(def)':>9} | {'Ours(112)':>9}"
                + (f" | {'Sm100':>8} | {'vs Sm100':>8}" if run_sm100 is not None else "")
                + f" | {'||up(def)':>9} | {'||up(112)':>9}"
            )
            print(hdr)
            print("-" * len(hdr))

        aux_stream = torch.cuda.Stream(device=dev)
        for p in (6, 48, 96, 192, 288):
            k = 768
            m_tot = world_size * p
            a_q, a_sf, b_q, b_sf = _make_random_mxfp8(m_tot, n, k, dev)
            b_qt = b_q.t()
            a_sf_e8 = a_sf.view(torch.float8_e8m0fnu)
            b_sf_e8 = b_sf.view(torch.float8_e8m0fnu)
            mm_out = torch.empty((m_tot, n), dtype=torch.bfloat16, device=dev)
            rs_out = torch.empty((p, n), dtype=torch.bfloat16, device=dev)

            # Concurrent routed-up stand-in GEMM on auxiliary stream (small [p, 7168] @ [7168, 1536])
            up_a_q, up_a_sf, up_b_q, up_b_sf = _make_random_mxfp8(max(p, 16), 1536, 7168, dev)
            up_b_qt = up_b_q.t()
            up_a_sf_e8 = up_a_sf.view(torch.float8_e8m0fnu)
            up_b_sf_e8 = up_b_sf.view(torch.float8_e8m0fnu)
            up_out = torch.empty((max(p, 16), 1536), dtype=torch.bfloat16, device=dev)

            unroll = 10 if p <= 96 else 6
            iters = 25

            def _scmm_lamp_b():
                torch._scaled_mm(a_q, b_qt, scale_a=a_sf_e8, scale_b=b_sf_e8, out_dtype=torch.bfloat16, out=mm_out)
                lamport_reduce_scatter(mm_out, buf, out=rs_out)

            def _ours_def():
                mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf, out=rs_out)

            def _ours_112():
                mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf, out=rs_out, max_ctas=112)

            ev_fork = torch.cuda.Event()
            ev_join = torch.cuda.Event()

            def _make_par(mc):
                def _run():
                    cur = torch.cuda.current_stream(dev)
                    ev_fork.record(cur)
                    with torch.cuda.stream(aux_stream):
                        aux_stream.wait_event(ev_fork)
                        torch._scaled_mm(
                            up_a_q, up_b_qt, scale_a=up_a_sf_e8, scale_b=up_b_sf_e8,
                            out_dtype=torch.bfloat16, out=up_out,
                        )
                        ev_join.record(aux_stream)
                    mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf, out=rs_out, max_ctas=mc)
                    cur.wait_event(ev_join)
                return _run

            t_lamp = _bench_cuda_graph(_scmm_lamp_b, 4, iters, unroll, dev, group)
            t_def = _bench_cuda_graph(_ours_def, 4, iters, unroll, dev, group)
            t_112 = _bench_cuda_graph(_ours_112, 4, iters, unroll, dev, group)
            t_sm100 = None
            if run_sm100 is not None:
                t_sm100 = _bench_cuda_graph(
                    lambda: run_sm100(a_q, a_sf, b_q, b_sf, rs_out), 4, iters, unroll, dev, group
                )
            t_par_def = _bench_cuda_graph(_make_par(None), 4, iters, unroll, dev, group)
            t_par_112 = _bench_cuda_graph(_make_par(112), 4, iters, unroll, dev, group)
            if rank == 0:
                line = f"{p:>5} | {t_lamp:>6.1f} us | {t_def:>6.1f} us | {t_112:>6.1f} us"
                if t_sm100 is not None:
                    line += f" | {t_sm100:>5.1f} us | {t_sm100/t_def:>7.2f}x"
                line += f" | {t_par_def:>6.1f} us | {t_par_112:>6.1f} us"
                print(line, flush=True)

        # Part C: Prefill KDA o_proj (K=1536, N=7168, Eager & CUDA Graph)
        if rank == 0:
            print(f"\n=== Part C: Prefill KDA o_proj MXFP8 (W={world_size}, K=1536, N={n}) ===")
            hdr = f"{'P':>5} | {'M':>6} | {'_scMM':>8} | {'scMM+Lamp':>9} | {'Ours(CG)':>9} | {'Ours(Eg)':>9}"
            if run_sm100 is not None:
                hdr += f" | {'Sm100(CG)':>9} | {'Sm100(Eg)':>9} | {'CG vsSm':>8} | {'Eg vsSm':>8}"
            hdr += f" | {'vs Lamp':>8}"
            print(hdr)
            print("-" * len(hdr))

        for p in (1024, 2048, 4096):
            k = 1536
            m_tot = world_size * p
            a_q, a_sf, b_q, b_sf = _make_random_mxfp8(m_tot, n, k, dev)
            b_qt = b_q.t()
            a_sf_e8 = a_sf.view(torch.float8_e8m0fnu)
            b_sf_e8 = b_sf.view(torch.float8_e8m0fnu)
            mm_out = torch.empty((m_tot, n), dtype=torch.bfloat16, device=dev)
            rs_out = torch.empty((p, n), dtype=torch.bfloat16, device=dev)

            unroll = 4 if p <= 2048 else 2
            iters = 15

            def _scmm_c():
                torch._scaled_mm(a_q, b_qt, scale_a=a_sf_e8, scale_b=b_sf_e8, out_dtype=torch.bfloat16, out=mm_out)

            def _scmm_lamp_c():
                torch._scaled_mm(a_q, b_qt, scale_a=a_sf_e8, scale_b=b_sf_e8, out_dtype=torch.bfloat16, out=mm_out)
                lamport_reduce_scatter(mm_out, buf, out=rs_out)

            def _ours_c():
                mxfp8_gemm_reduce_scatter(a_q, a_sf, b_q, b_sf, buf, out=rs_out)

            t_mm = _bench_cuda_graph(_scmm_c, 4, iters, unroll, dev, group)
            t_lamp = _bench_cuda_graph(_scmm_lamp_c, 4, iters, unroll, dev, group)
            t_cg = _bench_cuda_graph(_ours_c, 4, iters, unroll, dev, group)
            t_eg = _bench_eager(_ours_c, 6, iters, dev, group)
            t_sm_cg = t_sm_eg = None
            if run_sm100 is not None:
                fn_sm = lambda: run_sm100(a_q, a_sf, b_q, b_sf, rs_out)
                t_sm_cg = _bench_cuda_graph(fn_sm, 4, iters, unroll, dev, group)
                t_sm_eg = _bench_eager(fn_sm, 6, iters, dev, group)
            if rank == 0:
                line = (
                    f"{p:>5} | {m_tot:>6} | {t_mm:>5.1f} us | {t_lamp:>6.1f} us | "
                    f"{t_cg:>6.1f} us | {t_eg:>6.1f} us"
                )
                if t_sm_cg is not None and t_sm_eg is not None:
                    line += (
                        f" | {t_sm_cg:>6.1f} us | {t_sm_eg:>6.1f} us | "
                        f"{t_sm_cg/t_cg:>7.2f}x | {t_sm_eg/t_eg:>7.2f}x"
                    )
                line += f" | {t_lamp/t_cg:>7.2f}x"
                print(line, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--ref-sm100", type=str, default=None)
    args = parser.parse_args()
    if args.distributed:
        _run_distributed_tests()
    elif args.bench:
        _run_benchmarks(args.ref_sm100)
    else:
        pytest.main([__file__, "-v"])
