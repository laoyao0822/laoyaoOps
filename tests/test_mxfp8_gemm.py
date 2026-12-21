"""GPU verification & B300 benchmark suite for SM103 low-latency OCP MXFP8 GEMM (`mxfp8_gemm`).

Covers:
- Exact power-of-2 MXFP8 tests (exact FP32/BF16 parity with zero rounding noise)
- Randomized tests across all 4 Kimi K3.1 Pro target projections + edge shapes
  (`M=0, 1, 6, 17, 48, 64, 96, 128, 192, 256, 288, 512, 1024`, `K=32..12288`, `N=16..12288`)
- Both `uint8` and `float8_e8m0fnu` scales, 2D and 1D flat `SWIZZLE_32_4_4` layouts
- `residual=None`, out-of-place `residual`, in-place `out is residual`, row-strided `residual`/`out`
- Bitwise determinism across repeated launches (including Split-K and M-tiled paths)
- CUDA Graph capture & mutated replay (zero-warmup ephemeral capture stream + multiple shapes)
- Direct parity against both FP32 dequant reference and `torch._scaled_mm`
- Strict fail-fast contract checks and zero `cutlass` runtime import
- Head-to-head B300 CUDA Graph benchmark vs `torch._scaled_mm` and `torch._scaled_mm + residual.add_()`
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import torch

from laoyao_ops._core.loader import aot_status, clear_loader_cache
from laoyao_ops.api._mxfp8_gemm import mxfp8_gemm
from laoyao_ops.api.quant import mxfp8_quant, mxfp8_swizzled_scale_shape
from laoyao_ops.kernels.ref.basic import _swizzle_ue8m0_32_4_4_ref

TARGET_SHAPES: tuple[tuple[str, int, int, bool], ...] = (
    ("routed_down", 7168, 3584, False),
    ("routed_up", 3584, 7168, True),
    ("kda_in_proj", 7168, 6288, False),
    ("se_gate_up", 7168, 1536, False),
    ("g_proj", 7168, 12288, False),
    ("q_b_proj", 8192, 7168, False),
    ("o_proj", 12288, 7168, True),
)

TARGET_MS: tuple[int, ...] = (6, 48, 96, 192, 288)
LARGE_BENCH_MS: tuple[int, ...] = (768, 1536, 2304)
PREFILL_BENCH_CASES: tuple[tuple[str, int, int, int], ...] = (
    ("routed_up_pf", 4096, 3584, 7168),
    ("routed_dn_pf", 4096, 7168, 3584),
    ("dsa_g_pf", 4096, 7168, 12288),
    ("dsa_o_pf", 4096, 12288, 7168),
    ("kda_in_pf", 32768, 7168, 6288),
    ("se_gu_pf", 32768, 7168, 1536),
)


def _unswizzle_ue8m0(sf: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Invert Blackwell `SWIZZLE_32_4_4` to linear `[rows, k // 32]` uint8 UE8M0 scales."""
    g = k // 32
    padded_g = ((g + 3) // 4) * 4
    n_col_blocks = padded_g // 4
    flat = sf.view(torch.uint8).reshape(-1)
    if rows == 0:
        return torch.empty((0, g), dtype=torch.uint8, device=sf.device)
    r = torch.arange(rows, device=sf.device, dtype=torch.int64)[:, None]
    c = torch.arange(g, device=sf.device, dtype=torch.int64)[None, :]
    off = (
        ((r // 128) * n_col_blocks + (c // 4)) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (c % 4)
    )
    return flat[off]


def _dequant_mxfp8(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Exact FP32 dequantization of OCP MXFP8 (`group_size=32`, E4M3FN + SWIZZLE_32_4_4 UE8M0)."""
    rows, k = q.shape
    if rows == 0:
        return torch.empty((0, k), dtype=torch.float32, device=q.device)
    s_lin = _unswizzle_ue8m0(sf, rows, k).to(torch.int32)
    # UE8M0 scale = 2^(s - 127) for s in [0, 254]; s == 0 -> 2^-127 (fp32 subnormal 0x00400000).
    bits = torch.where(s_lin == 0, torch.full_like(s_lin, 0x00400000), s_lin << 23)
    scales = bits.view(torch.float32)
    return (q.float().view(rows, k // 32, 32) * scales.unsqueeze(-1)).view(rows, k)


def mxfp8_gemm_ref(
    a_q: torch.Tensor,
    a_sf: torch.Tensor,
    b_q: torch.Tensor,
    b_sf: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32 reference: `bf16(dequant(a_q, a_sf) @ dequant(b_q, b_sf).T + residual.float())`."""
    acc = torch.matmul(_dequant_mxfp8(a_q, a_sf), _dequant_mxfp8(b_q, b_sf).t())
    if residual is not None:
        acc = acc + residual.float()
    return acc.to(torch.bfloat16)


def _scaled_mm_ref(
    a_q: torch.Tensor,
    a_sf: torch.Tensor,
    b_q: torch.Tensor,
    b_sf: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = torch._scaled_mm(
        a_q,
        b_q.t(),
        scale_a=a_sf.view(torch.float8_e8m0fnu),
        scale_b=b_sf.view(torch.float8_e8m0fnu),
        out_dtype=torch.bfloat16,
    )
    if residual is not None:
        out = (out.float() + residual.float()).to(torch.bfloat16)
    return out


def _assert_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    atol: float = 2.0e-2,
    rtol: float = 2.0e-2,
    label: str,
) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape and got.dtype == ref.dtype
        return
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        diff = (got.float() - ref.float()).abs()
        max_abs = diff.max().item()
        rel_l2 = (
            diff.pow(2).sum().sqrt() / ref.float().pow(2).sum().sqrt().clamp_min(1e-12)
        ).item()
        raise AssertionError(
            f"{label} mismatch: max_abs={max_abs:.6g}, rel_l2={rel_l2:.6g} (atol={atol}, rtol={rtol})"
        )


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast, zero silent fallback)")


def test_aot_symbol_zero_cutlass() -> None:
    status = aot_status()
    assert status["loaded"], f"Expected precompiled AOT bundle: {status}"
    assert "mxfp8_gemm[dtype=mxfp8]" in status["kernels"], (
        f"Missing mxfp8_gemm[dtype=mxfp8] in AOT bundle: {status['kernels']}"
    )
    assert "cutlass" not in sys.modules, "Runtime AOT load must NOT import cutlass!"
    print(f"[PASS] mxfp8_gemm AOT symbol present ({status['arch']}, zero cutlass)")


def test_exact_power_of_two() -> None:
    """Bit-exact test using exact power-of-2 FP8 values & UE8M0 scales across all kernel tiers."""
    torch.manual_seed(11)
    dev = torch.device("cuda")
    # Values in {-2, -1, -0.5, 0, 0.5, 1, 2} and scales in {0.5, 1, 2} => exact in FP32 and BF16!
    val_choices = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32, device=dev)
    exp_choices = torch.tensor([126, 127, 128], dtype=torch.uint8, device=dev)

    cases = [
        (1, 16, 32),
        (6, 128, 128),
        (6, 3584, 512),     # Split-K kM=8
        (17, 256, 384),     # Split-K kM=32
        (48, 512, 640),     # Split-K kM=48
        (96, 512, 512),     # Split-K kM=96
        (128, 384, 512),    # Split-K kM=128
        (129, 512, 512),    # M-tiled m_tiles=2, tail m_len=1
        (192, 512, 512),    # M-tiled m_tiles=2, tile_m=128 + Split-K
        (192, 3584, 512),   # Family 1C 1-wave 2-SM 256x64 (even & odd SF shift)
        (192, 7168, 256),   # Family 2A 1-wave 2-SM 256x128 9-stage
        (192, 12288, 256),  # Family 1B Swapped 2-SM 256_N x 192_M
        (256, 384, 512),    # M-tiled m_tiles=2, tile_m=128
        (256, 12288, 256),  # Family 2A 1-wave 2-SM 256x256
        (257, 384, 512),    # M-tiled m_tiles=3, tail m_len=1
        (288, 384, 512),    # M-tiled m_tiles=3, tile_m=128
        (288, 3584, 256),   # Family 2A 1-wave 2-SM 256x128 (m_cl=2)
        (288, 7168, 256),   # Family 2A 1-wave 2-SM 256x256 (m_cl=2)
        (288, 12288, 256),  # Family 1B Swapped 2-SM 256_N x (128+160)_M
        (300, 384, 512),    # Family 2C 1-SM 128x128
        (512, 16, 128),     # Family 2 2-SM minimum N=16 (TMA Store clipping)
        (512, 512, 512),    # Family 2 2-SM 256x128
        (768, 3584, 256),   # Family 2 2-SM 1-wave / persistent
        (1536, 1536, 256),  # Family 2A 1-wave 2-SM 256x128
        (1536, 6288, 256),  # Family 2B 2-SM 256x192 (non-192-mult N tail + SF shift)
        (2304, 6288, 256),  # Family 2B 2-SM 256x224 (non-224-mult N tail + SF shift)
        (4096, 12288, 256), # Family 2B 2-SM 256x224 + CLC (waves >= 10)
        (8192, 6288, 256),  # Family 2B 2-SM 256x256 overlapped TMEM + CLC + N tail
    ]
    for m, n, k in cases:
        a_q = val_choices[torch.randint(0, len(val_choices), (m, k), device=dev)].to(
            torch.float8_e4m3fn
        )
        b_q = val_choices[torch.randint(0, len(val_choices), (n, k), device=dev)].to(
            torch.float8_e4m3fn
        )
        a_sf_lin = exp_choices[torch.randint(0, len(exp_choices), (m, k // 32), device=dev)]
        b_sf_lin = exp_choices[torch.randint(0, len(exp_choices), (n, k // 32), device=dev)]
        a_sf = _swizzle_ue8m0_32_4_4_ref(a_sf_lin)
        b_sf = _swizzle_ue8m0_32_4_4_ref(b_sf_lin)
        res = val_choices[torch.randint(0, len(val_choices), (m, n), device=dev)].to(torch.bfloat16)

        ref = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf)
        got = mxfp8_gemm(a_q, a_sf, b_q, b_sf)
        assert torch.equal(got, ref), (
            f"Exact pow2 mismatch (no_res) {(m, n, k)}: max_diff={(got.float()-ref.float()).abs().max()}"
        )

        ref_r = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res)
        got_r = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=res)
        assert torch.equal(got_r, ref_r), (
            f"Exact pow2 mismatch (res) {(m, n, k)}: max_diff={(got_r.float()-ref_r.float()).abs().max()}"
        )
    print(f"[PASS] Exact power-of-2 bit-exact tests ({len(cases)} shapes covering all tiers)")


def test_target_and_edge_shapes() -> None:
    torch.manual_seed(202)
    dev = torch.device("cuda")

    # 1. All 4 target projections x target Ms, compared vs BOTH FP32 ref AND torch._scaled_mm
    for name, k, n, _ in TARGET_SHAPES:
        b_bf = (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16)
        b_q, b_sf = mxfp8_quant(b_bf, swizzled=True)
        for m in TARGET_MS:
            a_bf = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            a_q, a_sf = mxfp8_quant(a_bf, swizzled=True)
            res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)

            got = mxfp8_gemm(a_q, a_sf, b_q, b_sf)
            ref_fp32 = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf)
            ref_mm = _scaled_mm_ref(a_q, a_sf, b_q, b_sf)
            _assert_close(got, ref_fp32, label=f"{name} M={m} vs fp32_ref")
            _assert_close(got, ref_mm, label=f"{name} M={m} vs _scaled_mm")

            got_res = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=res)
            ref_res = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res)
            _assert_close(got_res, ref_res, label=f"{name} M={m} res vs fp32_ref")

    # 2. Edge & large shapes (K=32, 64, 96, non-128-mult K, N=16, 48, 144, M=1..1024)
    edge_cases = [
        (1, 16, 32),
        (1, 48, 64),
        (1, 144, 96),
        (6, 16, 32),
        (6, 144, 160),
        (17, 16, 32),
        (17, 256, 288),
        (48, 192, 96),
        (64, 16, 512),
        (96, 144, 1024),
        (128, 304, 128),
        (135, 512, 384),
        (192, 16, 32),
        (256, 400, 640),
        (288, 16, 96),
        (288, 20000, 512),  # n_tiles > sm_count -> direct persistent Family 1!
        (289, 256, 512),    # Family 2 1-SM
        (384, 512, 512),    # Family 2 1-SM (odd grid_m=3)
        (512, 3584, 1024),  # Family 2 2-SM
        (513, 144, 96),     # Family 2 2-SM with tail M & non-128-mult K, N
        (768, 7168, 8192),  # Family 2A 2-SM medium decode
        (769, 3584, 96),    # Family 2 2-SM tail M=1 & non-128-mult K
        (1024, 7168, 512),  # Family 2 2-SM
        (1536, 1536, 7168), # SE gate_up Decode M=1536
        (2304, 1536, 7168), # SE gate_up Decode M=2304 (256x192)
        (1536, 6288, 7168), # KDA in_proj Decode M=1536 (256x192, N%192!=0)
        (2304, 6288, 7168), # KDA in_proj Decode M=2304 (256x224, N%224!=0)
        (4096, 3584, 7168), # routed_down Prefill M=4096 (256x224)
        (4096, 6288, 512),  # 256x224 + N%224=16 tail (TMA Store valid_chunks regression test!)
        (4096, 7168, 3584), # routed_up Prefill M=4096 (256x224)
        (4096, 12288, 7168),# DSA g_proj Prefill M=4096 (256x224 + CLC)
        (4096, 7168, 12288),# DSA o_proj Prefill M=4096 (256x224)
    ]
    for m, n, k in edge_cases:
        a_bf = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        b_bf = (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16)
        a_q, a_sf = mxfp8_quant(a_bf, swizzled=True)
        b_q, b_sf = mxfp8_quant(b_bf, swizzled=True)
        res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)

        got = mxfp8_gemm(a_q, a_sf, b_q, b_sf)
        _assert_close(got, mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf), label=f"edge {(m, n, k)} no_res")
        if m >= 1536:
            _assert_close(got, _scaled_mm_ref(a_q, a_sf, b_q, b_sf), label=f"edge {(m, n, k)} vs mm")
        _assert_close(
            mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=res),
            mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res),
            label=f"edge {(m, n, k)} res",
        )

    # 3. Large Prefill M=32768 parity (exercises 256x256 overlapped TMEM + CLC & 256x192 + CLC)
    for m, n, k in [(32768, 6288, 7168), (32768, 1536, 7168)]:
        a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        got = mxfp8_gemm(a_q, a_sf, b_q, b_sf)
        _assert_close(got, _scaled_mm_ref(a_q, a_sf, b_q, b_sf), label=f"prefill {(m, n, k)} vs mm")
        _assert_close(got, mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf), label=f"prefill {(m, n, k)} vs fp32")
        res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        got_r = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=res)
        _assert_close(
            got_r, _scaled_mm_ref(a_q, a_sf, b_q, b_sf, residual=res), label=f"prefill {(m, n, k)} res"
        )

    print(
        f"[PASS] Target matrix ({len(TARGET_SHAPES)}x{len(TARGET_MS)}) + "
        f"edge/large shapes ({len(edge_cases)} cases)"
    )


def test_inplace_strided_sf_formats_and_empty() -> None:
    torch.manual_seed(303)
    dev = torch.device("cuda")

    # 1. In-place out is residual across Split-K, M-tiled, direct Family 1, and Family 2
    for m, n, k in [
        (6, 7168, 3584),
        (48, 7168, 3584),
        (96, 3584, 7168),
        (192, 7168, 3584),
        (288, 7168, 3584),
        (512, 512, 512),
        (4096, 7168, 3584),
    ]:
        a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        ref = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res)
        buf = res.clone()
        ret = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=buf, out=buf)
        assert ret.data_ptr() == buf.data_ptr()
        _assert_close(buf, ref, label=f"inplace {(m, n, k)}")

    # 2. float8_e8m0fnu + 1D flat scales
    a_q, a_sf = mxfp8_quant(torch.randn((48, 512), dtype=torch.bfloat16, device=dev), swizzled=True)
    b_q, b_sf = mxfp8_quant(torch.randn((256, 512), dtype=torch.bfloat16, device=dev), swizzled=True)
    ref = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf)
    got_e8 = mxfp8_gemm(
        a_q, a_sf.view(torch.float8_e8m0fnu), b_q, b_sf.view(torch.float8_e8m0fnu)
    )
    got_1d = mxfp8_gemm(
        a_q, a_sf.reshape(-1), b_q, b_sf.reshape(-1).view(torch.float8_e8m0fnu)
    )
    assert torch.equal(got_e8, got_1d)
    _assert_close(got_e8, ref, label="e8m0fnu_1d")

    # 3. Row-strided residual & out (both 16B-aligned and non-16B-aligned row strides!)
    for m, n, k, res_pad, out_pad in [
        (6, 256, 512, 16, 24),
        (48, 384, 512, 5, 7),
        (288, 256, 512, 3, 11),
        (192, 3584, 256, 5, 9),    # 256x64 non-16B-aligned row-strided
        (192, 12288, 256, 5, 9),   # Swapped 2-SM 192M non-16B-aligned row-strided
        (288, 12288, 256, 5, 9),   # Swapped 2-SM 288M non-16B-aligned row-strided
        (512, 256, 512, 5, 9),
        (1536, 6288, 256, 5, 9),   # Family 2B 256x192 non-16B-aligned row-strided (non-TMA store)
        (2304, 6288, 256, 8, 16),  # Family 2B 256x224 16B-aligned row-strided
        (8192, 6288, 256, 5, 9),   # Family 2B 256x256 overlapped + CLC non-16B-aligned row-strided
    ]:
        a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        res_full = torch.randn((m, n + res_pad), dtype=torch.bfloat16, device=dev)
        out_full = torch.empty((m, n + out_pad), dtype=torch.bfloat16, device=dev)
        res_v = res_full[:, :n]
        out_v = out_full[:, :n]
        ret = mxfp8_gemm(a_q, a_sf, b_q, b_sf, out=out_v)
        assert ret.data_ptr() == out_v.data_ptr()
        _assert_close(
            out_v, mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf), label=f"strided no_res {(m, n, k)}"
        )
        ret = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=res_v, out=out_v)
        assert ret.data_ptr() == out_v.data_ptr()
        _assert_close(
            out_v, mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res_v), label=f"strided {(m, n, k)}"
        )

    # 4. M == 0 empty input
    a0_q = torch.empty((0, 7168), dtype=torch.float8_e4m3fn, device=dev)
    a0_sf = torch.empty(mxfp8_swizzled_scale_shape(0, 7168), dtype=torch.uint8, device=dev)
    b0_q, b0_sf = mxfp8_quant(torch.randn((128, 7168), dtype=torch.bfloat16, device=dev), swizzled=True)
    r0 = torch.empty((0, 128), dtype=torch.bfloat16, device=dev)
    o0 = mxfp8_gemm(a0_q, a0_sf, b0_q, b0_sf, residual=r0)
    assert o0.shape == (0, 128) and o0.dtype == torch.bfloat16
    o0_in = mxfp8_gemm(a0_q, a0_sf, b0_q, b0_sf, residual=r0, out=r0)
    assert o0_in.data_ptr() == r0.data_ptr()

    # 5. Bitwise determinism across repeated launches (including Split-K & M-tiled!)
    for m, n, k in [(6, 3584, 7168), (48, 7168, 3584), (192, 12288, 7168), (288, 7168, 12288)]:
        a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        r = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        first = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=r)
        for _ in range(5):
            again = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=r)
            assert torch.equal(first, again), f"Non-deterministic output for {(m, n, k)}"

    print("[PASS] In-place, e8m0fnu/1D scales, row-strided, M=0, and Split-K determinism")


def test_cuda_graph_capture_replay() -> None:
    torch.manual_seed(404)
    dev = torch.device("cuda")

    cases = [
        (6, 3584, 7168, False),
        (48, 7168, 3584, True),    # in-place residual
        (192, 3584, 7168, False),  # 256x64
        (192, 12288, 7168, False), # Swapped 2-SM 192M
        (288, 12288, 7168, False), # Swapped 2-SM 288M
        (288, 7168, 12288, True),  # 1-wave 256x256 in-place residual
        (1536, 6288, 512, False),  # Family 2B 256x192 TMA store
        (4096, 12288, 256, False), # Family 2B 256x224 + CLC TMA store
        (4096, 7168, 256, True),   # Family 2B 256x224 in-place residual
        (8192, 6288, 256, False),  # Family 2B 256x256 overlapped + CLC TMA store
    ]
    slots = []
    for m, n, k, inplace in cases:
        a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        out_buf = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        slots.append((m, n, k, inplace, a_q, a_sf, b_q, b_sf, out_buf))

    # Zero-warmup capture on ephemeral stream: verifies zero-memset Split-K & workspace safety
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _, _, _, inplace, a_q, a_sf, b_q, b_sf, out_buf in slots:
            if inplace:
                mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=out_buf, out=out_buf)
            else:
                mxfp8_gemm(a_q, a_sf, b_q, b_sf, out=out_buf)
    torch.cuda.synchronize()

    for step in range(4):
        expected = []
        for m, n, k, inplace, a_q, a_sf, b_q, b_sf, out_buf in slots:
            na_q, na_sf = mxfp8_quant(
                torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True
            )
            a_q.copy_(na_q)
            a_sf.copy_(na_sf)
            if inplace:
                nr = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
                out_buf.copy_(nr)
                expected.append(mxfp8_gemm_ref(na_q, na_sf, b_q, b_sf, residual=nr))
            else:
                expected.append(mxfp8_gemm_ref(na_q, na_sf, b_q, b_sf))
        g.replay()
        torch.cuda.synchronize()
        for idx, (_, _, _, _, _, _, _, _, out_buf) in enumerate(slots):
            _assert_close(out_buf, expected[idx], label=f"graph_step{step}_slot{idx}")

    print("[PASS] CUDA Graph capture & 4 mutated replays (zero-warmup, Split-K + in-place + 2-SM)")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    a_q, a_sf = mxfp8_quant(torch.randn((16, 128), dtype=torch.bfloat16, device=dev), swizzled=True)
    b_q, b_sf = mxfp8_quant(torch.randn((64, 128), dtype=torch.bfloat16, device=dev), swizzled=True)

    _assert_raises(ValueError, lambda: mxfp8_gemm(a_q.to(torch.bfloat16), a_sf, b_q, b_sf), "bf16 a_q")
    _assert_raises(ValueError, lambda: mxfp8_gemm(a_q.cpu(), a_sf, b_q, b_sf), "cpu a_q")
    _assert_raises(ValueError, lambda: mxfp8_gemm(a_q, a_sf.float(), b_q, b_sf), "fp32 a_sf")
    _assert_raises(ValueError, lambda: mxfp8_gemm(a_q, a_sf[:, :2].contiguous(), b_q, b_sf), "bad a_sf shape")
    _assert_raises(
        ValueError,
        lambda: mxfp8_gemm(
            torch.empty((16, 48), dtype=torch.float8_e4m3fn, device=dev),
            a_sf,
            torch.empty((64, 48), dtype=torch.float8_e4m3fn, device=dev),
            b_sf,
        ),
        "K % 32 != 0",
    )
    _assert_raises(
        ValueError,
        lambda: mxfp8_gemm(
            a_q,
            a_sf,
            torch.empty((24, 128), dtype=torch.float8_e4m3fn, device=dev),
            b_sf,
        ),
        "N % 16 != 0",
    )

    prev = os.environ.get("LAOYAO_OPS_COMPILED_DIR")
    os.environ["LAOYAO_OPS_COMPILED_DIR"] = "/nonexistent/laoyao_ops_compiled"
    clear_loader_cache()
    try:
        _assert_raises(RuntimeError, lambda: mxfp8_gemm(a_q, a_sf, b_q, b_sf), "missing AOT bundle")
    finally:
        if prev is None:
            os.environ.pop("LAOYAO_OPS_COMPILED_DIR", None)
        else:
            os.environ["LAOYAO_OPS_COMPILED_DIR"] = prev
        clear_loader_cache()

    assert "cutlass" not in sys.modules, "Fail-fast path must NOT import cutlass!"
    print("[PASS] Fail-fast contracts (dtype/shape/alignment/aliasing/missing bundle, zero cutlass)")


def test_non_divisible_m_and_residual_aliasing() -> None:
    """Verify non-divisible M values and `out is residual` aliasing across all live kernel tiers."""
    torch.manual_seed(505)
    dev = torch.device("cuda")

    non_div_ms = (1, 3, 7, 13, 31, 63, 65, 127, 193, 255, 257, 383, 513)
    nk_pairs = (
        (144, 96),
        (304, 512),
        (3584, 512),
        (6288, 256),
    )
    for m in non_div_ms:
        for n, k in nk_pairs:
            a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
            b_q, b_sf = mxfp8_quant(
                (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
                swizzled=True,
            )
            res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
            _assert_close(
                mxfp8_gemm(a_q, a_sf, b_q, b_sf),
                mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf),
                label=f"nondiv_m {(m, n, k)} no_res",
            )
            buf = res.clone()
            ret = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=buf, out=buf)
            assert ret.data_ptr() == buf.data_ptr()
            _assert_close(
                buf,
                mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res),
                label=f"nondiv_m {(m, n, k)} out_is_res",
            )

    # Explicit out-is-residual aliasing across every 2-SM / 1-SM specialized kernel tier
    alias_tiers = [
        (192, 3584, 512),    # Family 1C: 2-SM 256x64
        (192, 12288, 256),   # Family 1B: Swapped 2-SM 192M
        (288, 12288, 256),   # Family 1B: Swapped 2-SM 288M
        (288, 7168, 256),    # Family 2A: 1-wave 2-SM 256x256
        (383, 512, 512),     # Family 2C: 1-SM 128x128 (odd M)
        (1536, 6288, 256),   # Family 2B: 2-SM 256x192
        (2304, 6288, 256),   # Family 2B: 2-SM 256x224
        (4096, 12288, 256),  # Family 2B: 2-SM 256x224 + CLC
    ]
    for m, n, k in alias_tiers:
        a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        ref = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res)
        buf = res.clone()
        ret = mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=buf, out=buf)
        assert ret.data_ptr() == buf.data_ptr()
        _assert_close(buf, ref, label=f"alias_tier {(m, n, k)}")

    print(
        f"[PASS] Non-divisible M ({len(non_div_ms)} Ms x {len(nk_pairs)} NK) "
        f"+ out-is-residual across all {len(alias_tiers)} tiers"
    )


def test_concurrent_high_priority_stream_stress() -> None:
    """Stress all live MXFP8 GEMM kernels concurrently with a high-priority aux stream."""
    torch.manual_seed(606)
    dev = torch.device("cuda")
    aux_stream = torch.cuda.Stream(priority=-1)
    bg_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    bg_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)

    stress_cases = [
        (6, 3584, 512),      # Swapped 1-SM Split-K
        (192, 3584, 512),    # 2-SM 256x64
        (192, 12288, 512),   # Swapped 2-SM 192M
        (288, 7168, 512),    # 1-wave 2-SM 256x256
        (383, 512, 512),     # 1-SM 128x128
        (1536, 6288, 512),   # 2-SM 256x192
        (4096, 12288, 256),  # 2-SM 256x224 + CLC
    ]
    prepped = []
    for m, n, k in stress_cases:
        a_q, a_sf = mxfp8_quant(torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True)
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        res = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        ref_no = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf)
        ref_r = mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf, residual=res)
        prepped.append((m, n, k, a_q, a_sf, b_q, b_sf, res, ref_no, ref_r))

    for it in range(5):
        with torch.cuda.stream(aux_stream):
            for _ in range(4):
                _ = torch.matmul(bg_a, bg_b)
        for m, n, k, a_q, a_sf, b_q, b_sf, res, ref_no, ref_r in prepped:
            got_no = mxfp8_gemm(a_q, a_sf, b_q, b_sf)
            buf = res.clone()
            mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=buf, out=buf)
            _assert_close(got_no, ref_no, label=f"aux_stress_no {(m, n, k)} it{it}")
            _assert_close(buf, ref_r, label=f"aux_stress_res {(m, n, k)} it{it}")
    torch.cuda.synchronize()
    print(f"[PASS] Concurrent high-priority aux_stream stress ({len(stress_cases)} tiers x 5 iters)")


def _bench_graph(fn, *, warmup: int = 30, iters: int = 200, inner: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / (iters * inner)


def _bench_cold_graph(make_fn, weight_bytes: int, *, warmup: int = 5, iters: int = 40) -> float:
    n_copies = max(2, min(10, (160 * 1024 * 1024 + weight_bytes - 1) // weight_bytes))
    fns = [make_fn() for _ in range(n_copies)]
    for f in fns:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / (iters * n_copies)


def run_benchmark() -> None:
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)

    def _bench_one(name: str, m: int, k: int, n: int, *, inner: int = 10, iters: int = 200) -> None:
        a_q, a_sf = mxfp8_quant(
            torch.randn((m, k), dtype=torch.bfloat16, device=dev), swizzled=True
        )
        b_q, b_sf = mxfp8_quant(
            (torch.randn((n, k), dtype=torch.float32, device=dev) * (k**-0.5)).to(torch.bfloat16),
            swizzled=True,
        )
        a_sf_e = a_sf.view(torch.float8_e8m0fnu)
        b_sf_e = b_sf.view(torch.float8_e8m0fnu)
        b_qt = b_q.t()
        out_mm = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        res_mm = torch.randn((m, n), dtype=torch.bfloat16, device=dev)
        out_ours = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        res_ours = torch.randn((m, n), dtype=torch.bfloat16, device=dev)

        w_mm = _bench_graph(
            lambda: torch._scaled_mm(
                a_q, b_qt, scale_a=a_sf_e, scale_b=b_sf_e, out_dtype=torch.bfloat16, out=out_mm
            ),
            inner=inner,
            iters=iters,
        )
        w_ours = _bench_graph(
            lambda: mxfp8_gemm(a_q, a_sf, b_q, b_sf, out=out_ours), inner=inner, iters=iters
        )

        def fn_mm_res():
            torch._scaled_mm(
                a_q, b_qt, scale_a=a_sf_e, scale_b=b_sf_e, out_dtype=torch.bfloat16, out=out_mm
            )
            res_mm.add_(out_mm)

        w_mm_r = _bench_graph(fn_mm_res, inner=inner, iters=iters)
        w_ours_r = _bench_graph(
            lambda: mxfp8_gemm(a_q, a_sf, b_q, b_sf, residual=res_ours, out=res_ours),
            inner=inner,
            iters=iters,
        )

        w_bytes = n * k + b_sf.numel() + m * k + m * n * 2

        def mk_mm_no():
            bq = b_q.clone()
            bsf = b_sf.clone().view(torch.float8_e8m0fnu)
            ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            bqt = bq.t()
            return lambda: torch._scaled_mm(
                a_q, bqt, scale_a=a_sf_e, scale_b=bsf, out_dtype=torch.bfloat16, out=ob
            )

        def mk_ours_no():
            bq = b_q.clone()
            bsf = b_sf.clone()
            ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            return lambda: mxfp8_gemm(a_q, a_sf, bq, bsf, out=ob)

        def mk_mm_res():
            bq = b_q.clone()
            bsf = b_sf.clone().view(torch.float8_e8m0fnu)
            ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            rb = res_mm.clone()
            bqt = bq.t()

            def _run():
                torch._scaled_mm(
                    a_q, bqt, scale_a=a_sf_e, scale_b=bsf, out_dtype=torch.bfloat16, out=ob
                )
                rb.add_(ob)

            return _run

        def mk_ours_res():
            bq = b_q.clone()
            bsf = b_sf.clone()
            rb = res_ours.clone()
            return lambda: mxfp8_gemm(a_q, a_sf, bq, bsf, residual=rb, out=rb)

        c_iters = 40 if m <= 288 else 20
        c_mm = _bench_cold_graph(mk_mm_no, w_bytes, iters=c_iters)
        c_ours = _bench_cold_graph(mk_ours_no, w_bytes, iters=c_iters)
        c_mm_r = _bench_cold_graph(mk_mm_res, w_bytes, iters=c_iters)
        c_ours_r = _bench_cold_graph(mk_ours_res, w_bytes, iters=c_iters)

        print(
            f"{name:<12} {m:>4} {k:>5} {n:>5} | "
            f"{w_mm:>6.2f}u {w_ours:>6.2f}u {w_mm/w_ours:>4.2f}x | "
            f"{w_mm_r:>6.2f}u {w_ours_r:>6.2f}u {w_mm_r/w_ours_r:>4.2f}x | "
            f"{c_mm:>6.2f}u {c_ours:>6.2f}u {c_mm/c_ours:>4.2f}x | "
            f"{c_mm_r:>6.2f}u {c_ours_r:>6.2f}u {c_mm_r/c_ours_r:>4.2f}x"
        )

    print(f"\n=== B300 CUDA Graph Benchmark: mxfp8_gemm vs torch._scaled_mm ({props.name}, {props.multi_processor_count} SMs) ===")
    print(
        f"{'Shape':<12} {'M':>4} {'K':>5} {'N':>5} | "
        f"{'W_mm':>7} {'W_ours':>7} {'Spd':>5} | "
        f"{'W_mm+r':>7} {'W_our+r':>7} {'Spd':>5} | "
        f"{'C_mm':>7} {'C_ours':>7} {'Spd':>5} | "
        f"{'C_mm+r':>7} {'C_our+r':>7} {'Spd':>5}"
    )
    print("-" * 124)
    for name, k, n, _ in TARGET_SHAPES:
        for m in TARGET_MS:
            _bench_one(name, m, k, n, inner=10, iters=160)
    print("-" * 124)
    for name, k, n, _ in TARGET_SHAPES:
        for m in LARGE_BENCH_MS:
            _bench_one(name, m, k, n, inner=5, iters=60)
    print("-" * 124)
    for name, m, k, n in PREFILL_BENCH_CASES:
        _bench_one(name, m, k, n, inner=4, iters=40)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run B300 CUDA Graph benchmark")
    parser.add_argument("--bench-only", action="store_true", help="Run benchmark only")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    if not args.bench_only:
        test_aot_symbol_zero_cutlass()
        test_exact_power_of_two()
        test_target_and_edge_shapes()
        test_inplace_strided_sf_formats_and_empty()
        test_cuda_graph_capture_replay()
        test_fail_fast_contracts()
        test_non_divisible_m_and_residual_aliasing()
        test_concurrent_high_priority_stream_stress()
        print("ALL MXFP8 GEMM TESTS PASSED!")

    if args.bench or args.bench_only:
        run_benchmark()
    return 0


if __name__ == "__main__":
    sys.exit(main())
