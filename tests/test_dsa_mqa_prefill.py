"""GPU & Reference verification suite for SM103 AOT `dsa_indexer_mqa_logits_prefill`.

Covers:
- FP8 (`KVCacheFormat.FP8_E4M3`) with BOTH `float32` per-key scales AND `int32` UE8M0x4 scales
  (uniform UE8M0x4, distinct per-32 MXFP8, and optional `q_scales`).
- MXFP4 (`KVCacheFormat.MXFP4`) with `int32` UE8M0x4 `q_scales` and `k_scales`.
- Both `torch.float32` and `torch.bfloat16` output dtypes, contiguous & row-strided `out`.
- `clean_logits=True` (exact `-inf` outside `[ks, ke)`) and `clean_logits=False` (untouched sentinel).
- Multi-sequence varlen ragged `[ks, ke)` causal masks, unaligned `ks`, inter-sequence holes,
  large `M` (Reverse-Odd-Wave schedule) & small `M` / large `N` (KV-split schedule).
- Non-multiple-of-128 `M` and `N` (`M=1, 3, 7, 128, 513`, `N=17, 129, 2048, 8192`),
  empty rows (`ks == ke`), `M=0`, `N=0`, `max_seqlen_k=0`.
- General `H` (`8, 16, 24, 64, 160`) and `D` (`128, 256`) (zero shape whitelists).
- Fail-fast contract validation, CUDA Graph capture/replay, and zero-`cutlass` runtime import.
"""

from __future__ import annotations

import sys
from typing import Optional

import torch

from laoyao_ops import KVCacheFormat, dsa_indexer_mqa_logits_prefill
from laoyao_ops._core.loader import clear_loader_cache
from laoyao_ops.kernels.ref import dsa_indexer_mqa_logits_prefill_ref
from laoyao_ops.kernels.ref.moe import quantize_mxfp4_ref
from laoyao_ops.kernels.sm100.mla_dsa.indexer.mqa_logits_prefill import (
    get_dsa_mqa_logits_prefill_aot_specs,
)


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _make_mxfp4_inputs(
    m: int,
    n: int,
    h: int,
    d: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_f = torch.randn((m, h, d), dtype=torch.float32, device=dev)
    k_f = torch.randn((n, d), dtype=torch.float32, device=dev)
    q_packed, q_sf_u8 = quantize_mxfp4_ref(q_f, swizzled=False)
    k_packed, k_sf_u8 = quantize_mxfp4_ref(k_f, swizzled=False)
    # Pack 4 consecutive UE8M0 bytes little-endian into int32: [M, H] / [N] for D=128, or [..., D//128]
    if d == 128:
        q_scales = q_sf_u8.contiguous().view(torch.int32).squeeze(-1).contiguous()
        k_scales = k_sf_u8.contiguous().view(torch.int32).squeeze(-1).contiguous()
    else:
        q_scales = q_sf_u8.contiguous().view(torch.int32).contiguous()
        k_scales = k_sf_u8.contiguous().view(torch.int32).contiguous()
    weights = torch.randn((m, h), dtype=torch.float32, device=dev) * ((h * d) ** -0.5)
    return q_packed.contiguous(), q_scales, k_packed.contiguous(), k_scales, weights


def _make_fp8_inputs(
    m: int,
    n: int,
    h: int,
    d: int,
    dev: torch.device,
    *,
    scale_mode: str = "ue8m0_uniform",
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    q_f = torch.randn((m, h, d), dtype=torch.float32, device=dev) * 2.0
    k_f = torch.randn((n, d), dtype=torch.float32, device=dev) * 2.0
    q_fp8 = q_f.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    k_fp8 = k_f.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    weights = torch.randn((m, h), dtype=torch.float32, device=dev) * ((h * d) ** -0.5)

    if scale_mode == "fp32":
        k_scales = (torch.rand((n,), dtype=torch.float32, device=dev) * 1.5 + 0.1).contiguous()
        return q_fp8, None, k_fp8, k_scales, weights

    if scale_mode == "ue8m0_uniform":
        # Four identical UE8M0 bytes per key, matching vLLM SM100 FP8 indexer cache (e in [123..131]).
        exp = torch.randint(123, 132, (n, d // 128), dtype=torch.int32, device=dev)
        k_scales = (exp * 0x01010101).contiguous()
        if d == 128:
            k_scales = k_scales.squeeze(-1).contiguous()
        return q_fp8, None, k_fp8, k_scales, weights

    if scale_mode == "ue8m0_per32_with_q":
        # Distinct UE8M0 per 32-dim group for both K and Q (full MXFP8).
        k_u8 = torch.randint(124, 130, (n, d // 32), dtype=torch.uint8, device=dev)
        q_u8 = torch.randint(124, 130, (m, h, d // 32), dtype=torch.uint8, device=dev)
        k_scales = k_u8.view(torch.int32)
        q_scales = q_u8.view(torch.int32)
        if d == 128:
            k_scales = k_scales.squeeze(-1)
            q_scales = q_scales.squeeze(-1)
        return q_fp8, q_scales.contiguous(), k_fp8, k_scales.contiguous(), weights

    raise ValueError(f"unknown scale_mode={scale_mode!r}")


def _make_varlen_causal_ranges(
    m: int,
    n: int,
    dev: torch.device,
    *,
    num_seqs: int = 1,
    include_empty_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build realistic multi-sequence ragged `[ks, ke)` causal ranges into `[0, N)`."""
    if m == 0:
        z = torch.empty((0,), dtype=torch.int32, device=dev)
        return z, z, min(n, 16)
    ks_list: list[int] = []
    ke_list: list[int] = []
    num_seqs = max(1, min(num_seqs, m))
    q_splits = [m * i // num_seqs for i in range(num_seqs + 1)]
    k_splits = [n * i // num_seqs for i in range(num_seqs + 1)]
    max_len = 0
    for s in range(num_seqs):
        q_lo, q_hi = q_splits[s], q_splits[s + 1]
        k_lo, k_hi = k_splits[s], k_splits[s + 1]
        q_cnt = q_hi - q_lo
        k_cnt = k_hi - k_lo
        prefix = max(0, k_cnt - q_cnt)
        for idx in range(q_cnt):
            row = q_lo + idx
            if include_empty_rows and (row % 5 == 2):
                ks_list.append(k_lo)
                ke_list.append(k_lo)
            else:
                ks_val = k_lo
                ke_val = min(k_hi, k_lo + prefix + idx + 1)
                ks_list.append(ks_val)
                ke_list.append(ke_val)
                max_len = max(max_len, ke_val - ks_val)
    ks = torch.tensor(ks_list, dtype=torch.int32, device=dev)
    ke = torch.tensor(ke_list, dtype=torch.int32, device=dev)
    return ks, ke, max(max_len, 1)


def _check_logits_close(
    actual: torch.Tensor,
    ref: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    n: int,
    *,
    clean_logits: bool,
    sentinel: Optional[float] = None,
    label: str = "",
) -> None:
    assert actual.shape == ref.shape and actual.dtype == ref.dtype, (
        f"{label}: shape/dtype mismatch actual={actual.shape}/{actual.dtype} vs ref={ref.shape}/{ref.dtype}"
    )
    m, width = actual.shape
    if m == 0 or width == 0:
        return

    j = torch.arange(width, device=actual.device, dtype=torch.int64).unsqueeze(0)
    ks64 = ks.to(torch.int64).unsqueeze(1)
    ke64 = torch.clamp(ke.to(torch.int64), max=n).unsqueeze(1)
    k_idx = ks64 + j
    valid = (k_idx >= 0) & (k_idx < ke64)
    invalid = ~valid

    if valid.any():
        a_v = actual[valid].float()
        r_v = ref[valid].float()
        assert torch.isfinite(a_v).all(), f"{label}: non-finite values on valid positions"
        if actual.dtype == torch.float32:
            torch.testing.assert_close(a_v, r_v, rtol=1e-4, atol=2e-4)
        else:
            torch.testing.assert_close(a_v, r_v, rtol=2e-2, atol=2e-2)

    if invalid.any():
        a_inv = actual[invalid]
        if clean_logits:
            assert torch.isneginf(a_inv).all(), f"{label}: expected exact -inf on all invalid positions"
        elif sentinel is not None:
            expected_sent = torch.full_like(a_inv, sentinel)
            assert torch.equal(a_inv, expected_sent), f"{label}: clean_logits=False modified invalid positions"


def test_aot_specs_and_ref_cpu() -> None:
    """Offline check: verify 4 CudaAotSpecs and CPU reference semantics."""
    specs = get_dsa_mqa_logits_prefill_aot_specs()
    assert len(specs) == 4, f"Expected 4 AOT specs, got {len(specs)}"
    keys = {s.manifest_key for s in specs}
    syms = {s.symbol_name for s in specs}
    assert len(keys) == 4 and len(syms) == 4
    expected_keys = {
        "dsa_indexer_mqa_logits_prefill[kv_format=mxfp4,out_dtype=fp32]",
        "dsa_indexer_mqa_logits_prefill[kv_format=mxfp4,out_dtype=bf16]",
        "dsa_indexer_mqa_logits_prefill[kv_format=fp8_e4m3,out_dtype=fp32]",
        "dsa_indexer_mqa_logits_prefill[kv_format=fp8_e4m3,out_dtype=bf16]",
    }
    assert keys == expected_keys, f"Unexpected manifest keys: {keys}"

    torch.manual_seed(900)
    dev = torch.device("cpu")
    q, q_sf, k, k_sf, w = _make_mxfp4_inputs(7, 17, 32, 128, dev)
    ks, ke, max_k = _make_varlen_causal_ranges(7, 17, dev, num_seqs=2, include_empty_rows=True)
    ref = dsa_indexer_mqa_logits_prefill_ref(
        q, k, k_sf, w, ks, ke, q_scales=q_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k + 5
    )
    assert ref.shape == (7, max_k + 5) and ref.dtype == torch.float32
    assert torch.isneginf(ref[2]).all(), "Empty row must be all -inf"
    print("[PASS] test_aot_specs_and_ref_cpu")


def test_mxfp4_and_fp8_core_shapes() -> None:
    """Verify MXFP4 & FP8 (UE8M0x4 + FP32 scales), FP32 & BF16 outputs across ragged shapes."""
    torch.manual_seed(901)
    dev = torch.device("cuda")
    h, d = 32, 128

    shapes = [
        # (M, N, num_seqs, pad_width, include_empty)
        (1, 17, 1, 7, False),
        (3, 129, 2, 11, True),
        (6, 131, 2, 7, True),
        (7, 17, 3, 5, True),
        (7, 2048, 2, 0, True),
        (128, 129, 4, 15, True),
        (513, 2048, 5, 31, True),
        (16, 8192, 2, 64, False),   # Small M, large N -> exercises KV-split schedule!
        (1300, 1400, 4, 32, True),  # Large M -> exercises Heaviest-First Snake schedule!
    ]

    for m, n, nseqs, pad_w, inc_empty in shapes:
        ks, ke, base_max_k = _make_varlen_causal_ranges(
            m, n, dev, num_seqs=nseqs, include_empty_rows=inc_empty
        )
        max_k = base_max_k + pad_w

        # 1. MXFP4 (FP32 & BF16 output)
        q4, q4_sf, k4, k4_sf, w4 = _make_mxfp4_inputs(m, n, h, d, dev)
        for out_dt in (torch.float32, torch.bfloat16):
            for clean in (True, False):
                sent = 123.5
                out_buf = torch.full((m, max_k), sent, dtype=out_dt, device=dev) if not clean else None
                actual = dsa_indexer_mqa_logits_prefill(
                    q4, k4, k4_sf, w4, ks, ke,
                    q_scales=q4_sf,
                    kv_format=KVCacheFormat.MXFP4,
                    max_seqlen_k=max_k,
                    clean_logits=clean,
                    out_dtype=out_dt,
                    out=out_buf,
                )
                ref = dsa_indexer_mqa_logits_prefill_ref(
                    q4, k4, k4_sf, w4, ks, ke,
                    q_scales=q4_sf,
                    kv_format=KVCacheFormat.MXFP4,
                    max_seqlen_k=max_k,
                    clean_logits=clean,
                    out_dtype=out_dt,
                )
                _check_logits_close(
                    actual, ref, ks, ke, n,
                    clean_logits=clean,
                    sentinel=sent if not clean else None,
                    label=f"MXFP4 M={m} N={n} {out_dt} clean={clean}",
                )

        # 2. FP8 (FP32 scales, uniform UE8M0x4 scales, and per-32 UE8M0x4 with q_scales)
        for scale_mode in ("fp32", "ue8m0_uniform", "ue8m0_per32_with_q"):
            q8, q8_sf, k8, k8_sf, w8 = _make_fp8_inputs(m, n, h, d, dev, scale_mode=scale_mode)
            for out_dt in (torch.float32, torch.bfloat16):
                actual = dsa_indexer_mqa_logits_prefill(
                    q8, k8, k8_sf, w8, ks, ke,
                    q_scales=q8_sf,
                    kv_format=KVCacheFormat.FP8_E4M3,
                    max_seqlen_k=max_k,
                    clean_logits=True,
                    out_dtype=out_dt,
                )
                ref = dsa_indexer_mqa_logits_prefill_ref(
                    q8, k8, k8_sf, w8, ks, ke,
                    q_scales=q8_sf,
                    kv_format=KVCacheFormat.FP8_E4M3,
                    max_seqlen_k=max_k,
                    clean_logits=True,
                    out_dtype=out_dt,
                )
                _check_logits_close(
                    actual, ref, ks, ke, n,
                    clean_logits=True,
                    label=f"FP8({scale_mode}) M={m} N={n} {out_dt}",
                )

    print("[PASS] test_mxfp4_and_fp8_core_shapes")


def test_ragged_holes_unaligned_and_edges() -> None:
    """Verify inter-sequence holes, unaligned ks, empty tensors (M=0, N=0), and strided out."""
    torch.manual_seed(902)
    dev = torch.device("cuda")
    h, d = 32, 128

    # Pathological Q-block with huge holes between tokens inside the SAME 8-row block & unaligned ks!
    m, n = 11, 2048
    ks = torch.tensor([3, 3, 17, 17, 1500, 1500, 1501, 500, 0, 2047, 100], dtype=torch.int32, device=dev)
    ke = torch.tensor([20, 3, 180, 195, 1650, 1500, 2048, 500, 1, 2048, 90], dtype=torch.int32, device=dev)
    max_k = 600

    # Non-contiguous row-strided output buffer (padded row stride = 768 > max_k = 600)
    q4, q4_sf, k4, k4_sf, w4 = _make_mxfp4_inputs(m, n, h, d, dev)
    backing = torch.full((m, 768), 77.0, dtype=torch.float32, device=dev)
    out_strided = backing[:, :max_k]
    actual = dsa_indexer_mqa_logits_prefill(
        q4, k4, k4_sf, w4, ks, ke,
        q_scales=q4_sf,
        kv_format="mxfp4",
        clean_logits=True,
        out_dtype=torch.float32,
        out=out_strided,
    )
    ref = dsa_indexer_mqa_logits_prefill_ref(
        q4, k4, k4_sf, w4, ks, ke,
        q_scales=q4_sf,
        kv_format="mxfp4",
        max_seqlen_k=max_k,
        clean_logits=True,
        out_dtype=torch.float32,
    )
    _check_logits_close(actual, ref, ks, ke, n, clean_logits=True, label="holes+strided MXFP4")
    assert torch.equal(backing[:, max_k:], torch.full((m, 768 - max_k), 77.0, device=dev)), (
        "Kernel overwrote padding past max_seqlen_k in strided out"
    )

    # Same holes test on FP8 (fp32 scales) with clean_logits=False
    q8, _, k8, k8_sf, w8 = _make_fp8_inputs(m, n, h, d, dev, scale_mode="fp32")
    out_sent = torch.full((m, max_k), -99.5, dtype=torch.bfloat16, device=dev)
    actual8 = dsa_indexer_mqa_logits_prefill(
        q8, k8, k8_sf, w8, ks, ke,
        kv_format="fp8_e4m3",
        clean_logits=False,
        out_dtype=torch.bfloat16,
        out=out_sent,
    )
    ref8 = dsa_indexer_mqa_logits_prefill_ref(
        q8, k8, k8_sf, w8, ks, ke,
        kv_format="fp8_e4m3",
        max_seqlen_k=max_k,
        clean_logits=False,
        out_dtype=torch.bfloat16,
    )
    _check_logits_close(actual8, ref8, ks, ke, n, clean_logits=False, sentinel=-99.5, label="holes FP8")

    # Empty M=0, N=0, and max_seqlen_k=0
    for fmt, make_fn in (
        (KVCacheFormat.MXFP4, lambda mm, nn: _make_mxfp4_inputs(mm, nn, h, d, dev)),
        (KVCacheFormat.FP8_E4M3, lambda mm, nn: _make_fp8_inputs(mm, nn, h, d, dev, scale_mode="ue8m0_uniform")),
    ):
        # M = 0
        qm0, qsf0, km0, ksf0, wm0 = make_fn(0, 64)
        ks0 = torch.empty((0,), dtype=torch.int32, device=dev)
        out0 = dsa_indexer_mqa_logits_prefill(
            qm0, km0, ksf0, wm0, ks0, ks0, q_scales=qsf0, kv_format=fmt, max_seqlen_k=32
        )
        assert out0.shape == (0, 32)

        # N = 0, M = 7 (clean=True -> all -inf; clean=False -> untouched sentinel)
        qn0, qsfn0, kn0, ksfn0, wn0 = make_fn(7, 0)
        ks7 = torch.zeros((7,), dtype=torch.int32, device=dev)
        out_n0_clean = dsa_indexer_mqa_logits_prefill(
            qn0, kn0, ksfn0, wn0, ks7, ks7, q_scales=qsfn0, kv_format=fmt, max_seqlen_k=19, clean_logits=True
        )
        assert out_n0_clean.shape == (7, 19) and torch.isneginf(out_n0_clean).all()

        sent_n0 = torch.full((7, 19), 5.25, dtype=torch.float32, device=dev)
        dsa_indexer_mqa_logits_prefill(
            qn0, kn0, ksfn0, wn0, ks7, ks7, q_scales=qsfn0, kv_format=fmt, clean_logits=False, out=sent_n0
        )
        assert (sent_n0 == 5.25).all()

        # max_seqlen_k = 0
        out_w0 = dsa_indexer_mqa_logits_prefill(
            qn0, km0, ksf0, wn0, ks7, ks7, q_scales=qsfn0, kv_format=fmt, max_seqlen_k=0
        )
        assert out_w0.shape == (7, 0)

    print("[PASS] test_ragged_holes_unaligned_and_edges")


def test_general_h_and_d() -> None:
    """Verify general H (8, 16, 24, 64, 160) and D (128, 256) with zero shape whitelists."""
    torch.manual_seed(903)
    dev = torch.device("cuda")

    configs = [
        (9, 145, 8, 128),
        (5, 260, 16, 128),
        (7, 130, 24, 128),
        (11, 300, 64, 128),
        (6, 150, 160, 128),  # H > 128 -> multi-head-chunk accumulation!
        (8, 200, 32, 256),   # D = 256 -> multi-D-chunk accumulation!
        (5, 135, 16, 256),
    ]
    for m, n, h, d in configs:
        ks, ke, max_k = _make_varlen_causal_ranges(m, n, dev, num_seqs=2, include_empty_rows=True)
        max_k += 9

        # MXFP4
        q4, q4_sf, k4, k4_sf, w4 = _make_mxfp4_inputs(m, n, h, d, dev)
        actual4 = dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
        )
        ref4 = dsa_indexer_mqa_logits_prefill_ref(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
        )
        _check_logits_close(actual4, ref4, ks, ke, n, clean_logits=True, label=f"Gen MXFP4 H={h} D={d}")

        # FP8 (fp32 & ue8m0)
        for mode in ("fp32", "ue8m0_uniform", "ue8m0_per32_with_q"):
            q8, q8_sf, k8, k8_sf, w8 = _make_fp8_inputs(m, n, h, d, dev, scale_mode=mode)
            actual8 = dsa_indexer_mqa_logits_prefill(
                q8, k8, k8_sf, w8, ks, ke,
                q_scales=q8_sf,
                kv_format=KVCacheFormat.FP8_E4M3,
                max_seqlen_k=max_k,
                out_dtype=torch.bfloat16 if mode == "fp32" else torch.float32,
            )
            ref8 = dsa_indexer_mqa_logits_prefill_ref(
                q8, k8, k8_sf, w8, ks, ke,
                q_scales=q8_sf,
                kv_format=KVCacheFormat.FP8_E4M3,
                max_seqlen_k=max_k,
                out_dtype=torch.bfloat16 if mode == "fp32" else torch.float32,
            )
            _check_logits_close(actual8, ref8, ks, ke, n, clean_logits=True, label=f"Gen FP8({mode}) H={h} D={d}")

    print("[PASS] test_general_h_and_d")


def test_cuda_graph_capture_and_replay() -> None:
    """Capture MXFP4 and FP8 prefill MQA logits in CUDA Graphs and replay with mutated inputs."""
    torch.manual_seed(904)
    dev = torch.device("cuda")
    m, n, h, d, max_k = 67, 521, 32, 128, 400

    ks, ke, _ = _make_varlen_causal_ranges(m, n, dev, num_seqs=3, include_empty_rows=True)
    q4, q4_sf, k4, k4_sf, w4 = _make_mxfp4_inputs(m, n, h, d, dev)
    q8, _, k8, k8_sf_i32, w8 = _make_fp8_inputs(m, n, h, d, dev, scale_mode="ue8m0_uniform")
    _, _, _, k8_sf_f32, _ = _make_fp8_inputs(m, n, h, d, dev, scale_mode="fp32")

    out4_f32 = torch.empty((m, max_k), dtype=torch.float32, device=dev)
    out4_bf16 = torch.empty((m, max_k), dtype=torch.bfloat16, device=dev)
    out8_i32 = torch.empty((m, max_k), dtype=torch.float32, device=dev)
    out8_f32 = torch.empty((m, max_k), dtype=torch.bfloat16, device=dev)

    def run_all() -> None:
        dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4,
            clean_logits=True, out_dtype=torch.float32, out=out4_f32,
        )
        dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4,
            clean_logits=True, out_dtype=torch.bfloat16, out=out4_bf16,
        )
        dsa_indexer_mqa_logits_prefill(
            q8, k8, k8_sf_i32, w8, ks, ke, kv_format=KVCacheFormat.FP8_E4M3,
            clean_logits=True, out_dtype=torch.float32, out=out8_i32,
        )
        dsa_indexer_mqa_logits_prefill(
            q8, k8, k8_sf_f32, w8, ks, ke, kv_format=KVCacheFormat.FP8_E4M3,
            clean_logits=True, out_dtype=torch.bfloat16, out=out8_f32,
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run_all()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        run_all()

    for step in range(3):
        nq4, nq4_sf, nk4, nk4_sf, nw4 = _make_mxfp4_inputs(m, n, h, d, dev)
        nq8, _, nk8, nk8_i32, nw8 = _make_fp8_inputs(m, n, h, d, dev, scale_mode="ue8m0_uniform")
        _, _, _, nk8_f32, _ = _make_fp8_inputs(m, n, h, d, dev, scale_mode="fp32")
        nks, nke, _ = _make_varlen_causal_ranges(m, n, dev, num_seqs=2 + step, include_empty_rows=True)
        q4.copy_(nq4)
        q4_sf.copy_(nq4_sf)
        k4.copy_(nk4)
        k4_sf.copy_(nk4_sf)
        w4.copy_(nw4)
        q8.copy_(nq8)
        k8.copy_(nk8)
        k8_sf_i32.copy_(nk8_i32)
        k8_sf_f32.copy_(nk8_f32)
        w8.copy_(nw8)
        ks.copy_(nks)
        ke.copy_(nke)

        graph.replay()
        torch.cuda.synchronize()

        r4_f32 = dsa_indexer_mqa_logits_prefill_ref(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
        )
        r4_bf16 = r4_f32.to(torch.bfloat16)
        r8_i32 = dsa_indexer_mqa_logits_prefill_ref(
            q8, k8, k8_sf_i32, w8, ks, ke, kv_format=KVCacheFormat.FP8_E4M3, max_seqlen_k=max_k
        )
        r8_f32 = dsa_indexer_mqa_logits_prefill_ref(
            q8, k8, k8_sf_f32, w8, ks, ke, kv_format=KVCacheFormat.FP8_E4M3,
            max_seqlen_k=max_k, out_dtype=torch.bfloat16,
        )
        _check_logits_close(out4_f32, r4_f32, ks, ke, n, clean_logits=True, label=f"Graph MXFP4 fp32 s={step}")
        _check_logits_close(out4_bf16, r4_bf16, ks, ke, n, clean_logits=True, label=f"Graph MXFP4 bf16 s={step}")
        _check_logits_close(out8_i32, r8_i32, ks, ke, n, clean_logits=True, label=f"Graph FP8 i32 s={step}")
        _check_logits_close(out8_f32, r8_f32, ks, ke, n, clean_logits=True, label=f"Graph FP8 f32 s={step}")

    print("[PASS] test_cuda_graph_capture_and_replay")


def test_fail_fast_contracts() -> None:
    """Verify strict Fail-Fast validation (zero silent fallback)."""
    dev = torch.device("cuda")
    q4, q4_sf, k4, k4_sf, w4 = _make_mxfp4_inputs(8, 32, 32, 128, dev)
    q8, _, k8, k8_sf_f32, w8 = _make_fp8_inputs(8, 32, 32, 128, dev, scale_mode="fp32")
    ks = torch.zeros((8,), dtype=torch.int32, device=dev)
    ke = torch.full((8,), 16, dtype=torch.int32, device=dev)

    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks, ke, q_scales=None, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=16
        ),
        "MXFP4 missing q_scales",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_prefill(
            q8, k8, k8_sf_f32, w8, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.FP8_E4M3, max_seqlen_k=16
        ),
        "FP8 fp32 k_scales with q_scales",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.BF16, max_seqlen_k=16
        ),
        "unsupported kv_format BF16",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=None
        ),
        "missing max_seqlen_k when out is None",
    )
    _assert_raises(
        ValueError,
        lambda: dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4,
            max_seqlen_k=16, out_dtype=torch.float16,
        ),
        "unsupported out_dtype fp16",
    )
    print("[PASS] test_fail_fast_contracts")


def test_loader_cache_and_zero_cutlass_import() -> None:
    """Verify clear_loader_cache() reloads cleanly, non-16B k_scales work, and zero cutlass runtime import."""
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    torch.manual_seed(905)
    dev = torch.device("cuda")
    m, n, h, d = 12, 257, 32, 128
    ks, ke, max_k = _make_varlen_causal_ranges(m, n, dev, num_seqs=2, include_empty_rows=True)
    q4, q4_sf, k4, k4_sf, w4 = _make_mxfp4_inputs(m, n, h, d, dev)

    # Slice by 1 int32 (4-byte offset) -> non-16B-aligned k_scales view!
    k4_sf_unaligned = torch.cat([torch.zeros((1,), dtype=torch.int32, device=dev), k4_sf])[1:]
    assert (k4_sf_unaligned.data_ptr() & 15) != 0

    out1 = dsa_indexer_mqa_logits_prefill(
        q4, k4, k4_sf_unaligned, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
    )
    clear_loader_cache()
    out2 = dsa_indexer_mqa_logits_prefill(
        q4, k4, k4_sf_unaligned, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
    )
    ref = dsa_indexer_mqa_logits_prefill_ref(
        q4, k4, k4_sf_unaligned, w4, ks, ke, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
    )
    _check_logits_close(out1, ref, ks, ke, n, clean_logits=True, label="unaligned k_sf pre-clear")
    assert torch.equal(out1, out2), "Output differed after clear_loader_cache()"
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("[PASS] test_loader_cache_and_zero_cutlass_import")


def test_prime_varlen_and_aux_stream_contention() -> None:
    """Prime/non-divisible shapes, extreme mixed varlen ranges, and priority=-1 aux_stream contention."""
    torch.manual_seed(906)
    dev = torch.device("cuda")
    varlen = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    m_v = len(varlen)
    n_v = 2049
    ks_v = torch.zeros((m_v,), dtype=torch.int32, device=dev)
    ke_v = torch.tensor(varlen, dtype=torch.int32, device=dev)
    max_k = 2053

    for h in (1, 3, 7, 13, 31, 32, 33):
        q4, q4_sf, k4, k4_sf, w4 = _make_mxfp4_inputs(m_v, n_v, h, 128, dev)
        a4 = dsa_indexer_mqa_logits_prefill(
            q4, k4, k4_sf, w4, ks_v, ke_v, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
        )
        r4 = dsa_indexer_mqa_logits_prefill_ref(
            q4, k4, k4_sf, w4, ks_v, ke_v, q_scales=q4_sf, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=max_k
        )
        _check_logits_close(a4, r4, ks_v, ke_v, n_v, clean_logits=True, label=f"prime_varlen MXFP4 H={h}")

        q8, _, k8, k8_sf, w8 = _make_fp8_inputs(m_v, n_v, h, 128, dev, scale_mode="ue8m0_uniform")
        a8 = dsa_indexer_mqa_logits_prefill(
            q8, k8, k8_sf, w8, ks_v, ke_v, kv_format=KVCacheFormat.FP8_E4M3, max_seqlen_k=max_k
        )
        r8 = dsa_indexer_mqa_logits_prefill_ref(
            q8, k8, k8_sf, w8, ks_v, ke_v, kv_format=KVCacheFormat.FP8_E4M3, max_seqlen_k=max_k
        )
        _check_logits_close(a8, r8, ks_v, ke_v, n_v, clean_logits=True, label=f"prime_varlen FP8 H={h}")

    # High-priority aux_stream (priority=-1) concurrent SM-contention hang stress (fast + general kernels)
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    main_stream = torch.cuda.current_stream(dev)
    ma = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    mb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    q4_f, q4s_f, k4_f, k4s_f, w4_f = _make_mxfp4_inputs(67, 2049, 32, 128, dev)
    ks_f, ke_f, mk_f = _make_varlen_causal_ranges(67, 2049, dev, num_seqs=3, include_empty_rows=True)
    q8_g, _, k8_g, k8s_g, w8_g = _make_fp8_inputs(m_v, n_v, 13, 128, dev, scale_mode="fp32")
    for _ in range(15):
        with torch.cuda.stream(aux_stream):
            _ = torch.mm(ma, mb)
            _ = torch.mm(ma, mb)
        with torch.cuda.stream(main_stream):
            dsa_indexer_mqa_logits_prefill(
                q4_f, k4_f, k4s_f, w4_f, ks_f, ke_f, q_scales=q4s_f, kv_format=KVCacheFormat.MXFP4, max_seqlen_k=mk_f
            )
            dsa_indexer_mqa_logits_prefill(
                q8_g, k8_g, k8s_g, w8_g, ks_v, ke_v, kv_format=KVCacheFormat.FP8_E4M3, max_seqlen_k=max_k
            )
    torch.cuda.synchronize(dev)
    print("[PASS] test_prime_varlen_and_aux_stream_contention")


def main() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    test_aot_specs_and_ref_cpu()
    if not torch.cuda.is_available():
        print("[SKIP] CUDA unavailable; skipping GPU E2E tests")
        return
    test_fail_fast_contracts()
    test_mxfp4_and_fp8_core_shapes()
    test_ragged_holes_unaligned_and_edges()
    test_general_h_and_d()
    test_cuda_graph_capture_and_replay()
    test_loader_cache_and_zero_cutlass_import()
    test_prime_varlen_and_aux_stream_contention()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL DSA INDEXER MQA PREFILL TESTS PASSED!")


if __name__ == "__main__":
    main()
