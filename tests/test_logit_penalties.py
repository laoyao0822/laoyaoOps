"""GPU verification & B300 benchmark suite for Blackwell CUDA AOT `apply_logit_penalties`.

Covers:
  - BF16 & FP32 bit-exact verification against FP32 IEEE PyTorch reference.
  - 2D `[B, V]` and 3D `[B, Q, V]` (including DSpark `Q=6`, `Q=1`, `Q=13`), contiguous & strided views.
  - Prompt-only (`token_counts == 0`), output (`token_counts > 0`), negative count skip (`< 0`),
    `token_counts=None` (`rp`-only), and all `rp / fp / pp` combinations (including per-row fast skip
    and non-finite/non-positive parameter guards).
  - Race-free `mask_eos` (`uint8` and `bool`) with overlap between `token_ids` and `eos_token_ids`,
    for both fused single-launch `E <= 32` (`E=1, 4, 32`, invalid EOS IDs) and PDL-chained `E > 32`
    (`E=33, 64, 513`).
  - Special values: `NaN`, `+inf`, `-inf`, `-0.0`, `+0.0`, max finite, subnormals.
  - `row_ids` with `-1` / `>= B` padding, out-of-range `token_ids`, empty CSR rows (>512 empty rows
    exercising global fallback), `row_offsets[B_p] > N` clamp, and 4096:1 extreme skew.
  - CUDA Graph capture & mutated replays (`actual_N < N_cap`, `actual_N == 0`, mutated `row_ids` /
    `mask_eos` / penalties) asserting exact `cudaGraphGetNodes == 1` for CSR-only, EOS-only, and
    fused CSR+EOS (`E <= 32`), and `2` for PDL-chained CSR+EOS (`E > 32`).
  - Zero `cutlass` runtime import check & comprehensive fail-fast `ValueError` validation.
  - Optional `--bench` B300 CUDA Graph benchmark table vs PyTorch reference.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
from typing import Optional

import pytest
import torch

from laoyao_ops.api._logit_penalties import apply_logit_penalties


# ---------------------------------------------------------------------------
# Exact PyTorch Reference (FP32 internal math, OpenAI / vLLM aligned)
# ---------------------------------------------------------------------------


def _ref_apply_logit_penalties(
    logits: torch.Tensor,
    *,
    row_offsets: Optional[torch.Tensor] = None,
    token_ids: Optional[torch.Tensor] = None,
    token_counts: Optional[torch.Tensor] = None,
    row_ids: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    frequency_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    mask_eos: Optional[torch.Tensor] = None,
    eos_token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = logits.clone()
    is_2d = out.ndim == 2
    out_3d = out.unsqueeze(1) if is_2d else out
    b_size, _, v_size = out_3d.shape
    orig_dtype = out.dtype

    if b_size == 0 or out_3d.shape[1] == 0:
        return out

    work = out_3d.float()

    has_any_pen = (
        repetition_penalty is not None
        or frequency_penalty is not None
        or presence_penalty is not None
    )
    if row_offsets is not None and token_ids is not None and has_any_pen:
        ro = row_offsets.cpu().tolist()
        tids = token_ids.cpu().tolist()
        tcnts = token_counts.cpu().tolist() if token_counts is not None else None
        rids = row_ids.cpu().tolist() if row_ids is not None else None
        rp_list = repetition_penalty.cpu().tolist() if repetition_penalty is not None else None
        fp_list = frequency_penalty.cpu().tolist() if frequency_penalty is not None else None
        pp_list = presence_penalty.cpu().tolist() if presence_penalty is not None else None

        b_p = len(ro) - 1
        n_cap = len(tids)
        actual_n = min(ro[b_p], n_cap) if b_p >= 0 else 0
        start_off = max(0, ro[0]) if b_p >= 0 else 0

        if actual_n > start_off:
            for r in range(b_p):
                b = rids[r] if rids is not None else r
                if b < 0 or b >= b_size:
                    continue
                s = max(ro[r], start_off)
                e = min(ro[r + 1], actual_n)
                if s >= e:
                    continue

                rp = rp_list[b] if rp_list is not None else 1.0
                fp = fp_list[b] if fp_list is not None else 0.0
                pp = pp_list[b] if pp_list is not None else 0.0

                do_rp = (rp != 1.0) and torch.isfinite(torch.tensor(rp)).item() and (rp > 0.0)
                eff_fp = fp if torch.isfinite(torch.tensor(fp)).item() else 0.0
                eff_pp = pp if torch.isfinite(torch.tensor(pp)).item() else 0.0
                do_fp_pp = (eff_fp != 0.0) or (eff_pp != 0.0)
                if not do_rp and not do_fp_pp:
                    continue

                for idx in range(s, e):
                    tok = tids[idx]
                    if tok < 0 or tok >= v_size:
                        continue
                    cnt = tcnts[idx] if tcnts is not None else 0
                    if cnt < 0:
                        continue
                    do_sub = do_fp_pp and (cnt > 0)
                    if not do_rp and not do_sub:
                        continue

                    col = work[b, :, tok]
                    fin = torch.isfinite(col)
                    if not fin.any():
                        continue
                    x = col.clone()
                    if do_rp:
                        rp_t = torch.tensor(rp, dtype=torch.float32, device=x.device)
                        x = torch.where(x > 0.0, x / rp_t, x * rp_t)
                    if do_sub:
                        sub = torch.tensor(eff_fp, dtype=torch.float32, device=x.device) * float(cnt)
                        sub = sub + torch.tensor(eff_pp, dtype=torch.float32, device=x.device)
                        x = x - sub
                    work[b, :, tok] = torch.where(fin, x, col)

    # Convert modified entries back to orig_dtype while preserving untouched bit patterns (e.g. NaN payload)
    out_3d_converted = work.to(orig_dtype)
    # Copy finite/changed values back, preserving exact NaN bits where unmodified
    orig_fin = torch.isfinite(out_3d)
    out_3d.copy_(torch.where(orig_fin, out_3d_converted, out_3d))

    if mask_eos is not None and eos_token_ids is not None and eos_token_ids.numel() > 0:
        m_list = mask_eos.to(torch.uint8).cpu().tolist()
        e_list = [eid for eid in eos_token_ids.cpu().tolist() if 0 <= eid < v_size]
        if e_list:
            e_idx = torch.tensor(e_list, dtype=torch.long, device=out.device)
            for b, m in enumerate(m_list):
                if m != 0:
                    out_3d[b, :, e_idx] = float("-inf")

    return out


def _assert_exact_match(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
    assert got.dtype == ref.dtype, f"{label}: dtype {got.dtype} != {ref.dtype}"
    if got.numel() == 0:
        return
    got_c = got.contiguous()
    ref_c = ref.contiguous()

    got_nan = torch.isnan(got_c)
    ref_nan = torch.isnan(ref_c)
    assert torch.equal(got_nan, ref_nan), (
        f"{label}: NaN mismatch (got={got_nan.sum().item()}, ref={ref_nan.sum().item()})"
    )
    non_nan = ~ref_nan
    if not non_nan.any():
        return

    if got.dtype == torch.bfloat16:
        gb = got_c[non_nan].view(torch.int16)
        rb = ref_c[non_nan].view(torch.int16)
        mask_hex = 0xFFFF
    else:
        gb = got_c[non_nan].view(torch.int32)
        rb = ref_c[non_nan].view(torch.int32)
        mask_hex = 0xFFFFFFFF

    if not torch.equal(gb, rb):
        diff = (gb != rb).nonzero(as_tuple=False).flatten()
        idx0 = int(diff[0].item())
        raise AssertionError(
            f"{label}: {diff.numel()} bit mismatch(es); first at non_nan[{idx0}]: "
            f"got=0x{int(gb[idx0].item()) & mask_hex:x} ({got_c[non_nan][idx0].item()}) vs "
            f"ref=0x{int(rb[idx0].item()) & mask_hex:x} ({ref_c[non_nan][idx0].item()})"
        )


def _make_sparse_csr(
    b_p: int,
    v_size: int,
    lengths: list[int],
    *,
    device: torch.device,
    pad_cap: int = 0,
    include_prompt_zero: bool = True,
    include_invalid_tokens: bool = False,
    include_neg_counts: bool = False,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    offsets = [0]
    all_tids: list[int] = []
    all_cnts: list[int] = []
    for r in range(b_p):
        ln = lengths[r]
        offsets.append(offsets[-1] + ln)
        if ln == 0:
            continue
        # Unique token IDs per row
        perm = torch.randperm(v_size, generator=g)[:ln].tolist()
        if include_invalid_tokens and ln >= 3:
            perm[0] = -1
            perm[-1] = v_size + 5
        cnts = torch.randint(0 if include_prompt_zero else 1, 8, (ln,), generator=g).tolist()
        if include_neg_counts and ln >= 2:
            cnts[1] = -3
        all_tids.extend(perm)
        all_cnts.extend(cnts)

    n_actual = len(all_tids)
    n_cap = max(n_actual + pad_cap, n_actual)
    if n_cap > n_actual:
        all_tids.extend([0] * (n_cap - n_actual))
        all_cnts.extend([5] * (n_cap - n_actual))

    row_offsets = torch.tensor(offsets, dtype=torch.int32, device=device)
    token_ids = torch.tensor(all_tids, dtype=torch.int32, device=device)
    token_counts = torch.tensor(all_cnts, dtype=torch.int32, device=device)
    return row_offsets, token_ids, token_counts


def _cuda_graph_node_count(graph: torch.cuda.CUDAGraph) -> tuple[int, list[int]]:
    cudart = ctypes.CDLL("libcudart.so")
    raw_g = ctypes.c_void_p(graph.raw_cuda_graph())
    num_nodes = ctypes.c_size_t(0)
    assert cudart.cudaGraphGetNodes(raw_g, None, ctypes.byref(num_nodes)) == 0
    n = num_nodes.value
    if n == 0:
        return 0, []
    node_arr = (ctypes.c_void_p * n)()
    assert cudart.cudaGraphGetNodes(raw_g, node_arr, ctypes.byref(num_nodes)) == 0
    types: list[int] = []
    for i in range(n):
        nt = ctypes.c_int(-1)
        assert cudart.cudaGraphNodeGetType(node_arr[i], ctypes.byref(nt)) == 0
        types.append(nt.value)
    return n, types


# ---------------------------------------------------------------------------
# Correctness Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 257), (8, 1024), (32, 4096), (1, 6, 513), (16, 6, 2048), (7, 13, 1000)])
def test_basic_csr_and_penalty_combos(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    torch.manual_seed(101)
    dev = torch.device("cuda")
    b = shape[0]
    v = shape[-1]
    base_logits = torch.randn(shape, dtype=dtype, device=dev) * 4.0

    lengths = [((i * 17 + 5) % min(v - 4, 97)) for i in range(b)]
    ro, tids, tcnts = _make_sparse_csr(
        b, v, lengths, device=dev, include_prompt_zero=True, include_invalid_tokens=True, include_neg_counts=True
    )

    rp = torch.linspace(0.7, 1.8, b, dtype=torch.float32, device=dev)
    if b >= 3:
        rp[1] = 1.0  # fast skip candidate
    fp = torch.linspace(-0.2, 0.6, b, dtype=torch.float32, device=dev)
    pp = torch.linspace(0.0, 1.2, b, dtype=torch.float32, device=dev)
    if b >= 3:
        fp[1] = 0.0
        pp[1] = 0.0  # row 1 has rp=1, fp=0, pp=0 -> O(1) fast skip!

    combos = [
        ("rp_only_with_counts", rp, None, None, tcnts),
        ("rp_only_no_counts", rp, None, None, None),
        ("fp_only", None, fp, None, tcnts),
        ("pp_only", None, None, pp, tcnts),
        ("fp_pp", None, fp, pp, tcnts),
        ("rp_fp", rp, fp, None, tcnts),
        ("rp_pp", rp, None, pp, tcnts),
        ("all_three", rp, fp, pp, tcnts),
        ("none_noop", None, None, None, tcnts),
    ]
    for name, c_rp, c_fp, c_pp, c_cnts in combos:
        got = base_logits.clone()
        ret = apply_logit_penalties(
            got,
            row_offsets=ro,
            token_ids=tids,
            token_counts=c_cnts,
            repetition_penalty=c_rp,
            frequency_penalty=c_fp,
            presence_penalty=c_pp,
        )
        assert ret is got
        ref = _ref_apply_logit_penalties(
            base_logits,
            row_offsets=ro,
            token_ids=tids,
            token_counts=c_cnts,
            repetition_penalty=c_rp,
            frequency_penalty=c_fp,
            presence_penalty=c_pp,
        )
        _assert_exact_match(got, ref, f"{dtype}_{shape}_{name}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_strided_views_and_guards(dtype: torch.dtype) -> None:
    torch.manual_seed(202)
    dev = torch.device("cuda")
    b, q, v = 12, 6, 513

    # 2D strided with odd BF16 column offset (2B aligned) & row padding
    parent2d = torch.randn((b + 4, v + 37), dtype=dtype, device=dev) * 3.0
    guard2d = parent2d.clone()
    view2d = parent2d[2 : 2 + b, 7 : 7 + v]

    # 3D strided with padded Q and V + odd column offset
    parent3d = torch.randn((b + 2, q + 3, v + 29), dtype=dtype, device=dev) * 3.0
    guard3d = parent3d.clone()
    view3d = parent3d[1 : 1 + b, 1 : 1 + q, 5 : 5 + v]

    # 3D transposed [Q, B, V].transpose(0, 1) -> [B, Q, V] with stride(0) < stride(1)
    parent_tr = torch.randn((q, b, v), dtype=dtype, device=dev) * 3.0
    view_tr = parent_tr.transpose(0, 1)

    # Singleton dim with stride 0 (B=1 expanded on dim 0, Q=1 expanded on dim 1)
    single_base = torch.randn((1, 1, v), dtype=dtype, device=dev) * 2.5
    view_single = single_base.as_strided((1, 1, v), (0, 0, 1))

    ro, tids, tcnts = _make_sparse_csr(b, v, [25] * b, device=dev, seed=7)
    rp = torch.full((b,), 1.25, dtype=torch.float32, device=dev)
    fp = torch.full((b,), 0.3, dtype=torch.float32, device=dev)
    pp = torch.full((b,), 0.5, dtype=torch.float32, device=dev)
    mask_eos = (torch.arange(b, device=dev) % 2 == 0).to(torch.uint8)
    eos_ids = torch.tensor([0, 7, 128, v - 1], dtype=torch.int32, device=dev)

    for tag, view in [("strided2d", view2d), ("strided3d", view3d), ("transposed3d", view_tr)]:
        ref = _ref_apply_logit_penalties(
            view,
            row_offsets=ro,
            token_ids=tids,
            token_counts=tcnts,
            repetition_penalty=rp,
            frequency_penalty=fp,
            presence_penalty=pp,
            mask_eos=mask_eos,
            eos_token_ids=eos_ids,
        )
        apply_logit_penalties(
            view,
            row_offsets=ro,
            token_ids=tids,
            token_counts=tcnts,
            repetition_penalty=rp,
            frequency_penalty=fp,
            presence_penalty=pp,
            mask_eos=mask_eos,
            eos_token_ids=eos_ids,
        )
        _assert_exact_match(view, ref, f"{dtype}_{tag}")

    # Verify guard borders untouched
    assert torch.equal(parent2d[:2], guard2d[:2])
    assert torch.equal(parent2d[2 + b :], guard2d[2 + b :])
    assert torch.equal(parent2d[2 : 2 + b, :7], guard2d[2 : 2 + b, :7])
    assert torch.equal(parent2d[2 : 2 + b, 7 + v :], guard2d[2 : 2 + b, 7 + v :])

    assert torch.equal(parent3d[:1], guard3d[:1])
    assert torch.equal(parent3d[1 + b :], guard3d[1 + b :])
    assert torch.equal(parent3d[1 : 1 + b, :1], guard3d[1 : 1 + b, :1])
    assert torch.equal(parent3d[1 : 1 + b, 1 + q :], guard3d[1 : 1 + b, 1 + q :])
    assert torch.equal(parent3d[1 : 1 + b, 1 : 1 + q, :5], guard3d[1 : 1 + b, 1 : 1 + q, :5])
    assert torch.equal(parent3d[1 : 1 + b, 1 : 1 + q, 5 + v :], guard3d[1 : 1 + b, 1 : 1 + q, 5 + v :])

    # Singleton stride-0 view
    ro1, tids1, tcnts1 = _make_sparse_csr(1, v, [15], device=dev, seed=9)
    ref1 = _ref_apply_logit_penalties(
        view_single,
        row_offsets=ro1,
        token_ids=tids1,
        token_counts=tcnts1,
        repetition_penalty=rp[:1],
        mask_eos=mask_eos[:1],
        eos_token_ids=eos_ids,
    )
    apply_logit_penalties(
        view_single,
        row_offsets=ro1,
        token_ids=tids1,
        token_counts=tcnts1,
        repetition_penalty=rp[:1],
        mask_eos=mask_eos[:1],
        eos_token_ids=eos_ids,
    )
    _assert_exact_match(view_single, ref1, f"{dtype}_singleton_stride0")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("eos_count", [0, 1, 4, 32, 33, 64, 513])
@pytest.mark.parametrize("mask_dtype", [torch.uint8, torch.bool])
def test_eos_masking_and_race_free_overlap(
    dtype: torch.dtype, eos_count: int, mask_dtype: torch.dtype
) -> None:
    torch.manual_seed(303)
    dev = torch.device("cuda")
    b, q, v = 32, 6, 2048

    # Construct EOS token IDs with valid + out-of-range padding
    if eos_count == 0:
        eos_ids = torch.empty((0,), dtype=torch.int32, device=dev)
    else:
        raw_eos = [(i * 3) % v for i in range(eos_count)]
        if eos_count >= 4:
            raw_eos[0] = -1
            raw_eos[-1] = v + 10
        eos_ids = torch.tensor(raw_eos, dtype=torch.int32, device=dev)

    # Non-1 nonzero uint8 values (e.g. 2, 255) when uint8
    raw_mask = [(i % 3 != 0) for i in range(b)]
    if mask_dtype == torch.uint8:
        mask_eos = torch.tensor([0 if not m else (255 if i % 2 else 2) for i, m in enumerate(raw_mask)],
                                dtype=torch.uint8, device=dev)
    else:
        mask_eos = torch.tensor(raw_mask, dtype=torch.bool, device=dev)

    # Deliberately overlap EVERY valid EOS token ID into CSR token_ids for EVERY row!
    valid_eos = [x for x in eos_ids.cpu().tolist() if 0 <= x < v]
    unique_valid_eos = list(dict.fromkeys(valid_eos))
    offsets = [0]
    tids_list: list[int] = []
    tcnts_list: list[int] = []
    for r in range(b):
        row_toks = list(unique_valid_eos[: min(len(unique_valid_eos), 64)])
        # Add extra non-EOS tokens
        for extra in range(16):
            cand = (r * 31 + extra * 7 + 1) % v
            if cand not in row_toks:
                row_toks.append(cand)
        offsets.append(offsets[-1] + len(row_toks))
        tids_list.extend(row_toks)
        tcnts_list.extend([(j % 5) for j in range(len(row_toks))])

    ro = torch.tensor(offsets, dtype=torch.int32, device=dev)
    tids = torch.tensor(tids_list, dtype=torch.int32, device=dev)
    tcnts = torch.tensor(tcnts_list, dtype=torch.int32, device=dev)
    rp = torch.full((b,), 1.5, dtype=torch.float32, device=dev)
    fp = torch.full((b,), 0.4, dtype=torch.float32, device=dev)
    pp = torch.full((b,), 0.7, dtype=torch.float32, device=dev)

    base = torch.randn((b, q, v), dtype=dtype, device=dev) * 3.0
    # Put NaN and +inf at some EOS positions to verify unconditional -inf overwrite!
    if unique_valid_eos:
        base[:, 0, unique_valid_eos[0]] = float("nan")
        base[:, 1, unique_valid_eos[-1]] = float("inf")

    # 1. EOS-only
    got_eos = base.clone()
    apply_logit_penalties(got_eos, mask_eos=mask_eos, eos_token_ids=eos_ids)
    ref_eos = _ref_apply_logit_penalties(base, mask_eos=mask_eos, eos_token_ids=eos_ids)
    _assert_exact_match(got_eos, ref_eos, f"eos_only_{dtype}_E{eos_count}_{mask_dtype}")

    # 2. Combined CSR + EOS repeated 5x to stress zero-race guarantee
    ref_both = _ref_apply_logit_penalties(
        base,
        row_offsets=ro,
        token_ids=tids,
        token_counts=tcnts,
        repetition_penalty=rp,
        frequency_penalty=fp,
        presence_penalty=pp,
        mask_eos=mask_eos,
        eos_token_ids=eos_ids,
    )
    for rep in range(5):
        got_both = base.clone()
        apply_logit_penalties(
            got_both,
            row_offsets=ro,
            token_ids=tids,
            token_counts=tcnts,
            repetition_penalty=rp,
            frequency_penalty=fp,
            presence_penalty=pp,
            mask_eos=mask_eos,
            eos_token_ids=eos_ids,
        )
        _assert_exact_match(got_both, ref_both, f"both_{dtype}_E{eos_count}_{mask_dtype}_rep{rep}")

    # 3. All-invalid EOS IDs edge case
    if eos_count in (1, 4, 33):
        bad_eos = torch.tensor([-5, v, v + 100], dtype=torch.int32, device=dev)
        got_bad = base.clone()
        apply_logit_penalties(
            got_bad,
            row_offsets=ro,
            token_ids=tids,
            token_counts=tcnts,
            repetition_penalty=rp,
            mask_eos=mask_eos,
            eos_token_ids=bad_eos,
        )
        ref_bad = _ref_apply_logit_penalties(
            base,
            row_offsets=ro,
            token_ids=tids,
            token_counts=tcnts,
            repetition_penalty=rp,
            mask_eos=mask_eos,
            eos_token_ids=bad_eos,
        )
        _assert_exact_match(got_bad, ref_bad, f"all_invalid_eos_{dtype}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_nan_inf_signed_zero_and_param_edge_cases(dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    b, v = 6, 32
    base = torch.zeros((b, v), dtype=dtype, device=dev)
    # Populate special values across columns 0..11
    specials = [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.0,
        1.5,
        -1.5,
        1e-6,
        -1e-6,
        3.3895313892515355e38 if dtype == torch.bfloat16 else 3.4e38,
        -3.3895313892515355e38 if dtype == torch.bfloat16 else -3.4e38,
        42.25,
    ]
    for i, val in enumerate(specials):
        base[:, i] = val

    # Every row visits columns 0..11 with different counts (0, 1, 3)
    ro = torch.arange(0, (b + 1) * 12, 12, dtype=torch.int32, device=dev)
    tids = torch.arange(12, dtype=torch.int32, device=dev).repeat(b)
    tcnts = torch.tensor([0, 1, 2, 0, 0, 1, 3, 2, 0, 1, 2, 4], dtype=torch.int32, device=dev).repeat(b)

    # Row-by-row pathological params:
    # row 0: normal rp=1.5, fp=0.25, pp=0.5
    # row 1: rp=0.0 (non-positive -> ignored), fp=0.5, pp=0.2
    # row 2: rp=-2.0 (negative -> ignored), fp=0.0, pp=0.0 -> no-op
    # row 3: rp=NaN, fp=NaN, pp=NaN -> no-op
    # row 4: rp=+inf, fp=-inf, pp=+inf -> no-op
    # row 5: rp=2.0, fp=0.0, pp=0.0 (checks -0.0 * 2.0 == -0.0!)
    rp = torch.tensor([1.5, 0.0, -2.0, float("nan"), float("inf"), 2.0], dtype=torch.float32, device=dev)
    fp = torch.tensor([0.25, 0.5, 0.0, float("nan"), float("-inf"), 0.0], dtype=torch.float32, device=dev)
    pp = torch.tensor([0.5, 0.2, 0.0, float("nan"), float("inf"), 0.0], dtype=torch.float32, device=dev)

    got = base.clone()
    apply_logit_penalties(
        got,
        row_offsets=ro,
        token_ids=tids,
        token_counts=tcnts,
        repetition_penalty=rp,
        frequency_penalty=fp,
        presence_penalty=pp,
    )
    ref = _ref_apply_logit_penalties(
        base,
        row_offsets=ro,
        token_ids=tids,
        token_counts=tcnts,
        repetition_penalty=rp,
        frequency_penalty=fp,
        presence_penalty=pp,
    )
    _assert_exact_match(got, ref, f"specials_{dtype}")

    # Explicit sign-bit check for -0.0 on row 5 col 4 (cnt == 0, rp == 2.0 -> -0.0 preserved!)
    if dtype == torch.bfloat16:
        assert int(got[5, 4].view(torch.uint16).item()) == 0x8000
        assert int(got[5, 3].view(torch.uint16).item()) == 0x0000
    else:
        assert int(got[5, 4].view(torch.uint32).item()) == 0x80000000
        assert int(got[5, 3].view(torch.uint32).item()) == 0x00000000

    # Explicit check: NaN, +inf, -inf unchanged on row 0
    assert torch.isnan(got[0, 0]).item()
    assert got[0, 1].item() == float("inf")
    assert got[0, 2].item() == float("-inf")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_row_ids_padding_empty_rows_and_skew(dtype: torch.dtype) -> None:
    torch.manual_seed(404)
    dev = torch.device("cuda")

    # 1. row_ids with -1 / >=B padding, B_p > B and B_p < B, and >600 empty rows (global search path!)
    b, v = 16, 1024
    b_p = 700  # > kSmemMaxRows (512) inside one CTA when mostly empty!
    lengths = [0] * b_p
    row_ids_list = [-1] * b_p
    active_slots = [0, 5, 100, 350, 620, 699]
    for k, pos in enumerate(active_slots):
        lengths[pos] = 10 + k * 7
        row_ids_list[pos] = (k * 3) % b if k < 5 else b + 2  # last one out-of-range >= B!

    ro, tids, tcnts = _make_sparse_csr(b_p, v, lengths, device=dev, pad_cap=128, seed=11)
    row_ids = torch.tensor(row_ids_list, dtype=torch.int32, device=dev)
    rp = torch.linspace(0.8, 1.6, b, dtype=torch.float32, device=dev)
    fp = torch.linspace(0.1, 0.5, b, dtype=torch.float32, device=dev)
    pp = torch.linspace(0.0, 0.4, b, dtype=torch.float32, device=dev)

    base = torch.randn((b, 3, v), dtype=dtype, device=dev) * 2.0
    got = base.clone()
    apply_logit_penalties(
        got,
        row_offsets=ro,
        token_ids=tids,
        token_counts=tcnts,
        row_ids=row_ids,
        repetition_penalty=rp,
        frequency_penalty=fp,
        presence_penalty=pp,
    )
    ref = _ref_apply_logit_penalties(
        base,
        row_offsets=ro,
        token_ids=tids,
        token_counts=tcnts,
        row_ids=row_ids,
        repetition_penalty=rp,
        frequency_penalty=fp,
        presence_penalty=pp,
    )
    _assert_exact_match(got, ref, f"empty_rows_and_row_ids_{dtype}")

    # 2. Extreme skew: 1 row with 65536 tokens + 383 rows with 16 tokens (V=163840)
    b_skew, v_skew = 384, 163840
    skew_lens = [16] * b_skew
    skew_lens[137] = 65536  # mega row in the middle!
    ro_s, tids_s, tcnts_s = _make_sparse_csr(b_skew, v_skew, skew_lens, device=dev, seed=19)
    rp_s = torch.full((b_skew,), 1.15, dtype=torch.float32, device=dev)
    fp_s = torch.full((b_skew,), 0.05, dtype=torch.float32, device=dev)
    pp_s = torch.full((b_skew,), 0.25, dtype=torch.float32, device=dev)
    mask_s = (torch.arange(b_skew, device=dev) % 5 == 0).to(torch.uint8)
    eos_s = torch.tensor([2, 163835, 163836], dtype=torch.int32, device=dev)

    base_s = torch.randn((b_skew, v_skew), dtype=dtype, device=dev) * 2.0
    got_s = base_s.clone()
    apply_logit_penalties(
        got_s,
        row_offsets=ro_s,
        token_ids=tids_s,
        token_counts=tcnts_s,
        repetition_penalty=rp_s,
        frequency_penalty=fp_s,
        presence_penalty=pp_s,
        mask_eos=mask_s,
        eos_token_ids=eos_s,
    )
    # Vectorized bit-exact check across ALL 384 rows on GPU (fast for V=163840)
    ref_s = base_s.clone().float()
    row_idx_s = torch.repeat_interleave(
        torch.arange(b_skew, device=dev), torch.tensor(skew_lens, device=dev)
    )
    tids_sl = tids_s.long()
    x = ref_s[row_idx_s, tids_sl]
    rp_e = rp_s[row_idx_s]
    fp_e = fp_s[row_idx_s]
    pp_e = pp_s[row_idx_s]
    x = torch.where(x > 0.0, x / rp_e, x * rp_e)
    sub = fp_e * tcnts_s.float() + pp_e
    x = torch.where(tcnts_s > 0, x - sub, x)
    ref_s[row_idx_s, tids_sl] = x
    ref_out = ref_s.to(dtype)
    mask_rows = (mask_s != 0).nonzero(as_tuple=False).flatten()
    ref_out[mask_rows[:, None], eos_s.long()[None, :]] = float("-inf")
    _assert_exact_match(got_s, ref_out, f"skew_all384_{dtype}")

    # 3. row_offsets[B_p] > N clamp (must not OOB)
    ro_clamp = torch.tensor([0, 4, 10, 25], dtype=torch.int32, device=dev)
    tids_clamp = torch.arange(12, dtype=torch.int32, device=dev)
    tcnts_clamp = torch.ones(12, dtype=torch.int32, device=dev)
    base_c = torch.randn((3, 64), dtype=dtype, device=dev)
    got_c = base_c.clone()
    apply_logit_penalties(
        got_c,
        row_offsets=ro_clamp,
        token_ids=tids_clamp,
        token_counts=tcnts_clamp,
        repetition_penalty=torch.full((3,), 1.4, dtype=torch.float32, device=dev),
    )
    ref_c = _ref_apply_logit_penalties(
        base_c,
        row_offsets=ro_clamp,
        token_ids=tids_clamp,
        token_counts=tcnts_clamp,
        repetition_penalty=torch.full((3,), 1.4, dtype=torch.float32, device=dev),
    )
    _assert_exact_match(got_c, ref_c, f"clamp_{dtype}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_graph_single_node_and_mutated_replay(dtype: torch.dtype) -> None:
    torch.manual_seed(505)
    dev = torch.device("cuda")
    b, q, v = 16, 6, 4096
    b_p = 24
    n_cap = 2048

    logits = torch.randn((b, q, v), dtype=dtype, device=dev)
    row_offsets = torch.zeros((b_p + 1,), dtype=torch.int32, device=dev)
    token_ids = torch.zeros((n_cap,), dtype=torch.int32, device=dev)
    token_counts = torch.zeros((n_cap,), dtype=torch.int32, device=dev)
    row_ids = torch.full((b_p,), -1, dtype=torch.int32, device=dev)
    rp = torch.full((b,), 1.2, dtype=torch.float32, device=dev)
    fp = torch.full((b,), 0.2, dtype=torch.float32, device=dev)
    pp = torch.full((b,), 0.3, dtype=torch.float32, device=dev)
    mask_eos = torch.zeros((b,), dtype=torch.uint8, device=dev)

    # Check exact node counts for all launch regimes:
    cases = [
        ("csr_only", True, None, 1),
        ("eos_only_small", False, torch.tensor([2, 10, 99], dtype=torch.int32, device=dev), 1),
        ("eos_only_large", False, torch.arange(64, dtype=torch.int32, device=dev), 1),
        ("fused_e1", True, torch.tensor([2], dtype=torch.int32, device=dev), 1),
        ("fused_e32", True, torch.arange(32, dtype=torch.int32, device=dev), 1),
        ("pdl_e64", True, torch.arange(64, dtype=torch.int32, device=dev), 2),
    ]

    for tag, use_csr, eos_ids, expected_nodes in cases:
        def call() -> None:
            apply_logit_penalties(
                logits,
                row_offsets=row_offsets if use_csr else None,
                token_ids=token_ids if use_csr else None,
                token_counts=token_counts if use_csr else None,
                row_ids=row_ids if use_csr else None,
                repetition_penalty=rp if use_csr else None,
                frequency_penalty=fp if use_csr else None,
                presence_penalty=pp if use_csr else None,
                mask_eos=mask_eos if eos_ids is not None else None,
                eos_token_ids=eos_ids,
            )

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                call()
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=s):
            call()

        n_nodes, node_types = _cuda_graph_node_count(g)
        assert n_nodes == expected_nodes, f"{dtype}_{tag}: expected {expected_nodes} nodes, got {n_nodes}"
        assert all(t == 0 for t in node_types), f"{dtype}_{tag}: non-kernel graph node types {node_types}"

        # Replay with dynamically mutated actual_N (0, small, large < n_cap, full n_cap) & row_ids/mask_eos!
        for step, target_len in enumerate([0, 3, 27, 80]):
            src_logits = torch.randn((b, q, v), dtype=dtype, device=dev) * 2.0
            logits.copy_(src_logits)
            mask_eos.copy_(((torch.arange(b, device=dev) + step) % 2 == 0).to(torch.uint8))

            if use_csr:
                lens = [0] * b_p
                rids = [-1] * b_p
                for r in range(min(b, b_p)):
                    if (r + step) % 3 != 0:
                        lens[r] = target_len
                        rids[r] = (r + step) % b
                ro_s, tids_s, tcnts_s = _make_sparse_csr(
                    b_p, v, lens, device=dev, pad_cap=n_cap - sum(lens), seed=100 + step
                )
                row_offsets.copy_(ro_s)
                token_ids.copy_(tids_s[:n_cap])
                token_counts.copy_(tcnts_s[:n_cap])
                row_ids.copy_(torch.tensor(rids, dtype=torch.int32, device=dev))
                rp.copy_(torch.full((b,), 1.0 + 0.1 * (step + 1), dtype=torch.float32, device=dev))

            g.replay()
            torch.cuda.synchronize()

            ref = _ref_apply_logit_penalties(
                src_logits,
                row_offsets=row_offsets if use_csr else None,
                token_ids=token_ids if use_csr else None,
                token_counts=token_counts if use_csr else None,
                row_ids=row_ids if use_csr else None,
                repetition_penalty=rp if use_csr else None,
                frequency_penalty=fp if use_csr else None,
                presence_penalty=pp if use_csr else None,
                mask_eos=mask_eos if eos_ids is not None else None,
                eos_token_ids=eos_ids,
            )
            _assert_exact_match(logits, ref, f"graph_{dtype}_{tag}_step{step}_len{target_len}")


def test_empty_batch_or_q_noop() -> None:
    dev = torch.device("cuda")
    for shape in [(0, 128), (0, 6, 128), (4, 0, 128)]:
        b = shape[0]
        x = torch.empty(shape, dtype=torch.bfloat16, device=dev)
        ro = torch.zeros((b + 1,), dtype=torch.int32, device=dev)
        tids = torch.empty((0,), dtype=torch.int32, device=dev)
        rp = torch.ones((b,), dtype=torch.float32, device=dev)
        mask_eos = torch.zeros((b,), dtype=torch.uint8, device=dev)
        eos_ids = torch.tensor([2], dtype=torch.int32, device=dev)
        ret = apply_logit_penalties(
            x,
            row_offsets=ro,
            token_ids=tids,
            repetition_penalty=rp,
            mask_eos=mask_eos,
            eos_token_ids=eos_ids,
        )
        assert ret is x


def test_fail_fast_validation() -> None:
    dev = torch.device("cuda")
    b, v = 4, 64
    logits = torch.randn((b, v), dtype=torch.bfloat16, device=dev)
    ro = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32, device=dev)
    tids = torch.arange(8, dtype=torch.int32, device=dev)
    tcnts = torch.ones(8, dtype=torch.int32, device=dev)
    rids = torch.arange(b, dtype=torch.int32, device=dev)
    rp = torch.ones(b, dtype=torch.float32, device=dev)
    fp = torch.zeros(b, dtype=torch.float32, device=dev)
    pp = torch.zeros(b, dtype=torch.float32, device=dev)
    mask_eos = torch.zeros(b, dtype=torch.uint8, device=dev)
    eos_ids = torch.tensor([1, 2], dtype=torch.int32, device=dev)

    # Bad logits
    with pytest.raises(ValueError):
        apply_logit_penalties(logits.cpu())
    with pytest.raises(ValueError):
        apply_logit_penalties(logits.half())
    with pytest.raises(ValueError):
        apply_logit_penalties(logits.to(torch.int32))
    with pytest.raises(ValueError):
        apply_logit_penalties(logits.view(-1))  # 1D
    with pytest.raises(ValueError):
        apply_logit_penalties(logits.view(1, 2, 2, v))  # 4D
    with pytest.raises(ValueError):
        apply_logit_penalties(logits.t())  # stride(-1) != 1
    with pytest.raises(ValueError):
        apply_logit_penalties(logits[:1].expand(b, v))  # stride(0) == 0 for non-singleton B
    with pytest.raises(ValueError):
        apply_logit_penalties(torch.empty((b, 0), dtype=torch.bfloat16, device=dev))  # V == 0

    # CSR pairing errors
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, token_ids=tids)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_ids=rids)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, token_counts=tcnts)

    # token_counts=None forbidden with fp or pp
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro, token_ids=tids, presence_penalty=pp)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro, token_ids=tids, frequency_penalty=fp)

    # CSR shape/dtype/device/contiguity mismatches
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=torch.empty((0,), dtype=torch.int32, device=dev), token_ids=tids)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro[:-1], token_ids=tids)  # B_p != B when row_ids is None
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro, token_ids=tids, row_ids=rids[:-1])
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro, token_ids=tids, token_counts=tcnts[:-1])
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro.long(), token_ids=tids)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro, token_ids=tids.cpu())
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, row_offsets=ro, token_ids=tids[::2])  # non-contiguous

    # Penalty parameter errors
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, repetition_penalty=rp.bfloat16())
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, frequency_penalty=fp[:-1])
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, presence_penalty=pp.cpu())

    # EOS pairing & parameter errors
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, mask_eos=mask_eos)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, eos_token_ids=eos_ids)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, mask_eos=mask_eos.to(torch.int32), eos_token_ids=eos_ids)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, mask_eos=mask_eos[:-1], eos_token_ids=eos_ids)
    with pytest.raises(ValueError):
        apply_logit_penalties(logits, mask_eos=mask_eos, eos_token_ids=eos_ids.long())


def test_zero_cutlass_runtime_import() -> None:
    code = (
        "import sys, torch; "
        "from laoyao_ops.api._logit_penalties import apply_logit_penalties; "
        "x = torch.randn((4, 128), dtype=torch.bfloat16, device='cuda'); "
        "m = torch.ones((4,), dtype=torch.uint8, device='cuda'); "
        "e = torch.tensor([2], dtype=torch.int32, device='cuda'); "
        "apply_logit_penalties(x, mask_eos=m, eos_token_ids=e); "
        "torch.cuda.synchronize(); "
        "assert 'cutlass' not in sys.modules, 'cutlass leaked into runtime!'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# B300 CUDA Graph Benchmark (--bench)
# ---------------------------------------------------------------------------


def _bench_cuda_graph(fn, warmup: int = 20, iters: int = 200) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    torch.cuda.synchronize()

    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / iters  # microseconds


def _torch_ref_sparse_gpu(
    logits: torch.Tensor,
    row_idx_flat: torch.Tensor,
    token_ids_l: torch.Tensor,
    token_counts_f: torch.Tensor,
    rp: torch.Tensor,
    fp: torch.Tensor,
    pp: torch.Tensor,
    mask_eos_b: Optional[torch.Tensor] = None,
    eos_ids_l: Optional[torch.Tensor] = None,
) -> None:
    """Fast vectorized PyTorch GPU baseline using pre-expanded flat CSR indices (best-case PyTorch!)."""
    if logits.ndim == 2:
        x = logits[row_idx_flat, token_ids_l].float()
        rp_e = rp[row_idx_flat]
        fp_e = fp[row_idx_flat]
        pp_e = pp[row_idx_flat]
        x = torch.where(x > 0.0, x / rp_e, x * rp_e)
        sub = fp_e * token_counts_f + pp_e
        x = torch.where(token_counts_f > 0.0, x - sub, x)
        logits[row_idx_flat, token_ids_l] = x.to(logits.dtype)
        if mask_eos_b is not None and eos_ids_l is not None:
            cur = logits[:, eos_ids_l]
            logits[:, eos_ids_l] = torch.where(mask_eos_b.unsqueeze(1), float("-inf"), cur)
    else:
        # 3D [B, Q, V]
        x = logits[row_idx_flat, :, token_ids_l].float()
        rp_e = rp[row_idx_flat].unsqueeze(1)
        fp_e = fp[row_idx_flat].unsqueeze(1)
        pp_e = pp[row_idx_flat].unsqueeze(1)
        cnt_e = token_counts_f.unsqueeze(1)
        x = torch.where(x > 0.0, x / rp_e, x * rp_e)
        sub = fp_e * cnt_e + pp_e
        x = torch.where(cnt_e > 0.0, x - sub, x)
        logits[row_idx_flat, :, token_ids_l] = x.to(logits.dtype)
        if mask_eos_b is not None and eos_ids_l is not None:
            cur = logits[:, :, eos_ids_l]
            logits[:, :, eos_ids_l] = torch.where(mask_eos_b.view(-1, 1, 1), float("-inf"), cur)


def run_benchmarks() -> None:
    dev = torch.device("cuda")
    v_size = 163840
    eos_ids = torch.tensor([2, 163835, 163836, 163837], dtype=torch.int32, device=dev)
    eos_ids_l = eos_ids.long()

    print(
        f"{'Dtype':5s} | {'Shape':16s} | {'Case':22s} | {'N_tok':8s} | "
        f"{'AOT (us)':9s} | {'PyTorch (us)':12s} | {'Speedup':8s}"
    )
    print("-" * 96)

    for dtype in (torch.bfloat16, torch.float32):
        dt_name = "bf16" if dtype == torch.bfloat16 else "fp32"
        for q in (1, 6):
            for b in (1, 32, 128, 256, 384):
                shape = (b, v_size) if q == 1 else (b, q, v_size)
                logits_aot = torch.randn(shape, dtype=dtype, device=dev)
                logits_ref = logits_aot.clone()
                rp = torch.full((b,), 1.15, dtype=torch.float32, device=dev)
                fp = torch.full((b,), 0.05, dtype=torch.float32, device=dev)
                pp = torch.full((b,), 0.25, dtype=torch.float32, device=dev)
                mask_eos = (torch.arange(b, device=dev) % 2 == 0).to(torch.uint8)
                mask_eos_b = mask_eos.bool()

                # Sparse avg tokens/row {32, 256, 2048} + EOS fused
                for avg in (32, 256, 2048):
                    n_tok = b * avg
                    ro = torch.arange(0, (b + 1) * avg, avg, dtype=torch.int32, device=dev)
                    tids = torch.randint(0, v_size, (n_tok,), dtype=torch.int32, device=dev)
                    tcnts = torch.randint(0, 6, (n_tok,), dtype=torch.int32, device=dev)
                    row_idx_flat = torch.repeat_interleave(torch.arange(b, device=dev), avg)
                    tids_l = tids.long()
                    tcnts_f = tcnts.float()

                    aot_us = _bench_cuda_graph(
                        lambda: apply_logit_penalties(
                            logits_aot,
                            row_offsets=ro,
                            token_ids=tids,
                            token_counts=tcnts,
                            repetition_penalty=rp,
                            frequency_penalty=fp,
                            presence_penalty=pp,
                            mask_eos=mask_eos,
                            eos_token_ids=eos_ids,
                        )
                    )
                    ref_us = _bench_cuda_graph(
                        lambda: _torch_ref_sparse_gpu(
                            logits_ref, row_idx_flat, tids_l, tcnts_f, rp, fp, pp, mask_eos_b, eos_ids_l
                        )
                    )
                    print(
                        f"{dt_name:5s} | {str(shape):16s} | {f'csr+eos avg={avg}':22s} | {n_tok:8d} | "
                        f"{aot_us:9.2f} | {ref_us:12.2f} | {ref_us / aot_us:7.2f}x"
                    )

                # EOS-only
                aot_eos_us = _bench_cuda_graph(
                    lambda: apply_logit_penalties(
                        logits_aot, mask_eos=mask_eos, eos_token_ids=eos_ids
                    )
                )

                def ref_eos_fn() -> None:
                    if logits_ref.ndim == 2:
                        cur = logits_ref[:, eos_ids_l]
                        logits_ref[:, eos_ids_l] = torch.where(mask_eos_b.unsqueeze(1), float("-inf"), cur)
                    else:
                        cur = logits_ref[:, :, eos_ids_l]
                        logits_ref[:, :, eos_ids_l] = torch.where(mask_eos_b.view(-1, 1, 1), float("-inf"), cur)

                ref_eos_us = _bench_cuda_graph(ref_eos_fn)
                print(
                    f"{dt_name:5s} | {str(shape):16s} | {'eos_only E=4':22s} | {0:8d} | "
                    f"{aot_eos_us:9.2f} | {ref_eos_us:12.2f} | {ref_eos_us / aot_eos_us:7.2f}x"
                )

                del logits_aot, logits_ref
                torch.cuda.empty_cache()

            # Extreme skew: B=384, 1 row with 65536 tokens + 383 rows with 16 tokens
            b = 384
            shape = (b, v_size) if q == 1 else (b, q, v_size)
            logits_aot = torch.randn(shape, dtype=dtype, device=dev)
            logits_ref = logits_aot.clone()
            rp = torch.full((b,), 1.15, dtype=torch.float32, device=dev)
            fp = torch.full((b,), 0.05, dtype=torch.float32, device=dev)
            pp = torch.full((b,), 0.25, dtype=torch.float32, device=dev)
            mask_eos = (torch.arange(b, device=dev) % 2 == 0).to(torch.uint8)
            mask_eos_b = mask_eos.bool()
            lens = [16] * b
            lens[0] = 65536
            n_tok = sum(lens)
            ro_list = [0]
            for ln in lens:
                ro_list.append(ro_list[-1] + ln)
            ro = torch.tensor(ro_list, dtype=torch.int32, device=dev)
            tids = torch.randint(0, v_size, (n_tok,), dtype=torch.int32, device=dev)
            tcnts = torch.randint(0, 6, (n_tok,), dtype=torch.int32, device=dev)
            row_idx_flat = torch.repeat_interleave(
                torch.arange(b, device=dev), torch.tensor(lens, device=dev)
            )
            tids_l = tids.long()
            tcnts_f = tcnts.float()

            aot_us = _bench_cuda_graph(
                lambda: apply_logit_penalties(
                    logits_aot,
                    row_offsets=ro,
                    token_ids=tids,
                    token_counts=tcnts,
                    repetition_penalty=rp,
                    frequency_penalty=fp,
                    presence_penalty=pp,
                    mask_eos=mask_eos,
                    eos_token_ids=eos_ids,
                )
            )
            ref_us = _bench_cuda_graph(
                lambda: _torch_ref_sparse_gpu(
                    logits_ref, row_idx_flat, tids_l, tcnts_f, rp, fp, pp, mask_eos_b, eos_ids_l
                )
            )
            print(
                f"{dt_name:5s} | {str(shape):16s} | {'skew 65536+383x16':22s} | {n_tok:8d} | "
                f"{aot_us:9.2f} | {ref_us:12.2f} | {ref_us / aot_us:7.2f}x"
            )
            del logits_aot, logits_ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run B300 CUDA Graph benchmark table")
    args = parser.parse_args()
    if args.bench:
        run_benchmarks()
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
