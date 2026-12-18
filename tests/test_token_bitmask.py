"""GPU verification & B300 benchmark suite for Blackwell CUDA AOT `apply_token_bitmask_inplace`.

Covers:
  - Bit-exact parity (raw uint16 / int32 bit checks) for BF16 and FP32 across 2D `[B, V]` and
    3D `[B, Q, V]` (DSpark) tensors, all 3 alignment tiers (32B v8, 16B v4, 2B/4B unaligned),
    both warp-coalesced ILP-2 and 1-pass dispatch regimes, and all densities (0%, 1%, 50%, 100%).
  - Non-multiple-of-32 `V` (`1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 1023, 1024,
    1025, 4097, 163840`), padded `bitmask` width `M > ceil(V/32)` & strided `bitmask`, and
    sentinel guard verification that bits `>= V` never touch memory outside `[0, V)`.
  - `row_indices=None` and explicit `row_indices` (subsets, permutations, `-1` / `>= B` /
    `INT32_MIN` / `INT32_MAX` padded CUDA Graph sentinels).
  - Special bit patterns: `bit==0` unconditionally overwrites finite/`+inf`/`-inf`/`NaN` with
    exact `-inf` (`0xFF80` / `0xFF800000`); `bit==1` preserves exact raw bits (`NaN` payloads,
    `-0.0`, `+0.0`, subnormals, `+/-inf`).
  - Empty tensors (`B==0`, `Q==0`, `B_m==0`), fail-fast `ValueError` contract checks, zero
    `cutlass` runtime import, and CUDA Graph capture/replay with `cudaGraphGetNodes == 1`.
  - Optional `--bench` cold-L2 CUDA Graph benchmark vs PyTorch reference on B300.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from typing import Optional

import pytest
import torch

from laoyao_ops.api._token_bitmask import apply_token_bitmask_inplace


def _bitmask_to_bool(bitmask: torch.Tensor, v: int) -> torch.Tensor:
    """Unpack LSB-first int32 `[B_m, M]` bitmask into `[B_m, V]` bool tensor (True = allowed)."""
    b_m = bitmask.shape[0]
    if b_m == 0:
        return torch.empty((0, v), dtype=torch.bool, device=bitmask.device)
    n_words = (v + 31) // 32
    words = bitmask[:, :n_words]
    shifts = torch.arange(32, dtype=torch.int32, device=bitmask.device)
    bits = ((words.unsqueeze(-1) >> shifts) & 1).ne(0).reshape(b_m, n_words * 32)
    return bits[:, :v]


def _apply_token_bitmask_ref(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    row_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact PyTorch reference implementation (returns a new tensor)."""
    out = logits.clone()
    b = logits.shape[0]
    v = logits.shape[-1]
    b_m = bitmask.shape[0]
    if b == 0 or (logits.ndim == 3 and logits.shape[1] == 0) or b_m == 0:
        return out

    allowed = _bitmask_to_bool(bitmask, v)  # [B_m, V]
    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)

    if row_indices is None:
        mask = allowed if logits.ndim == 2 else allowed.unsqueeze(1)
        return torch.where(mask, out, neg_inf)

    idx_cpu = row_indices.cpu().tolist()
    for i, target_b in enumerate(idx_cpu):
        if 0 <= target_b < b:
            row_allow = allowed[i] if logits.ndim == 2 else allowed[i].unsqueeze(0)
            out[target_b] = torch.where(row_allow, out[target_b], neg_inf)
    return out


def _raw_bits(t: torch.Tensor) -> torch.Tensor:
    c = t.contiguous()
    if c.dtype == torch.bfloat16:
        return c.view(torch.uint16)
    if c.dtype == torch.float32:
        return c.view(torch.int32)
    raise AssertionError(f"unexpected dtype: {c.dtype}")


def _assert_bit_exact(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert got.dtype == ref.dtype and got.shape == ref.shape, (
        f"{label}: metadata mismatch {got.dtype}/{got.shape} vs {ref.dtype}/{ref.shape}"
    )
    if got.numel() == 0:
        return
    gb = _raw_bits(got)
    rb = _raw_bits(ref)
    if not torch.equal(gb, rb):
        diff = torch.nonzero(gb != rb, as_tuple=False)
        idx = tuple(diff[0].tolist())
        raise AssertionError(
            f"{label}: bit mismatch at {diff.shape[0]} positions; first={idx} "
            f"got_bits=0x{int(gb[idx].item()) & 0xFFFFFFFF:X} "
            f"ref_bits=0x{int(rb[idx].item()) & 0xFFFFFFFF:X}"
        )


def _make_random_bitmask(
    b_m: int,
    m: int,
    density: float,
    device: torch.device,
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if density <= 0.0:
        return torch.zeros((b_m, m), dtype=torch.int32, device=device)
    if density >= 1.0:
        return torch.full((b_m, m), -1, dtype=torch.int32, device=device)
    bits = (torch.rand((b_m, m, 32), device=device, generator=generator) < density).to(torch.int32)
    shifts = torch.arange(32, dtype=torch.int32, device=device)
    return (bits << shifts).sum(dim=-1, dtype=torch.int32)


def _assert_single_kernel_graph_node(graph: torch.cuda.CUDAGraph, label: str) -> None:
    cudart = ctypes.CDLL("libcudart.so")
    raw_g = ctypes.c_void_p(graph.raw_cuda_graph())
    num_nodes = ctypes.c_size_t(0)
    assert cudart.cudaGraphGetNodes(raw_g, None, ctypes.byref(num_nodes)) == 0
    assert num_nodes.value == 1, f"{label}: expected 1 kernel node, got {num_nodes.value}"
    node_arr = (ctypes.c_void_p * 1)()
    assert cudart.cudaGraphGetNodes(raw_g, node_arr, ctypes.byref(num_nodes)) == 0
    node_type = ctypes.c_int(-1)
    assert cudart.cudaGraphNodeGetType(node_arr[0], ctypes.byref(node_type)) == 0
    assert node_type.value == 0, f"{label}: expected cudaGraphNodeTypeKernel (0), got {node_type.value}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_non_multiple_of_32_v_and_densities(dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(101 if dtype == torch.bfloat16 else 202)

    v_list = [1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 1023, 1024, 1025, 4097, 163840]
    for v in v_list:
        b = 1 if v == 163840 else 5
        m = (v + 31) // 32
        for density in (0.0, 0.01, 0.5, 1.0):
            logits = torch.randn((b, v), dtype=dtype, device=dev, generator=gen) * 3.0
            bm = _make_random_bitmask(b, m, density, dev, generator=gen)
            ref = _apply_token_bitmask_ref(logits, bm)
            ret = apply_token_bitmask_inplace(logits, bm)
            assert ret is logits
            _assert_bit_exact(logits, ref, f"{dtype} 2D B={b} V={v} d={density}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_large_batch_warp_coalesced_and_tail_warp(dtype: torch.dtype) -> None:
    """Explicitly exercises Tier 1A (warp-coalesced ILP-2 v8) including tail warps & mixed warps."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(303 if dtype == torch.bfloat16 else 404)

    # 1. Full 163840 vocab at B=32 (hits warp-coalesced ILP-2 path cleanly across all densities)
    v = 163840
    m = v // 32
    for b in (1, 8, 32):
        for density in (0.0, 0.01, 0.5, 1.0):
            logits = torch.randn((b, v), dtype=dtype, device=dev, generator=gen)
            bm = _make_random_bitmask(b, m, density, dev, generator=gen)
            # Mix all-0, all-1, and mixed warps within the same row on density==0.5
            if density == 0.5:
                bm[:, 0:32] = 0
                bm[:, 32:64] = -1
                bm[:, 64:96] = 0x55555555
            ref = _apply_token_bitmask_ref(logits, bm)
            apply_token_bitmask_inplace(logits, bm)
            _assert_bit_exact(logits, ref, f"{dtype} large B={b} V={v} d={density}")

    # 2. Large batch with non-multiple-of-32/1024 V AND 32B-aligned stride (hits Tier 1A tail warp!)
    # Guard columns [V, pad_v) MUST remain untouched even when bitmask bits >= V are 0!
    for v_odd in (33, 47, 127, 1023, 1025, 2049):
        b = 320  # guarantees total_rows * warp_tiles >= 296 (Tier 1A!)
        pad_v = ((v_odd + 31) // 32) * 32 + 32  # 32B-aligned row stride for both BF16 & FP32
        parent = torch.randn((b, pad_v), dtype=dtype, device=dev, generator=gen)
        guard_before = parent[:, v_odd:].clone()
        logits_view = parent[:, :v_odd]

        m = (v_odd + 31) // 32
        bm = _make_random_bitmask(b, m, 0.35, dev, generator=gen)
        # Force all high bits >= V in final word to 0 AND verify guard columns are untouched!
        if v_odd % 32 != 0:
            low_mask = (1 << (v_odd % 32)) - 1
            bm[:, -1] &= low_mask

        ref = _apply_token_bitmask_ref(logits_view, bm)
        apply_token_bitmask_inplace(logits_view, bm)
        _assert_bit_exact(logits_view, ref, f"{dtype} warp_tail B={b} V={v_odd}")
        _assert_bit_exact(parent[:, v_odd:], guard_before, f"{dtype} warp_tail guard V={v_odd}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_3d_dspark_and_strided_unaligned_views(dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(505 if dtype == torch.bfloat16 else 606)

    # 1. Contiguous 3D [B, Q, V] (both small-batch 1-pass and large-batch warp-coalesced)
    for b, q, v in [(2, 8, 163840), (4, 5, 127), (64, 6, 1031), (1, 1, 33)]:
        logits = torch.randn((b, q, v), dtype=dtype, device=dev, generator=gen)
        m = (v + 31) // 32
        bm = _make_random_bitmask(b, m, 0.25, dev, generator=gen)
        ref = _apply_token_bitmask_ref(logits, bm)
        apply_token_bitmask_inplace(logits, bm)
        _assert_bit_exact(logits, ref, f"{dtype} 3D [{b},{q},{v}]")

    # 2. Transposed 3D [Q, B, V].transpose(0, 1) -> positive non-contiguous strides!
    b, q, v = 6, 4, 259
    base_3d = torch.randn((q, b, v + 13), dtype=dtype, device=dev, generator=gen)
    logits_3d = base_3d[:, :, 1 : 1 + v].transpose(0, 1)  # unaligned + transposed + padded!
    guard_left = base_3d[:, :, :1].clone()
    guard_right = base_3d[:, :, 1 + v :].clone()
    bm = _make_random_bitmask(b, (v + 31) // 32 + 3, 0.5, dev, generator=gen)
    ref = _apply_token_bitmask_ref(logits_3d, bm)
    apply_token_bitmask_inplace(logits_3d, bm)
    _assert_bit_exact(logits_3d, ref, f"{dtype} 3D transposed unaligned")
    _assert_bit_exact(base_3d[:, :, :1], guard_left, f"{dtype} 3D guard left")
    _assert_bit_exact(base_3d[:, :, 1 + v :], guard_right, f"{dtype} 3D guard right")

    # 3. Explicitly hit all 3 alignment tiers on 2D views:
    #    - 32B aligned (offset 0)
    #    - 16B-only aligned (offset 8 bf16 = 16B, or offset 4 fp32 = 16B)
    #    - element-only unaligned (offset 1 = 2B bf16 / 4B fp32)
    off_16b = 8 if dtype == torch.bfloat16 else 4
    for v_test in (31, 32, 33, 257, 4096):
        parent = torch.randn((10, v_test + 32), dtype=dtype, device=dev, generator=gen)
        for off, tier in [(0, "32B"), (off_16b, "16B"), (1, "unaligned"), (3, "unaligned3")]:
            p = parent.clone()
            view = p[:, off : off + v_test]
            left_guard = p[:, :off].clone()
            right_guard = p[:, off + v_test :].clone()
            bm = _make_random_bitmask(10, (v_test + 31) // 32, 0.4, dev, generator=gen)
            ref = _apply_token_bitmask_ref(view, bm)
            apply_token_bitmask_inplace(view, bm)
            _assert_bit_exact(view, ref, f"{dtype} tier={tier} V={v_test}")
            _assert_bit_exact(p[:, :off], left_guard, f"{dtype} tier={tier} left guard V={v_test}")
            _assert_bit_exact(p[:, off + v_test :], right_guard, f"{dtype} tier={tier} right guard V={v_test}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_padded_and_strided_bitmask(dtype: torch.dtype) -> None:
    """Supports padded bitmask widths M > ceil(V/32) and strided bitmask (stride(0) > M)."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(707 if dtype == torch.bfloat16 else 808)

    for v in (1, 17, 31, 33, 127, 1025, 163840):
        b = 4
        min_w = (v + 31) // 32
        m_pad = min_w + 17
        bm_parent = torch.zeros((b, m_pad + 11), dtype=torch.int32, device=dev)
        bm_view = bm_parent[:, :m_pad]  # stride(0) == m_pad + 11 > m_pad
        bm_view[:, :min_w] = _make_random_bitmask(b, min_w, 0.5, dev, generator=gen)
        # Put alternating poison patterns in padded words >= min_w
        bm_view[:, min_w:] = 0x00000000
        bm_parent[:, m_pad:] = -1

        logits = torch.randn((b, v), dtype=dtype, device=dev, generator=gen)
        ref = _apply_token_bitmask_ref(logits, bm_view)
        apply_token_bitmask_inplace(logits, bm_view)
        _assert_bit_exact(logits, ref, f"{dtype} padded+strided bm V={v}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_row_indices_and_sentinels(dtype: torch.dtype) -> None:
    """Explicit row_indices (subset, permutation, -1/>=B/INT32_MIN/INT32_MAX sentinels) for 2D & 3D."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(909 if dtype == torch.bfloat16 else 1010)

    # 1. 2D subset + permutation + out-of-range sentinels (B_m < B and B_m > B)
    for b, idx_list, v in [
        (8, [5, 1, -1, 8, 3, -100, 2147483647, -2147483648, 0, 99], 4099),
        (16, [15, -1, 2, 7], 163840),
        (64, [-1 if i % 3 == 0 else (i // 3) for i in range(400)], 1025),  # hits Tier 1A!
        (1, [-1, 1, 0, -5], 33),
    ]:
        b_m = len(idx_list)
        m = (v + 31) // 32 + 2
        logits = torch.randn((b, v), dtype=dtype, device=dev, generator=gen)
        bm = _make_random_bitmask(b_m, m, 0.2, dev, generator=gen)
        row_idx = torch.tensor(idx_list, dtype=torch.int32, device=dev)

        ref = _apply_token_bitmask_ref(logits, bm, row_idx)
        apply_token_bitmask_inplace(logits, bm, row_idx)
        _assert_bit_exact(logits, ref, f"{dtype} 2D row_indices B={b} B_m={b_m} V={v}")

    # 2. 3D [B, Q, V] with row_indices + sentinels (must apply across all Q for valid b, skip invalid)
    b, q, v = 10, 6, 1031
    idx_list = [-1, 7, 10, 2, -99, 0, 9, 100, 4, -1, 5, -1]
    b_m = len(idx_list)
    logits = torch.randn((b, q, v), dtype=dtype, device=dev, generator=gen)
    bm = _make_random_bitmask(b_m, (v + 31) // 32, 0.3, dev, generator=gen)
    row_idx = torch.tensor(idx_list, dtype=torch.int32, device=dev)
    ref = _apply_token_bitmask_ref(logits, bm, row_idx)
    apply_token_bitmask_inplace(logits, bm, row_idx)
    _assert_bit_exact(logits, ref, f"{dtype} 3D row_indices B={b} Q={q} B_m={b_m}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_special_bit_semantics_nan_inf_negzero(dtype: torch.dtype) -> None:
    """bit==0 overwrites NaN/+inf/-0.0 with exact -inf; bit==1 preserves exact raw bits."""
    dev = torch.device("cuda")
    if dtype == torch.bfloat16:
        specials = [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x7F80,  # +inf
            0xFF80,  # -inf
            0x7FC0,  # canonical qNaN
            0x7FC5,  # qNaN with payload
            0xFFC7,  # negative qNaN with payload
            0x7F81,  # sNaN
            0x0001,  # min +subnormal
            0x8001,  # min -subnormal
            0x3F80,  # +1.0
            0xBF80,  # -1.0
            0x7F7F,  # +max finite
            0xFF7F,  # -max finite
        ]
        neginf_bits = 0xFF80
        raw_t = torch.tensor(specials * 4, dtype=torch.uint16, device=dev)  # 56 elements
    else:
        specials = [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            0x7F800000,  # +inf
            0xFF800000,  # -inf
            0x7FC00000,  # canonical qNaN
            0x7FC12345,  # qNaN with payload
            0xFFCABCDE,  # negative qNaN with payload
            0x7F800001,  # sNaN
            0x00000001,  # min +subnormal
            0x80000001,  # min -subnormal
            0x3F800000,  # +1.0
            0xBF800000,  # -1.0
            0x7F7FFFFF,  # +max finite
            0xFF7FFFFF,  # -max finite
        ]
        neginf_bits = 0xFF800000
        raw_t = torch.tensor(
            [s if s < 0x80000000 else s - 0x100000000 for s in specials * 4],
            dtype=torch.int32,
            device=dev,
        )

    v = raw_t.numel()  # 56 (not a multiple of 32!)
    # Test across all 3 alignment tiers (32B, 16B, unaligned) and all 4 mask patterns
    def _u32_to_i32(x: int) -> int:
        x &= 0xFFFFFFFF
        return x - 0x100000000 if x >= 0x80000000 else x

    patterns = [
        ("all0", [0, 0]),
        ("all1", [-1, -1]),
        ("alt_even", [0x55555555, 0x55555555]),
        ("alt_odd", [_u32_to_i32(0xAAAAAAAA), _u32_to_i32(0xAAAAAAAA)]),
        ("single_edge", [_u32_to_i32(1 | (1 << 31)), _u32_to_i32(1 << (v - 33))]),
    ]
    off_16b = 8 if dtype == torch.bfloat16 else 4
    for off in (0, off_16b, 1):
        for name, words in patterns:
            parent_raw = torch.zeros((4, v + 16), dtype=raw_t.dtype, device=dev)
            parent_raw[:, off : off + v] = raw_t.unsqueeze(0)
            logits = parent_raw.view(dtype)[:, off : off + v]
            bm = torch.tensor([words] * 4, dtype=torch.int32, device=dev)
            orig_bits = raw_t.unsqueeze(0).expand(4, v).clone()

            apply_token_bitmask_inplace(logits, bm)
            got_bits = _raw_bits(logits)

            allowed = _bitmask_to_bool(bm, v)
            expected_neginf = torch.full_like(
                orig_bits,
                neginf_bits if dtype == torch.bfloat16 else (neginf_bits - 0x100000000),
            )
            expected_bits = torch.where(allowed, orig_bits, expected_neginf)
            assert torch.equal(got_bits, expected_bits), f"{dtype} specials off={off} pat={name}"

    # Also verify Tier 1A (warp-coalesced ILP-2 v8) full-warp & tail-warp on special bit patterns!
    v_big = 1024 + 56  # 1 full 1024-token warp + 1 partial 56-token tail warp
    reps = (v_big + raw_t.numel() - 1) // raw_t.numel()
    row_raw = raw_t.repeat(reps)[:v_big]
    pad_big = ((v_big + 31) // 32) * 32 + 32
    parent_big = torch.zeros((320, pad_big), dtype=raw_t.dtype, device=dev)
    parent_big[:, :v_big] = row_raw.unsqueeze(0)
    logits_big = parent_big.view(dtype)[:, :v_big]
    m_big = (v_big + 31) // 32
    bm_big = torch.full((320, m_big), _u32_to_i32(0xAAAAAAAA), dtype=torch.int32, device=dev)
    bm_big[:100, :32] = 0          # all-0 full warp
    bm_big[100:200, :32] = -1      # all-1 full warp
    orig_big = row_raw.unsqueeze(0).expand(320, v_big).clone()
    apply_token_bitmask_inplace(logits_big, bm_big)
    allowed_big = _bitmask_to_bool(bm_big, v_big)
    exp_neginf_big = torch.full_like(
        orig_big,
        neginf_bits if dtype == torch.bfloat16 else (neginf_bits - 0x100000000),
    )
    assert torch.equal(_raw_bits(logits_big), torch.where(allowed_big, orig_big, exp_neginf_big)), (
        f"{dtype} Tier 1A warp-coalesced specials mismatch"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_empty_noops_and_singleton_strides(dtype: torch.dtype) -> None:
    dev = torch.device("cuda")

    # B == 0, row_indices is None
    l0 = torch.empty((0, 64), dtype=dtype, device=dev)
    bm0 = torch.empty((0, 2), dtype=torch.int32, device=dev)
    assert apply_token_bitmask_inplace(l0, bm0) is l0

    # B == 0, explicit row_indices with non-empty B_m
    bm_ne = torch.zeros((3, 2), dtype=torch.int32, device=dev)
    idx_ne = torch.tensor([0, -1, 1], dtype=torch.int32, device=dev)
    assert apply_token_bitmask_inplace(l0, bm_ne, idx_ne) is l0

    # Q == 0 (3D)
    l_q0 = torch.empty((4, 0, 64), dtype=dtype, device=dev)
    bm_q0 = torch.zeros((4, 2), dtype=torch.int32, device=dev)
    assert apply_token_bitmask_inplace(l_q0, bm_q0) is l_q0

    # B_m == 0 with non-empty logits + empty row_indices (logits must be untouched!)
    l_keep = torch.randn((4, 64), dtype=dtype, device=dev)
    l_orig = l_keep.clone()
    idx_empty = torch.empty((0,), dtype=torch.int32, device=dev)
    assert apply_token_bitmask_inplace(l_keep, bm0, idx_empty) is l_keep
    _assert_bit_exact(l_keep, l_orig, f"{dtype} B_m==0 no-op")

    # Singleton outer dims with 0 stride (expanded (1, V) or (1, 1, V))
    l_sing = torch.randn((37,), dtype=dtype, device=dev).as_strided((1, 37), (0, 1))
    bm_sing = torch.tensor([[0x55555555, 0x00000015]], dtype=torch.int32, device=dev)
    ref = _apply_token_bitmask_ref(l_sing, bm_sing)
    apply_token_bitmask_inplace(l_sing, bm_sing)
    _assert_bit_exact(l_sing, ref, f"{dtype} singleton stride=0")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    x = torch.randn((4, 64), dtype=torch.bfloat16, device=dev)
    bm = torch.zeros((4, 2), dtype=torch.int32, device=dev)
    idx = torch.arange(4, dtype=torch.int32, device=dev)

    # Bad logits
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x.cpu(), bm)  # CPU logits
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x.half(), bm)  # FP16 unsupported
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x.double(), bm)  # FP64 unsupported
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x.view(-1), bm)  # 1D unsupported
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x.view(2, 2, 4, 16), bm)  # 4D unsupported
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x.t(), torch.zeros((64, 1), dtype=torch.int32, device=dev))  # stride(-1)!=1
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x[:1].expand(4, 64), bm)  # stride(0)==0 with B>1
    with pytest.raises(ValueError):
        x3_bad = torch.randn((4, 1, 64), dtype=torch.bfloat16, device=dev).expand(4, 3, 64)
        apply_token_bitmask_inplace(x3_bad, bm)  # stride(1)==0 with Q>1
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(torch.empty((4, 0), dtype=torch.bfloat16, device=dev), bm)  # V == 0

    # Bad bitmask
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm.cpu())  # CPU bitmask
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm.long())  # int64 bitmask
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm.view(-1))  # 1D bitmask
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm[:, :1])  # M=1 < ceil(64/32)=2
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, torch.zeros((2, 4), dtype=torch.int32, device=dev).t())  # stride(1)!=1
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm[:1].expand(4, 2))  # stride(0)==0 < M
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm[:3])  # B_m != B when row_indices is None

    # Bad row_indices
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm, idx.cpu())  # CPU row_indices
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm, idx.long())  # int64 row_indices
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm, idx.view(2, 2))  # 2D row_indices
    with pytest.raises(ValueError):
        apply_token_bitmask_inplace(x, bm, idx[:3])  # len != B_m
    with pytest.raises(ValueError):
        idx_nc = torch.arange(8, dtype=torch.int32, device=dev)[::2]
        apply_token_bitmask_inplace(x, bm, idx_nc)  # non-contiguous row_indices


def test_cuda_graph_single_node_and_zero_cutlass() -> None:
    """Verify CUDA Graph capture/replay with mutated inputs, cudaGraphGetNodes == 1, zero cutlass."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2026)

    cases = [
        ("bf16_2d_b1", (1, 163840), torch.bfloat16, 1, False),
        ("bf16_2d_b32", (32, 163840), torch.bfloat16, 32, False),
        ("fp32_2d_b32", (32, 163840), torch.float32, 32, False),
        ("bf16_3d_idx", (8, 4, 163840), torch.bfloat16, 12, True),
        ("fp32_3d_idx_odd", (6, 3, 129), torch.float32, 10, True),
    ]

    for tag, shape, dtype, b_m, use_idx in cases:
        b = shape[0]
        v = shape[-1]
        m = (v + 31) // 32 + 2
        logits = torch.randn(shape, dtype=dtype, device=dev, generator=gen)
        bm = _make_random_bitmask(b_m, m, 0.1, dev, generator=gen)
        row_idx = (
            torch.tensor([i if i < b else -1 for i in range(b_m)], dtype=torch.int32, device=dev)
            if use_idx
            else None
        )

        # Warmup on dedicated capture stream
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            tmp = logits.clone()
            apply_token_bitmask_inplace(tmp, bm, row_idx)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=s):
            apply_token_bitmask_inplace(logits, bm, row_idx)
        torch.cuda.synchronize()

        _assert_single_kernel_graph_node(g, tag)

        # Replay 4 times with freshly mutated logits, bitmask, and row_indices (flipping sentinels!)
        for step in range(4):
            new_logits = torch.randn(shape, dtype=dtype, device=dev, generator=gen) * (step + 1.5)
            dens = [0.0, 0.01, 0.5, 1.0][step]
            new_bm = _make_random_bitmask(b_m, m, dens, dev, generator=gen)
            logits.copy_(new_logits)
            bm.copy_(new_bm)
            if row_idx is not None:
                # Rotate active/sentinel slots each step
                vals = [((i + step) % (b + 3)) - 1 for i in range(b_m)]
                # Keep distinct valid target rows to avoid duplicate-row race
                seen: set[int] = set()
                clean_vals: list[int] = []
                for val in vals:
                    if 0 <= val < b and val in seen:
                        clean_vals.append(-1)
                    else:
                        if 0 <= val < b:
                            seen.add(val)
                        clean_vals.append(val)
                row_idx.copy_(torch.tensor(clean_vals, dtype=torch.int32, device=dev))

            g.replay()
            torch.cuda.synchronize()

            ref = _apply_token_bitmask_ref(new_logits, new_bm, row_idx)
            _assert_bit_exact(logits, ref, f"graph {tag} step={step}")

    assert "cutlass" not in sys.modules, "Runtime AOT execution must NOT import cutlass!"


def _pytorch_apply_bitmask_inplace(logits: torch.Tensor, bitmask: torch.Tensor, shifts: torch.Tensor) -> None:
    """Fast vectorized PyTorch reference for cold-L2 benchmark comparison."""
    b_m, v = logits.shape
    n_words = (v + 31) // 32
    allowed = ((bitmask[:, :n_words].unsqueeze(-1) >> shifts) & 1).ne(0).view(b_m, n_words * 32)
    if n_words * 32 != v:
        allowed = allowed[:, :v]
    logits.masked_fill_(~allowed, float("-inf"))


def run_benchmark() -> None:
    dev = torch.device("cuda")
    v = 163840
    m = (v + 31) // 32
    batches = [1, 8, 32, 128, 256, 384]
    densities = [(0.01, "1% (JSON)"), (0.50, "50% (rand)"), (1.00, "100% (all)")]
    shifts = torch.arange(32, dtype=torch.int32, device=dev)

    def bench_cold_l2_graph(
        fn,
        logits_pool: list[torch.Tensor],
        bm_pool: list[torch.Tensor],
        reps: int,
    ) -> float:
        k_l = len(logits_pool)
        k_b = len(bm_pool)
        # Run >= 40 back-to-back calls inside the graph to amortize Python g.replay() host gap
        # while rotating logits (>=384 MB) and bitmask (>=256 MB for large B_m) for true cold-L2.
        total_calls = max(40, k_l, k_b)
        # Warmup
        fn(logits_pool[0], bm_pool[0])
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for step in range(total_calls):
                fn(logits_pool[step % k_l], bm_pool[step % k_b])
        torch.cuda.synchronize()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000.0 / (reps * total_calls)

    for dtype, dtype_name in [(torch.bfloat16, "BF16"), (torch.float32, "FP32")]:
        elem_bytes = dtype.itemsize
        k_sec_elems = 32 // elem_bytes  # 16 for BF16, 8 for FP32 (32B L2 sector)
        print(f"\n=== B300 Cold-L2 CUDA Graph Benchmark: apply_token_bitmask_inplace ({dtype_name}, V={v}) ===")
        print(
            f"{'Density':>11s} | {'B_m':>4s} | {'PyTorch(us)':>11s} | {'laoyao(us)':>10s} | "
            f"{'Speedup':>8s} | {'ActBW(TB/s)':>11s} | {'EffBW(TB/s)':>11s}"
        )
        print("-" * 82)
        for dens, d_label in densities:
            for b_m in batches:
                logits_bytes = b_m * v * elem_bytes
                bm_bytes = b_m * m * 4
                # Rotate across >= 384 MB (> 3x B300 126 MB L2) so every call is 100% cold-L2!
                target_pool_bytes = 384 * 1024 * 1024
                k_l = max(4, min(512, (target_pool_bytes + logits_bytes - 1) // logits_bytes))
                k_b = max(k_l, min(256, (256 * 1024 * 1024 + bm_bytes - 1) // bm_bytes))
                reps = 6 if max(k_l, k_b) >= 256 else 12

                gen = torch.Generator(device=dev).manual_seed(1234)
                base_bm = _make_random_bitmask(b_m, m, dens, dev, generator=gen)
                logits_pool = [torch.randn((b_m, v), dtype=dtype, device=dev, generator=gen) for _ in range(k_l)]
                bm_pool = [base_bm.clone() for _ in range(k_b)]

                pt_us = bench_cold_l2_graph(
                    lambda l, bm: _pytorch_apply_bitmask_inplace(l, bm, shifts),
                    logits_pool,
                    bm_pool,
                    reps=max(4, reps // 2),
                )
                ly_us = bench_cold_l2_graph(
                    lambda l, bm: apply_token_bitmask_inplace(l, bm),
                    logits_pool,
                    bm_pool,
                    reps=reps,
                )

                # Logical R+W bytes (naive full read+write logits + read bitmask)
                logical_bytes = 2 * logits_bytes + bm_bytes
                # Exact algorithmic sector bytes (bitmask read + 1x all-0 write-only + 2x mixed R+W)
                if dens >= 1.0:
                    actual_bytes = bm_bytes
                elif dens <= 0.0:
                    actual_bytes = logits_bytes + bm_bytes
                else:
                    p_all0 = (1.0 - dens) ** k_sec_elems
                    p_all1 = dens ** k_sec_elems
                    p_mixed = 1.0 - p_all0 - p_all1
                    actual_bytes = logits_bytes * (1.0 * p_all0 + 2.0 * p_mixed) + bm_bytes

                act_bw = actual_bytes / (ly_us * 1e-6) / 1e12
                eff_bw = logical_bytes / (ly_us * 1e-6) / 1e12
                sp = pt_us / ly_us
                print(
                    f"{d_label:>11s} | {b_m:4d} | {pt_us:11.2f} | {ly_us:10.2f} | "
                    f"{sp:7.2f}x | {act_bw:11.2f} | {eff_bw:11.2f}"
                )
                del logits_pool, bm_pool
                torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run B300 cold-L2 CUDA Graph benchmark")
    args = parser.parse_args()
    if args.bench:
        run_benchmark()
    return 0


if __name__ == "__main__":
    sys.exit(main())
