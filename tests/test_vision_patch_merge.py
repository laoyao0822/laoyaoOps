"""GPU verification & B300 benchmark suite for `vision_patch_merge`.

Covers:
  - Zero-`cutlass` runtime loading and fail-fast contract validation.
  - Exact parity against MoonViT3d `tpool_patch_merger` (`sd2_tpool`) across single and
    multi-image/video mixed batches (`t in {1, 2, 3, 4, 5, 8}`, mixed `(h, w)`).
  - 2D `merge_idx [N_merged, S]` (bit-exact 0 ULP, including `-0.0`, subnormals, `inf`, `NaN`).
  - 3D `merge_idx [N_merged, S, max_t]` with `counts=None`, `counts=[N_merged]`, and
    `counts=[N_merged, S]` (including mixed `c == 0`, `c == 1` bit-exact, `c > 1` FP32 mean,
    and poisoned out-of-bounds indices in unused `ti >= c` slots).
  - Both `int32` and `int64` `merge_idx`, wide `D % 8 == 0` sweep (`8..4096` including
    `72, 1024, 1152, 1280, 1536`), `S in {1, 3, 4, 9}`, 16B-only-aligned `v4` path,
    `N_merged == 0`, `N_patches == 0` with `c == 0`, pre-allocated `out=`.
  - CUDA Graph capture + mutated replays and chained PDL dependency correctness.
  - Optional `--bench` / `--bench-only` B300 benchmark (Eager + CUDA Graph) vs PyTorch
    `tpool_patch_merger` loop and `x[merge_idx].reshape(...)` on K3.1-Pro MoonViT shapes.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

import torch

from laoyao_ops.api._vision_patch_merge import vision_patch_merge


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _tpool_patch_merger_ref(
    x: torch.Tensor,
    grid_thws: Sequence[tuple[int, int, int]],
    merge_kernel_size: tuple[int, int] = (2, 2),
) -> torch.Tensor:
    """Exact FP32-accum reference matching MoonViT3d `tpool_patch_merger` (`sd2_tpool`)."""
    kh, kw = merge_kernel_size
    d = x.shape[-1]
    if not grid_thws:
        return torch.empty((0, kh * kw * d), dtype=x.dtype, device=x.device)

    outputs: list[torch.Tensor] = []
    offset = 0
    for t, h, w in grid_thws:
        n = t * h * w
        seq = x[offset : offset + n]
        nh, nw = h // kh, w // kw
        v = seq.view(t, nh, kh, nw, kw, d)
        if t == 1:
            v = v.squeeze(0)
        else:
            # Explicit FP32 accumulation + multiply by 1.0f/t -> RN BF16
            v = (v.float().sum(dim=0) * (1.0 / float(t))).to(torch.bfloat16)
        outputs.append(v.permute(0, 2, 1, 3, 4).reshape(nh * nw, kh * kw * d))
        offset += n
    return torch.cat(outputs, dim=0)


def _tpool_patch_merger_pytorch_loop(
    x: torch.Tensor,
    grid_thws: Sequence[tuple[int, int, int]],
    merge_kernel_size: tuple[int, int] = (2, 2),
) -> torch.Tensor:
    """Baseline PyTorch `tpool_patch_merger` loop (as in MoonViT3d / vLLM / SGLang)."""
    kh, kw = merge_kernel_size
    d = x.shape[-1]
    lengths = [t * h * w for t, h, w in grid_thws]
    seqs = x.split(lengths, dim=0)
    outputs: list[torch.Tensor] = []
    for seq, (t, h, w) in zip(seqs, grid_thws):
        nh, nw = h // kh, w // kw
        v = seq.view(t, nh, kh, nw, kw, d)
        v = v.squeeze(0) if t == 1 else v.mean(dim=0)
        outputs.append(v.permute(0, 2, 1, 3, 4).reshape(nh * nw, kh * kw * d))
    return torch.cat(outputs, dim=0)


def _build_image_merge_idx(
    grid_thws: Sequence[tuple[int, int, int]],
    merge_kernel_size: tuple[int, int] = (2, 2),
    *,
    dtype: torch.dtype = torch.int32,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Build 2D `[N_merged, kh*kw]` gather indices matching vLLM `build_image_merge_gather_idx`."""
    kh, kw = merge_kernel_size
    parts: list[torch.Tensor] = []
    offset = 0
    for t, h, w in grid_thws:
        assert t == 1, f"2D image gather requires t == 1, got t={t}"
        idx = torch.arange(h * w, dtype=dtype).view(h // kh, kh, w // kw, kw)
        parts.append(idx.permute(0, 2, 1, 3).reshape(-1, kh * kw) + offset)
        offset += h * w
    if not parts:
        return torch.empty((0, kh * kw), dtype=dtype, device=device)
    return torch.cat(parts, dim=0).to(device=device).contiguous()


def _build_tpool_merge_idx(
    grid_thws: Sequence[tuple[int, int, int]],
    merge_kernel_size: tuple[int, int] = (2, 2),
    *,
    dtype: torch.dtype = torch.int32,
    device: torch.device | str = "cuda",
    max_t_override: Optional[int] = None,
    poison_unused: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 3D `[N_merged, kh*kw, max_t]` gather indices and `[N_merged]` int32 counts.

    Unused padding frame slots (`ti >= t`) are optionally filled with an out-of-bounds
    sentinel (`999_999_999`) to verify the kernel never reads beyond `counts[m]`.
    """
    kh, kw = merge_kernel_size
    s = kh * kw
    if not grid_thws:
        max_t = max_t_override or 1
        return (
            torch.empty((0, s, max_t), dtype=dtype, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )

    max_t = max(t for t, _, _ in grid_thws)
    if max_t_override is not None:
        assert max_t_override >= max_t
        max_t = max_t_override

    idx_parts: list[torch.Tensor] = []
    cnt_parts: list[torch.Tensor] = []
    offset = 0
    poison = 999_999_999 if poison_unused else 0
    for t, h, w in grid_thws:
        nh, nw = h // kh, w // kw
        n_tok = nh * nw
        base = torch.arange(t * h * w, dtype=dtype).view(t, nh, kh, nw, kw)
        # [nh, nw, kh, kw, t] -> [n_tok, s, t]
        valid = base.permute(1, 3, 2, 4, 0).reshape(n_tok, s, t) + offset
        full = torch.full((n_tok, s, max_t), poison, dtype=dtype)
        full[:, :, :t] = valid
        idx_parts.append(full)
        cnt_parts.append(torch.full((n_tok,), t, dtype=torch.int32))
        offset += t * h * w

    merge_idx = torch.cat(idx_parts, dim=0).to(device=device).contiguous()
    counts = torch.cat(cnt_parts, dim=0).to(device=device).contiguous()
    return merge_idx, counts


def _assert_bit_exact(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype, (
        f"{label}: shape/dtype mismatch {got.shape}/{got.dtype} vs {ref.shape}/{ref.dtype}"
    )
    assert got.is_contiguous(), f"{label}: output is not contiguous"
    if got.numel() == 0:
        return
    got_u16 = got.view(torch.uint16)
    ref_u16 = ref.view(torch.uint16)
    if not torch.equal(got_u16, ref_u16):
        mismatch = (got_u16 != ref_u16).nonzero(as_tuple=False)
        first = tuple(mismatch[0].tolist())
        raise AssertionError(
            f"{label}: not bit-exact ({mismatch.shape[0]} diffs); first at {first}: "
            f"got=0x{got_u16[first].item():04x} ref=0x{ref_u16[first].item():04x}"
        )


def _assert_bf16_ulp(got: torch.Tensor, ref: torch.Tensor, max_ulp: int, label: str) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype, (
        f"{label}: shape/dtype mismatch {got.shape}/{got.dtype} vs {ref.shape}/{ref.dtype}"
    )
    assert got.is_contiguous(), f"{label}: output is not contiguous"
    if got.numel() == 0:
        return
    if max_ulp == 0:
        _assert_bit_exact(got, ref, label)
        return
    got_u = got.view(torch.uint16).to(torch.int32)
    ref_u = ref.view(torch.uint16).to(torch.int32)
    # Ordered sign-magnitude conversion for signed ULP distance (finite values).
    got_ord = torch.where((got_u & 0x8000) != 0, 0x8000 - (got_u & 0x7FFF), got_u + 0x8000)
    ref_ord = torch.where((ref_u & 0x8000) != 0, 0x8000 - (ref_u & 0x7FFF), ref_u + 0x8000)
    ulp = (got_ord - ref_ord).abs()
    worst = int(ulp.max().item())
    assert worst <= max_ulp, f"{label}: max ULP {worst} > {max_ulp}"


def test_zero_cutlass_and_2d_bit_exact() -> None:
    dev = torch.device("cuda")
    had_cutlass = "cutlass" in sys.modules

    grid_thws = [(1, 16, 24), (1, 32, 32), (1, 12, 18)]
    total_patches = sum(t * h * w for t, h, w in grid_thws)
    d = 1024
    torch.manual_seed(42)
    x = torch.randn((total_patches, d), dtype=torch.bfloat16, device=dev)
    # Inject special BF16 bit patterns: -0.0, +0.0, subnormals, +/-inf, NaN payloads.
    raw = x.view(torch.uint16)
    raw[0, :8] = torch.tensor(
        [0x0000, 0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC1, 0x7FFF],
        dtype=torch.uint16,
        device=dev,
    )

    ref = _tpool_patch_merger_ref(x, grid_thws, (2, 2))
    for idx_dtype in (torch.int32, torch.int64):
        idx_2d = _build_image_merge_idx(grid_thws, (2, 2), dtype=idx_dtype, device=dev)
        got = vision_patch_merge(x, idx_2d)
        _assert_bit_exact(got, ref, f"2D bit-exact ({idx_dtype})")

        # Pre-allocated out=
        out = torch.empty_like(ref)
        ret = vision_patch_merge(x, idx_2d, out=out)
        assert ret is out
        _assert_bit_exact(ret, ref, f"2D pre-alloc out ({idx_dtype})")

        # 3D with max_t=1 and counts=None must also be bit-exact
        idx_3d_t1 = idx_2d.unsqueeze(-1).contiguous()
        got_t1 = vision_patch_merge(x, idx_3d_t1)
        _assert_bit_exact(got_t1, ref, f"3D max_t=1 counts=None ({idx_dtype})")

    if not had_cutlass:
        assert "cutlass" not in sys.modules, "vision_patch_merge must not import cutlass at runtime"
    print("[PASS] test_zero_cutlass_and_2d_bit_exact")


def test_3d_tpool_mixed_batches_and_counts_modes() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(123)

    # 1. Mixed image (t=1) & video (t=2, 3, 4, 5, 8) with mixed resolutions in ONE batch
    mixed_grids = [
        (1, 16, 16),   # image (t=1 -> bit-exact fast path)
        (4, 24, 32),   # 4-frame video
        (1, 14, 18),   # image (t=1)
        (2, 20, 20),   # 2-frame video
        (8, 12, 16),   # 8-frame video
        (3, 10, 14),   # odd-frame video (tests odd tail in 2x unrolled loop)
        (5, 8, 12),    # odd-frame video (5 frames)
    ]
    total_patches = sum(t * h * w for t, h, w in mixed_grids)
    d = 1024
    x = torch.randn((total_patches, d), dtype=torch.bfloat16, device=dev)
    # Put special BF16 bit patterns in the first t=1 image to prove bit-exact c==1 inside 3D batch
    raw = x.view(torch.uint16)
    raw[0, :8] = torch.tensor(
        [0x0000, 0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC3, 0x7FDE],
        dtype=torch.uint16,
        device=dev,
    )

    ref = _tpool_patch_merger_ref(x, mixed_grids, (2, 2))
    ref_pt = _tpool_patch_merger_pytorch_loop(x, mixed_grids, (2, 2))

    for idx_dtype in (torch.int32, torch.int64):
        idx_3d, counts_1d = _build_tpool_merge_idx(
            mixed_grids, (2, 2), dtype=idx_dtype, device=dev, poison_unused=True
        )
        got_1d = vision_patch_merge(x, idx_3d, counts_1d)
        # First image has 8*8 = 64 merged tokens with t=1 -> must be strictly bit-exact!
        _assert_bit_exact(got_1d[:64], ref[:64], f"3D mixed c==1 slice ({idx_dtype})")
        # Entire batch matches FP32 accum * (1/c) reference within 0 ULP!
        _assert_bit_exact(got_1d, ref, f"3D mixed counts[N_merged] ({idx_dtype})")
        # Also verify parity against PyTorch `v.mean(dim=0)` (ignoring NaN slot at [0, :8])
        _assert_bf16_ulp(got_1d[1:], ref_pt[1:], max_ulp=1, label=f"3D vs PyTorch mean ({idx_dtype})")

        # counts=[N_merged, S] replicated from counts_1d
        counts_2d = counts_1d.unsqueeze(1).expand(-1, 4).contiguous()
        got_2d = vision_patch_merge(x, idx_3d, counts_2d)
        _assert_bit_exact(got_2d, ref, f"3D mixed counts[N_merged, S] ({idx_dtype})")

    # 2. Uniform 3D with counts=None across max_t in {1, 2, 3, 4, 5, 7, 8}
    for max_t in (1, 2, 3, 4, 5, 7, 8):
        grids = [(max_t, 12, 16), (max_t, 8, 10)]
        n_p = sum(t * h * w for t, h, w in grids)
        xu = torch.randn((n_p, d), dtype=torch.bfloat16, device=dev)
        ref_u = _tpool_patch_merger_ref(xu, grids, (2, 2))
        for idx_dtype in (torch.int32, torch.int64):
            idx_u, _ = _build_tpool_merge_idx(grids, (2, 2), dtype=idx_dtype, device=dev)
            got_u = vision_patch_merge(xu, idx_u, counts=None)
            _assert_bit_exact(got_u, ref_u, f"3D uniform counts=None max_t={max_t} ({idx_dtype})")

    # 3. Per-slot heterogeneous counts=[N_merged, S] including c==0, c==1, c==2, c==3, c==6
    n_patches = 256
    n_merged, s, max_t = 37, 4, 6
    xh = torch.randn((n_patches, d), dtype=torch.bfloat16, device=dev)
    xh.view(torch.uint16)[7, :4] = torch.tensor([0x8000, 0x0001, 0x7F80, 0x7FC5], dtype=torch.uint16, device=dev)
    idx_h = torch.randint(0, n_patches, (n_merged, s, max_t), dtype=torch.int32, device=dev)
    counts_h = torch.tensor(
        [[(m * s + j) % (max_t + 1) for j in range(s)] for m in range(n_merged)],
        dtype=torch.int32,
        device=dev,
    )
    # Poison unused frame indices (including ALL frames of c==0 slots)
    for m in range(n_merged):
        for j in range(s):
            c = int(counts_h[m, j].item())
            if c < max_t:
                idx_h[m, j, c:] = 999_999_999
            if c == 1:
                idx_h[m, j, 0] = 7

    # Reference
    ref_h = torch.zeros((n_merged, s, d), dtype=torch.bfloat16, device=dev)
    for m in range(n_merged):
        for j in range(s):
            c = int(counts_h[m, j].item())
            if c == 0:
                ref_h[m, j].zero_()
            elif c == 1:
                ref_h[m, j] = xh[idx_h[m, j, 0]]
            else:
                pts = xh[idx_h[m, j, :c]].float()
                ref_h[m, j] = (pts.sum(dim=0) * (1.0 / float(c))).to(torch.bfloat16)
    ref_h = ref_h.view(n_merged, s * d)

    # Pre-poison output buffer with non-zero NaN bits to verify c==0 zeroes every element
    out_h = torch.empty((n_merged, s * d), dtype=torch.bfloat16, device=dev)
    out_h.view(torch.uint16).fill_(0xBEEF)
    got_h = vision_patch_merge(xh, idx_h, counts_h, out=out_h)
    assert got_h is out_h
    _assert_bit_exact(got_h, ref_h, "3D per-slot heterogeneous counts (c=0..6)")

    # 4. N_patches == 0 with counts all zero (must write 0.0 safely without reading x)
    x_empty = torch.empty((0, d), dtype=torch.bfloat16, device=dev)
    idx_zero = torch.full((8, 4, 3), 999_999_999, dtype=torch.int32, device=dev)
    cnt_zero = torch.zeros((8,), dtype=torch.int32, device=dev)
    out_zero = torch.empty((8, 4 * d), dtype=torch.bfloat16, device=dev)
    out_zero.view(torch.uint16).fill_(0xDEAD)
    got_zero = vision_patch_merge(x_empty, idx_zero, cnt_zero, out=out_zero)
    assert (got_zero.view(torch.uint16) == 0).all(), "c==0 with empty x must zero output"

    print("[PASS] test_3d_tpool_mixed_batches_and_counts_modes")


def test_dimension_s_alignment_and_empty_matrix() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(777)

    # Wide D sweep (v8 GroupShift=6, v8 GroupShift=5, v4 GroupShift=6, v4 GroupShift=5)
    d_values = [8, 16, 24, 72, 128, 512, 1024, 1152, 1280, 1536, 2048, 4096]
    s_kernels = [(1, 1), (1, 3), (2, 2), (3, 3)]  # S in {1, 3, 4, 9}

    for d in d_values:
        for kh, kw in s_kernels:
            if d > 1536 and (kh, kw) not in ((2, 2), (1, 1)):
                continue
            grids = [(1, kh * 3, kw * 4), (3, kh * 2, kw * 3), (4, kh * 2, kw * 2)]
            n_p = sum(t * h * w for t, h, w in grids)
            x = torch.randn((n_p, d), dtype=torch.bfloat16, device=dev)
            ref = _tpool_patch_merger_ref(x, grids, (kh, kw))

            idx_3d, cnt_1d = _build_tpool_merge_idx(
                grids, (kh, kw), dtype=torch.int32, device=dev, poison_unused=True
            )
            got = vision_patch_merge(x, idx_3d, cnt_1d)
            _assert_bit_exact(got, ref, f"matrix 3D D={d} S={kh * kw}")

            # 2D image-only
            img_grids = [(1, kh * 4, kw * 5)]
            x2 = torch.randn((kh * 4 * kw * 5, d), dtype=torch.bfloat16, device=dev)
            idx_2d = _build_image_merge_idx(img_grids, (kh, kw), dtype=torch.int64, device=dev)
            ref2 = _tpool_patch_merger_ref(x2, img_grids, (kh, kw))
            got2 = vision_patch_merge(x2, idx_2d)
            _assert_bit_exact(got2, ref2, f"matrix 2D D={d} S={kh * kw}")

    # Test all 3 CTA scaling tiers (small <= 4*SM, mid <= 16*SM, large > 16*SM) for D=1024 and D=1152
    for d in (1024, 1152):
        for n_img_h, n_img_w in ((8, 8), (32, 32), (128, 128)):
            grids = [(1, n_img_h, n_img_w)]
            x = torch.randn((n_img_h * n_img_w, d), dtype=torch.bfloat16, device=dev)
            idx_2d = _build_image_merge_idx(grids, (2, 2), dtype=torch.int32, device=dev)
            ref = _tpool_patch_merger_ref(x, grids, (2, 2))
            got = vision_patch_merge(x, idx_2d)
            _assert_bit_exact(got, ref, f"tier 2D D={d} {n_img_h}x{n_img_w}")

            grids_t = [(2, n_img_h, n_img_w)]
            xt = torch.randn((2 * n_img_h * n_img_w, d), dtype=torch.bfloat16, device=dev)
            idx_t, cnt_t = _build_tpool_merge_idx(grids_t, (2, 2), dtype=torch.int32, device=dev)
            reft = _tpool_patch_merger_ref(xt, grids_t, (2, 2))
            gott = vision_patch_merge(xt, idx_t, cnt_t)
            _assert_bit_exact(gott, reft, f"tier 3D D={d} {n_img_h}x{n_img_w}")

    # Force 16B-only alignment (not 32B-aligned) with D=1024 (D % 16 == 0) to exercise v4 path
    d = 1024
    grids = [(1, 16, 16), (3, 12, 16)]
    n_p = sum(t * h * w for t, h, w in grids)
    n_m = sum((h // 2) * (w // 2) for _, h, w in grids)
    x_backing = torch.randn((n_p * d + 8,), dtype=torch.bfloat16, device=dev)
    x_16b = x_backing[8 : 8 + n_p * d].view(n_p, d)
    assert (x_16b.data_ptr() & 15) == 0 and (x_16b.data_ptr() & 31) == 16

    out_backing = torch.empty((n_m * 4 * d + 8,), dtype=torch.bfloat16, device=dev)
    out_16b = out_backing[8 : 8 + n_m * 4 * d].view(n_m, 4 * d)
    assert (out_16b.data_ptr() & 15) == 0 and (out_16b.data_ptr() & 31) == 16

    idx_3d, cnt_1d = _build_tpool_merge_idx(grids, (2, 2), dtype=torch.int32, device=dev)
    ref_16b = _tpool_patch_merger_ref(x_16b, grids, (2, 2))
    got_16b = vision_patch_merge(x_16b, idx_3d, cnt_1d, out=out_16b)
    assert got_16b is out_16b
    _assert_bit_exact(got_16b, ref_16b, "16B-only aligned 3D D=1024")

    # 2D 16B-only aligned
    x2_16b = x_backing[8 : 8 + 256 * d].view(256, d)
    out2_16b = out_backing[8 : 8 + 64 * 4 * d].view(64, 4 * d)
    idx_2d = _build_image_merge_idx([(1, 16, 16)], (2, 2), dtype=torch.int32, device=dev)
    ref2_16b = _tpool_patch_merger_ref(x2_16b, [(1, 16, 16)], (2, 2))
    got2_16b = vision_patch_merge(x2_16b, idx_2d, out=out2_16b)
    _assert_bit_exact(got2_16b, ref2_16b, "16B-only aligned 2D D=1024")

    # Empty N_merged == 0 cases
    for n_p_e in (0, 16):
        xe = torch.empty((n_p_e, 1024), dtype=torch.bfloat16, device=dev)
        o2 = vision_patch_merge(xe, torch.empty((0, 4), dtype=torch.int32, device=dev))
        assert o2.shape == (0, 4096) and o2.dtype == torch.bfloat16

        idx3e = torch.empty((0, 4, 4), dtype=torch.int64, device=dev)
        o3_none = vision_patch_merge(xe, idx3e)
        assert o3_none.shape == (0, 4096)

        o3_c1 = vision_patch_merge(xe, idx3e, torch.empty((0,), dtype=torch.int32, device=dev))
        assert o3_c1.shape == (0, 4096)

        out_pre = torch.empty((0, 4096), dtype=torch.bfloat16, device=dev)
        o3_c2 = vision_patch_merge(
            xe, idx3e, torch.empty((0, 4), dtype=torch.int32, device=dev), out=out_pre
        )
        assert o3_c2 is out_pre and o3_c2.shape == (0, 4096)

    print("[PASS] test_dimension_s_alignment_and_empty_matrix")


def test_cuda_graph_and_pdl_chain() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(999)
    d = 1024

    # 1. Capture 2D image gather-concat in CUDA Graph with upstream & downstream ops (PDL test)
    grids_2d = [(1, 32, 32), (1, 16, 24)]
    n_p2 = sum(t * h * w for t, h, w in grids_2d)
    n_m2 = sum((h // 2) * (w // 2) for _, h, w in grids_2d)

    x_src = torch.randn((n_p2, d), dtype=torch.bfloat16, device=dev)
    x_buf = torch.empty_like(x_src)
    idx_buf = _build_image_merge_idx(grids_2d, (2, 2), dtype=torch.int32, device=dev)
    out_buf = torch.empty((n_m2, 4 * d), dtype=torch.bfloat16, device=dev)
    post_buf = torch.empty_like(out_buf)

    # Warmup on capture stream
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        torch.mul(x_src, 1.5, out=x_buf)
        vision_patch_merge(x_buf, idx_buf, out=out_buf)
        torch.add(out_buf, 0.25, out=post_buf)
    torch.cuda.synchronize()

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=s):
        torch.mul(x_src, 1.5, out=x_buf)
        vision_patch_merge(x_buf, idx_buf, out=out_buf)
        torch.add(out_buf, 0.25, out=post_buf)

    for step in range(4):
        x_src.normal_(mean=float(step), std=0.5)
        if step % 2 == 1:
            # Mutate gather indices between replays!
            idx_buf.copy_(torch.randint(0, n_p2, idx_buf.shape, dtype=torch.int32, device=dev))
        g2.replay()
        torch.cuda.synchronize()
        exp_x = (x_src * 1.5).to(torch.bfloat16)
        exp_out = exp_x[idx_buf.long()].reshape(n_m2, 4 * d)
        exp_post = (exp_out + 0.25).to(torch.bfloat16)
        _assert_bit_exact(out_buf, exp_out, f"CUDA Graph 2D replay step={step}")
        _assert_bit_exact(post_buf, exp_post, f"CUDA Graph 2D PDL downstream step={step}")

    # 2. Capture 3D tpool with dynamic counts mutated across replays (c=1 -> c=4 -> c=0!)
    n_p3, n_m3, max_t = 2048, 128, 4
    x3_src = torch.randn((n_p3, d), dtype=torch.bfloat16, device=dev)
    x3_buf = torch.empty_like(x3_src)
    idx3_buf = torch.randint(0, n_p3, (n_m3, 4, max_t), dtype=torch.int32, device=dev)
    cnt3_buf = torch.full((n_m3,), 2, dtype=torch.int32, device=dev)
    out3_buf = torch.empty((n_m3, 4 * d), dtype=torch.bfloat16, device=dev)

    with torch.cuda.stream(s):
        torch.add(x3_src, 0.5, out=x3_buf)
        vision_patch_merge(x3_buf, idx3_buf, cnt3_buf, out=out3_buf)
    torch.cuda.synchronize()

    g3 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g3, stream=s):
        torch.add(x3_src, 0.5, out=x3_buf)
        vision_patch_merge(x3_buf, idx3_buf, cnt3_buf, out=out3_buf)

    for step, pattern in enumerate(([1, 4, 0, 3], [0, 0, 1, 2], [4, 3, 2, 1])):
        x3_src.normal_(mean=float(step) * 0.25, std=1.0)
        idx3_buf.copy_(torch.randint(0, n_p3, idx3_buf.shape, dtype=torch.int32, device=dev))
        new_cnt = torch.tensor(
            [pattern[m % len(pattern)] for m in range(n_m3)], dtype=torch.int32, device=dev
        )
        cnt3_buf.copy_(new_cnt)
        out3_buf.view(torch.uint16).fill_(0xCAFE)
        g3.replay()
        torch.cuda.synchronize()

        exp_x3 = (x3_src + 0.5).to(torch.bfloat16)
        exp_out3 = torch.zeros((n_m3, 4, d), dtype=torch.bfloat16, device=dev)
        for m in range(n_m3):
            c = int(cnt3_buf[m].item())
            if c == 1:
                exp_out3[m] = exp_x3[idx3_buf[m, :, 0].long()]
            elif c > 1:
                pts = exp_x3[idx3_buf[m, :, :c].long()].float()  # [4, c, d]
                exp_out3[m] = (pts.sum(dim=1) * (1.0 / float(c))).to(torch.bfloat16)
        _assert_bit_exact(out3_buf, exp_out3.view(n_m3, 4 * d), f"CUDA Graph 3D replay step={step}")

    print("[PASS] test_cuda_graph_and_pdl_chain")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    x = torch.randn((32, 1024), dtype=torch.bfloat16, device=dev)
    idx2 = torch.zeros((8, 4), dtype=torch.int32, device=dev)
    idx3 = torch.zeros((8, 4, 2), dtype=torch.int32, device=dev)
    cnt1 = torch.ones((8,), dtype=torch.int32, device=dev)
    out = torch.empty((8, 4096), dtype=torch.bfloat16, device=dev)

    # Non-CUDA / CPU
    _assert_raises(ValueError, lambda: vision_patch_merge(x.cpu(), idx2), "x on CPU")
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx2.cpu()), "merge_idx on CPU")
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx3, cnt1.cpu()), "counts on CPU")
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx2, out=out.cpu()), "out on CPU")

    # Wrong dtypes
    _assert_raises(ValueError, lambda: vision_patch_merge(x.float(), idx2), "x fp32")
    _assert_raises(ValueError, lambda: vision_patch_merge(x.half(), idx2), "x fp16")
    _assert_raises(
        ValueError, lambda: vision_patch_merge(x, idx2.to(torch.int16)), "merge_idx int16"
    )
    _assert_raises(
        ValueError, lambda: vision_patch_merge(x, idx3, cnt1.to(torch.int64)), "counts int64"
    )
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx2, out=out.float()), "out fp32")

    # Wrong ndims & contiguity
    _assert_raises(ValueError, lambda: vision_patch_merge(x.view(-1), idx2), "x 1D")
    _assert_raises(ValueError, lambda: vision_patch_merge(x.unsqueeze(0), idx2), "x 3D")
    _assert_raises(ValueError, lambda: vision_patch_merge(x.t(), idx2), "x non-contiguous")
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx2.view(-1)), "merge_idx 1D")
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx3.unsqueeze(-1)), "merge_idx 4D")
    _assert_raises(
        ValueError, lambda: vision_patch_merge(x, idx2.t()), "merge_idx non-contiguous"
    )
    _assert_raises(
        ValueError, lambda: vision_patch_merge(x, idx3, cnt1[::2]), "counts non-contiguous"
    )
    _assert_raises(
        ValueError, lambda: vision_patch_merge(x, idx2, out=out.t()), "out non-contiguous"
    )

    # 2D merge_idx with non-None counts
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx2, cnt1), "2D with counts")

    # Invalid dimensions
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(torch.empty((8, 0), dtype=torch.bfloat16, device=dev), idx2),
        "D == 0",
    )
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(torch.empty((8, 12), dtype=torch.bfloat16, device=dev), idx2),
        "D % 8 != 0",
    )
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(x, torch.empty((8, 0), dtype=torch.int32, device=dev)),
        "S == 0",
    )
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(x, torch.empty((8, 4, 0), dtype=torch.int32, device=dev)),
        "max_t == 0",
    )
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(
            x, idx3, torch.ones((7,), dtype=torch.int32, device=dev)
        ),
        "counts bad shape 1D",
    )
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(
            x, idx3, torch.ones((8, 3), dtype=torch.int32, device=dev)
        ),
        "counts bad shape 2D",
    )
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(
            x, idx2, out=torch.empty((8, 2048), dtype=torch.bfloat16, device=dev)
        ),
        "out bad shape",
    )
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(
            torch.empty((0, 1024), dtype=torch.bfloat16, device=dev), idx2
        ),
        "N_patches==0 with N_merged>0 and counts=None",
    )

    # Misaligned x / out (not 16B aligned)
    raw_buf = torch.empty((32 * 1024 + 4,), dtype=torch.bfloat16, device=dev)
    x_mis = raw_buf[1 : 1 + 32 * 1024].view(32, 1024)
    assert (x_mis.data_ptr() & 15) != 0
    _assert_raises(ValueError, lambda: vision_patch_merge(x_mis, idx2), "x misaligned")

    out_mis = raw_buf[1 : 1 + 8 * 4096].view(8, 4096)
    assert (out_mis.data_ptr() & 15) != 0
    _assert_raises(ValueError, lambda: vision_patch_merge(x, idx2, out=out_mis), "out misaligned")

    # Overlapping out with x / merge_idx / counts
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(x, idx2, out=x.view(8, 4096)),
        "out aliases x",
    )
    shared_u8 = torch.empty((8 * 4096 * 2 + 4096,), dtype=torch.uint8, device=dev)
    idx_alias = shared_u8[: 8 * 4 * 4].view(torch.int32).view(8, 4)
    out_alias = shared_u8[: 8 * 4096 * 2].view(torch.bfloat16).view(8, 4096)
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(x, idx_alias, out=out_alias),
        "out overlaps merge_idx",
    )
    cnt_alias = shared_u8[: 8 * 4].view(torch.int32).view(8)
    _assert_raises(
        ValueError,
        lambda: vision_patch_merge(x, idx3, cnt_alias, out=out_alias),
        "out overlaps counts",
    )

    print("[PASS] test_fail_fast_contracts")


def _bench_eager_us(fn, *, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / iters


def _bench_graph_us(fn, *, warmup: int = 10, iters: int = 100, unroll: int = 10) -> float:
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(unroll):
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / (iters * unroll)


def run_benchmark() -> None:
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(
        f"\n=== B300 Benchmark: {props.name} (SM{props.major}{props.minor}, "
        f"{props.multi_processor_count} SMs) ==="
    )

    d = 1024
    s = 4

    # 1. Image-only (2D merge_idx, K3.1-Pro MoonViT 48x48 patches/img -> 576 merged tokens/img)
    print("\n--- Image-Only 2D Spatial Merge [N_patches, 1024] -> [N_merged, 4096] ---")
    print(
        f"{'Case':>20} | {'N_p -> N_m':>15} | {'PT Loop Eag':>11} | {'PT Idx Eag':>10} | "
        f"{'VPM Eag':>8} | {'PT Idx Grp':>10} | {'VPM Grp':>8} | {'Spd Loop':>8} | "
        f"{'Spd Idx(G)':>10} | {'EffBW(TB/s)':>11}"
    )
    for n_imgs in (1, 4, 8, 16):
        grids = [(1, 48, 48) for _ in range(n_imgs)]
        n_p = n_imgs * 48 * 48
        n_m = n_imgs * 24 * 24
        x = torch.randn((n_p, d), dtype=torch.bfloat16, device=dev)
        idx_i32 = _build_image_merge_idx(grids, (2, 2), dtype=torch.int32, device=dev)
        idx_i64 = idx_i32.to(torch.int64)
        out_buf = torch.empty((n_m, s * d), dtype=torch.bfloat16, device=dev)

        iters = 100 if n_imgs <= 8 else 60
        unroll = 10 if n_imgs <= 8 else 6

        t_loop_e = _bench_eager_us(lambda: _tpool_patch_merger_pytorch_loop(x, grids), iters=iters)
        t_idx_e = _bench_eager_us(lambda: x[idx_i64].reshape(n_m, s * d), iters=iters)
        t_vpm_e = _bench_eager_us(lambda: vision_patch_merge(x, idx_i32, out=out_buf), iters=iters)
        t_idx_g = _bench_graph_us(
            lambda: x[idx_i64].reshape(n_m, s * d), iters=iters, unroll=unroll
        )
        t_vpm_g = _bench_graph_us(
            lambda: vision_patch_merge(x, idx_i32, out=out_buf), iters=iters, unroll=unroll
        )

        # Read x (n_p * D * 2) + read idx (n_m * 4 * 4) + write out (n_m * 4 * D * 2)
        total_bytes = n_p * d * 2 + n_m * s * 4 + n_m * s * d * 2
        eff_bw = (total_bytes / (t_vpm_g * 1e-6)) / 1e12
        print(
            f"{f'{n_imgs}x img (48x48)':>20} | {f'{n_p}->{n_m}':>15} | {t_loop_e:9.2f}us | "
            f"{t_idx_e:8.2f}us | {t_vpm_e:6.2f}us | {t_idx_g:8.2f}us | {t_vpm_g:6.2f}us | "
            f"{t_loop_e / t_vpm_e:7.2f}x | {t_idx_g / t_vpm_g:9.2f}x | {eff_bw:11.2f}"
        )

    # 2. Mixed Image + Video 3D Temporal Pool + Spatial Merge
    print("\n--- Mixed Image & Video 3D sd2_tpool [N_patches, 1024] -> [N_merged, 4096] ---")
    print(
        f"{'Case':>24} | {'N_p -> N_m':>15} | {'PT Loop Eag':>11} | {'VPM Eag':>8} | "
        f"{'VPM Grp':>8} | {'Spd(Eag)':>8} | {'Spd(Grp)':>8} | {'EffBW(TB/s)':>11}"
    )
    mixed_cases = [
        ("1x vid (t=4, 32x32)", [(4, 32, 32)]),
        ("4x mix (1,2,4,8)", [(1, 48, 48), (2, 32, 32), (4, 32, 32), (8, 24, 24)]),
        (
            "8x mix (img+vid)",
            [(1, 48, 48), (4, 32, 32), (1, 48, 48), (8, 24, 24)] * 2,
        ),
        (
            "16x mix (img+vid)",
            [(1, 48, 48), (2, 32, 32), (4, 32, 32), (8, 24, 24)] * 4,
        ),
    ]
    for name, grids in mixed_cases:
        n_p = sum(t * h * w for t, h, w in grids)
        n_m = sum((h // 2) * (w // 2) for _, h, w in grids)
        x = torch.randn((n_p, d), dtype=torch.bfloat16, device=dev)
        idx_3d, cnt_1d = _build_tpool_merge_idx(grids, (2, 2), dtype=torch.int32, device=dev)
        out_buf = torch.empty((n_m, s * d), dtype=torch.bfloat16, device=dev)

        iters = 100 if len(grids) <= 8 else 60
        unroll = 10 if len(grids) <= 8 else 6

        t_loop_e = _bench_eager_us(lambda: _tpool_patch_merger_pytorch_loop(x, grids), iters=iters)
        t_vpm_e = _bench_eager_us(
            lambda: vision_patch_merge(x, idx_3d, cnt_1d, out=out_buf), iters=iters
        )
        t_vpm_g = _bench_graph_us(
            lambda: vision_patch_merge(x, idx_3d, cnt_1d, out=out_buf),
            iters=iters,
            unroll=unroll,
        )

        # Read actual active patches (n_p * D * 2) + active idx (n_p * 4) + counts (n_m * 4) + write out
        total_bytes = n_p * d * 2 + n_p * 4 + n_m * 4 + n_m * s * d * 2
        eff_bw = (total_bytes / (t_vpm_g * 1e-6)) / 1e12
        print(
            f"{name:>24} | {f'{n_p}->{n_m}':>15} | {t_loop_e:9.2f}us | {t_vpm_e:6.2f}us | "
            f"{t_vpm_g:6.2f}us | {t_loop_e / t_vpm_e:7.2f}x | {t_loop_e / t_vpm_g:7.2f}x | "
            f"{eff_bw:11.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Test & benchmark vision_patch_merge")
    parser.add_argument("--bench", action="store_true", help="Run B300 benchmark suite")
    parser.add_argument("--bench-only", action="store_true", help="Skip unit tests, run benchmark only")
    args = parser.parse_args()

    if not args.bench_only:
        test_zero_cutlass_and_2d_bit_exact()
        test_3d_tpool_mixed_batches_and_counts_modes()
        test_dimension_s_alignment_and_empty_matrix()
        test_cuda_graph_and_pdl_chain()
        test_fail_fast_contracts()
        print("ALL vision_patch_merge TESTS PASSED!")

    if args.bench or args.bench_only:
        run_benchmark()


if __name__ == "__main__":
    main()
