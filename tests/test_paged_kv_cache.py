"""GPU verification suite for `paged_kv_cache_insert` (copy & fused K-RMSNorm+RoPE+v_scale).

Covers:
1. Single-layer separated `k, v` (contiguous, strided `qkv.split(...)`, 2B-odd-offset strided slice)
2. Single-layer merged `kv [T, 2, H_kv, D]` (unified `kv_cache`, separated `k_cache, v_cache`,
   vLLM `[2, B, P, H, D].transpose(0, 1)`, HND `[B, H, P, D].transpose(1, 2)`)
3. Multi-layer grouped separated `k [L, T, H_kv, D], v [L, T, H_kv, D]` (1D, 2D, broadcast slots)
4. Multi-layer grouped token-major merged `kv [T, L, 2, H_kv, D]` (zero-copy DFlash Context KV)
5. Hot `D in {64, 128}` + generic `D % 8 == 0` (`8, 24, 48, 72, 96, 192, 256`),
   `page_size in {1, 12, 16, 64}`, explicit `block_stride` (packed pools & override)
6. `slot_mapping` int32 & int64, strided 1D, `<0` skip (incl. all `-1`), `slot == 0` padding sink
7. Fused mode (`k_norm_weight`, `positions`+`cos_sin_cache`, `v_scale`, and all combinations):
   - NeoX (`is_neox=True`) & GPT-J (`is_neox=False`), full & partial RoPE (incl. odd half)
   - BF16 & FP32 `cos_sin_cache`, int32 & int64 strided `positions`, `pos < 0` skip
   - Parity vs `paged_kv_cache_insert_ref` and vs unfused `rmsnorm_ref` + `rotary_embedding_ref`
8. T=0 / L=0 empty batches, strict Fail-Fast contract checks
9. Full CUDA Graph capture & mutated-input replay for both `mode=copy` and `mode=fused`
10. Strict zero-`cutlass` runtime import check.
"""

from __future__ import annotations

import sys

import pytest
import torch

from laoyao_ops.api._paged_kv_cache import paged_kv_cache_insert
from laoyao_ops.kernels.ref.paged_kv_cache import paged_kv_cache_insert_ref


def _make_unique_slots(
    t: int,
    total_slots: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    seed_offset: int = 0,
    include_zero: bool = True,
    include_neg: bool = True,
) -> torch.Tensor:
    slots: list[int] = []
    used: set[int] = set()
    for i in range(t):
        if include_zero and i == 0:
            s = 0
        elif include_neg and (i % 5 == 2 or i == t - 1 and t > 2):
            s = -(i + 1)
        else:
            s = ((i * 17 + 3 + seed_offset * 11) % max(total_slots - 1, 1)) + (
                1 if total_slots > 1 else 0
            )
            while s in used:
                s = (s + 1) % total_slots
        if s >= 0:
            used.add(s)
        slots.append(s)
    return torch.tensor(slots, dtype=dtype, device=device)


def _make_cos_sin_cache(
    max_pos: int, rotary_dim: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    half = rotary_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).contiguous()


def _assert_close(got: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float, label: str) -> None:
    if got.numel() == 0:
        assert ref.numel() == 0 and got.shape == ref.shape
        return
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        diff = (got.float() - ref.float()).abs()
        raise AssertionError(
            f"{label}: max_abs={diff.max().item():.6g}, mean_abs={diff.mean().item():.6g} "
            f"(atol={atol}, rtol={rtol})"
        )


# ---------------------------------------------------------------------------
# 1. Pure Copy: Single-Layer (Separated, Strided qkv.split, Merged, Layouts)
# ---------------------------------------------------------------------------


def test_single_layer_copy_modes_and_layouts() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")

    cases = [
        # (T, H_q, H_kv, D, page_size, slot_dtype, mode)
        (7, 16, 2, 64, 16, torch.int32, "qkv_split_unified"),
        (56, 32, 8, 128, 64, torch.int64, "qkv_split_unified"),
        (29, 8, 2, 64, 16, torch.int32, "merged_kv_unified"),
        (37, 16, 4, 128, 16, torch.int64, "sep_kv_sep_cache"),
        (19, 8, 3, 64, 12, torch.int32, "vllm_2bphd_cache"),
        (17, 4, 2, 128, 16, torch.int64, "hnd_transposed_cache"),
        (13, 4, 1, 64, 1, torch.int32, "qkv_split_unified"),
        # Generic D % 8 == 0 & 16B-only / 2B-only alignments
        (15, 4, 2, 8, 16, torch.int32, "sep_kv_sep_cache"),
        (11, 4, 3, 24, 16, torch.int64, "qkv_split_unified"),
        (13, 4, 2, 48, 16, torch.int32, "merged_kv_unified"),
        (17, 4, 2, 72, 16, torch.int32, "qkv_split_unified"),
        (19, 4, 2, 96, 16, torch.int64, "sep_kv_sep_cache"),
        (9, 4, 2, 192, 16, torch.int32, "qkv_split_unified"),
        (11, 4, 2, 256, 64, torch.int64, "merged_kv_unified"),
        (15, 4, 2, 64, 16, torch.int32, "odd_2b_offset_slice"),
    ]

    for t, h_q, h_kv, d, ps, slot_dtype, mode in cases:
        num_blocks = max(6, (t + ps - 1) // ps + 3)
        slots = _make_unique_slots(t, num_blocks * ps, slot_dtype, dev)
        # Also test strided 1D slot_mapping on half of cases
        if t % 2 == 1:
            slots_buf = torch.full((t * 2 + 1,), -99, dtype=slot_dtype, device=dev)
            slots_buf[1::2] = slots
            slot_arg = slots_buf[1::2]
        else:
            slot_arg = slots

        if mode == "qkv_split_unified":
            qkv = torch.randn((t, (h_q + 2 * h_kv) * d), dtype=torch.bfloat16, device=dev)
            q_dim = h_q * d
            kv_dim = h_kv * d
            k = qkv[:, q_dim : q_dim + kv_dim].view(t, h_kv, d)
            v = qkv[:, q_dim + kv_dim :].view(t, h_kv, d)
            assert not k.is_contiguous()
            cache = torch.randn((num_blocks, 2, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
            cache_ref = cache.clone()
            paged_kv_cache_insert(k, v, cache, slot_arg, page_size=ps)
            paged_kv_cache_insert_ref(k, v, cache_ref, slot_arg, page_size=ps)
            assert torch.equal(cache, cache_ref), f"mismatch on {mode} D={d}"
        elif mode == "merged_kv_unified":
            kv = torch.randn((t, 2, h_kv, d), dtype=torch.bfloat16, device=dev)
            cache = torch.randn((num_blocks, 2, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
            cache_ref = cache.clone()
            paged_kv_cache_insert(kv=kv, kv_cache=cache, slot_mapping=slot_arg)
            paged_kv_cache_insert_ref(kv=kv, kv_cache=cache_ref, slot_mapping=slot_arg)
            assert torch.equal(cache, cache_ref), f"mismatch on {mode} D={d}"
        elif mode == "sep_kv_sep_cache":
            k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            kc = torch.randn((num_blocks, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
            vc = torch.randn((num_blocks, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
            kc_ref, vc_ref = kc.clone(), vc.clone()
            paged_kv_cache_insert(k, v, slot_mapping=slot_arg, k_cache=kc, v_cache=vc)
            paged_kv_cache_insert_ref(k, v, slot_mapping=slot_arg, k_cache=kc_ref, v_cache=vc_ref)
            assert torch.equal(kc, kc_ref) and torch.equal(vc, vc_ref), f"mismatch on {mode} D={d}"
        elif mode == "vllm_2bphd_cache":
            k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            raw = torch.randn((2, num_blocks, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
            raw_ref = raw.clone()
            paged_kv_cache_insert(k, v, raw.transpose(0, 1), slot_arg)
            paged_kv_cache_insert_ref(k, v, raw_ref.transpose(0, 1), slot_arg)
            assert torch.equal(raw, raw_ref), "vLLM [2, B, P, H, D].transpose(0,1) mismatch"
        elif mode == "hnd_transposed_cache":
            k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            kc_hnd = torch.randn((num_blocks, h_kv, ps, d), dtype=torch.bfloat16, device=dev)
            vc_hnd = torch.randn((num_blocks, h_kv, ps, d), dtype=torch.bfloat16, device=dev)
            kc_ref, vc_ref = kc_hnd.clone(), vc_hnd.clone()
            paged_kv_cache_insert(
                k, v, slot_mapping=slot_arg, k_cache=kc_hnd.transpose(1, 2), v_cache=vc_hnd.transpose(1, 2)
            )
            paged_kv_cache_insert_ref(
                k, v, slot_mapping=slot_arg, k_cache=kc_ref.transpose(1, 2), v_cache=vc_ref.transpose(1, 2)
            )
            assert torch.equal(kc_hnd, kc_ref) and torch.equal(vc_hnd, vc_ref)
        elif mode == "odd_2b_offset_slice":
            raw_k = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
            raw_v = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
            k = raw_k[:, :, 1 : 1 + d]  # 2B aligned only!
            v = raw_v[:, :, 1 : 1 + d]
            raw_c = torch.randn((num_blocks, 2, ps, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
            raw_c_ref = raw_c.clone()
            paged_kv_cache_insert(k, v, raw_c[..., 1 : 1 + d], slot_arg)
            paged_kv_cache_insert_ref(k, v, raw_c_ref[..., 1 : 1 + d], slot_arg)
            assert torch.equal(raw_c, raw_c_ref), "2B odd-offset slice mismatch"


def test_custom_block_stride_and_all_negative_slots() -> None:
    torch.manual_seed(2027)
    dev = torch.device("cuda")
    t, h_kv, d, ps, num_blocks = 23, 2, 64, 16, 6
    extra_elems = 136  # 272B extra (16B aligned, NOT 32B aligned!)
    base_blk_elems = 2 * ps * h_kv * d
    custom_blk_stride = base_blk_elems + extra_elems

    pool = torch.randn((num_blocks, custom_blk_stride), dtype=torch.bfloat16, device=dev)
    pool_ref = pool.clone()
    cache_view = pool.as_strided(
        (num_blocks, 2, ps, h_kv, d),
        (custom_blk_stride, ps * h_kv * d, h_kv * d, d, 1),
    )
    cache_ref_view = pool_ref.as_strided(cache_view.shape, cache_view.stride())

    k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
    v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)

    # 1. Explicit block_stride matching strided view (verifies trailing sentinel untouched)
    paged_kv_cache_insert(k, v, cache_view, slots, block_stride=custom_blk_stride)
    paged_kv_cache_insert_ref(k, v, cache_ref_view, slots, block_stride=custom_blk_stride)
    assert torch.equal(pool, pool_ref)

    # 2. Explicit block_stride override differing from tensor stride(0)
    pool2 = torch.randn((num_blocks, custom_blk_stride), dtype=torch.bfloat16, device=dev)
    pool2_ref = pool2.clone()
    # Flat contiguous prefix shape [num_blocks, 2, ps, h_kv, d] whose stride(0) != custom_blk_stride,
    # overridden by explicit block_stride=custom_blk_stride.
    base_view = pool2.view(-1)[: num_blocks * base_blk_elems].view(num_blocks, 2, ps, h_kv, d)
    base_ref_view = pool2_ref.view(-1)[: num_blocks * base_blk_elems].view(num_blocks, 2, ps, h_kv, d)
    paged_kv_cache_insert(k, v, base_view, slots, block_stride=custom_blk_stride)
    paged_kv_cache_insert_ref(k, v, base_ref_view, slots, block_stride=custom_blk_stride)
    assert torch.equal(pool2, pool2_ref)

    # 3. All negative slots -> cache 100% untouched
    neg_slots = torch.full((t,), -1, dtype=torch.int64, device=dev)
    snap = pool.clone()
    paged_kv_cache_insert(k, v, cache_view, neg_slots)
    assert torch.equal(pool, snap)


# ---------------------------------------------------------------------------
# 2. Pure Copy: Multi-Layer Grouped (Separated & Token-Major Merged)
# ---------------------------------------------------------------------------


def test_grouped_multilayer_copy() -> None:
    torch.manual_seed(2028)
    dev = torch.device("cuda")

    for l_cnt, t, h_kv, d, ps in [
        (5, 7, 2, 64, 16),
        (5, 56, 2, 64, 16),
        (5, 63, 8, 128, 64),
        (3, 19, 3, 96, 16),
    ]:
        num_blocks = max(6, (t + ps - 1) // ps + 2)
        slots_1d = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)

        # (a) Token-major merged [T, L, 2, H_kv, D] directly from flat GEMM -> unified [L, B, 2, P, H, D]
        all_kv_flat = torch.randn((t, l_cnt * 2 * h_kv * d), dtype=torch.bfloat16, device=dev)
        all_kv = all_kv_flat.view(t, l_cnt, 2, h_kv, d)
        cache = torch.randn((l_cnt, num_blocks, 2, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
        cache_ref = cache.clone()
        paged_kv_cache_insert(kv=all_kv, kv_cache=cache, slot_mapping=slots_1d)
        paged_kv_cache_insert_ref(kv=all_kv, kv_cache=cache_ref, slot_mapping=slots_1d)
        assert torch.equal(cache, cache_ref), f"grouped token-major mismatch L={l_cnt}, D={d}"

        # (b) Grouped separated [L, T, H_kv, D] -> separated [L, B, P, H, D] with 2D & broadcast slots
        k = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev)
        v = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev)
        kc = torch.randn((l_cnt, num_blocks, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
        vc = torch.randn((l_cnt, num_blocks, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
        kc_ref, vc_ref = kc.clone(), vc.clone()

        slots_2d = torch.stack(
            [
                _make_unique_slots(t, num_blocks * ps, torch.int64, dev, seed_offset=li)
                for li in range(l_cnt)
            ],
            dim=0,
        )
        paged_kv_cache_insert(k, v, slot_mapping=slots_2d, k_cache=kc, v_cache=vc)
        paged_kv_cache_insert_ref(k, v, slot_mapping=slots_2d, k_cache=kc_ref, v_cache=vc_ref)
        assert torch.equal(kc, kc_ref) and torch.equal(vc, vc_ref)

        slots_bcast = slots_1d.unsqueeze(0).expand(l_cnt, -1)
        paged_kv_cache_insert(k, v, slot_mapping=slots_bcast, k_cache=kc, v_cache=vc)
        paged_kv_cache_insert_ref(k, v, slot_mapping=slots_bcast, k_cache=kc_ref, v_cache=vc_ref)
        assert torch.equal(kc, kc_ref) and torch.equal(vc, vc_ref)


# ---------------------------------------------------------------------------
# 3. Fused Mode: K-RMSNorm + RoPE + v_scale + Insert
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_fused_single_and_grouped_matrix(
    is_neox: bool, cache_dtype: torch.dtype, pos_dtype: torch.dtype
) -> None:
    torch.manual_seed(3001 + int(is_neox) * 10)
    dev = torch.device("cuda")
    max_pos = 512

    # Cover D=64/128 fast path (full & partial RoPE), generic D, odd partial RoPE, and odd-offset alignment.
    configs = [
        # (grouped, L, T, H_kv, D, rotary_dim, ps, use_norm, use_rope, v_scale, input_kind)
        (False, 1, 23, 2, 64, 64, 16, True, True, None, "qkv_split"),
        (False, 1, 29, 8, 128, 128, 64, True, True, 0.75, "qkv_split"),
        (False, 1, 17, 4, 128, 64, 16, True, True, None, "sep"),
        (False, 1, 15, 2, 64, 32, 16, True, True, -0.5, "merged"),
        (False, 1, 13, 2, 128, 96, 16, True, True, None, "sep"),        # non-pow2 partial
        (False, 1, 11, 2, 128, 66, 16, True, True, None, "sep"),        # odd half (33)
        (False, 1, 13, 2, 96, 64, 16, True, True, 0.25, "sep"),         # generic D=96
        (False, 1, 11, 2, 256, 128, 16, True, True, None, "sep"),       # generic D=256
        (False, 1, 13, 2, 64, 64, 16, True, False, None, "sep"),        # k_norm only
        (False, 1, 13, 2, 128, 128, 16, False, True, None, "sep"),      # rope only
        (False, 1, 13, 2, 64, 64, 16, False, False, 0.37, "sep"),       # v_scale only
        (True, 5, 35, 2, 64, 64, 16, True, True, 0.5, "token_major"),   # DFlash Context KV D=64
        (True, 5, 42, 8, 128, 128, 64, True, True, None, "token_major"),  # DFlash Context KV D=128
        (True, 5, 19, 4, 128, 64, 16, True, True, 0.125, "grouped_sep"),
        (True, 3, 13, 2, 72, 48, 16, True, True, 0.5, "token_major"),   # generic grouped D=72
    ]

    for (
        grouped,
        l_cnt,
        t,
        h_kv,
        d,
        rot_dim,
        ps,
        use_norm,
        use_rope,
        v_scale,
        input_kind,
    ) in configs:
        num_blocks = max(6, (t + ps - 1) // ps + 2)
        slot_dtype = torch.int32 if (t % 2 == 1) else torch.int64
        slots = _make_unique_slots(t, num_blocks * ps, slot_dtype, dev)

        pos_full = torch.randint(0, max_pos, (t * 2,), dtype=pos_dtype, device=dev)
        pos = pos_full[::2]  # strided positions
        if t >= 4:
            pos[1] = -1      # pos < 0 while slot >= 0 -> skips RoPE, keeps k_norm!
            pos[t // 2] = -7
        cos_sin = _make_cos_sin_cache(max_pos, rot_dim, cache_dtype, dev) if use_rope else None
        pos_arg = pos if use_rope else None

        if use_norm:
            w_shape = (l_cnt, d) if grouped else (d,)
            k_norm_w = torch.randn(w_shape, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
        else:
            k_norm_w = None

        cache_shape = (l_cnt, num_blocks, 2, ps, h_kv, d) if grouped else (num_blocks, 2, ps, h_kv, d)
        cache = torch.randn(cache_shape, dtype=torch.bfloat16, device=dev)
        cache_ref = cache.clone()

        kwargs = dict(
            k_norm_weight=k_norm_w,
            rms_norm_eps=1e-6,
            positions=pos_arg,
            cos_sin_cache=cos_sin,
            is_neox=is_neox,
            v_scale=v_scale,
        )

        if input_kind == "qkv_split":
            qkv = torch.randn((t, (8 + 2 * h_kv) * d), dtype=torch.bfloat16, device=dev)
            k = qkv[:, 8 * d : (8 + h_kv) * d].view(t, h_kv, d)
            v = qkv[:, (8 + h_kv) * d :].view(t, h_kv, d)
            paged_kv_cache_insert(k, v, cache, slots, **kwargs)
            paged_kv_cache_insert_ref(k, v, cache_ref, slots, **kwargs)
        elif input_kind == "merged":
            kv = torch.randn((t, 2, h_kv, d), dtype=torch.bfloat16, device=dev)
            paged_kv_cache_insert(kv=kv, kv_cache=cache, slot_mapping=slots, **kwargs)
            paged_kv_cache_insert_ref(kv=kv, kv_cache=cache_ref, slot_mapping=slots, **kwargs)
        elif input_kind == "token_major":
            kv = torch.randn((t, l_cnt, 2, h_kv, d), dtype=torch.bfloat16, device=dev)
            paged_kv_cache_insert(kv=kv, kv_cache=cache, slot_mapping=slots, **kwargs)
            paged_kv_cache_insert_ref(kv=kv, kv_cache=cache_ref, slot_mapping=slots, **kwargs)
        elif input_kind == "grouped_sep":
            k = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev)
            v = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev)
            paged_kv_cache_insert(k, v, cache, slots, **kwargs)
            paged_kv_cache_insert_ref(k, v, cache_ref, slots, **kwargs)
        else:
            k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
            paged_kv_cache_insert(k, v, cache, slots, **kwargs)
            paged_kv_cache_insert_ref(k, v, cache_ref, slots, **kwargs)

        tag = f"fused({input_kind},L={l_cnt},D={d},rot={rot_dim},neox={is_neox},{cache_dtype},{pos_dtype})"
        # V plane must be bit-exact (even with v_scale!); K plane within <= 1 BF16 ULP of ref.
        v_got = cache[:, :, 1] if grouped else cache[:, 1]
        v_ref = cache_ref[:, :, 1] if grouped else cache_ref[:, 1]
        assert torch.equal(v_got, v_ref), f"{tag}: V plane not bit-exact"

        k_got = cache[:, :, 0] if grouped else cache[:, 0]
        k_ref = cache_ref[:, :, 0] if grouped else cache_ref[:, 0]
        if not use_rope:
            # Pure k_norm (no rope) matches rmsnorm_ref tightly (<= 1 BF16 ULP from rsqrt approx / sum order)
            _assert_close(k_got, k_ref, atol=1.6e-2, rtol=1.6e-2, label=tag + ".K_norm")
        else:
            _assert_close(k_got, k_ref, atol=2.5e-2, rtol=2.0e-2, label=tag + ".K_fused")


def test_fused_unaligned_2b_offset_and_partial_tail() -> None:
    torch.manual_seed(3099)
    dev = torch.device("cuda")
    t, h_kv, d, rot_dim, ps, num_blocks = 13, 2, 64, 32, 16, 4
    raw_k = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
    raw_v = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
    k = raw_k[:, :, 1 : 1 + d]
    v = raw_v[:, :, 1 : 1 + d]
    raw_c = torch.randn((num_blocks, 2, ps, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
    raw_c_ref = raw_c.clone()
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)
    pos = torch.arange(t, dtype=torch.int32, device=dev)
    w = torch.randn((d,), dtype=torch.bfloat16, device=dev)
    cos_sin = _make_cos_sin_cache(64, rot_dim, torch.float32, dev)

    paged_kv_cache_insert(
        k, v, raw_c[..., 1 : 1 + d], slots,
        k_norm_weight=w, rms_norm_eps=1e-6, positions=pos, cos_sin_cache=cos_sin, is_neox=True, v_scale=0.5
    )
    paged_kv_cache_insert_ref(
        k, v, raw_c_ref[..., 1 : 1 + d], slots,
        k_norm_weight=w, rms_norm_eps=1e-6, positions=pos, cos_sin_cache=cos_sin, is_neox=True, v_scale=0.5
    )
    # Guard elements outside [1 : 1+d] must remain bit-identical!
    assert torch.equal(raw_c[..., :1], raw_c_ref[..., :1])
    assert torch.equal(raw_c[..., 1 + d :], raw_c_ref[..., 1 + d :])
    _assert_close(raw_c[..., 1 : 1 + d], raw_c_ref[..., 1 : 1 + d], atol=2.5e-2, rtol=2.0e-2, label="2B_fused")


def test_fused_parity_with_unfused_rmsnorm_and_rope() -> None:
    """Verify fused Context KV matches unfused `rmsnorm` + `rotary_embedding` + `paged_kv_cache_insert`."""
    from laoyao_ops.kernels.ref.basic import rmsnorm_ref
    from laoyao_ops.kernels.ref.rope import rotary_embedding_ref

    torch.manual_seed(3141)
    dev = torch.device("cuda")
    t, l_cnt, h_kv, d, ps, num_blocks = 35, 5, 4, 128, 16, 8
    kv = torch.randn((t, l_cnt, 2, h_kv, d), dtype=torch.bfloat16, device=dev)
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)
    pos = torch.randint(0, 256, (t,), dtype=torch.int32, device=dev)
    pos[0] = -1
    w = torch.randn((l_cnt, d), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    cs = _make_cos_sin_cache(256, d, torch.float32, dev)

    cache_fused = torch.zeros((l_cnt, num_blocks, 2, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
    paged_kv_cache_insert(
        kv=kv,
        kv_cache=cache_fused,
        slot_mapping=slots,
        k_norm_weight=w,
        rms_norm_eps=1e-6,
        positions=pos,
        cos_sin_cache=cs,
        is_neox=True,
        v_scale=0.5,
    )

    # Unfused reference path: permute -> rmsnorm -> rotary_embedding -> v.mul_(0.5) -> copy insert
    all_k = kv[:, :, 0].permute(1, 0, 2, 3).contiguous()
    all_v = kv[:, :, 1].permute(1, 0, 2, 3).contiguous()
    all_v.mul_(0.5)
    k_proc = torch.empty_like(all_k)
    for li in range(l_cnt):
        kn = rmsnorm_ref(all_k[li], w[li], eps=1e-6)
        kr, _ = rotary_embedding_ref(pos, kn, None, cs, is_neox_style=True)
        k_proc[li].copy_(kr)

    cache_unfused = torch.zeros_like(cache_fused)
    paged_kv_cache_insert(k_proc, all_v, cache_unfused, slots)

    assert torch.equal(cache_fused[:, :, 1], cache_unfused[:, :, 1]), "V plane must be bit-exact"
    _assert_close(
        cache_fused[:, :, 0], cache_unfused[:, :, 0], atol=2.5e-2, rtol=2.0e-2, label="fused_vs_unfused"
    )


# ---------------------------------------------------------------------------
# 4. CUDA Graph Capture & Mutated Replay (Copy + Fused)
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(4040)
    dev = torch.device("cuda")

    # (a) Single-layer copy mode (strided qkv.split)
    t, h_q, h_kv, d, ps, num_blocks = 56, 16, 2, 64, 16, 10
    qkv = torch.randn((t, (h_q + 2 * h_kv) * d), dtype=torch.bfloat16, device=dev)
    k = qkv[:, h_q * d : (h_q + h_kv) * d].view(t, h_kv, d)
    v = qkv[:, (h_q + h_kv) * d :].view(t, h_kv, d)
    cache_copy = torch.zeros((num_blocks, 2, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)

    # (b) Grouped token-major fused mode (L=5, k_norm + rope + v_scale)
    l_cnt = 5
    kv_ctx = torch.randn((t, l_cnt, 2, h_kv, d), dtype=torch.bfloat16, device=dev)
    cache_fused = torch.zeros((l_cnt, num_blocks, 2, ps, h_kv, d), dtype=torch.bfloat16, device=dev)
    k_norm_w = torch.randn((l_cnt, d), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    pos = torch.randint(0, 256, (t,), dtype=torch.int32, device=dev)
    pos[0] = -1
    cos_sin = _make_cos_sin_cache(256, d, torch.float32, dev)

    # Warmup on side stream before capture
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        paged_kv_cache_insert(k, v, cache_copy, slots)
        paged_kv_cache_insert(
            kv=kv_ctx,
            kv_cache=cache_fused,
            slot_mapping=slots,
            k_norm_weight=k_norm_w,
            rms_norm_eps=1e-6,
            positions=pos,
            cos_sin_cache=cos_sin,
            is_neox=True,
            v_scale=0.5,
        )
    torch.cuda.current_stream(dev).wait_stream(s)

    # Capture both copy & fused into a single CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        paged_kv_cache_insert(k, v, cache_copy, slots)
        paged_kv_cache_insert(
            kv=kv_ctx,
            kv_cache=cache_fused,
            slot_mapping=slots,
            k_norm_weight=k_norm_w,
            rms_norm_eps=1e-6,
            positions=pos,
            cos_sin_cache=cos_sin,
            is_neox=True,
            v_scale=0.5,
        )

    # Mutate all inputs & reset caches, then replay graph and compare vs ref
    qkv.normal_()
    kv_ctx.normal_()
    slots.copy_(_make_unique_slots(t, num_blocks * ps, torch.int32, dev, seed_offset=3))
    pos.copy_(torch.randint(0, 256, (t,), dtype=torch.int32, device=dev))
    pos[2] = -1
    cache_copy.zero_()
    cache_fused.zero_()

    cache_copy_ref = cache_copy.clone()
    cache_fused_ref = cache_fused.clone()

    g.replay()
    torch.cuda.synchronize(dev)

    paged_kv_cache_insert_ref(k, v, cache_copy_ref, slots)
    paged_kv_cache_insert_ref(
        kv=kv_ctx,
        kv_cache=cache_fused_ref,
        slot_mapping=slots,
        k_norm_weight=k_norm_w,
        rms_norm_eps=1e-6,
        positions=pos,
        cos_sin_cache=cos_sin,
        is_neox=True,
        v_scale=0.5,
    )
    assert torch.equal(cache_copy, cache_copy_ref), "CUDA Graph replay copy mismatch"
    _assert_close(cache_fused, cache_fused_ref, atol=2.5e-2, rtol=2.0e-2, label="CUDA Graph replay fused")


# ---------------------------------------------------------------------------
# 5. Empty Batches, Fail-Fast Contract Checks & Zero-Cutlass Runtime Check
# ---------------------------------------------------------------------------


def test_empty_batches_and_fail_fast() -> None:
    dev = torch.device("cuda")
    cache = torch.zeros((4, 2, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    k0 = torch.empty((0, 2, 64), dtype=torch.bfloat16, device=dev)
    v0 = torch.empty((0, 2, 64), dtype=torch.bfloat16, device=dev)
    s0 = torch.empty((0,), dtype=torch.int32, device=dev)
    w = torch.ones((64,), dtype=torch.bfloat16, device=dev)
    p0 = torch.empty((0,), dtype=torch.int32, device=dev)
    cs = _make_cos_sin_cache(16, 64, torch.float32, dev)

    # T == 0 empty batches (both copy and fused)
    paged_kv_cache_insert(k0, v0, cache, s0)
    paged_kv_cache_insert(k0, v0, cache, s0, k_norm_weight=w, positions=p0, cos_sin_cache=cs, v_scale=0.5)

    # L == 0 empty grouped batch
    kv_l0 = torch.empty((4, 0, 2, 2, 64), dtype=torch.bfloat16, device=dev)
    c_l0 = torch.empty((0, 4, 2, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    s4 = torch.zeros((4,), dtype=torch.int32, device=dev)
    paged_kv_cache_insert(kv=kv_l0, kv_cache=c_l0, slot_mapping=s4)

    k = torch.randn((4, 2, 64), dtype=torch.bfloat16, device=dev)
    v = torch.randn((4, 2, 64), dtype=torch.bfloat16, device=dev)
    kv = torch.randn((4, 2, 2, 64), dtype=torch.bfloat16, device=dev)
    kc = torch.zeros((4, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    vc = torch.zeros((4, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    p4 = torch.arange(4, dtype=torch.int32, device=dev)

    # Ambiguous / missing inputs or caches
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, kv=kv)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, None, cache, s4)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, k_cache=kc, v_cache=vc)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, None, s4, k_cache=kc)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, None)

    # D % 8 != 0
    with pytest.raises(ValueError):
        paged_kv_cache_insert(
            torch.randn((4, 2, 60), dtype=torch.bfloat16, device=dev),
            torch.randn((4, 2, 60), dtype=torch.bfloat16, device=dev),
            torch.zeros((4, 2, 16, 2, 60), dtype=torch.bfloat16, device=dev),
            s4,
        )

    # Wrong dtype / CPU tensor
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k.float(), v.float(), cache, s4)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k.cpu(), v.cpu(), cache.cpu(), s4.cpu())
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4.to(torch.int16))

    # Mismatched page_size / invalid block_stride
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, page_size=64)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, block_stride=-1)

    # Fused argument contract violations
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, positions=p4)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, cos_sin_cache=cs)
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, k_norm_weight=torch.ones((1, 64), dtype=torch.bfloat16, device=dev))
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, v_scale=float("nan"))
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, v_scale=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        paged_kv_cache_insert(k, v, cache, s4, positions=p4, cos_sin_cache=_make_cos_sin_cache(16, 128, torch.float32, dev))

    # Zero cutlass runtime import check
    assert "cutlass" not in sys.modules, "paged_kv_cache_insert must NOT import cutlass at runtime"
