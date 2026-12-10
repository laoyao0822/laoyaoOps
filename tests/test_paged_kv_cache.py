"""GPU verification suite for `paged_kv_cache_insert` (BF16 & FP8 E4M3, copy & fused K-RMSNorm+RoPE+v_scale).

Covers:
1. Single-layer & grouped multi-layer copy (`mode=copy` & `mode=copy_fp8`) across BF16,
   `float8_e4m3fn`, and `uint8` caches, all layouts (`qkv.split`, merged, separated, vLLM
   `[2, B, P, H, D].transpose(0, 1)`, HND `[B, H, P, D].transpose(1, 2)`, token-major
   `[T, L, 2, H_kv, D]`), `D in {8, 24, 48, 64, 72, 96, 128, 192, 256}`, `page_size in {1, 12, 16, 64}`,
   odd-byte/2B slices, custom `block_stride` + override, int32/int64 strided/2D/broadcast/`<0`/`0` slots.
2. FP8 E4M3 scales (`None`, scalar `1.0`/`!=1.0`, 0D `()`, 1D `[1]`, per-layer `[L]`),
   saturation clamping (`+-500.0`, `+-1e38 / 0.1` -> `+-448.0`, zero NaN), and edge values.
3. Fused mode (`mode=fused` & `mode=fused_fp8`): K-RMSNorm + RoPE (NeoX & GPT-J, full & partial
   incl. odd half, BF16/FP32 `cos_sin_cache`, int32/int64 strided `positions`, `pos < 0` skip)
   + `v_scale`, parity vs `paged_kv_cache_insert_ref` and unfused `rmsnorm_ref` + `rotary_embedding_ref`.
4. Full CUDA Graph capture & mutated replay (including in-place mutated GPU scale tensors).
5. T=0 / L=0 empty batches, strict Fail-Fast contract checks (BF16 & FP8), and zero-`cutlass` check.
"""

from __future__ import annotations

import sys
from typing import Any, Optional, Union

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


def _alloc_cache(shape: tuple[int, ...], cache_dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    if cache_dtype == torch.bfloat16:
        return torch.randn(shape, dtype=torch.bfloat16, device=dev)
    # Non-zero finite FP8 sentinel bytes (< 126 avoids E4M3FN NaN 0x7F/0xFF) to verify skips/guards.
    raw = torch.randint(0, 126, shape, dtype=torch.uint8, device=dev)
    return raw.view(torch.float8_e4m3fn) if cache_dtype == torch.float8_e4m3fn else raw


def _make_fp8_scales(
    scale_kind: str, l_cnt: int, dev: torch.device
) -> tuple[Optional[Union[torch.Tensor, float]], Optional[Union[torch.Tensor, float]]]:
    if scale_kind == "none":
        return None, None
    if scale_kind == "scalar_one":
        return 1.0, 1.0
    if scale_kind == "scalar":
        return 0.45, 1.35
    if scale_kind == "tensor_0d":
        return torch.tensor(0.625, dtype=torch.float32, device=dev), torch.tensor(1.75, dtype=torch.float32, device=dev)
    if scale_kind == "tensor_1":
        return torch.tensor([0.35], dtype=torch.float32, device=dev), torch.tensor([1.9], dtype=torch.float32, device=dev)
    if scale_kind == "mixed":
        return 0.85, torch.tensor([1.25], dtype=torch.float32, device=dev)
    assert scale_kind == "per_layer"
    return (
        torch.linspace(0.3, 1.8, l_cnt, dtype=torch.float32, device=dev),
        torch.linspace(1.5, 0.4, l_cnt, dtype=torch.float32, device=dev),
    )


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


def _assert_fp8_equal(got: torch.Tensor, ref: torch.Tensor, *, label: str) -> None:
    got_f = got.view(torch.float8_e4m3fn).float()
    ref_f = ref.view(torch.float8_e4m3fn).float()
    assert not got_f.isnan().any(), f"{label}: unexpected NaN in got"
    assert not ref_f.isnan().any(), f"{label}: unexpected NaN in ref"
    if not torch.equal(got_f, ref_f):
        diff = (got_f - ref_f).abs()
        mism = (got_f != ref_f).sum().item()
        raise AssertionError(
            f"{label}: FP8 mismatch count={mism}/{got_f.numel()}, max_abs={diff.max().item():.6g}"
        )


def _assert_fp8_within_1ulp(got: torch.Tensor, ref: torch.Tensor, *, label: str) -> None:
    got_f = got.view(torch.float8_e4m3fn).float()
    ref_f = ref.view(torch.float8_e4m3fn).float()
    assert not got_f.isnan().any(), f"{label}: unexpected NaN in got"
    assert not ref_f.isnan().any(), f"{label}: unexpected NaN in ref"
    got_u8 = got.view(torch.uint8).to(torch.int32)
    ref_u8 = ref.view(torch.uint8).to(torch.int32)
    got_ord = torch.where((got_u8 & 0x80) != 0, -(got_u8 & 0x7F), got_u8 & 0x7F)
    ref_ord = torch.where((ref_u8 & 0x80) != 0, -(ref_u8 & 0x7F), ref_u8 & 0x7F)
    ulp_diff = (got_ord - ref_ord).abs()
    max_ulp = int(ulp_diff.max().item()) if ulp_diff.numel() > 0 else 0
    assert max_ulp <= 1, (
        f"{label}: max FP8 ULP diff={max_ulp} > 1 "
        f"(>1 ULP count={(ulp_diff > 1).sum().item()}/{ulp_diff.numel()})"
    )


def _assert_cache_equal(got: torch.Tensor, ref: torch.Tensor, cache_dtype: torch.dtype, label: str) -> None:
    if cache_dtype == torch.bfloat16:
        assert torch.equal(got, ref), f"{label}: BF16 cache mismatch"
    else:
        _assert_fp8_equal(got, ref, label=label)


def _run_both_kv_inputs(
    input_kind: str,
    l_cnt: int,
    t: int,
    h_kv: int,
    d: int,
    cache: torch.Tensor,
    cache_ref: torch.Tensor,
    slots: torch.Tensor,
    dev: torch.device,
    *,
    input_scale: float = 1.0,
    **kwargs: Any,
) -> None:
    if input_kind == "qkv_split":
        qkv = torch.randn((t, (8 + 2 * h_kv) * d), dtype=torch.bfloat16, device=dev) * input_scale
        k = qkv[:, 8 * d : (8 + h_kv) * d].view(t, h_kv, d)
        v = qkv[:, (8 + h_kv) * d :].view(t, h_kv, d)
        paged_kv_cache_insert(k, v, cache, slots, **kwargs)
        paged_kv_cache_insert_ref(k, v, cache_ref, slots, **kwargs)
    elif input_kind == "merged":
        kv = torch.randn((t, 2, h_kv, d), dtype=torch.bfloat16, device=dev) * input_scale
        paged_kv_cache_insert(kv=kv, kv_cache=cache, slot_mapping=slots, **kwargs)
        paged_kv_cache_insert_ref(kv=kv, kv_cache=cache_ref, slot_mapping=slots, **kwargs)
    elif input_kind == "token_major":
        kv = torch.randn((t, l_cnt, 2, h_kv, d), dtype=torch.bfloat16, device=dev) * input_scale
        paged_kv_cache_insert(kv=kv, kv_cache=cache, slot_mapping=slots, **kwargs)
        paged_kv_cache_insert_ref(kv=kv, kv_cache=cache_ref, slot_mapping=slots, **kwargs)
    elif input_kind == "grouped_sep":
        k = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev) * input_scale
        v = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev) * input_scale
        paged_kv_cache_insert(k, v, cache, slots, **kwargs)
        paged_kv_cache_insert_ref(k, v, cache_ref, slots, **kwargs)
    else:
        k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * input_scale
        v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * input_scale
        paged_kv_cache_insert(k, v, cache, slots, **kwargs)
        paged_kv_cache_insert_ref(k, v, cache_ref, slots, **kwargs)


# ---------------------------------------------------------------------------
# 1. Pure Copy: Single-Layer, Custom block_stride, Grouped Multi-Layer (BF16 & FP8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.uint8])
def test_single_layer_copy_modes_and_layouts(cache_dtype: torch.dtype) -> None:
    is_fp8 = cache_dtype != torch.bfloat16
    torch.manual_seed(2026 + (0 if not is_fp8 else (1 if cache_dtype == torch.float8_e4m3fn else 2)))
    dev = torch.device("cuda")

    cases = [
        # (T, H_q, H_kv, D, page_size, slot_dtype, mode, scale_kind)
        (7, 16, 2, 64, 16, torch.int32, "qkv_split_unified", "none"),
        (37, 16, 16, 64, 16, torch.int64, "qkv_split_unified", "scalar"),
        (56, 32, 8, 128, 64, torch.int64, "qkv_split_unified", "tensor_0d"),
        (29, 8, 2, 64, 16, torch.int32, "merged_kv_unified", "tensor_0d"),
        (37, 16, 4, 128, 16, torch.int64, "sep_kv_sep_cache", "tensor_1"),
        (19, 8, 3, 64, 12, torch.int32, "vllm_2bphd_cache", "scalar_one"),
        (17, 4, 2, 128, 16, torch.int64, "hnd_transposed_cache", "mixed"),
        (13, 4, 1, 64, 1, torch.int32, "qkv_split_unified", "none"),
        # Generic D % 8 == 0 & odd-offset alignment
        (15, 4, 2, 8, 16, torch.int32, "sep_kv_sep_cache", "none"),
        (11, 4, 3, 24, 16, torch.int64, "qkv_split_unified", "tensor_1"),
        (13, 4, 2, 48, 16, torch.int32, "merged_kv_unified", "scalar"),
        (17, 4, 2, 72, 16, torch.int32, "qkv_split_unified", "scalar"),
        (19, 4, 2, 96, 16, torch.int64, "sep_kv_sep_cache", "none"),
        (9, 4, 2, 192, 16, torch.int32, "qkv_split_unified", "scalar"),
        (11, 4, 2, 256, 64, torch.int64, "merged_kv_unified", "scalar"),
        (15, 4, 2, 64, 16, torch.int32, "odd_offset_slice", "scalar"),
    ]

    for t, h_q, h_kv, d, ps, slot_dtype, mode, scale_kind in cases:
        num_blocks = max(6, (t + ps - 1) // ps + 3)
        slots = _make_unique_slots(t, num_blocks * ps, slot_dtype, dev)
        if t % 2 == 1:
            slots_buf = torch.full((t * 2 + 1,), -99, dtype=slot_dtype, device=dev)
            slots_buf[1::2] = slots
            slot_arg = slots_buf[1::2]
        else:
            slot_arg = slots

        ks, vs = _make_fp8_scales(scale_kind, 1, dev) if is_fp8 else (None, None)
        s_kw: dict[str, Any] = {"k_cache_scale": ks, "v_cache_scale": vs} if is_fp8 else {}
        in_scale = 3.0 if is_fp8 else 1.0
        tag = f"copy({cache_dtype},{mode},D={d},{scale_kind})"

        if mode == "qkv_split_unified":
            qkv = torch.randn((t, (h_q + 2 * h_kv) * d), dtype=torch.bfloat16, device=dev) * in_scale
            k = qkv[:, h_q * d : (h_q + h_kv) * d].view(t, h_kv, d)
            v = qkv[:, (h_q + h_kv) * d :].view(t, h_kv, d)
            assert not k.is_contiguous()
            cache = _alloc_cache((num_blocks, 2, ps, h_kv, d), cache_dtype, dev)
            cache_ref = cache.clone()
            paged_kv_cache_insert(k, v, cache, slot_arg, page_size=ps, **s_kw)
            paged_kv_cache_insert_ref(k, v, cache_ref, slot_arg, page_size=ps, **s_kw)
            _assert_cache_equal(cache, cache_ref, cache_dtype, tag)
        elif mode == "merged_kv_unified":
            kv = torch.randn((t, 2, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
            cache = _alloc_cache((num_blocks, 2, ps, h_kv, d), cache_dtype, dev)
            cache_ref = cache.clone()
            paged_kv_cache_insert(kv=kv, kv_cache=cache, slot_mapping=slot_arg, **s_kw)
            paged_kv_cache_insert_ref(kv=kv, kv_cache=cache_ref, slot_mapping=slot_arg, **s_kw)
            _assert_cache_equal(cache, cache_ref, cache_dtype, tag)
        elif mode == "sep_kv_sep_cache":
            k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
            v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
            kc = _alloc_cache((num_blocks, ps, h_kv, d), cache_dtype, dev)
            vc = _alloc_cache((num_blocks, ps, h_kv, d), cache_dtype, dev)
            kc_ref, vc_ref = kc.clone(), vc.clone()
            paged_kv_cache_insert(k, v, slot_mapping=slot_arg, k_cache=kc, v_cache=vc, **s_kw)
            paged_kv_cache_insert_ref(k, v, slot_mapping=slot_arg, k_cache=kc_ref, v_cache=vc_ref, **s_kw)
            _assert_cache_equal(kc, kc_ref, cache_dtype, tag + ".K")
            _assert_cache_equal(vc, vc_ref, cache_dtype, tag + ".V")
        elif mode == "vllm_2bphd_cache":
            k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
            v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
            raw = _alloc_cache((2, num_blocks, ps, h_kv, d), cache_dtype, dev)
            raw_ref = raw.clone()
            paged_kv_cache_insert(k, v, raw.transpose(0, 1), slot_arg, **s_kw)
            paged_kv_cache_insert_ref(k, v, raw_ref.transpose(0, 1), slot_arg, **s_kw)
            _assert_cache_equal(raw, raw_ref, cache_dtype, tag)
        elif mode == "hnd_transposed_cache":
            k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
            v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
            kc_hnd = _alloc_cache((num_blocks, h_kv, ps, d), cache_dtype, dev)
            vc_hnd = _alloc_cache((num_blocks, h_kv, ps, d), cache_dtype, dev)
            kc_ref, vc_ref = kc_hnd.clone(), vc_hnd.clone()
            paged_kv_cache_insert(
                k, v, slot_mapping=slot_arg, k_cache=kc_hnd.transpose(1, 2), v_cache=vc_hnd.transpose(1, 2), **s_kw
            )
            paged_kv_cache_insert_ref(
                k, v, slot_mapping=slot_arg, k_cache=kc_ref.transpose(1, 2), v_cache=vc_ref.transpose(1, 2), **s_kw
            )
            _assert_cache_equal(kc_hnd, kc_ref, cache_dtype, tag + ".K")
            _assert_cache_equal(vc_hnd, vc_ref, cache_dtype, tag + ".V")
        elif mode == "odd_offset_slice":
            raw_k = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
            raw_v = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
            k, v = raw_k[:, :, 1 : 1 + d], raw_v[:, :, 1 : 1 + d]
            raw_c = _alloc_cache((num_blocks, 2, ps, h_kv, d + 3), cache_dtype, dev)
            raw_c_ref = raw_c.clone()
            paged_kv_cache_insert(k, v, raw_c[..., 1 : 1 + d], slot_arg, **s_kw)
            paged_kv_cache_insert_ref(k, v, raw_c_ref[..., 1 : 1 + d], slot_arg, **s_kw)
            raw_u = raw_c.view(torch.uint8) if is_fp8 else raw_c
            ref_u = raw_c_ref.view(torch.uint8) if is_fp8 else raw_c_ref
            assert torch.equal(raw_u[..., :1], ref_u[..., :1])
            assert torch.equal(raw_u[..., 1 + d :], ref_u[..., 1 + d :])
            _assert_cache_equal(raw_c[..., 1 : 1 + d], raw_c_ref[..., 1 : 1 + d], cache_dtype, tag)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.uint8])
def test_custom_block_stride_and_all_negative_slots(cache_dtype: torch.dtype) -> None:
    is_fp8 = cache_dtype != torch.bfloat16
    torch.manual_seed(2027 + int(is_fp8))
    dev = torch.device("cuda")
    t, h_kv, d, ps, num_blocks = 23, 2, 64, 16, 6
    base_blk_elems = 2 * ps * h_kv * d
    extra_list = (16, 8) if is_fp8 else (136,)  # BF16: 272B (16B not 32B); FP8: 16B & 8B
    s_kw: dict[str, Any] = {"k_cache_scale": 0.5, "v_cache_scale": 1.5} if is_fp8 else {}

    k = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
    v = torch.randn((t, h_kv, d), dtype=torch.bfloat16, device=dev)
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)

    for extra_elems in extra_list:
        custom_blk_stride = base_blk_elems + extra_elems
        pool = _alloc_cache((num_blocks, custom_blk_stride), cache_dtype, dev)
        pool_ref = pool.clone()
        cache_view = pool.as_strided((num_blocks, 2, ps, h_kv, d), (custom_blk_stride, ps * h_kv * d, h_kv * d, d, 1))
        cache_ref_view = pool_ref.as_strided(cache_view.shape, cache_view.stride())

        # 1. Explicit block_stride matching strided view (verifies trailing sentinel untouched)
        paged_kv_cache_insert(k, v, cache_view, slots, block_stride=custom_blk_stride, **s_kw)
        paged_kv_cache_insert_ref(k, v, cache_ref_view, slots, block_stride=custom_blk_stride, **s_kw)
        _assert_cache_equal(pool, pool_ref, cache_dtype, f"blk_stride({cache_dtype},extra={extra_elems})")

        # 2. Explicit block_stride override differing from tensor stride(0)
        pool2 = _alloc_cache((num_blocks, custom_blk_stride), cache_dtype, dev)
        pool2_ref = pool2.clone()
        base_view = pool2.view(-1)[: num_blocks * base_blk_elems].view(num_blocks, 2, ps, h_kv, d)
        base_ref_view = pool2_ref.view(-1)[: num_blocks * base_blk_elems].view(num_blocks, 2, ps, h_kv, d)
        paged_kv_cache_insert(k, v, base_view, slots, block_stride=custom_blk_stride, **s_kw)
        paged_kv_cache_insert_ref(k, v, base_ref_view, slots, block_stride=custom_blk_stride, **s_kw)
        _assert_cache_equal(pool2, pool2_ref, cache_dtype, f"blk_override({cache_dtype},extra={extra_elems})")

        # 3. All negative slots -> cache 100% untouched
        neg_slots = torch.full((t,), -1, dtype=torch.int64, device=dev)
        snap = pool.clone()
        paged_kv_cache_insert(k, v, cache_view, neg_slots, **s_kw)
        raw_pool = pool.view(torch.uint8) if is_fp8 else pool
        raw_snap = snap.view(torch.uint8) if is_fp8 else snap
        assert torch.equal(raw_pool, raw_snap)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.uint8])
def test_grouped_multilayer_copy(cache_dtype: torch.dtype) -> None:
    is_fp8 = cache_dtype != torch.bfloat16
    torch.manual_seed(2028 + int(is_fp8))
    dev = torch.device("cuda")

    for l_cnt, t, h_kv, d, ps in [
        (5, 7, 2, 64, 16),
        (5, 48, 16, 64, 16),  # K3.1P DSpark 5-layer Context KV
        (5, 63, 8, 128, 64),
        (3, 19, 3, 96, 16),
    ]:
        num_blocks = max(6, (t + ps - 1) // ps + 2)
        slots_1d = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)
        ks, vs = _make_fp8_scales("per_layer", l_cnt, dev) if is_fp8 else (None, None)
        s_kw: dict[str, Any] = {"k_cache_scale": ks, "v_cache_scale": vs} if is_fp8 else {}
        in_scale = 4.0 if is_fp8 else 1.0

        # (a) Token-major merged [T, L, 2, H_kv, D] directly from flat GEMM -> unified [L, B, 2, P, H, D]
        all_kv = (torch.randn((t, l_cnt * 2 * h_kv * d), dtype=torch.bfloat16, device=dev) * in_scale).view(
            t, l_cnt, 2, h_kv, d
        )
        cache = _alloc_cache((l_cnt, num_blocks, 2, ps, h_kv, d), cache_dtype, dev)
        cache_ref = cache.clone()
        paged_kv_cache_insert(kv=all_kv, kv_cache=cache, slot_mapping=slots_1d, **s_kw)
        paged_kv_cache_insert_ref(kv=all_kv, kv_cache=cache_ref, slot_mapping=slots_1d, **s_kw)
        _assert_cache_equal(cache, cache_ref, cache_dtype, f"grouped_tm({cache_dtype},L={l_cnt},D={d})")

        # (b) Grouped separated [L, T, H_kv, D] -> separated [L, B, P, H, D] with 2D & broadcast slots
        k = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
        v = torch.randn((l_cnt, t, h_kv, d), dtype=torch.bfloat16, device=dev) * in_scale
        kc = _alloc_cache((l_cnt, num_blocks, ps, h_kv, d), cache_dtype, dev)
        vc = _alloc_cache((l_cnt, num_blocks, ps, h_kv, d), cache_dtype, dev)
        kc_ref, vc_ref = kc.clone(), vc.clone()

        slots_2d = torch.stack(
            [_make_unique_slots(t, num_blocks * ps, torch.int64, dev, seed_offset=li) for li in range(l_cnt)],
            dim=0,
        )
        for slot_arg in (slots_2d, slots_1d.unsqueeze(0).expand(l_cnt, -1)):
            paged_kv_cache_insert(k, v, slot_mapping=slot_arg, k_cache=kc, v_cache=vc, **s_kw)
            paged_kv_cache_insert_ref(k, v, slot_mapping=slot_arg, k_cache=kc_ref, v_cache=vc_ref, **s_kw)
            _assert_cache_equal(kc, kc_ref, cache_dtype, f"grouped_sep.K({cache_dtype},L={l_cnt},D={d})")
            _assert_cache_equal(vc, vc_ref, cache_dtype, f"grouped_sep.V({cache_dtype},L={l_cnt},D={d})")


# ---------------------------------------------------------------------------
# 2. FP8 E4M3 Saturation Clamping & Edge Values
# ---------------------------------------------------------------------------


def test_fp8_saturation_clamp_and_edge_values() -> None:
    """Verify exact saturation clamping to +-448.0 (including +-500.0 & +-1e38 overflow, zero NaN)."""
    dev = torch.device("cuda")
    t, h_kv, d, ps, num_blocks = 4, 2, 64, 16, 2
    k = torch.zeros((t, h_kv, d), dtype=torch.bfloat16, device=dev)
    v = torch.zeros((t, h_kv, d), dtype=torch.bfloat16, device=dev)

    # Row 0: +-500 / +-600 -> +-448; Row 1: +-1000 & +-1e38 overflow under scale=0.1 -> +-448 (no NaN)
    k[0, 0, :32], k[0, 0, 32:] = 500.0, -500.0
    v[0, 0, :32], v[0, 0, 32:] = 600.0, -600.0
    k[1, 0, :16], k[1, 0, 16:32], k[1, 0, 32:48], k[1, 0, 48:] = 1000.0, -1000.0, 1.0e38, -1.0e38
    v[1, 0, :32], v[1, 0, 32:] = 1.0e38, -1.0e38
    # Row 2: +-0.0, exact +-448.0, subnormal
    k[2, 0, :5] = torch.tensor([0.0, -0.0, 448.0, -448.0, 0.001953125], dtype=torch.bfloat16, device=dev)
    v[2, 0, :2] = torch.tensor([-0.0, 448.0], dtype=torch.bfloat16, device=dev)

    slots = torch.arange(t, dtype=torch.int32, device=dev)

    # 1. Pure copy FP8 with scale=None, scalar 0.1, tensor [0.1]
    t01 = torch.tensor([0.1], dtype=torch.float32, device=dev)
    for ks, vs in [(None, None), (0.1, 0.1), (t01, t01)]:
        cache = torch.zeros((num_blocks, 2, ps, h_kv, d), dtype=torch.float8_e4m3fn, device=dev)
        cache_ref = cache.clone()
        paged_kv_cache_insert(k, v, cache, slots, k_cache_scale=ks, v_cache_scale=vs)
        paged_kv_cache_insert_ref(k, v, cache_ref, slots, k_cache_scale=ks, v_cache_scale=vs)
        _assert_fp8_equal(cache, cache_ref, label=f"fp8_clamp_copy:ks={ks}")
        assert not cache.float().isnan().any()
        assert torch.all(cache[0, 0, 0, 0, :32].float() == 448.0)
        assert torch.all(cache[0, 0, 0, 0, 32:].float() == -448.0)
        assert torch.all(cache[0, 1, 0, 0, :32].float() == 448.0)
        assert torch.all(cache[0, 1, 0, 0, 32:].float() == -448.0)
        assert torch.all(cache[0, 0, 1, 0, 32:48].float() == 448.0)
        assert torch.all(cache[0, 0, 1, 0, 48:].float() == -448.0)

    # 2. Fused FP8 with v_scale=2.0 pushing +-300.0 -> +-600.0 -> clamps to +-448.0
    v2 = torch.full((t, h_kv, d), 300.0, dtype=torch.bfloat16, device=dev)
    v2[:, :, 32:] = -300.0
    cache_f = torch.zeros((num_blocks, 2, ps, h_kv, d), dtype=torch.float8_e4m3fn, device=dev)
    cache_f_ref = cache_f.clone()
    paged_kv_cache_insert(k, v2, cache_f, slots, v_scale=2.0, k_cache_scale=0.5, v_cache_scale=1.0)
    paged_kv_cache_insert_ref(k, v2, cache_f_ref, slots, v_scale=2.0, k_cache_scale=0.5, v_cache_scale=1.0)
    _assert_fp8_equal(cache_f, cache_f_ref, label="fp8_clamp_fused_v_scale")
    assert torch.all(cache_f[0, 1, 0, 0, :32].float() == 448.0)
    assert torch.all(cache_f[0, 1, 0, 0, 32:].float() == -448.0)


# ---------------------------------------------------------------------------
# 3. Fused Mode: K-RMSNorm + RoPE + v_scale + Insert (BF16 & FP8)
# ---------------------------------------------------------------------------


def _run_fused_case(
    cfg: tuple[bool, int, int, int, int, int, int, bool, bool, Optional[float], str, str],
    *,
    cache_dtype: torch.dtype,
    is_neox: bool,
    cs_dtype: torch.dtype,
    pos_dtype: torch.dtype,
    dev: torch.device,
) -> None:
    grouped, l_cnt, t, h_kv, d, rot_dim, ps, use_norm, use_rope, v_scale, scale_kind, input_kind = cfg
    is_fp8 = cache_dtype != torch.bfloat16
    max_pos = 512
    num_blocks = max(6, (t + ps - 1) // ps + 2)
    slot_dtype = torch.int32 if (t % 2 == 1) else torch.int64
    slots = _make_unique_slots(t, num_blocks * ps, slot_dtype, dev)

    pos_full = torch.randint(0, max_pos, (t * 2,), dtype=pos_dtype, device=dev)
    pos = pos_full[::2]  # strided positions
    if t >= 4:
        pos[1] = -1  # pos < 0 while slot >= 0 -> skips RoPE, keeps k_norm & FP8 quant!
        pos[t // 2] = -7
    cos_sin = _make_cos_sin_cache(max_pos, rot_dim, cs_dtype, dev) if use_rope else None
    pos_arg = pos if use_rope else None

    k_norm_w = (
        torch.randn((l_cnt, d) if grouped else (d,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
        if use_norm
        else None
    )

    cache_shape = (l_cnt, num_blocks, 2, ps, h_kv, d) if grouped else (num_blocks, 2, ps, h_kv, d)
    cache = _alloc_cache(cache_shape, cache_dtype, dev)
    cache_ref = cache.clone()

    kwargs: dict[str, Any] = dict(
        k_norm_weight=k_norm_w,
        rms_norm_eps=1e-6,
        positions=pos_arg,
        cos_sin_cache=cos_sin,
        is_neox=is_neox,
        v_scale=v_scale,
    )
    if is_fp8:
        ks, vs = _make_fp8_scales(scale_kind, l_cnt, dev)
        kwargs["k_cache_scale"] = ks
        kwargs["v_cache_scale"] = vs

    _run_both_kv_inputs(
        input_kind, l_cnt, t, h_kv, d, cache, cache_ref, slots, dev, input_scale=2.0 if is_fp8 else 1.0, **kwargs
    )

    tag = f"fused({cache_dtype},{input_kind},L={l_cnt},D={d},rot={rot_dim},neox={is_neox},{scale_kind})"
    v_got, v_ref = (cache[:, :, 1], cache_ref[:, :, 1]) if grouped else (cache[:, 1], cache_ref[:, 1])
    k_got, k_ref = (cache[:, :, 0], cache_ref[:, :, 0]) if grouped else (cache[:, 0], cache_ref[:, 0])

    # V plane must always be exact (even with v_scale & FP8 quant)
    _assert_cache_equal(v_got, v_ref, cache_dtype, tag + ".V")
    if is_fp8:
        if not use_norm and not use_rope:
            _assert_fp8_equal(k_got, k_ref, label=tag + ".K_exact")
        else:
            _assert_fp8_within_1ulp(k_got, k_ref, label=tag + ".K_1ulp")
    else:
        if not use_rope:
            _assert_close(k_got, k_ref, atol=1.6e-2, rtol=1.6e-2, label=tag + ".K_norm")
        else:
            _assert_close(k_got, k_ref, atol=2.5e-2, rtol=2.0e-2, label=tag + ".K_fused")


@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("cs_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_fused_bf16_single_and_grouped_matrix(
    is_neox: bool, cs_dtype: torch.dtype, pos_dtype: torch.dtype
) -> None:
    torch.manual_seed(3001 + int(is_neox) * 10)
    dev = torch.device("cuda")
    configs = [
        # (grouped, L, T, H_kv, D, rot_dim, ps, use_norm, use_rope, v_scale, scale_kind, input_kind)
        (False, 1, 23, 2, 64, 64, 16, True, True, None, "none", "qkv_split"),
        (False, 1, 29, 8, 128, 128, 64, True, True, 0.75, "none", "qkv_split"),
        (False, 1, 17, 4, 128, 64, 16, True, True, None, "none", "sep"),
        (False, 1, 15, 2, 64, 32, 16, True, True, -0.5, "none", "merged"),
        (False, 1, 13, 2, 128, 96, 16, True, True, None, "none", "sep"),
        (False, 1, 11, 2, 128, 66, 16, True, True, None, "none", "sep"),
        (False, 1, 13, 2, 96, 64, 16, True, True, 0.25, "none", "sep"),
        (False, 1, 11, 2, 256, 128, 16, True, True, None, "none", "sep"),
        (False, 1, 13, 2, 64, 64, 16, True, False, None, "none", "sep"),
        (False, 1, 13, 2, 128, 128, 16, False, True, None, "none", "sep"),
        (False, 1, 13, 2, 64, 64, 16, False, False, 0.37, "none", "sep"),
        (True, 5, 35, 2, 64, 64, 16, True, True, 0.5, "none", "token_major"),
        (True, 5, 42, 8, 128, 128, 64, True, True, None, "none", "token_major"),
        (True, 5, 19, 4, 128, 64, 16, True, True, 0.125, "none", "grouped_sep"),
        (True, 3, 13, 2, 72, 48, 16, True, True, 0.5, "none", "token_major"),
    ]
    for cfg in configs:
        _run_fused_case(
            cfg, cache_dtype=torch.bfloat16, is_neox=is_neox, cs_dtype=cs_dtype, pos_dtype=pos_dtype, dev=dev
        )


@pytest.mark.parametrize("cache_dtype", [torch.float8_e4m3fn, torch.uint8])
@pytest.mark.parametrize("is_neox", [True, False])
def test_fused_fp8_single_and_grouped_matrix(cache_dtype: torch.dtype, is_neox: bool) -> None:
    torch.manual_seed(7001 + int(is_neox) * 17 + (0 if cache_dtype == torch.float8_e4m3fn else 3))
    dev = torch.device("cuda")
    configs = [
        # (grouped, L, T, H_kv, D, rot_dim, ps, use_norm, use_rope, v_scale, scale_kind, input_kind)
        (False, 1, 23, 2, 64, 64, 16, True, True, None, "none", "qkv_split"),
        (False, 1, 29, 8, 128, 128, 64, True, True, 0.75, "scalar", "qkv_split"),
        (False, 1, 17, 4, 128, 64, 16, True, True, 0.5, "tensor_1", "sep"),
        (False, 1, 15, 2, 64, 32, 16, True, True, -0.5, "tensor_0d", "merged"),
        (False, 1, 13, 2, 128, 66, 16, True, True, 0.25, "scalar", "sep"),
        (False, 1, 13, 2, 72, 48, 16, True, True, 0.5, "tensor_1", "sep"),
        (False, 1, 13, 2, 64, 64, 16, True, False, None, "scalar", "sep"),
        (False, 1, 13, 2, 128, 128, 16, False, True, None, "tensor_1", "sep"),
        (False, 1, 13, 2, 64, 64, 16, False, False, 0.37, "scalar", "sep"),
        (True, 5, 42, 16, 64, 64, 16, True, True, 0.5, "per_layer", "token_major"),   # K3.1P DSpark 5x16x64
        (True, 5, 35, 8, 128, 128, 64, True, True, 0.25, "per_layer", "token_major"),
        (True, 5, 19, 4, 128, 64, 16, True, True, 0.125, "scalar", "grouped_sep"),
        (True, 3, 13, 2, 72, 48, 16, True, True, 0.5, "per_layer", "token_major"),
    ]
    for cfg in configs:
        t, d = cfg[2], cfg[4]
        _run_fused_case(
            cfg,
            cache_dtype=cache_dtype,
            is_neox=is_neox,
            cs_dtype=torch.bfloat16 if (t % 3 == 0) else torch.float32,
            pos_dtype=torch.int32 if (d == 64) else torch.int64,
            dev=dev,
        )


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fused_unaligned_offset_and_partial_tail(cache_dtype: torch.dtype) -> None:
    is_fp8 = cache_dtype != torch.bfloat16
    torch.manual_seed(3099 + int(is_fp8))
    dev = torch.device("cuda")
    t, h_kv, d, rot_dim, ps, num_blocks = 13, 2, 64, 32, 16, 4
    raw_k = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
    raw_v = torch.randn((t, h_kv, d + 3), dtype=torch.bfloat16, device=dev)
    k, v = raw_k[:, :, 1 : 1 + d], raw_v[:, :, 1 : 1 + d]
    raw_c = _alloc_cache((num_blocks, 2, ps, h_kv, d + 3), cache_dtype, dev)
    raw_c_ref = raw_c.clone()
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)
    pos = torch.arange(t, dtype=torch.int32, device=dev)
    w = torch.randn((d,), dtype=torch.bfloat16, device=dev)
    cs = _make_cos_sin_cache(64, rot_dim, torch.float32, dev)
    s_kw: dict[str, Any] = {"k_cache_scale": 0.75, "v_cache_scale": 1.25} if is_fp8 else {}

    paged_kv_cache_insert(
        k, v, raw_c[..., 1 : 1 + d], slots,
        k_norm_weight=w, rms_norm_eps=1e-6, positions=pos, cos_sin_cache=cs, is_neox=True, v_scale=0.5, **s_kw,
    )
    paged_kv_cache_insert_ref(
        k, v, raw_c_ref[..., 1 : 1 + d], slots,
        k_norm_weight=w, rms_norm_eps=1e-6, positions=pos, cos_sin_cache=cs, is_neox=True, v_scale=0.5, **s_kw,
    )
    raw_u = raw_c.view(torch.uint8) if is_fp8 else raw_c
    ref_u = raw_c_ref.view(torch.uint8) if is_fp8 else raw_c_ref
    assert torch.equal(raw_u[..., :1], ref_u[..., :1])
    assert torch.equal(raw_u[..., 1 + d :], ref_u[..., 1 + d :])
    if is_fp8:
        _assert_fp8_equal(raw_c[:, 1, ..., 1 : 1 + d], raw_c_ref[:, 1, ..., 1 : 1 + d], label="fp8_1b_fused.V")
        _assert_fp8_within_1ulp(raw_c[:, 0, ..., 1 : 1 + d], raw_c_ref[:, 0, ..., 1 : 1 + d], label="fp8_1b_fused.K")
    else:
        _assert_close(raw_c[..., 1 : 1 + d], raw_c_ref[..., 1 : 1 + d], atol=2.5e-2, rtol=2.0e-2, label="2B_fused")


@pytest.mark.parametrize(
    "cache_dtype,h_kv,d",
    [(torch.bfloat16, 4, 128), (torch.float8_e4m3fn, 16, 64)],
)
def test_fused_parity_with_unfused_rmsnorm_and_rope(
    cache_dtype: torch.dtype, h_kv: int, d: int
) -> None:
    """Verify fused Context KV matches unfused `rmsnorm` + `rotary_embedding` + `v.mul_` + copy insert."""
    from laoyao_ops.kernels.ref.basic import rmsnorm_ref
    from laoyao_ops.kernels.ref.rope import rotary_embedding_ref

    is_fp8 = cache_dtype != torch.bfloat16
    torch.manual_seed(3141 + int(is_fp8))
    dev = torch.device("cuda")
    t, l_cnt, ps, num_blocks = 35, 5, 16, 8
    kv = torch.randn((t, l_cnt, 2, h_kv, d), dtype=torch.bfloat16, device=dev) * (2.0 if is_fp8 else 1.0)
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)
    pos = torch.randint(0, 256, (t,), dtype=torch.int32, device=dev)
    pos[0] = -1
    w = torch.randn((l_cnt, d), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    cs = _make_cos_sin_cache(256, d, torch.float32, dev)
    s_kw: dict[str, Any] = {}
    if is_fp8:
        s_kw = {
            "k_cache_scale": torch.tensor([0.4, 0.7, 1.0, 1.3, 2.0], dtype=torch.float32, device=dev),
            "v_cache_scale": torch.tensor([1.8, 1.1, 0.9, 0.5, 1.4], dtype=torch.float32, device=dev),
        }

    cache_fused = torch.zeros((l_cnt, num_blocks, 2, ps, h_kv, d), dtype=cache_dtype, device=dev)
    paged_kv_cache_insert(
        kv=kv, kv_cache=cache_fused, slot_mapping=slots,
        k_norm_weight=w, rms_norm_eps=1e-6, positions=pos, cos_sin_cache=cs, is_neox=True, v_scale=0.5, **s_kw,
    )

    all_k = kv[:, :, 0].permute(1, 0, 2, 3).contiguous()
    all_v = kv[:, :, 1].permute(1, 0, 2, 3).contiguous()
    all_v.mul_(0.5)
    k_proc = torch.empty_like(all_k)
    for li in range(l_cnt):
        kn = rmsnorm_ref(all_k[li], w[li], eps=1e-6)
        kr, _ = rotary_embedding_ref(pos, kn, None, cs, is_neox_style=True)
        k_proc[li].copy_(kr)

    cache_unfused = torch.zeros_like(cache_fused)
    paged_kv_cache_insert(k_proc, all_v, cache_unfused, slots, **s_kw)

    _assert_cache_equal(cache_fused[:, :, 1], cache_unfused[:, :, 1], cache_dtype, "fused_vs_unfused.V")
    if is_fp8:
        _assert_fp8_within_1ulp(cache_fused[:, :, 0], cache_unfused[:, :, 0], label="fp8_fused_vs_unfused.K")
    else:
        _assert_close(cache_fused[:, :, 0], cache_unfused[:, :, 0], atol=2.5e-2, rtol=2.0e-2, label="fused_vs_unfused.K")


# ---------------------------------------------------------------------------
# 4. CUDA Graph Capture & Mutated Replay (BF16 & FP8 with Mutated Scale Tensors)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_fp8", [False, True])
def test_cuda_graph_capture_and_replay(is_fp8: bool) -> None:
    torch.manual_seed(4040 + int(is_fp8))
    dev = torch.device("cuda")
    t, h_q, h_kv, d, ps, num_blocks, l_cnt = 56, 16, (16 if is_fp8 else 2), 64, 16, 10, 5
    copy_dtype = torch.float8_e4m3fn if is_fp8 else torch.bfloat16
    fused_dtype = torch.uint8 if is_fp8 else torch.bfloat16

    qkv = torch.randn((t, (h_q + 2 * h_kv) * d), dtype=torch.bfloat16, device=dev) * (2.0 if is_fp8 else 1.0)
    k = qkv[:, h_q * d : (h_q + h_kv) * d].view(t, h_kv, d)
    v = qkv[:, (h_q + h_kv) * d :].view(t, h_kv, d)
    cache_copy = torch.zeros((num_blocks, 2, ps, h_kv, d), dtype=copy_dtype, device=dev)
    slots = _make_unique_slots(t, num_blocks * ps, torch.int32, dev)

    kv_ctx = torch.randn((t, l_cnt, 2, h_kv, d), dtype=torch.bfloat16, device=dev) * (2.0 if is_fp8 else 1.0)
    cache_fused = torch.zeros((l_cnt, num_blocks, 2, ps, h_kv, d), dtype=fused_dtype, device=dev)
    k_norm_w = torch.randn((l_cnt, d), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    pos = torch.randint(0, 256, (t,), dtype=torch.int32, device=dev)
    pos[0] = -1
    cos_sin = _make_cos_sin_cache(256, d, torch.float32, dev)

    copy_s_kw: dict[str, Any] = {}
    fused_s_kw: dict[str, Any] = {}
    if is_fp8:
        ks_1 = torch.tensor([0.75], dtype=torch.float32, device=dev)
        vs_1 = torch.tensor([1.25], dtype=torch.float32, device=dev)
        ks_l = torch.tensor([0.5, 0.8, 1.0, 1.2, 1.6], dtype=torch.float32, device=dev)
        vs_l = torch.tensor([1.5, 1.1, 0.9, 0.7, 0.4], dtype=torch.float32, device=dev)
        copy_s_kw = {"k_cache_scale": ks_1, "v_cache_scale": vs_1}
        fused_s_kw = {"k_cache_scale": ks_l, "v_cache_scale": vs_l}

    def run_step(fn: Any, c_copy: torch.Tensor, c_fused: torch.Tensor) -> None:
        fn(k, v, c_copy, slots, **copy_s_kw)
        fn(
            kv=kv_ctx, kv_cache=c_fused, slot_mapping=slots,
            k_norm_weight=k_norm_w, rms_norm_eps=1e-6, positions=pos, cos_sin_cache=cos_sin,
            is_neox=True, v_scale=0.5, **fused_s_kw,
        )

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        run_step(paged_kv_cache_insert, cache_copy, cache_fused)
    torch.cuda.current_stream(dev).wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_step(paged_kv_cache_insert, cache_copy, cache_fused)

    # Mutate all inputs (including in-place GPU scale tensors for FP8), reset caches, replay!
    qkv.normal_().mul_(2.0 if is_fp8 else 1.0)
    kv_ctx.normal_().mul_(2.0 if is_fp8 else 1.0)
    if is_fp8:
        ks_1.fill_(1.8)
        vs_1.fill_(0.4)
        ks_l.copy_(torch.tensor([1.9, 1.3, 0.6, 0.9, 2.2], dtype=torch.float32, device=dev))
        vs_l.copy_(torch.tensor([0.35, 0.75, 1.4, 1.8, 0.9], dtype=torch.float32, device=dev))
    slots.copy_(_make_unique_slots(t, num_blocks * ps, torch.int32, dev, seed_offset=5))
    pos.copy_(torch.randint(0, 256, (t,), dtype=torch.int32, device=dev))
    pos[3] = -1
    (cache_copy.view(torch.uint8) if is_fp8 else cache_copy).zero_()
    cache_fused.zero_()

    cache_copy_ref = cache_copy.clone()
    cache_fused_ref = cache_fused.clone()

    g.replay()
    torch.cuda.synchronize(dev)

    run_step(paged_kv_cache_insert_ref, cache_copy_ref, cache_fused_ref)
    _assert_cache_equal(cache_copy, cache_copy_ref, copy_dtype, f"graph_copy(fp8={is_fp8})")
    if is_fp8:
        _assert_fp8_equal(cache_fused[:, :, 1], cache_fused_ref[:, :, 1], label="fp8_graph_fused.V")
        _assert_fp8_within_1ulp(cache_fused[:, :, 0], cache_fused_ref[:, :, 0], label="fp8_graph_fused.K")
    else:
        _assert_close(cache_fused, cache_fused_ref, atol=2.5e-2, rtol=2.0e-2, label="bf16_graph_fused")


# ---------------------------------------------------------------------------
# 5. Empty Batches, Strict Fail-Fast Contract Checks (BF16 & FP8) & Zero-Cutlass Check
# ---------------------------------------------------------------------------


def test_empty_batches_and_fail_fast() -> None:
    dev = torch.device("cuda")
    cache_bf16 = torch.zeros((4, 2, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    cache_fp8 = torch.zeros((4, 2, 16, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
    k0 = torch.empty((0, 2, 64), dtype=torch.bfloat16, device=dev)
    v0 = torch.empty((0, 2, 64), dtype=torch.bfloat16, device=dev)
    s0 = torch.empty((0,), dtype=torch.int32, device=dev)
    w = torch.ones((64,), dtype=torch.bfloat16, device=dev)
    p0 = torch.empty((0,), dtype=torch.int32, device=dev)
    cs = _make_cos_sin_cache(16, 64, torch.float32, dev)
    s4 = torch.zeros((4,), dtype=torch.int32, device=dev)

    # Empty batches: T == 0 and L == 0 for both BF16 & FP8 (copy & fused)
    paged_kv_cache_insert(k0, v0, cache_bf16, s0)
    paged_kv_cache_insert(k0, v0, cache_bf16, s0, k_norm_weight=w, positions=p0, cos_sin_cache=cs, v_scale=0.5)
    paged_kv_cache_insert(k0, v0, cache_fp8, s0, k_cache_scale=0.5, v_cache_scale=1.0)
    paged_kv_cache_insert(k0, v0, cache_fp8, s0, k_norm_weight=w, v_scale=0.5, k_cache_scale=0.5)

    kv_l0 = torch.empty((4, 0, 2, 2, 64), dtype=torch.bfloat16, device=dev)
    paged_kv_cache_insert(kv=kv_l0, kv_cache=torch.empty((0, 4, 2, 16, 2, 64), dtype=torch.bfloat16, device=dev), slot_mapping=s4)
    paged_kv_cache_insert(
        kv=kv_l0,
        kv_cache=torch.empty((0, 4, 2, 16, 2, 64), dtype=torch.float8_e4m3fn, device=dev),
        slot_mapping=s4,
        k_cache_scale=torch.empty((0,), dtype=torch.float32, device=dev),
    )

    k = torch.randn((4, 2, 64), dtype=torch.bfloat16, device=dev)
    v = torch.randn((4, 2, 64), dtype=torch.bfloat16, device=dev)
    kv = torch.randn((4, 2, 2, 64), dtype=torch.bfloat16, device=dev)
    kc_bf16 = torch.zeros((4, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    vc_bf16 = torch.zeros((4, 16, 2, 64), dtype=torch.bfloat16, device=dev)
    kc_fp8 = torch.zeros((4, 16, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
    vc_u8 = torch.zeros((4, 16, 2, 64), dtype=torch.uint8, device=dev)
    p4 = torch.arange(4, dtype=torch.int32, device=dev)
    kv_g = torch.randn((4, 5, 2, 2, 64), dtype=torch.bfloat16, device=dev)
    c_g = torch.zeros((5, 4, 2, 16, 2, 64), dtype=torch.float8_e4m3fn, device=dev)

    invalid_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        # Ambiguous / missing inputs or caches
        ((k, v, cache_bf16, s4), {"kv": kv}),
        ((k, None, cache_bf16, s4), {}),
        ((k, v, cache_bf16, s4), {"k_cache": kc_bf16, "v_cache": vc_bf16}),
        ((k, v, None, s4), {"k_cache": kc_bf16}),
        ((k, v, cache_bf16, None), {}),
        # D % 8 != 0
        ((torch.randn((4, 2, 60), dtype=torch.bfloat16, device=dev),
          torch.randn((4, 2, 60), dtype=torch.bfloat16, device=dev),
          torch.zeros((4, 2, 16, 2, 60), dtype=torch.bfloat16, device=dev), s4), {}),
        # Wrong dtype / CPU / unsupported cache dtype / mismatched k_cache & v_cache dtype
        ((k.float(), v.float(), cache_bf16, s4), {}),
        ((k.cpu(), v.cpu(), cache_bf16.cpu(), s4.cpu()), {}),
        ((k, v, cache_bf16, s4.to(torch.int16)), {}),
        ((k, v, cache_bf16.half(), s4), {}),
        ((k, v), {"slot_mapping": s4, "k_cache": kc_fp8, "v_cache": vc_u8}),
        ((k, v), {"slot_mapping": s4, "k_cache": kc_fp8, "v_cache": vc_bf16}),
        # Mismatched page_size / invalid block_stride / fused arg violations
        ((k, v, cache_bf16, s4), {"page_size": 64}),
        ((k, v, cache_bf16, s4), {"block_stride": -1}),
        ((k, v, cache_bf16, s4), {"positions": p4}),
        ((k, v, cache_bf16, s4), {"cos_sin_cache": cs}),
        ((k, v, cache_bf16, s4), {"k_norm_weight": torch.ones((1, 64), dtype=torch.bfloat16, device=dev)}),
        ((k, v, cache_bf16, s4), {"v_scale": float("nan")}),
        ((k, v, cache_bf16, s4), {"v_scale": True}),
        ((k, v, cache_bf16, s4), {"positions": p4, "cos_sin_cache": _make_cos_sin_cache(16, 128, torch.float32, dev)}),
        # Reject k_cache_scale / v_cache_scale with BF16 cache (even on empty batch!)
        ((k, v, cache_bf16, s4), {"k_cache_scale": 1.0}),
        ((k, v, cache_bf16, s4), {"v_cache_scale": 0.5}),
        ((k0, v0, cache_bf16, s0), {"k_cache_scale": 1.0}),
        # Invalid tensor scales (CPU, wrong dtype, non-contiguous, wrong shapes)
        ((k, v, cache_fp8, s4), {"k_cache_scale": torch.tensor([1.0], dtype=torch.float32)}),
        ((k, v, cache_fp8, s4), {"k_cache_scale": torch.tensor([1.0], dtype=torch.bfloat16, device=dev)}),
        ((k, v, cache_fp8, s4), {"k_cache_scale": torch.ones((4,), dtype=torch.float32, device=dev)[::2]}),
        ((k, v, cache_fp8, s4), {"k_cache_scale": torch.ones((2,), dtype=torch.float32, device=dev)}),
        ((k, v, cache_fp8, s4), {"v_cache_scale": torch.ones((1, 1), dtype=torch.float32, device=dev)}),
        ((), {"kv": kv_g, "kv_cache": c_g, "slot_mapping": s4, "k_cache_scale": torch.ones((3,), dtype=torch.float32, device=dev)}),
    ]
    for args, kwargs in invalid_calls:
        with pytest.raises(ValueError):
            paged_kv_cache_insert(*args, **kwargs)

    # Reject invalid scalar scales (0, negative, NaN, inf, bool, subnormal/overflow, string)
    for bad_s in (0.0, -1.0, float("nan"), float("inf"), -float("inf"), True, 1e-45, 1e39, "1.0"):
        with pytest.raises(ValueError):
            paged_kv_cache_insert(k, v, cache_fp8, s4, k_cache_scale=bad_s)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            paged_kv_cache_insert(k, v, cache_fp8, s4, v_cache_scale=bad_s)  # type: ignore[arg-type]

    assert "cutlass" not in sys.modules, "paged_kv_cache_insert must NOT import cutlass at runtime"
