"""GPU E2E verification suite for Sparse MLA Forward Core (Plain FP8 576B & BF16 1152B).

Covers:
1. Plain FP8 (`576B`, `sparse_mla_fwd_fp8`) and BF16 (`1152B`, `sparse_mla_fwd_bf16`) across:
   - Native `H=96` (3 x BH=32, zero head-padding!) and general `H in {12, 16, 48, 96}`.
   - Dynamic `T in {0, 1, 6, 17, 64, 256}` (Split-KV decode/verify and S=1 no-split prefill).
   - `K_topk in {64, 512, 2048}`.
   - `valid_counts` including `0, 1, 13, 2048`, `valid_counts=None`, and scattered `-1`s (including all-`-1` rows).
   - Custom `block_stride_bytes` (packed `[MLA | Indexer]` strided KV pool views) & `block_stride_rows`.
   - Static FP32 GPU `[1]` / `()` `q_scale` & `k_scale`, `return_lse=True`, preallocated `out=` / `out_lse=`.
2. CUDA Graph capture + mutated replay (including `q_scale`/`k_scale`/`valid_counts` mutation and
   `clear_workspaces()` + `torch.cuda.empty_cache()` UAF verification) for both FP8 and BF16.
3. Reference cross-consistency (`sparse_mla_fwd_ref` vs `dense_mla_fwd_ref` vs `merge_attn_states_ref`
   across `BF16`, `FP8_E4M3`, and `FP8_DS_MLA`).
4. Fail-fast contract checks, AOT spec validation, and zero-`cutlass` runtime import check.
"""

from __future__ import annotations

import sys

import torch

from laoyao_ops import KVCacheFormat, aot_status, sparse_mla_fwd_bf16, sparse_mla_fwd_fp8
from laoyao_ops._core.workspace import clear_workspaces
from laoyao_ops.kernels.ref.mla_attn import (
    dense_mla_fwd_ref,
    merge_attn_states_ref,
    sparse_mla_fwd_ref,
)
from laoyao_ops.kernels.sm100.mla_dsa import (
    get_sparse_mla_bf16_aot_specs,
    get_sparse_mla_fp8_aot_specs,
    sparse_mla_bf16_workspace_bytes,
    sparse_mla_fp8_workspace_bytes,
)

_HEAD_DIM = 576
_LATENT_DIM = 512
_SM_SCALE = 192.0 ** -0.5


def _assert_raises(exc_type: type[BaseException], fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} (fail-fast)")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-12)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        return 1.0
    return torch.nn.functional.cosine_similarity(af, bf, dim=0).item()


def _check_out_and_lse(
    got_out: torch.Tensor,
    got_lse: torch.Tensor,
    ref_out: torch.Tensor,
    ref_lse: torch.Tensor,
    *,
    is_fp8: bool,
    label: str,
) -> None:
    assert got_out.shape == ref_out.shape and got_out.dtype == torch.bfloat16, f"{label}: bad out shape/dtype"
    assert got_lse.shape == ref_lse.shape and got_lse.dtype == torch.float32, f"{label}: bad lse shape/dtype"
    if got_out.numel() == 0:
        return

    empty_mask = torch.isneginf(ref_lse)  # [T, H]
    if bool(empty_mask.any().item()):
        assert torch.isneginf(got_lse[empty_mask]).all(), f"{label}: empty row LSE not -inf"
        assert (got_out[empty_mask] == 0).all(), f"{label}: empty row output not exact 0.0"

    valid_mask = ~empty_mask
    if bool(valid_mask.any().item()):
        go = got_out[valid_mask]
        ro = ref_out[valid_mask]
        gl = got_lse[valid_mask]
        rl = ref_lse[valid_mask]
        assert torch.isfinite(go).all() and torch.isfinite(gl).all(), f"{label}: non-finite valid output/lse"

        cos = _cos_sim(go, ro)
        rel = _rel_l2(go, ro)
        lse_err = (gl - rl).abs().max().item()
        cos_min = 0.999 if is_fp8 else 0.9998
        rel_max = 3.5e-2 if is_fp8 else 5.0e-3
        lse_max = 8.0e-3 if is_fp8 else 3.0e-3
        assert cos >= cos_min, f"{label}: cos={cos:.6f} < {cos_min}"
        assert rel <= rel_max, f"{label}: rel_l2={rel:.6f} > {rel_max}"
        assert lse_err <= lse_max, f"{label}: lse_err={lse_err:.6f} > {lse_max}"


def _make_fp8_inputs(
    num_tokens: int,
    num_heads: int,
    topk: int,
    num_blocks: int,
    block_size: int,
    dev: torch.device,
    *,
    packed_extra_bytes_per_block: int = 0,
    kv_as_u8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_f32 = torch.randn((num_tokens, num_heads, _HEAD_DIM), dtype=torch.float32, device=dev) * 0.5
    q_fp8 = q_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    mla_block_bytes = block_size * _HEAD_DIM
    if packed_extra_bytes_per_block > 0:
        stride_bytes = mla_block_bytes + packed_extra_bytes_per_block
        pool = torch.randint(0, 255, (num_blocks, stride_bytes), dtype=torch.uint8, device=dev)
        kv_vals = (
            (torch.randn((num_blocks, block_size, _HEAD_DIM), dtype=torch.float32, device=dev) * 0.5)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        pool[:, :mla_block_bytes].copy_(kv_vals.reshape(num_blocks, mla_block_bytes))
        kv_u8 = pool.as_strided((num_blocks, block_size, _HEAD_DIM), (stride_bytes, _HEAD_DIM, 1))
        kv = kv_u8 if kv_as_u8 else kv_u8.view(torch.float8_e4m3fn)
    else:
        kv_fp8 = (
            (torch.randn((num_blocks, block_size, _HEAD_DIM), dtype=torch.float32, device=dev) * 0.5)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        kv = kv_fp8.view(torch.uint8) if kv_as_u8 else kv_fp8

    # Block 0 reserved as padding sink (valid indices start at block 1 = block_size).
    low_id = block_size if num_blocks > 1 else 0
    high_id = num_blocks * block_size
    physical_topk = torch.randint(low_id, high_id, (num_tokens, topk), dtype=torch.int32, device=dev)
    return q_fp8, kv, physical_topk


def _make_bf16_inputs(
    num_tokens: int,
    num_heads: int,
    topk: int,
    num_blocks: int,
    block_size: int,
    dev: torch.device,
    *,
    packed_extra_elems_per_block: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn((num_tokens, num_heads, _HEAD_DIM), dtype=torch.bfloat16, device=dev) * 0.5

    mla_block_elems = block_size * _HEAD_DIM
    if packed_extra_elems_per_block > 0:
        stride_elems = mla_block_elems + packed_extra_elems_per_block
        pool = torch.randn((num_blocks, stride_elems), dtype=torch.bfloat16, device=dev) * 0.5
        kv = pool.as_strided((num_blocks, block_size, _HEAD_DIM), (stride_elems, _HEAD_DIM, 1))
    else:
        kv = torch.randn((num_blocks, block_size, _HEAD_DIM), dtype=torch.bfloat16, device=dev) * 0.5

    low_id = block_size if num_blocks > 1 else 0
    high_id = num_blocks * block_size
    physical_topk = torch.randint(low_id, high_id, (num_tokens, topk), dtype=torch.int32, device=dev)
    return q, kv, physical_topk


def test_aot_specs_and_workspace() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    fp8_specs = get_sparse_mla_fp8_aot_specs()
    bf16_specs = get_sparse_mla_bf16_aot_specs()
    assert len(fp8_specs) == 1 and fp8_specs[0].manifest_key == "sparse_mla_fwd[kv_format=fp8_e4m3]"
    assert len(bf16_specs) == 1 and bf16_specs[0].manifest_key == "sparse_mla_fwd[kv_format=bf16]"
    assert fp8_specs[0].symbol_name != bf16_specs[0].symbol_name

    # Surgical Tail-Split workspace contract (sm_count=148, H=96, K=2048):
    #   - Exact full-wave / large-T prefill (T=0, 148, 288, 4096) -> 0 bytes (unsplit)
    #   - Decode & wave-cliff partial tails (T=1, 6, 160, 192, 512) -> >0 bytes (L2-hot tail-split)
    assert sparse_mla_fp8_workspace_bytes(0, 96, 2048, sm_count=148) == 0
    assert sparse_mla_fp8_workspace_bytes(1, 96, 2048, sm_count=148) > 0
    assert sparse_mla_fp8_workspace_bytes(6, 96, 2048, sm_count=148) > 0
    assert sparse_mla_fp8_workspace_bytes(148, 96, 2048, sm_count=148) == 0
    assert sparse_mla_fp8_workspace_bytes(160, 96, 2048, sm_count=148) > 0
    assert sparse_mla_fp8_workspace_bytes(192, 96, 2048, sm_count=148) > 0
    assert sparse_mla_fp8_workspace_bytes(256, 96, 2048, sm_count=148) == 0
    assert sparse_mla_fp8_workspace_bytes(288, 96, 2048, sm_count=148) == 0
    assert sparse_mla_fp8_workspace_bytes(512, 96, 2048, sm_count=148) > 0
    assert sparse_mla_fp8_workspace_bytes(4096, 96, 2048, sm_count=148) == 0

    assert sparse_mla_bf16_workspace_bytes(0, 96, 2048, sm_count=148) == 0
    assert sparse_mla_bf16_workspace_bytes(1, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(6, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(96, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(128, 96, 2048, sm_count=148) == 0
    assert sparse_mla_bf16_workspace_bytes(148, 96, 2048, sm_count=148) == 0
    assert sparse_mla_bf16_workspace_bytes(160, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(192, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(224, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(256, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(288, 96, 2048, sm_count=148) == 0
    assert sparse_mla_bf16_workspace_bytes(384, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(512, 96, 2048, sm_count=148) > 0
    assert sparse_mla_bf16_workspace_bytes(4096, 96, 2048, sm_count=148) == 0
    print("[PASS] test_aot_specs_and_workspace")


def test_reference_cross_consistency() -> None:
    """Verify sparse_mla_fwd_ref == dense_mla_fwd_ref == merge_attn_states_ref across all 3 formats."""
    torch.manual_seed(1100)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_size = 64
    num_blocks = 8
    h = 16
    kv_len = 150
    q_len = 4
    block_table = torch.tensor([[3, 1, 5, 0]], dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=dev)

    # Build equivalent causal physical_topk for the 4 queries
    topk = 160
    physical_topk = torch.full((q_len, topk), -1, dtype=torch.int32, device=dev)
    valid_counts = torch.empty((q_len,), dtype=torch.int32, device=dev)
    for qi in range(q_len):
        end_pos = kv_len - q_len + qi + 1
        valid_counts[qi] = end_pos
        for pos in range(end_pos):
            physical_topk[qi, pos] = int(block_table[0, pos // block_size].item()) * block_size + (pos % block_size)

    # 1. BF16
    q_bf16 = torch.randn((q_len, h, _HEAD_DIM), dtype=torch.bfloat16, device=dev) * 0.4
    kv_bf16 = torch.randn((num_blocks, block_size, _HEAD_DIM), dtype=torch.bfloat16, device=dev) * 0.4
    so, sl = sparse_mla_fwd_ref(
        q_bf16, kv_bf16, physical_topk, valid_counts=valid_counts, sm_scale=_SM_SCALE, return_lse=True
    )
    do, dl = dense_mla_fwd_ref(
        q_bf16, kv_bf16, block_table, seq_lens, cu_seqlens_q=cu_q, causal=True, sm_scale=_SM_SCALE, return_lse=True
    )
    assert _rel_l2(so, do) < 1e-4 and torch.allclose(so.float(), do.float(), rtol=1e-2, atol=1e-3)
    assert (sl - dl).abs().max().item() < 1e-5

    # 2. FP8_E4M3 with scales + 2-shard merge_attn_states_ref check
    q_fp8 = (q_bf16.float() * 2.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    kv_fp8 = (kv_bf16.float() * 1.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q_sc = torch.tensor([0.5], dtype=torch.float32, device=dev)
    k_sc = torch.tensor([0.6667], dtype=torch.float32, device=dev)
    so_f8, sl_f8 = sparse_mla_fwd_ref(
        q_fp8, kv_fp8, physical_topk, valid_counts=valid_counts,
        sm_scale=_SM_SCALE, q_scale=q_sc, k_scale=k_sc, return_lse=True,
    )
    do_f8, dl_f8 = dense_mla_fwd_ref(
        q_fp8, kv_fp8, block_table, seq_lens, cu_seqlens_q=cu_q, causal=True,
        sm_scale=_SM_SCALE, q_scale=q_sc, k_scale=k_sc, return_lse=True,
    )
    assert _rel_l2(so_f8, do_f8) < 1e-4 and torch.allclose(so_f8.float(), do_f8.float(), rtol=1e-2, atol=1e-3)
    assert (sl_f8 - dl_f8).abs().max().item() < 1e-5

    # Split physical_topk into two shards and merge via merge_attn_states_ref
    mid = 80
    o1, l1 = sparse_mla_fwd_ref(
        q_fp8, kv_fp8, physical_topk[:, :mid], sm_scale=_SM_SCALE, q_scale=q_sc, k_scale=k_sc, return_lse=True
    )
    o2, l2 = sparse_mla_fwd_ref(
        q_fp8, kv_fp8, physical_topk[:, mid:], sm_scale=_SM_SCALE, q_scale=q_sc, k_scale=k_sc, return_lse=True
    )
    mo, ml = merge_attn_states_ref(o1, l1, o2, l2)
    assert _rel_l2(mo, so_f8) < 5e-3 and (ml - sl_f8).abs().max().item() < 1e-4

    # Empty-shard merge identity
    empty_o = torch.zeros_like(o1)
    empty_l = torch.full_like(l1, float("-inf"))
    mo_e, ml_e = merge_attn_states_ref(empty_o, empty_l, empty_o, empty_l)
    assert (mo_e == 0).all() and torch.isneginf(ml_e).all()

    # 3. FP8_DS_MLA (656B/tok)
    raw_ds = torch.empty((num_blocks, block_size, 656), dtype=torch.uint8, device=dev)
    c_q = (torch.randn((num_blocks, block_size, 512), device=dev) * 10.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    sc = (torch.rand((num_blocks, block_size, 4), dtype=torch.float32, device=dev) * 0.5 + 0.1).contiguous()
    kpe = (torch.randn((num_blocks, block_size, 64), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
    raw_ds[..., :512].copy_(c_q.view(torch.uint8))
    raw_ds[..., 512:528].copy_(sc.view(torch.uint8))
    raw_ds[..., 528:656].copy_(kpe.view(torch.uint8))
    so_ds, sl_ds = sparse_mla_fwd_ref(
        q_bf16, raw_ds, physical_topk, valid_counts=valid_counts,
        kv_format=KVCacheFormat.FP8_DS_MLA, sm_scale=_SM_SCALE, return_lse=True,
    )
    do_ds, dl_ds = dense_mla_fwd_ref(
        q_bf16, raw_ds, block_table, seq_lens, cu_seqlens_q=cu_q, causal=True,
        kv_format=KVCacheFormat.FP8_DS_MLA, sm_scale=_SM_SCALE, return_lse=True,
    )
    assert _rel_l2(so_ds, do_ds) < 1e-4 and torch.allclose(so_ds.float(), do_ds.float(), rtol=1e-2, atol=1e-3)
    assert (sl_ds - dl_ds).abs().max().item() < 1e-5
    print("[PASS] test_reference_cross_consistency")


def test_sparse_mla_fp8() -> None:
    torch.manual_seed(1101)
    dev = torch.device("cuda")
    block_size = 64

    # 1. Core shape matrix: H in {12, 16, 48, 96}, T in {0, 1, 6, 17, 64, 256}, K in {64, 512, 2048}
    cases = [
        (0, 96, 2048, False, False),
        (1, 96, 2048, True, False),    # Decode H=96 native (N=96 single-CTA, Split-KV)
        (1, 1, 13, False, False),      # Edge: H=1, short ctx K=13 (N=16 TMA OOB zero-fill)
        (1, 12, 2048, True, False),    # Decode H=12 TP8 (N=16, Split-KV)
        (2, 77, 300, True, False),     # Arbitrary unaligned H=77 (N=96 TMA OOB zero-fill)
        (6, 96, 2048, True, True),     # DSpark-5 verify H=96 + packed pool stride!
        (17, 48, 512, True, False),    # Odd T, H=48 (N=48, zero padding)
        (32, 96, 2048, False, False),  # Batched decode H=96 (4-way Split-KV)
        (64, 16, 64, False, True),     # Small K=64 + packed pool uint8 view
        (4, 128, 512, True, False),    # General H=128 (2 x N=64, zero padding)
        (256, 96, 2048, False, False), # Prefill H=96 (S=1, zero workspace)
    ]
    for t, h, topk, use_vc, packed in cases:
        num_blocks = max(64, (topk // block_size) + 4)
        extra_bytes = block_size * 132 if packed else 0  # Packed [MLA 576B | Indexer 132B] pool!
        q, kv, ptopk = _make_fp8_inputs(
            t, h, topk, num_blocks, block_size, dev,
            packed_extra_bytes_per_block=extra_bytes,
            kv_as_u8=packed,
        )
        vc = None
        if use_vc and t > 0:
            vc = torch.full((t,), topk, dtype=torch.int32, device=dev)
            if t >= 1:
                vc[0] = min(13, topk)
            if t >= 2:
                vc[1] = 0
            if t >= 3:
                vc[2] = 1
            if t >= 4:
                vc[3] = min(2048, topk)
            if t >= 5:
                # Scattered -1s inside valid prefix
                ptopk[4, ::3] = -1
            if t >= 6:
                # All -1s despite non-zero valid_count
                ptopk[5, :] = -1
        elif t > 0:
            # Also exercise scattered -1s when valid_counts is None
            ptopk[0, ::5] = -1
            if t >= 2:
                ptopk[1, :] = -1

        q_scale = torch.tensor([0.37], dtype=torch.float32, device=dev)
        k_scale = torch.tensor(1.85, dtype=torch.float32, device=dev)  # 0D tensor

        got_out, got_lse = sparse_mla_fwd_fp8(
            q, kv, ptopk,
            valid_counts=vc,
            sm_scale=_SM_SCALE,
            q_scale=q_scale,
            k_scale=k_scale,
            block_size=block_size,
            return_lse=True,
        )
        ref_out, ref_lse = sparse_mla_fwd_ref(
            q, kv, ptopk,
            valid_counts=vc,
            sm_scale=_SM_SCALE,
            q_scale=q_scale,
            k_scale=k_scale,
            kv_format=KVCacheFormat.FP8_E4M3,
            block_size=block_size,
            return_lse=True,
        )
        _check_out_and_lse(
            got_out, got_lse, ref_out, ref_lse,
            is_fp8=True,
            label=f"fp8 T={t} H={h} K={topk} vc={use_vc} packed={packed}",
        )

    # 2. Custom non-pow2 block_stride_rows (linear_kv=0) + return_lse=False + None scales
    t, h, topk = 8, 96, 512
    bsr = 80  # larger than block_size=64, non-pow2, and non-linear stride (extra != 16*576)
    num_blocks = 32
    q, kv, _ = _make_fp8_inputs(
        t, h, topk, num_blocks, block_size, dev, packed_extra_bytes_per_block=16 * _HEAD_DIM + 256
    )
    blk_ids = torch.randint(1, num_blocks, (t, topk), dtype=torch.int32, device=dev)
    tok_offs = torch.randint(0, block_size, (t, topk), dtype=torch.int32, device=dev)
    ptopk = blk_ids * bsr + tok_offs
    out_only = sparse_mla_fwd_fp8(q, kv, ptopk, block_size=block_size, block_stride_rows=bsr, return_lse=False)
    ref_only = sparse_mla_fwd_ref(
        q, kv, ptopk, kv_format=KVCacheFormat.FP8_E4M3, block_size=block_size, block_stride_rows=bsr, return_lse=False
    )
    assert _cos_sim(out_only, ref_only) >= 0.999 and _rel_l2(out_only, ref_only) <= 3.5e-2

    # 3. Persistent multi-wave Prefill stress (T=320 > 148 SMs, H=96, K=2048):
    #    - Mixed odd/even num_chunks + empty tokens (verifies continuous cross-token kv_seq/qk_seq parity)
    #    - Late-chunk huge logit spikes on even & odd chunks (verifies lazy-max bar.red.or slow-path TMEM rescale)
    #    - Chunk-0 all-invalid (-1) followed by valid late chunks (verifies -inf -> finite transition)
    t_p, h_p, k_p = 320, 96, 2048
    q_p, kv_p, ptopk_p = _make_fp8_inputs(t_p, h_p, k_p, 64, block_size, dev)
    # Plant a high-alignment key at slot 65 (block 1, off 1) and spike tokens into even (c=4) and odd (c=5) chunks
    kv_hot = (q_p[0, 0].float() * 4.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    kv_p[1, 1].copy_(kv_hot)
    q_p[2, :].copy_(kv_hot)  # strong match when hitting (1, 1) -> huge >+10 log2 jump!
    q_p[3, :].copy_(kv_hot)
    ptopk_p[2, 4 * 128 + 17] = 65  # even chunk c=4
    ptopk_p[3, 5 * 128 + 91] = 65  # odd chunk c=5
    ptopk_p[4, :256] = -1          # chunks 0..1 all invalid, chunks 2..15 valid!
    vc_p = torch.full((t_p,), k_p, dtype=torch.int32, device=dev)
    vc_p[0] = 0                    # empty token on SM 0 wave 0
    vc_p[1] = 2 * 128 + 19         # odd num_chunks = 3
    vc_p[149] = 1 * 128            # odd num_chunks = 1 on wave 1
    vc_p[150] = 0                  # empty token on wave 1
    got_p, lse_p = sparse_mla_fwd_fp8(
        q_p, kv_p, ptopk_p, valid_counts=vc_p, sm_scale=_SM_SCALE, block_size=block_size, return_lse=True
    )
    ref_p, r_lse_p = sparse_mla_fwd_ref(
        q_p, kv_p, ptopk_p, valid_counts=vc_p, sm_scale=_SM_SCALE,
        kv_format=KVCacheFormat.FP8_E4M3, block_size=block_size, return_lse=True,
    )
    _check_out_and_lse(got_p, lse_p, ref_p, r_lse_p, is_fp8=True, label="fp8 persistent multi-wave rescale stress")
    print("[PASS] test_sparse_mla_fp8")


def test_sparse_mla_bf16() -> None:
    torch.manual_seed(1102)
    dev = torch.device("cuda")
    block_size = 64

    cases = [
        (0, 96, 2048, False, False),
        (1, 96, 2048, True, False),    # Decode H=96 native (N=96 single-CTA, Split-KV)
        (1, 1, 13, False, False),      # Edge: H=1, short ctx K=13 (N=16 TMA OOB zero-fill)
        (1, 12, 2048, True, False),    # Decode H=12 TP8 (N=16, Split-KV)
        (2, 77, 300, True, False),     # Arbitrary unaligned H=77 (N=96 TMA OOB zero-fill)
        (6, 96, 2048, True, True),     # DSpark-5 verify H=96 + packed pool stride!
        (17, 48, 512, True, False),    # Odd T, H=48 (N=48, zero padding)
        (32, 96, 2048, False, False),  # Batched decode H=96 (4-way Split-KV)
        (64, 16, 64, False, True),     # Small K=64 + packed pool
        (4, 128, 512, True, False),    # General H=128 (2 x N=64, zero padding)
        (256, 96, 2048, False, False), # Prefill H=96 (S=1, zero workspace)
    ]
    for t, h, topk, use_vc, packed in cases:
        num_blocks = max(64, (topk // block_size) + 4)
        extra_elems = block_size * 128 if packed else 0
        q, kv, ptopk = _make_bf16_inputs(
            t, h, topk, num_blocks, block_size, dev,
            packed_extra_elems_per_block=extra_elems,
        )
        vc = None
        if use_vc and t > 0:
            vc = torch.full((t,), topk, dtype=torch.int32, device=dev)
            if t >= 1:
                vc[0] = min(13, topk)
            if t >= 2:
                vc[1] = 0
            if t >= 3:
                vc[2] = 1
            if t >= 4:
                vc[3] = min(2048, topk)
            if t >= 5:
                ptopk[4, ::3] = -1
            if t >= 6:
                ptopk[5, :] = -1
        elif t > 0:
            ptopk[0, ::5] = -1
            if t >= 2:
                ptopk[1, :] = -1

        got_out, got_lse = sparse_mla_fwd_bf16(
            q, kv, ptopk,
            valid_counts=vc,
            sm_scale=_SM_SCALE,
            block_size=block_size,
            return_lse=True,
        )
        ref_out, ref_lse = sparse_mla_fwd_ref(
            q, kv, ptopk,
            valid_counts=vc,
            sm_scale=_SM_SCALE,
            kv_format=KVCacheFormat.BF16,
            block_size=block_size,
            return_lse=True,
        )
        _check_out_and_lse(
            got_out, got_lse, ref_out, ref_lse,
            is_fp8=False,
            label=f"bf16 T={t} H={h} K={topk} vc={use_vc} packed={packed}",
        )

    # Non-pow2 block_stride_rows (linear_kv=0) + return_lse=False
    t, h, topk = 8, 96, 512
    bsr = 80
    num_blocks = 32
    q, kv, _ = _make_bf16_inputs(
        t, h, topk, num_blocks, block_size, dev, packed_extra_elems_per_block=16 * _HEAD_DIM + 128
    )
    blk_ids = torch.randint(1, num_blocks, (t, topk), dtype=torch.int32, device=dev)
    tok_offs = torch.randint(0, block_size, (t, topk), dtype=torch.int32, device=dev)
    ptopk = blk_ids * bsr + tok_offs
    out_only = sparse_mla_fwd_bf16(q, kv, ptopk, block_size=block_size, block_stride_rows=bsr, return_lse=False)
    ref_only = sparse_mla_fwd_ref(
        q, kv, ptopk, kv_format=KVCacheFormat.BF16, block_size=block_size, block_stride_rows=bsr, return_lse=False
    )
    assert _cos_sim(out_only, ref_only) >= 0.9998 and _rel_l2(out_only, ref_only) <= 5.0e-3
    print("[PASS] test_sparse_mla_bf16")


def test_wave_cliff_tail_split() -> None:
    """Verify Surgical Tail-Split across 148-SM wave cliffs, mixed valid_counts, all--1 rows, and H=128."""
    torch.manual_seed(1104)
    dev = torch.device("cuda")
    block_size = 64
    num_blocks = 48

    # Covers Way-1 3-part boundary (T=75), Way-1 (T=96, 224), 1-token tail (T=149),
    # flagship Way-2 cliffs (T=160, 192), unsplit 2-wave (T=288), and multi-head-block H=128 (T=192).
    cliff_cases = [
        (75, 96, 2048),
        (96, 96, 2048),
        (149, 96, 2048),
        (160, 96, 2048),
        (192, 96, 2048),
        (224, 96, 2048),
        (288, 96, 2048),
        (192, 128, 512),
    ]
    for t, h, topk in cliff_cases:
        vc = torch.full((t,), topk, dtype=torch.int32, device=dev)
        vc[0] = 0
        vc[1] = min(13, topk)
        vc[2] = min(300, topk)
        if t > 148:
            vc[148] = 0
        if t > 149:
            vc[149] = min(13, topk)
        if t > 150:
            vc[150] = min(300, topk)
        if t > 151:
            vc[151] = min(700, topk)

        spot_rows = sorted(
            set(
                list(range(min(t, 6)))
                + [x for x in range(max(0, 146), min(t, 156))]
                + list(range(max(0, t - 4), t))
            )
        )
        spot_t = torch.tensor(spot_rows, dtype=torch.long, device=dev)

        # --- FP8 ---
        q_f8, kv_f8, ptopk_f8 = _make_fp8_inputs(t, h, topk, num_blocks, block_size, dev)
        ptopk_f8[3, ::3] = -1
        ptopk_f8[4, :] = -1
        if t > 152:
            ptopk_f8[152, ::3] = -1
        if t > 153:
            ptopk_f8[153, :] = -1
        q_sc = torch.tensor([0.55], dtype=torch.float32, device=dev)
        k_sc = torch.tensor([1.35], dtype=torch.float32, device=dev)
        go_f8, gl_f8 = sparse_mla_fwd_fp8(
            q_f8, kv_f8, ptopk_f8, valid_counts=vc, sm_scale=_SM_SCALE,
            q_scale=q_sc, k_scale=k_sc, block_size=block_size, return_lse=True,
        )
        ro_f8, rl_f8 = sparse_mla_fwd_ref(
            q_f8[spot_t], kv_f8, ptopk_f8[spot_t], valid_counts=vc[spot_t], sm_scale=_SM_SCALE,
            q_scale=q_sc, k_scale=k_sc, kv_format=KVCacheFormat.FP8_E4M3, block_size=block_size, return_lse=True,
        )
        _check_out_and_lse(
            go_f8[spot_t], gl_f8[spot_t], ro_f8, rl_f8,
            is_fp8=True, label=f"wave_cliff fp8 T={t} H={h} K={topk}",
        )

        # --- BF16 ---
        q_b16, kv_b16, ptopk_b16 = _make_bf16_inputs(t, h, topk, num_blocks, block_size, dev)
        ptopk_b16[3, ::3] = -1
        ptopk_b16[4, :] = -1
        if t > 152:
            ptopk_b16[152, ::3] = -1
        if t > 153:
            ptopk_b16[153, :] = -1
        go_b16, gl_b16 = sparse_mla_fwd_bf16(
            q_b16, kv_b16, ptopk_b16, valid_counts=vc, sm_scale=_SM_SCALE,
            block_size=block_size, return_lse=True,
        )
        ro_b16, rl_b16 = sparse_mla_fwd_ref(
            q_b16[spot_t], kv_b16, ptopk_b16[spot_t], valid_counts=vc[spot_t], sm_scale=_SM_SCALE,
            kv_format=KVCacheFormat.BF16, block_size=block_size, return_lse=True,
        )
        _check_out_and_lse(
            go_b16[spot_t], gl_b16[spot_t], ro_b16, rl_b16,
            is_fp8=False, label=f"wave_cliff bf16 T={t} H={h} K={topk}",
        )
    print("[PASS] test_wave_cliff_tail_split")


def test_cuda_graphs() -> None:
    torch.manual_seed(1103)
    dev = torch.device("cuda")
    block_size = 64
    num_blocks = 40
    h = 96
    topk = 2048

    # Capture Split-KV decode (T=6), No-Split prefill (T=128), and Flagship Wave-Cliff Tail-Split (T=192)
    # for both FP8 and BF16.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())

    for t in (6, 128, 192):
        # --- FP8 ---
        q_f8, kv_f8, ptopk_f8 = _make_fp8_inputs(
            t, h, topk, num_blocks, block_size, dev, packed_extra_bytes_per_block=block_size * 132
        )
        vc_f8 = torch.randint(0, topk + 1, (t,), dtype=torch.int32, device=dev)
        q_sc = torch.tensor([0.45], dtype=torch.float32, device=dev)
        k_sc = torch.tensor([1.25], dtype=torch.float32, device=dev)
        out_f8 = torch.empty((t, h, _LATENT_DIM), dtype=torch.bfloat16, device=dev)
        lse_f8 = torch.empty((t, h), dtype=torch.float32, device=dev)

        # --- BF16 ---
        q_b16, kv_b16, ptopk_b16 = _make_bf16_inputs(
            t, h, topk, num_blocks, block_size, dev, packed_extra_elems_per_block=block_size * 128
        )
        vc_b16 = torch.randint(0, topk + 1, (t,), dtype=torch.int32, device=dev)
        out_b16 = torch.empty((t, h, _LATENT_DIM), dtype=torch.bfloat16, device=dev)
        lse_b16 = torch.empty((t, h), dtype=torch.float32, device=dev)

        with torch.cuda.stream(s):
            sparse_mla_fwd_fp8(
                q_f8, kv_f8, ptopk_f8, valid_counts=vc_f8, q_scale=q_sc, k_scale=k_sc,
                return_lse=True, out=out_f8, out_lse=lse_f8,
            )
            sparse_mla_fwd_bf16(
                q_b16, kv_b16, ptopk_b16, valid_counts=vc_b16,
                return_lse=True, out=out_b16, out_lse=lse_b16,
            )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            sparse_mla_fwd_fp8(
                q_f8, kv_f8, ptopk_f8, valid_counts=vc_f8, q_scale=q_sc, k_scale=k_sc,
                return_lse=True, out=out_f8, out_lse=lse_f8,
            )
            sparse_mla_fwd_bf16(
                q_b16, kv_b16, ptopk_b16, valid_counts=vc_b16,
                return_lse=True, out=out_b16, out_lse=lse_b16,
            )

        # Verify graph-private workspace safety (no use-after-free when stream cache clears)
        clear_workspaces()
        torch.cuda.empty_cache()

        # Mutate inputs + GPU scales + valid_counts in-place and replay
        q_f8_new, _, ptopk_f8_new = _make_fp8_inputs(t, h, topk, num_blocks, block_size, dev)
        q_f8.copy_(q_f8_new)
        ptopk_f8.copy_(ptopk_f8_new)
        vc_f8.copy_(torch.randint(0, topk + 1, (t,), dtype=torch.int32, device=dev))
        vc_f8[0] = 0
        if t > 149:
            vc_f8[148] = 0
            vc_f8[149] = 13
        q_sc.fill_(0.82)
        k_sc.fill_(0.63)

        q_b16_new, _, ptopk_b16_new = _make_bf16_inputs(t, h, topk, num_blocks, block_size, dev)
        q_b16.copy_(q_b16_new)
        ptopk_b16.copy_(ptopk_b16_new)
        vc_b16.copy_(torch.randint(0, topk + 1, (t,), dtype=torch.int32, device=dev))
        vc_b16[0] = 0
        if t > 149:
            vc_b16[148] = 0
            vc_b16[149] = 13

        g.replay()
        torch.cuda.synchronize()

        e_f8, el_f8 = sparse_mla_fwd_fp8(
            q_f8, kv_f8, ptopk_f8, valid_counts=vc_f8, q_scale=q_sc, k_scale=k_sc, return_lse=True
        )
        e_b16, el_b16 = sparse_mla_fwd_bf16(
            q_b16, kv_b16, ptopk_b16, valid_counts=vc_b16, return_lse=True
        )
        assert torch.equal(out_f8, e_f8) and torch.equal(lse_f8, el_f8), f"FP8 graph replay mismatch T={t}"
        assert torch.equal(out_b16, e_b16) and torch.equal(lse_b16, el_b16), f"BF16 graph replay mismatch T={t}"

    print("[PASS] test_cuda_graphs")


def test_sparse_mla_fp8_asymmetric_wg_rescale() -> None:
    """Regression for cross-WG mbar_p_ready / mbar_qk_done lapping when one WG rescales on even chunks."""
    dev = torch.device("cuda")
    kv = torch.full((64, 64, 576), 0.25, device=dev, dtype=torch.bfloat16)
    kv[32:, :, :128] = 1.0
    kv[32:, :, 512:] = 2.0
    kv_f8 = kv.to(torch.float8_e4m3fn)
    sm_scale = 192.0 ** -0.5

    for h in (32, 64, 96):
        half = h // 2
        for t in (32, 192):
            for slow_hi in (False, True):
                q = torch.zeros((t, h, 576), device=dev, dtype=torch.bfloat16)
                q[:, :, :512] = 0.25
                if slow_hi:
                    q[:, half:, 512:] = 2.0
                else:
                    q[:, :half, 512:] = 2.0
                q_f8 = q.to(torch.float8_e4m3fn)

                for c_sp in (1, 2, 4, 6, 8, 10, 14, 15):
                    topk = (torch.arange(2048, device=dev, dtype=torch.int32) % (32 * 64))[None, :].expand(t, 2048).contiguous()
                    topk[:, c_sp * 128 : (c_sp + 1) * 128] = 32 * 64 + torch.arange(128, device=dev, dtype=torch.int32)[None, :]
                    got_o, got_lse = sparse_mla_fwd_fp8(q_f8, kv_f8, topk, sm_scale=sm_scale, return_lse=True)
                    ref_o, ref_lse = sparse_mla_fwd_ref(
                        q_f8[:1], kv_f8, topk[:1],
                        sm_scale=sm_scale,
                        kv_format=KVCacheFormat.FP8_E4M3,
                        block_size=64,
                        return_lse=True,
                    )
                    o_err = (got_o.float() - ref_o.float()).abs().max().item()
                    lse_err = (got_lse - ref_lse).abs().max().item()
                    assert o_err < 0.02, f"asymmetric WG rescale O mismatch H={h} T={t} slow_hi={slow_hi} c_sp={c_sp}: {o_err}"
                    assert lse_err < 1e-2, f"asymmetric WG rescale LSE mismatch H={h} T={t} slow_hi={slow_hi} c_sp={c_sp}: {lse_err}"

    # Back-to-back stress loop (no sync between launches) to catch any mbarrier phase-skip hang
    q_s = torch.zeros((192, 96, 576), device=dev, dtype=torch.bfloat16)
    q_s[:, :, :512] = 0.25
    q_s[:, :48, 512:] = 2.0
    q_s = q_s.to(torch.float8_e4m3fn)
    topks = []
    for c_sp in (2, 4, 6, 8, 10, 12, 14):
        tk = (torch.arange(2048, device=dev, dtype=torch.int32) % (32 * 64))[None, :].expand(192, 2048).contiguous()
        tk[:, c_sp * 128 : (c_sp + 1) * 128] = 32 * 64 + torch.arange(128, device=dev, dtype=torch.int32)[None, :]
        topks.append(tk)
    for _ in range(50):
        for tk in topks:
            sparse_mla_fwd_fp8(q_s, kv_f8, tk, sm_scale=sm_scale, return_lse=True)
    torch.cuda.synchronize()
    print("[PASS] test_sparse_mla_fp8_asymmetric_wg_rescale")


def test_fail_fast_contracts() -> None:
    dev = torch.device("cuda")
    q_f8, kv_f8, ptopk = _make_fp8_inputs(2, 16, 64, 4, 64, dev)
    q_b16, kv_b16, _ = _make_bf16_inputs(2, 16, 64, 4, 64, dev)

    _assert_raises(ValueError, lambda: sparse_mla_fwd_fp8(q_b16, kv_f8, ptopk), "fp8 wrong q dtype")
    _assert_raises(ValueError, lambda: sparse_mla_fwd_bf16(q_f8, kv_b16, ptopk), "bf16 wrong q dtype")
    _assert_raises(ValueError, lambda: sparse_mla_fwd_fp8(q_f8.cpu(), kv_f8.cpu(), ptopk.cpu()), "cpu tensor")
    _assert_raises(
        ValueError,
        lambda: sparse_mla_fwd_bf16(q_b16[:, :, :512].contiguous(), kv_b16, ptopk),
        "bad head dim",
    )
    _assert_raises(
        ValueError,
        lambda: sparse_mla_fwd_bf16(
            q_b16, kv_b16, ptopk, return_lse=False,
            out_lse=torch.empty((2, 16), dtype=torch.float32, device=dev),
        ),
        "out_lse with return_lse=False",
    )
    _assert_raises(
        ValueError,
        lambda: sparse_mla_fwd_fp8(q_f8, kv_f8, ptopk, sm_scale=float("nan")),
        "nan sm_scale",
    )
    print("[PASS] test_fail_fast_contracts")


def test_prime_varlen_and_aux_stream_contention() -> None:
    """Prime/non-divisible shapes, extreme mixed varlen valid_counts, and priority=-1 aux_stream contention."""
    torch.manual_seed(1105)
    dev = torch.device("cuda")
    block_size = 64
    num_blocks = 48
    varlen = [0, 1, 3, 17, 63, 64, 65, 127, 255, 256, 257, 1023, 2049]
    t_v = len(varlen)
    vc_v = torch.tensor(varlen, dtype=torch.int32, device=dev)

    for h in (7, 13, 31, 96):
        # FP8
        q8, kv8, pt8 = _make_fp8_inputs(t_v, h, 2049, num_blocks, block_size, dev)
        pt8[4, :128] = -1  # all-(-1) first chunk
        pt8[7, ::7] = -1
        qs = torch.tensor([0.5], dtype=torch.float32, device=dev)
        ks = torch.tensor([1.2], dtype=torch.float32, device=dev)
        go8, gl8 = sparse_mla_fwd_fp8(q8, kv8, pt8, valid_counts=vc_v, q_scale=qs, k_scale=ks, return_lse=True)
        ro8, rl8 = sparse_mla_fwd_ref(
            q8, kv8, pt8, valid_counts=vc_v, q_scale=qs, k_scale=ks,
            kv_format=KVCacheFormat.FP8_E4M3, block_size=block_size, return_lse=True,
        )
        _check_out_and_lse(go8, gl8, ro8, rl8, is_fp8=True, label=f"fp8 prime varlen H={h}")

        # BF16
        qb, kvb, ptb = _make_bf16_inputs(t_v, h, 2049, num_blocks, block_size, dev)
        ptb[4, :128] = -1
        ptb[7, ::7] = -1
        gob, glb = sparse_mla_fwd_bf16(qb, kvb, ptb, valid_counts=vc_v, return_lse=True)
        rob, rlb = sparse_mla_fwd_ref(
            qb, kvb, ptb, valid_counts=vc_v,
            kv_format=KVCacheFormat.BF16, block_size=block_size, return_lse=True,
        )
        _check_out_and_lse(gob, glb, rob, rlb, is_fp8=False, label=f"bf16 prime varlen H={h}")

    # High-priority aux_stream (priority=-1) concurrent SM-contention hang stress
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    main_stream = torch.cuda.current_stream(dev)
    ma = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    mb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    q8s, kv8s, pt8s = _make_fp8_inputs(t_v, 96, 2049, num_blocks, block_size, dev)
    qbs, kvbs, ptbs = _make_bf16_inputs(t_v, 96, 2049, num_blocks, block_size, dev)
    for _ in range(15):
        with torch.cuda.stream(aux_stream):
            _ = torch.mm(ma, mb)
            _ = torch.mm(ma, mb)
        with torch.cuda.stream(main_stream):
            sparse_mla_fwd_fp8(q8s, kv8s, pt8s, valid_counts=vc_v, return_lse=True)
            sparse_mla_fwd_bf16(qbs, kvbs, ptbs, valid_counts=vc_v, return_lse=True)
    torch.cuda.synchronize(dev)
    print("[PASS] test_prime_varlen_and_aux_stream_contention")


def main() -> None:
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported at runtime"
    test_aot_specs_and_workspace()
    test_reference_cross_consistency()

    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU AOT tests (specs + CPU refs passed).")
        return

    status = aot_status()
    expected = {
        "sparse_mla_fwd[kv_format=fp8_e4m3]",
        "sparse_mla_fwd[kv_format=bf16]",
    }
    assert status["loaded"] and expected.issubset(set(status["kernels"])), (
        f"Missing Sparse MLA AOT kernels: {expected - set(status['kernels'])}"
    )

    test_sparse_mla_fp8()
    test_sparse_mla_fp8_asymmetric_wg_rescale()
    test_sparse_mla_bf16()
    test_wave_cliff_tail_split()
    test_cuda_graphs()
    test_fail_fast_contracts()
    test_prime_varlen_and_aux_stream_contention()
    assert "cutlass" not in sys.modules, "cutlass must NOT be imported during execution"
    print("ALL SPARSE MLA (FP8 & BF16) TESTS PASSED!")


if __name__ == "__main__":
    main()
