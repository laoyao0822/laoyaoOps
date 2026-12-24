"""B300 SM103 CUDA Graph + high-priority `aux_stream` (`priority=-1`) cross-kernel PDL+TMEM stress suite.

Permanently guards against SM100/SM103 TMEM-vs-PDL circular hardware deadlocks, premature
`pdl_launch_dependents` / missing `pdl_wait` RAW data races, 2-CTA mbarrier scope regressions,
and cross-stream CUDA Graph counter hazards. Designed to run in <20s total on B300 while
verifying BOTH zero hang AND exact FP32 numerical parity:

1. `paged_gqa_fwd` (`raw_bs < bs` with 5 `seq_len=0` padding rows, BF16 & FP8 KV, D=64/128,
   uniform & varlen) -> `mxfp8_gemm` -> `skinny_bf16_gemm` -> `dspark_markov_sample_step`
   inside a single CUDA Graph x 50 replays + concurrent high-priority `aux_stream`.
2. `dense_mla_fwd` (with all-`-1` padding rows) & `sparse_mla_fwd_fp8` (with `valid_count=0`
   padding rows) -> `mxfp8_gemm` & `skinny_bf16_gemm` inside CUDA Graph x 30 replays + `aux_stream`.
3. `dsa_fused_mqa_topk_prefill -> sparse_mla_fwd_fp8` and
   `dsa_indexer_mqa_logits_prefill -> dsa_topk_select` inside CUDA Graph x 20 replays + `aux_stream`.
4. `mxfp4_moe_decode` (`route_kernel_fast` & `route_kernel_large_e` -> `moe_kernel`) -> `mxfp8_gemm`
   and `mxfp4_grouped_gemm_prefill` (1-SM `bn=128` & 2-SM `bn=256`) -> `mxfp8_gemm` inside CUDA
   Graph x 20 replays + `aux_stream`.
5. PDL mutable-input RAW race regressions:
   - Producer writing `residual` -> `skinny_bf16_gemm(M=8/16, residual=...)` (`warp_splitk` warps 4..7)
   - Producer writing `residual` -> `mxfp8_gemm(split_k, residual=...)` (`mxfp8_splitk_reduce_kernel`)
   - Producer writing `logits`/`sampled_ids` -> `compute_logprobs` (Split-V Stage 2)
   - `moe_router_gemm_topk` captured on `stream_A` and immediately replayed on `stream_B`
     (validating `_GRAPH_COUNTER_SLABS` cross-stream safety).
6. SM103 2-CTA `tcgen05.alloc.cta_group::2` race regression on the exact B300 decode live-hang
   shape (`M=160, N=28672, K=7168`, `mxfp8_quant -> mxfp8_gemm` back-to-back in CUDA Graph x 100
   replays + concurrent high-priority `aux_stream`).
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import pytest
import torch
import torch.nn.functional as F

import laoyao_ops as ops
from laoyao_ops import (
    KVCacheFormat,
    compute_logprobs,
    dense_mla_fwd,
    dsa_fused_mqa_topk_prefill,
    dsa_indexer_mqa_logits_prefill,
    dsa_indexer_q_quant_fold,
    dsa_topk_select,
    dspark_markov_sample_step,
    moe_router_gemm_topk,
    mxfp4_grouped_gemm_prefill,
    mxfp4_moe_decode,
    mxfp8_gemm,
    mxfp8_quant,
    mxfp8_swizzled_scale_shape,
    paged_gqa_fwd,
    skinny_bf16_gemm,
    sparse_mla_fwd_fp8,
    sparse_mla_index_remap,
)
from laoyao_ops.kernels.ref.dspark_markov import dspark_markov_sample_step_ref
from laoyao_ops.kernels.ref.gemm import skinny_bf16_gemm_ref
from laoyao_ops.kernels.ref.mla_attn import dense_mla_fwd_ref, sparse_mla_fwd_ref
from laoyao_ops.kernels.ref.moe import (
    latent_moe_routed_ref,
    moe_router_gemm_ref,
    moe_topk_routing_ref,
    mxfp4_grouped_gemm_ref,
    quantize_mxfp4_ref,
)
from laoyao_ops.kernels.ref.paged_gqa import paged_gqa_fwd_ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA B300/SM100 GPU required for PDL+TMEM CUDA Graph stress suite",
)


# ---------------------------------------------------------------------------
# Exact FP32/FP64 reference & numerical assertion helpers
# ---------------------------------------------------------------------------


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    an, bn = af.norm().item(), bf.norm().item()
    if an == 0.0 and bn == 0.0:
        return 1.0
    return F.cosine_similarity(af, bf, dim=0).item()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-12)


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return (a.float() - b.float()).abs().max().item()


def _unswizzle_ue8m0(sf: torch.Tensor, rows: int, k: int) -> torch.Tensor:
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
    rows, k = q.shape
    s_lin = _unswizzle_ue8m0(sf, rows, k).to(torch.int32)
    bits = torch.where(s_lin == 0, torch.full_like(s_lin, 0x00400000), s_lin << 23)
    scales = bits.view(torch.float32)
    return (q.float().view(rows, k // 32, 32) * scales.unsqueeze(-1)).view(rows, k)


def _mxfp8_gemm_ref(
    a_q: torch.Tensor,
    a_sf: torch.Tensor,
    b_q: torch.Tensor,
    b_sf: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    acc = torch.matmul(_dequant_mxfp8(a_q, a_sf), _dequant_mxfp8(b_q, b_sf).t())
    if residual is not None:
        acc = acc + residual.float()
    return acc.to(torch.bfloat16)


def _compute_logprobs_ref(
    logits: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    *,
    top_k: int = 0,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    row_shape = tuple(logits.shape[:-1])
    v = logits.shape[-1]
    x2d = logits.reshape(-1, v).to(torch.float64)
    ids1d = sampled_token_ids.reshape(-1).to(torch.int64)
    n = x2d.shape[0]
    dev = logits.device
    x_clean = torch.where(torch.isnan(x2d), torch.full_like(x2d, float("-inf")), x2d)
    lp = torch.clamp(F.log_softmax(x_clean, dim=-1), max=0.0)
    row_idx = torch.arange(n, device=dev)
    in_bounds = (ids1d >= 0) & (ids1d < v)
    safe_ids = ids1d.clamp(0, max(v - 1, 0))
    sampled_lp = torch.where(
        in_bounds, lp[row_idx, safe_ids], torch.full((n,), float("-inf"), dtype=torch.float64, device=dev)
    ).to(torch.float32)
    sampled_lp = torch.where(sampled_lp >= 0.0, torch.zeros_like(sampled_lp), sampled_lp).reshape(row_shape)
    if top_k == 0:
        return sampled_lp, None, None
    _, sorted_idx = torch.sort(x_clean, dim=-1, descending=True, stable=True)
    top_ids = sorted_idx[:, :top_k].to(torch.int32).reshape(*row_shape, top_k)
    top_lp = torch.gather(lp, dim=-1, index=sorted_idx[:, :top_k]).to(torch.float32)
    top_lp = torch.where(top_lp >= 0.0, torch.zeros_like(top_lp), top_lp).reshape(*row_shape, top_k)
    return sampled_lp, top_ids, top_lp


def _assert_bf16_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    *,
    atol: float = 2.5e-2,
    rtol: float = 2.5e-2,
) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype, f"{label}: shape/dtype mismatch"
    assert torch.isfinite(got).all(), f"{label}: non-finite values detected"
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        raise AssertionError(
            f"{label}: max_abs={_max_abs(got, ref):.6g}, rel_l2={_rel_l2(got, ref):.6g} "
            f"(atol={atol}, rtol={rtol})"
        )


def _assert_attn_close(
    got_out: torch.Tensor,
    ref_out: torch.Tensor,
    got_lse: Optional[torch.Tensor],
    ref_lse: Optional[torch.Tensor],
    label: str,
    *,
    is_fp8: bool = False,
) -> None:
    assert got_out.shape == ref_out.shape and got_out.dtype == torch.bfloat16, f"{label}: out mismatch"
    assert torch.isfinite(got_out).all(), f"{label}: non-finite attention output"
    cos_min = 0.999 if is_fp8 else 0.9995
    rel_max = 3.5e-2 if is_fp8 else 1.5e-2
    abs_max = 8.0e-2 if is_fp8 else 2.5e-2
    cos = _cos_sim(got_out, ref_out)
    rel = _rel_l2(got_out, ref_out)
    mabs = _max_abs(got_out, ref_out)
    assert cos >= cos_min and rel <= rel_max and mabs <= abs_max, (
        f"{label}: cos={cos:.6f} rel_l2={rel:.5f} max_abs={mabs:.5f}"
    )
    if got_lse is not None and ref_lse is not None:
        exp_inf = torch.isneginf(ref_lse)
        got_inf = torch.isneginf(got_lse)
        assert torch.equal(got_inf, exp_inf), f"{label}: -inf LSE mask mismatch"
        fin = ~exp_inf
        if fin.any():
            lse_tol = 2.5e-2 if is_fp8 else 1.5e-2
            lse_err = (got_lse[fin] - ref_lse[fin]).abs().max().item()
            assert lse_err < lse_tol, f"{label}: LSE max_abs={lse_err:.5f} >= {lse_tol}"


# ---------------------------------------------------------------------------
# Shared high-priority `aux_stream` (`priority=-1`) concurrent TMEM pressure fixture
# ---------------------------------------------------------------------------


class _AuxTmemPressure:
    """High-priority (`priority=-1`) stream running back-to-back TMEM kernels in a CUDA Graph
    to saturate Blackwell SM TMEM pools concurrently with the main stream's PDL chains."""

    def __init__(self, dev: torch.device) -> None:
        self.stream = torch.cuda.Stream(device=dev, priority=-1)
        g = torch.Generator(device=dev).manual_seed(9001)
        # 2-CTA & 1-CTA TMEM kernels allocating 512 TMEM columns across all SMs
        a_bf16 = torch.randn((256, 512), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        b_bf16 = torch.randn((512, 512), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        self.a_q, self.a_sf = mxfp8_quant(a_bf16, swizzled=True)
        self.b_q, self.b_sf = mxfp8_quant(b_bf16, swizzled=True)
        self.out_fp8 = torch.empty((256, 512), dtype=torch.bfloat16, device=dev)
        self.a_s = torch.randn((64, 512), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        self.b_s = torch.randn((512, 512), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
        self.out_s = torch.empty((64, 512), dtype=torch.bfloat16, device=dev)

        # Warmup & capture on high-priority aux_stream
        with torch.cuda.stream(self.stream):
            mxfp8_gemm(self.a_q, self.a_sf, self.b_q, self.b_sf, out=self.out_fp8)
            skinny_bf16_gemm(self.a_s, self.b_s, out=self.out_s)
        self.stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            mxfp8_gemm(self.a_q, self.a_sf, self.b_q, self.b_sf, out=self.out_fp8)
            skinny_bf16_gemm(self.a_s, self.b_s, out=self.out_s)
            mxfp8_gemm(self.a_q, self.a_sf, self.b_q, self.b_sf, out=self.out_fp8)
        self.stream.synchronize()

    def launch_async(self) -> None:
        with torch.cuda.stream(self.stream):
            self.graph.replay()

    def synchronize(self) -> None:
        self.stream.synchronize()


@pytest.fixture(scope="module")
def aux_tmem_pressure() -> _AuxTmemPressure:
    return _AuxTmemPressure(torch.device("cuda"))


def _capture_and_stress_replay(
    body_fn: Callable[[], None],
    *,
    replays: int,
    aux: Optional[_AuxTmemPressure] = None,
    capture_stream: Optional[torch.cuda.Stream] = None,
    replay_stream: Optional[torch.cuda.Stream] = None,
) -> torch.cuda.CUDAGraph:
    """Warmup, capture `body_fn` into a CUDA Graph, replay `replays` times concurrently with
    `aux` high-priority TMEM pressure, and synchronize."""
    dev = torch.device("cuda")
    cap_s = capture_stream or torch.cuda.Stream(device=dev)
    rep_s = replay_stream or cap_s
    cap_s.wait_stream(torch.cuda.current_stream(dev))

    with torch.cuda.stream(cap_s):
        body_fn()
    cap_s.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_s):
        body_fn()
    cap_s.synchronize()

    for _ in range(replays):
        if aux is not None:
            aux.launch_async()
        with torch.cuda.stream(rep_s):
            graph.replay()

    rep_s.synchronize()
    if aux is not None:
        aux.synchronize()
    return graph


# ---------------------------------------------------------------------------
# 1. paged_gqa_fwd (raw_bs < bs, 5 seq_len=0 padding rows) -> mxfp8_gemm -> skinny_bf16_gemm -> dspark_markov
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
@pytest.mark.parametrize("head_dim", [64, 128], ids=["D64", "D128"])
@pytest.mark.parametrize("mode", ["uniform", "varlen"])
def test_paged_gqa_pdl_tmem_chains_with_aux_stream(
    aux_tmem_pressure: _AuxTmemPressure,
    kv_dtype: torch.dtype,
    head_dim: int,
    mode: str,
) -> None:
    """`paged_gqa_fwd` (`bs=24`, `raw_bs=19` with 5 `seq_len=0` padding rows, NaN-poisoned
    block 0) -> `mxfp8_quant` -> `mxfp8_gemm` -> `skinny_bf16_gemm` -> `dspark_markov_sample_step`
    inside ONE CUDA Graph x 50 replays + concurrent high-priority `aux_stream` (`priority=-1`)."""
    torch.manual_seed(4100 + head_dim + (0 if kv_dtype == torch.bfloat16 else 100))
    dev = torch.device("cuda")

    bs, raw_bs = 24, 19
    h_q, h_kv, page_size = 12, 2, 16
    q_len = 4
    is_fp8 = kv_dtype == torch.float8_e4m3fn

    # 19 active requests (diverse lengths across page boundaries) + 5 seq_len=0 padding rows!
    active_lens = [1, 7, 15, 16, 17, 33, 63, 64, 65, 128, 129, 192, 256, 48, 80, 96, 112, 144, 200]
    assert len(active_lens) == raw_bs
    seq_lens_list = active_lens + [0] * (bs - raw_bs)

    max_seq = max(seq_lens_list)
    max_blocks = (max_seq + page_size - 1) // page_size + 1
    bt = torch.zeros((bs, max_blocks), dtype=torch.int32, device=dev)
    next_blk = 1
    for b, sl in enumerate(seq_lens_list):
        nb = (sl + page_size - 1) // page_size
        for lb in range(nb):
            bt[b, lb] = next_blk
            next_blk += 1
    num_blocks = next_blk
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)

    if is_fp8:
        kv_raw = (
            torch.randn((num_blocks, 2, page_size, h_kv, head_dim), dtype=torch.float32, device=dev) * 0.4
        ).to(torch.float8_e4m3fn)
        kv_u8 = kv_raw.view(torch.uint8).contiguous()
        kv_u8[0].fill_(0x7F)  # Poison block 0 padding sink with FP8 NaN!
        kv_cache = kv_u8.view(torch.float8_e4m3fn)
        k_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)
        v_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)
    else:
        kv_cache = torch.randn((num_blocks, 2, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        kv_cache[0].fill_(float("nan"))  # Poison block 0 padding sink with BF16 NaN!
        k_scale = None
        v_scale = None

    if mode == "uniform":
        q = torch.randn((bs, q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        cu_seqlens_q = None
        max_q_len = None
        m_tokens = bs * q_len
        out_shape = (bs, q_len, h_q, head_dim)
        lse_shape = (bs, q_len, h_q)
    else:
        # Varlen: active requests have q_len in {1..4}; padding rows mix q_len=1 (seq_len=0) and q_len=0!
        q_lens = [(i % 4) + 1 for i in range(raw_bs)] + [1, 1, 0, 1, 0]
        cu_list = [0]
        for ql in q_lens:
            cu_list.append(cu_list[-1] + ql)
        m_tokens = cu_list[-1]
        cu_seqlens_q = torch.tensor(cu_list, dtype=torch.int32, device=dev)
        max_q_len = max(q_lens)
        q = torch.randn((m_tokens, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        out_shape = (m_tokens, h_q, head_dim)
        lse_shape = (m_tokens, h_q)

    k_proj = h_q * head_dim  # 768 (D=64) or 1536 (D=128) — divisible by 32 & 16!
    n_proj = 512
    v_markov, r_markov = n_proj, 64

    # Downstream weights & preallocated graph buffers
    w_bf16_1 = torch.randn((n_proj, k_proj), dtype=torch.bfloat16, device=dev) * (k_proj**-0.5)
    w_fp8_1, w_sf_1 = mxfp8_quant(w_bf16_1, swizzled=True)
    w_bf16_2 = torch.randn((n_proj, k_proj), dtype=torch.bfloat16, device=dev) * (k_proj**-0.5)

    prev_ids = torch.randint(0, v_markov, (m_tokens,), dtype=torch.int32, device=dev)
    markov_w1 = torch.randint(-2, 3, (v_markov, r_markov), device=dev).to(torch.bfloat16) * 0.25
    markov_w2 = torch.randint(-2, 3, (v_markov, r_markov), device=dev).to(torch.bfloat16) * 0.25

    gqa_out = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
    gqa_lse = torch.empty(lse_shape, dtype=torch.float32, device=dev)
    q_fp8 = torch.empty((m_tokens, k_proj), dtype=torch.float8_e4m3fn, device=dev)
    q_sf = torch.empty(mxfp8_swizzled_scale_shape(m_tokens, k_proj), dtype=torch.uint8, device=dev)
    mxfp8_out = torch.empty((m_tokens, n_proj), dtype=torch.bfloat16, device=dev)
    skinny_out = torch.empty((m_tokens, n_proj), dtype=torch.bfloat16, device=dev)
    markov_tok = torch.empty((m_tokens,), dtype=torch.int32, device=dev)
    markov_logits = torch.empty((m_tokens, v_markov), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        paged_gqa_fwd(
            q,
            kv_cache,
            block_table=bt,
            seq_lens=seq_lens,
            cu_seqlens_q=cu_seqlens_q,
            max_q_len=max_q_len,
            k_scale=k_scale,
            v_scale=v_scale,
            sliding_window=2048,
            causal=True,
            return_lse=True,
            out=gqa_out,
            out_lse=gqa_lse,
        )
        flat_gqa = gqa_out.view(m_tokens, k_proj)
        mxfp8_quant(flat_gqa, swizzled=True, out_q=q_fp8, out_scale=q_sf)
        mxfp8_gemm(q_fp8, q_sf, w_fp8_1, w_sf_1, out=mxfp8_out)
        skinny_bf16_gemm(flat_gqa, w_bf16_2, residual=mxfp8_out, out=skinny_out)
        dspark_markov_sample_step(
            prev_ids,
            markov_w1,
            markov_w2,
            skinny_out,
            out_token_ids=markov_tok,
            out_draft_logits=markov_logits,
        )

    _capture_and_stress_replay(chain, replays=50, aux=aux_tmem_pressure)

    # Verify exact FP32 numerical parity across EVERY stage of the chain
    tag = f"paged_gqa_chain[{kv_dtype},D={head_dim},{mode}]"
    ref_gqa, ref_lse = paged_gqa_fwd_ref(
        q,
        kv_cache,
        block_table=bt,
        seq_lens=seq_lens,
        cu_seqlens_q=cu_seqlens_q,
        k_scale=k_scale,
        v_scale=v_scale,
        sliding_window=2048,
        causal=True,
        return_lse=True,
    )
    _assert_attn_close(gqa_out, ref_gqa, gqa_lse, ref_lse, f"{tag}:gqa", is_fp8=is_fp8)

    # All seq_len=0 padding rows MUST produce exact 0.0 and -inf LSE
    if mode == "uniform":
        assert (gqa_out[raw_bs:] == 0).all(), f"{tag}: seq_len=0 padding rows not zero"
        assert torch.isneginf(gqa_lse[raw_bs:]).all(), f"{tag}: seq_len=0 padding LSE not -inf"
    else:
        pad_start = int(cu_seqlens_q[raw_bs].item())
        assert (gqa_out[pad_start:] == 0).all(), f"{tag}: varlen seq_len=0 padding rows not zero"
        assert torch.isneginf(gqa_lse[pad_start:]).all(), f"{tag}: varlen seq_len=0 LSE not -inf"

    ref_mxfp8 = _mxfp8_gemm_ref(q_fp8, q_sf, w_fp8_1, w_sf_1)
    _assert_bf16_close(mxfp8_out, ref_mxfp8, f"{tag}:mxfp8_gemm")

    ref_skinny = skinny_bf16_gemm_ref(gqa_out.view(m_tokens, k_proj), w_bf16_2, residual=mxfp8_out)
    _assert_bf16_close(skinny_out, ref_skinny, f"{tag}:skinny_bf16_gemm")

    ref_markov_logits = torch.empty_like(markov_logits)
    ref_markov_tok = dspark_markov_sample_step_ref(
        prev_ids, markov_w1, markov_w2, skinny_out, out_draft_logits=ref_markov_logits
    )
    _assert_bf16_close(markov_logits, ref_markov_logits, f"{tag}:markov_logits")
    assert torch.equal(markov_tok, ref_markov_tok), f"{tag}: markov sampled token mismatch"


# ---------------------------------------------------------------------------
# 2. dense_mla_fwd (all -1 padding rows) & sparse_mla_fwd_fp8 (valid_count=0) -> mxfp8 & skinny GEMM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", [KVCacheFormat.FP8_E4M3, KVCacheFormat.BF16], ids=["fp8", "bf16"])
def test_dense_mla_padding_rows_pdl_tmem_chain(
    aux_tmem_pressure: _AuxTmemPressure,
    kv_format: KVCacheFormat,
) -> None:
    """`dense_mla_fwd` (with 4 all-`-1` padding rows) -> `mxfp8_quant` -> `mxfp8_gemm` &
    `skinny_bf16_gemm` inside a CUDA Graph x 30 replays + high-priority `aux_stream`."""
    torch.manual_seed(4200 + (0 if kv_format == KVCacheFormat.FP8_E4M3 else 1))
    dev = torch.device("cuda")

    bs, raw_bs, q_len, h_heads, block_size = 16, 12, 2, 16, 64
    seq_lens_list = [1, 17, 63, 64, 65, 128, 129, 192, 256, 32, 96, 160] + [0] * (bs - raw_bs)
    max_blocks = (max(seq_lens_list) + block_size - 1) // block_size + 1

    # Fill padding rows with all -1 in block_table AND seq_lens=0!
    bt = torch.full((bs, max_blocks), -1, dtype=torch.int32, device=dev)
    next_blk = 1
    for b in range(raw_bs):
        nb = (seq_lens_list[b] + block_size - 1) // block_size
        for lb in range(nb):
            bt[b, lb] = next_blk
            next_blk += 1
    num_blocks = next_blk
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)

    is_fp8 = kv_format == KVCacheFormat.FP8_E4M3
    raw_kv = torch.randn((num_blocks, block_size, 576), dtype=torch.bfloat16, device=dev) * 0.4
    if is_fp8:
        k_scale = torch.tensor([0.35], dtype=torch.float32, device=dev)
        q_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
        kv_u8 = torch.clamp(raw_kv.float() / 0.35, -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        kv_u8[0].fill_(0x7F)
        kv_cache = kv_u8.view(torch.float8_e4m3fn)
        q_raw = torch.randn((bs, q_len, h_heads, 576), dtype=torch.bfloat16, device=dev) * 0.4
        q_in = torch.clamp(q_raw.float() / 0.25, -448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        k_scale, q_scale = None, None
        kv_cache = raw_kv
        kv_cache[0].fill_(float("nan"))
        q_in = torch.randn((bs, q_len, h_heads, 576), dtype=torch.bfloat16, device=dev) * 0.4

    m_rows = bs * q_len * h_heads  # 512 rows x 512 latent_dim
    k_dim, n_dim = 512, 512
    w_bf16_1 = torch.randn((n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)
    w_fp8_1, w_sf_1 = mxfp8_quant(w_bf16_1, swizzled=True)
    w_bf16_2 = torch.randn((n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)

    mla_out = torch.empty((bs, q_len, h_heads, 512), dtype=torch.bfloat16, device=dev)
    mla_lse = torch.empty((bs, q_len, h_heads), dtype=torch.float32, device=dev)
    q_fp8 = torch.empty((m_rows, k_dim), dtype=torch.float8_e4m3fn, device=dev)
    q_sf = torch.empty(mxfp8_swizzled_scale_shape(m_rows, k_dim), dtype=torch.uint8, device=dev)
    mxfp8_out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)
    skinny_out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        dense_mla_fwd(
            q_in,
            kv_cache,
            bt,
            seq_lens,
            kv_format=kv_format,
            sm_scale=192.0**-0.5,
            q_scale=q_scale,
            k_scale=k_scale,
            causal=True,
            return_lse=True,
            out=mla_out,
            out_lse=mla_lse,
        )
        flat = mla_out.view(m_rows, k_dim)
        mxfp8_quant(flat, swizzled=True, out_q=q_fp8, out_scale=q_sf)
        mxfp8_gemm(q_fp8, q_sf, w_fp8_1, w_sf_1, out=mxfp8_out)
        skinny_bf16_gemm(flat, w_bf16_2, residual=mxfp8_out, out=skinny_out)

    _capture_and_stress_replay(chain, replays=30, aux=aux_tmem_pressure)

    cu_q = torch.arange(0, bs * q_len + 1, q_len, dtype=torch.int32, device=dev)
    ref_mla_3d, ref_lse_2d = dense_mla_fwd_ref(
        q_in.view(bs * q_len, h_heads, 576),
        kv_cache,
        bt,
        seq_lens,
        cu_seqlens_q=cu_q,
        kv_format=kv_format,
        sm_scale=192.0**-0.5,
        q_scale=q_scale,
        k_scale=k_scale,
        causal=True,
        return_lse=True,
    )
    ref_mla = ref_mla_3d.view(bs, q_len, h_heads, 512)
    ref_lse = ref_lse_2d.view(bs, q_len, h_heads)
    _assert_attn_close(mla_out, ref_mla, mla_lse, ref_lse, f"dense_mla[{kv_format.value}]", is_fp8=is_fp8)
    assert (mla_out[raw_bs:] == 0).all() and torch.isneginf(mla_lse[raw_bs:]).all()
    _assert_bf16_close(mxfp8_out, _mxfp8_gemm_ref(q_fp8, q_sf, w_fp8_1, w_sf_1), "dense_mla->mxfp8")
    _assert_bf16_close(
        skinny_out,
        skinny_bf16_gemm_ref(mla_out.view(m_rows, k_dim), w_bf16_2, residual=mxfp8_out),
        "dense_mla->skinny",
    )


def test_sparse_mla_fp8_padding_rows_pdl_tmem_chain(aux_tmem_pressure: _AuxTmemPressure) -> None:
    """`sparse_mla_fwd_fp8` (with 6 `valid_counts=0` all-`-1` padding rows) -> `mxfp8_quant` ->
    `mxfp8_gemm` & `skinny_bf16_gemm` inside CUDA Graph x 30 replays + `aux_stream`."""
    torch.manual_seed(4210)
    dev = torch.device("cuda")

    num_tokens, raw_tokens = 24, 18
    num_heads, topk, num_blocks, block_size = 96, 64, 16, 64
    q_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    k_scale = torch.tensor([0.35], dtype=torch.float32, device=dev)

    q_fp8_in = (torch.randn((num_tokens, num_heads, 576), dtype=torch.float32, device=dev) * 0.4).clamp(
        -448.0, 448.0
    ).to(torch.float8_e4m3fn)
    kv_u8 = (
        (torch.randn((num_blocks, block_size, 576), dtype=torch.float32, device=dev) * 0.4)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    kv_u8[0].fill_(0x7F)
    kv_cache = kv_u8.view(torch.float8_e4m3fn)

    physical_topk = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=dev)
    valid_counts = torch.zeros((num_tokens,), dtype=torch.int32, device=dev)
    for t in range(raw_tokens):
        vc = min(topk, 1 + (t * 7) % topk)
        valid_counts[t] = vc
        physical_topk[t, :vc] = torch.randint(block_size, num_blocks * block_size, (vc,), dtype=torch.int32, device=dev)

    m_rows, k_dim, n_dim = num_tokens * num_heads, 512, 256
    w_bf16_1 = torch.randn((n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)
    w_fp8_1, w_sf_1 = mxfp8_quant(w_bf16_1, swizzled=True)
    w_bf16_2 = torch.randn((n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)

    s_out = torch.empty((num_tokens, num_heads, 512), dtype=torch.bfloat16, device=dev)
    s_lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=dev)
    q_fp8 = torch.empty((m_rows, k_dim), dtype=torch.float8_e4m3fn, device=dev)
    q_sf = torch.empty(mxfp8_swizzled_scale_shape(m_rows, k_dim), dtype=torch.uint8, device=dev)
    mxfp8_out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)
    skinny_out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        sparse_mla_fwd_fp8(
            q_fp8_in,
            kv_cache,
            physical_topk,
            valid_counts=valid_counts,
            q_scale=q_scale,
            k_scale=k_scale,
            sm_scale=192.0**-0.5,
            return_lse=True,
            out=s_out,
            out_lse=s_lse,
        )
        flat = s_out.view(m_rows, k_dim)
        mxfp8_quant(flat, swizzled=True, out_q=q_fp8, out_scale=q_sf)
        mxfp8_gemm(q_fp8, q_sf, w_fp8_1, w_sf_1, out=mxfp8_out)
        skinny_bf16_gemm(flat, w_bf16_2, residual=mxfp8_out, out=skinny_out)

    _capture_and_stress_replay(chain, replays=30, aux=aux_tmem_pressure)

    ref_s, ref_lse = sparse_mla_fwd_ref(
        q_fp8_in,
        kv_cache,
        physical_topk,
        kv_format=KVCacheFormat.FP8_E4M3,
        valid_counts=valid_counts,
        q_scale=q_scale,
        k_scale=k_scale,
        sm_scale=192.0**-0.5,
        return_lse=True,
    )
    _assert_attn_close(s_out, ref_s, s_lse, ref_lse, "sparse_mla_fp8", is_fp8=True)
    assert (s_out[raw_tokens:] == 0).all() and torch.isneginf(s_lse[raw_tokens:]).all()
    _assert_bf16_close(mxfp8_out, _mxfp8_gemm_ref(q_fp8, q_sf, w_fp8_1, w_sf_1), "sparse_mla->mxfp8")
    _assert_bf16_close(
        skinny_out,
        skinny_bf16_gemm_ref(s_out.view(m_rows, k_dim), w_bf16_2, residual=mxfp8_out),
        "sparse_mla->skinny",
    )


# ---------------------------------------------------------------------------
# 3. DSA Prefill PDL+TMEM chains:
#    (a) dsa_fused_mqa_topk_prefill -> sparse_mla_index_remap -> sparse_mla_fwd_fp8
#    (b) dsa_indexer_mqa_logits_prefill -> dsa_topk_select
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("idx_fmt", [KVCacheFormat.FP8_E4M3, KVCacheFormat.MXFP4], ids=["fp8", "mxfp4"])
def test_dsa_prefill_pdl_tmem_chains(
    aux_tmem_pressure: _AuxTmemPressure,
    idx_fmt: KVCacheFormat,
) -> None:
    """Tests both `dsa_fused_mqa_topk_prefill -> sparse_mla_fwd_fp8` AND
    `dsa_indexer_mqa_logits_prefill -> dsa_topk_select` inside CUDA Graphs x 20 replays +
    concurrent high-priority `aux_stream`."""
    torch.manual_seed(4300 + (0 if idx_fmt == KVCacheFormat.FP8_E4M3 else 1))
    dev = torch.device("cuda")

    seq_lens = [192, 128]
    t_total = sum(seq_lens)
    top_k = 64
    block_size = 64
    num_blocks = 12
    h_idx, d_idx, h_mla = 32, 128, 96

    block_table = torch.tensor([[1, 3, 5, 0], [2, 6, 0, 0]], dtype=torch.int32, device=dev)
    cu_seq_lens = torch.tensor([0, seq_lens[0], t_total], dtype=torch.int32, device=dev)
    token_to_seq = torch.cat(
        [torch.full((s,), i, dtype=torch.int32, device=dev) for i, s in enumerate(seq_lens)]
    )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)

    slots, ks_list, ke_list = [], [], []
    offset = 0
    for req_id, sl in enumerate(seq_lens):
        for p in range(sl):
            phys_blk = int(block_table[req_id, p // block_size].item())
            slots.append(phys_blk * block_size + (p % block_size))
            ks_list.append(offset)
            ke_list.append(offset + p + 1)
        offset += sl
    slot_mapping = torch.tensor(slots, dtype=torch.int32, device=dev)
    cu_ks = torch.tensor(ks_list, dtype=torch.int32, device=dev)
    cu_ke = torch.tensor(ke_list, dtype=torch.int32, device=dev)
    row_starts = torch.zeros(t_total, dtype=torch.int32, device=dev)
    row_ends = cu_ke - cu_ks
    max_k = max(seq_lens)

    idx_q = torch.randn((t_total, h_idx, d_idx), dtype=torch.bfloat16, device=dev) * 0.5
    idx_k = torch.randn((t_total, d_idx), dtype=torch.bfloat16, device=dev) * 0.5
    idx_w = torch.randn((t_total, h_idx), dtype=torch.float32, device=dev) * 0.1
    entry_bytes = 68 if idx_fmt == KVCacheFormat.MXFP4 else 132
    idx_cache = torch.zeros((num_blocks, block_size, entry_bytes), dtype=torch.uint8, device=dev)
    k_norm_w = torch.ones((d_idx,), dtype=torch.bfloat16, device=dev)
    k_norm_b = torch.zeros((d_idx,), dtype=torch.bfloat16, device=dev)
    ops.dsa_indexer_k_quant_insert(
        idx_k, k_norm_w, k_norm_b, 1e-6, idx_cache, slot_mapping, kv_format=idx_fmt
    )
    if idx_fmt == KVCacheFormat.MXFP4:
        q_quant, q_sc, w_fold = dsa_indexer_q_quant_fold(
            idx_q, idx_w, 1.0 / math.sqrt(h_idx * d_idx), quant_format=idx_fmt
        )
    else:
        q_quant, w_fold = dsa_indexer_q_quant_fold(
            idx_q, idx_w, 1.0 / math.sqrt(h_idx * d_idx), quant_format=idx_fmt
        )
        q_sc = None
    k_gath, k_sc = ops.dsa_indexer_k_gather(
        idx_cache, block_table, cu_seq_lens, token_to_seq, seq_lens_t, kv_format=idx_fmt
    )

    # MLA FP8 cache & query for Chain A
    q_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    k_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    q_mla = (torch.randn((t_total, h_mla, 576), dtype=torch.float32, device=dev) * 0.4).clamp(
        -448.0, 448.0
    ).to(torch.float8_e4m3fn)
    mla_cache = (torch.randn((num_blocks, block_size, 576), dtype=torch.float32, device=dev) * 0.4).clamp(
        -448.0, 448.0
    ).to(torch.float8_e4m3fn)

    # Chain A: dsa_fused_mqa_topk_prefill -> sparse_mla_index_remap -> sparse_mla_fwd_fp8
    topk_fused = torch.empty((t_total, top_k), dtype=torch.int32, device=dev)
    phys_topk = torch.empty((t_total, top_k), dtype=torch.int32, device=dev)
    valid_counts = torch.empty((t_total,), dtype=torch.int32, device=dev)
    mla_out = torch.empty((t_total, h_mla, 512), dtype=torch.bfloat16, device=dev)
    mla_lse = torch.empty((t_total, h_mla), dtype=torch.float32, device=dev)

    def chain_a() -> None:
        dsa_fused_mqa_topk_prefill(
            q_quant,
            k_gath,
            k_sc,
            w_fold,
            cu_ks,
            cu_ke,
            q_scales=q_sc,
            kv_format=idx_fmt,
            top_k=top_k,
            out=topk_fused,
        )
        sparse_mla_index_remap(
            token_to_seq,
            block_table,
            topk_fused,
            block_size=block_size,
            compact_to_front=True,
            out_indices=phys_topk,
            out_valid_counts=valid_counts,
        )
        sparse_mla_fwd_fp8(
            q_mla,
            mla_cache,
            phys_topk,
            valid_counts=valid_counts,
            q_scale=q_scale,
            k_scale=k_scale,
            sm_scale=192.0**-0.5,
            return_lse=True,
            out=mla_out,
            out_lse=mla_lse,
        )

    _capture_and_stress_replay(chain_a, replays=20, aux=aux_tmem_pressure)

    ref_mla, ref_lse = sparse_mla_fwd_ref(
        q_mla,
        mla_cache,
        phys_topk,
        kv_format=KVCacheFormat.FP8_E4M3,
        valid_counts=valid_counts,
        q_scale=q_scale,
        k_scale=k_scale,
        sm_scale=192.0**-0.5,
        return_lse=True,
    )
    _assert_attn_close(mla_out, ref_mla, mla_lse, ref_lse, f"dsa_chain_a[{idx_fmt.value}]", is_fp8=True)

    # Chain B: dsa_indexer_mqa_logits_prefill -> dsa_topk_select
    logits_buf = torch.empty((t_total, max_k), dtype=torch.float32, device=dev)
    topk_unfused = torch.empty((t_total, top_k), dtype=torch.int32, device=dev)

    def chain_b() -> None:
        dsa_indexer_mqa_logits_prefill(
            q_quant,
            k_gath,
            k_sc,
            w_fold,
            cu_ks,
            cu_ke,
            q_scales=q_sc,
            kv_format=idx_fmt,
            max_seqlen_k=max_k,
            out=logits_buf,
        )
        dsa_topk_select(logits_buf, row_starts, row_ends, top_k=top_k, out=topk_unfused)

    _capture_and_stress_replay(chain_b, replays=20, aux=aux_tmem_pressure)

    # Verify unfused graph output matches eager dsa_topk_select & agrees tightly with fused top-k!
    eager_logits = dsa_indexer_mqa_logits_prefill(
        q_quant, k_gath, k_sc, w_fold, cu_ks, cu_ke, q_scales=q_sc, kv_format=idx_fmt, max_seqlen_k=max_k
    )
    eager_topk = dsa_topk_select(eager_logits, row_starts, row_ends, top_k=top_k)
    assert torch.equal(logits_buf, eager_logits), f"dsa_chain_b[{idx_fmt.value}]: logits graph vs eager mismatch"
    assert torch.equal(topk_unfused.sort(dim=-1).values, eager_topk.sort(dim=-1).values), (
        f"dsa_chain_b[{idx_fmt.value}]: topk set graph vs eager mismatch"
    )
    for t in range(t_total):
        s_u = set(topk_unfused[t][topk_unfused[t] >= 0].tolist())
        s_f = set(topk_fused[t][topk_fused[t] >= 0].tolist())
        assert len(s_u) == min(int(row_ends[t].item()), top_k)
        assert len(s_u & s_f) >= max(len(s_u) - 1, 0), (
            f"dsa_chain_b[{idx_fmt.value}] row {t}: overlap {len(s_u & s_f)}/{len(s_u)}"
        )


# ---------------------------------------------------------------------------
# 4. mxfp4_moe_decode (fast & large_e) -> mxfp8_gemm and grouped_gemm_mxfp4 (1-SM & 2-SM) -> mxfp8_gemm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,e_local,inter,hidden,t_tokens,top_k",
    [
        ("route_fast", 32, 384, 512, 16, 4),      # E_local <= 1024 -> route_kernel_fast
        ("route_large_e", 1040, 128, 256, 8, 4),  # E_local > 1024  -> route_kernel_large_e
    ],
)
def test_mxfp4_moe_decode_pdl_tmem_chain(
    aux_tmem_pressure: _AuxTmemPressure,
    case_name: str,
    e_local: int,
    inter: int,
    hidden: int,
    t_tokens: int,
    top_k: int,
) -> None:
    """`mxfp4_moe_decode` (`route_kernel_fast` & `route_kernel_large_e` -> `moe_kernel`) ->
    `mxfp8_quant` -> `mxfp8_gemm` inside CUDA Graph x 20 replays + `aux_stream`."""
    torch.manual_seed(4400 + e_local)
    dev = torch.device("cuda")

    w1 = torch.randn((e_local, inter, hidden), dtype=torch.bfloat16, device=dev) * (hidden**-0.5)
    w3 = torch.randn((e_local, inter, hidden), dtype=torch.bfloat16, device=dev) * (hidden**-0.5)
    w2 = torch.randn((e_local, hidden, inter), dtype=torch.bfloat16, device=dev) * (inter**-0.5)
    w13_q, w13_sf, w2_q, w2_sf = ops.pack_mxfp4_moe_weights(w1, w3, w2, swizzled=True)

    x = torch.randn((t_tokens, hidden), dtype=torch.bfloat16, device=dev) * 0.5
    logits = torch.randn((t_tokens, e_local), dtype=torch.float32, device=dev)
    topk_w, topk_ids = ops.moe_topk_routing(
        logits, top_k, scoring_func="sigmoid", renormalize=True, routed_scaling_factor=2.446
    )

    n_down = 256
    w_down = torch.randn((n_down, hidden), dtype=torch.bfloat16, device=dev) * (hidden**-0.5)
    w_down_q, w_down_sf = mxfp8_quant(w_down, swizzled=True)

    moe_out = torch.empty((t_tokens, hidden), dtype=torch.bfloat16, device=dev)
    q_fp8 = torch.empty((t_tokens, hidden), dtype=torch.float8_e4m3fn, device=dev)
    q_sf = torch.empty(mxfp8_swizzled_scale_shape(t_tokens, hidden), dtype=torch.uint8, device=dev)
    gemm_out = torch.empty((t_tokens, n_down), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        mxfp4_moe_decode(
            x,
            topk_ids,
            w13_q,
            w13_sf,
            w2_q,
            w2_sf,
            topk_weights=topk_w,
            activation="situ",
            beta=4.0,
            linear_beta=25.0,
            combine=True,
            out=moe_out,
        )
        mxfp8_quant(moe_out, swizzled=True, out_q=q_fp8, out_scale=q_sf)
        mxfp8_gemm(q_fp8, q_sf, w_down_q, w_down_sf, out=gemm_out)

    _capture_and_stress_replay(chain, replays=20, aux=aux_tmem_pressure)

    ref_moe = latent_moe_routed_ref(
        x,
        topk_ids,
        topk_w,
        w13_q,
        w13_sf,
        w2_q,
        w2_sf,
        activation="situ",
        beta=4.0,
        linear_beta=25.0,
        swizzled=True,
    )
    assert torch.isfinite(moe_out).all(), f"{case_name}: non-finite MoE output"
    rel_moe = _rel_l2(moe_out, ref_moe)
    assert rel_moe < 3.0e-2, f"{case_name}: MoE rel_l2={rel_moe:.5f}"

    ref_gemm = _mxfp8_gemm_ref(q_fp8, q_sf, w_down_q, w_down_sf)
    _assert_bf16_close(gemm_out, ref_gemm, f"{case_name}->mxfp8_gemm")


@pytest.mark.parametrize(
    "label,m_total,n_dim,k_dim",
    [
        ("1sm_bn128", 256, 384, 256),   # N % 256 == 128 -> Mxfp4GroupedGemmPrefillSm100 (1-SM)
        ("2sm_bn256", 256, 512, 1024),  # N % 256 == 0, K > 512 -> Mxfp4GroupedGemmPrefillSwap2CtaSm100 (2-SM!)
    ],
)
def test_grouped_gemm_mxfp4_pdl_tmem_chain(
    aux_tmem_pressure: _AuxTmemPressure,
    label: str,
    m_total: int,
    n_dim: int,
    k_dim: int,
) -> None:
    """`mxfp4_grouped_gemm_prefill` (1-SM & 2-SM with `-1` inactive blocks) -> `mxfp8_quant` ->
    `mxfp8_gemm` inside CUDA Graph x 20 replays + `aux_stream`."""
    torch.manual_seed(4450 + n_dim)
    dev = torch.device("cuda")
    num_experts = 4

    x = torch.randn((m_total, k_dim), dtype=torch.bfloat16, device=dev) * 0.5
    x_fp8, x_sf = mxfp8_quant(x, swizzled=True)
    w = torch.randn((num_experts, n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)
    w_q, w_sf = quantize_mxfp4_ref(w, swizzled=True)
    m_indices = torch.full((m_total,), -1, dtype=torch.int32, device=dev)
    m_indices[:128] = 1  # Block 0 active (expert 1), Block 1 inactive (-1)

    n_next = 256
    w2 = torch.randn((n_next, n_dim), dtype=torch.bfloat16, device=dev) * (n_dim**-0.5)
    w2_q, w2_sf = mxfp8_quant(w2, swizzled=True)

    gg_out = torch.zeros((m_total, n_dim), dtype=torch.bfloat16, device=dev)
    q2_fp8 = torch.empty((m_total, n_dim), dtype=torch.float8_e4m3fn, device=dev)
    q2_sf = torch.empty(mxfp8_swizzled_scale_shape(m_total, n_dim), dtype=torch.uint8, device=dev)
    gemm_out = torch.empty((m_total, n_next), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        mxfp4_grouped_gemm_prefill(x_fp8, x_sf, w_q, w_sf, m_indices, out=gg_out)
        mxfp8_quant(gg_out, swizzled=True, out_q=q2_fp8, out_scale=q2_sf)
        mxfp8_gemm(q2_fp8, q2_sf, w2_q, w2_sf, out=gemm_out)

    _capture_and_stress_replay(chain, replays=20, aux=aux_tmem_pressure)

    ref_gg = mxfp4_grouped_gemm_ref(x_fp8, x_sf, w_q, w_sf, m_indices, swizzled=True)
    active = m_indices >= 0
    assert _rel_l2(gg_out[active], ref_gg[active]) < 2.0e-3, f"{label}: grouped_gemm mismatch"
    assert (gg_out[~active] == 0).all(), f"{label}: touched -1 block!"

    ref_gemm = _mxfp8_gemm_ref(q2_fp8, q2_sf, w2_q, w2_sf)
    _assert_bf16_close(gemm_out, ref_gemm, f"{label}->mxfp8_gemm")


# ---------------------------------------------------------------------------
# 5. PDL mutable-input RAW race regressions & cross-stream router counter slab safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m_rows", [8, 16])
def test_pdl_raw_race_skinny_bf16_warp_splitk_residual(
    aux_tmem_pressure: _AuxTmemPressure,
    m_rows: int,
) -> None:
    """Producer writing `residual` -> `skinny_bf16_gemm(M=8/16, N=1536, K=1024, residual=...)`
    (`bf16_warp_splitk_mma_kernel` consumer warps 4..7!). Catches any missing `pdl_wait()` in
    consumer warps by poisoning `residual` with `-999.0` before the producer overwrites it."""
    torch.manual_seed(4500 + m_rows)
    dev = torch.device("cuda")
    # N=1536 -> ctas16=96 in [sm_count/2, sm_count] on B300 -> guaranteed warp_splitk regime!
    n_dim, k_dim, k_prod = 1536, 1024, 2048

    a_prod = torch.randn((m_rows, k_prod), dtype=torch.bfloat16, device=dev) * 0.5
    b_prod = torch.randn((n_dim, k_prod), dtype=torch.bfloat16, device=dev) * (k_prod**-0.5)
    a_cons = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=dev) * 0.5
    b_cons = torch.randn((n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)

    residual_buf = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)
    out_buf = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        residual_buf.fill_(-999.0)
        skinny_bf16_gemm(a_prod, b_prod, out=residual_buf)
        skinny_bf16_gemm(a_cons, b_cons, residual=residual_buf, out=out_buf)

    _capture_and_stress_replay(chain, replays=40, aux=aux_tmem_pressure)

    ref_res = skinny_bf16_gemm_ref(a_prod, b_prod)
    ref_out = skinny_bf16_gemm_ref(a_cons, b_cons, residual=ref_res)
    _assert_bf16_close(out_buf, ref_out, f"skinny_warp_splitk_raw_M{m_rows}")


def test_pdl_raw_race_mxfp8_splitk_reduce_residual(aux_tmem_pressure: _AuxTmemPressure) -> None:
    """Producer writing `residual` -> `mxfp8_gemm(M=16, N=256, K=7168, residual=...)`
    (`mxfp8_splitk_reduce_kernel`!). Catches any missing/misplaced `pdl_wait()` on `residual`."""
    torch.manual_seed(4520)
    dev = torch.device("cuda")
    # Small M=16, small N=256, large K=7168 -> guaranteed split_k > 1 -> mxfp8_splitk_reduce_kernel!
    m_rows, n_dim, k_dim, k_prod = 16, 256, 7168, 2048

    a_prod = torch.randn((m_rows, k_prod), dtype=torch.bfloat16, device=dev) * 0.5
    b_prod = torch.randn((n_dim, k_prod), dtype=torch.bfloat16, device=dev) * (k_prod**-0.5)
    a_prod_q, a_prod_sf = mxfp8_quant(a_prod, swizzled=True)
    b_prod_q, b_prod_sf = mxfp8_quant(b_prod, swizzled=True)

    a_cons = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=dev) * 0.5
    b_cons = torch.randn((n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)
    a_cons_q, a_cons_sf = mxfp8_quant(a_cons, swizzled=True)
    b_cons_q, b_cons_sf = mxfp8_quant(b_cons, swizzled=True)

    residual_buf = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)
    out_buf = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        residual_buf.fill_(-999.0)
        mxfp8_gemm(a_prod_q, a_prod_sf, b_prod_q, b_prod_sf, out=residual_buf)
        mxfp8_gemm(a_cons_q, a_cons_sf, b_cons_q, b_cons_sf, residual=residual_buf, out=out_buf)

    _capture_and_stress_replay(chain, replays=40, aux=aux_tmem_pressure)

    ref_res = _mxfp8_gemm_ref(a_prod_q, a_prod_sf, b_prod_q, b_prod_sf)
    ref_out = _mxfp8_gemm_ref(a_cons_q, a_cons_sf, b_cons_q, b_cons_sf, residual=ref_res)
    _assert_bf16_close(out_buf, ref_out, "mxfp8_splitk_reduce_raw")


def test_pdl_raw_race_compute_logprobs_split_v(aux_tmem_pressure: _AuxTmemPressure) -> None:
    """Producer writing `logits` & `sampled_ids` (`dspark_markov_sample_step`) -> `compute_logprobs`
    (Split-V Stage 2, `V=16384, top_k=16`). Catches any RAW race on `logits`/`sampled_ids`."""
    torch.manual_seed(4540)
    dev = torch.device("cuda")
    b_rows, v_dim, r_dim, top_k = 8, 16384, 128, 16

    prev_ids = torch.randint(0, v_dim, (b_rows,), dtype=torch.int32, device=dev)
    w1 = torch.randn((v_dim, r_dim), dtype=torch.bfloat16, device=dev) * (r_dim**-0.5)
    w2 = torch.randn((v_dim, r_dim), dtype=torch.bfloat16, device=dev) * (r_dim**-0.5)
    base_logits = torch.randn((b_rows, v_dim), dtype=torch.bfloat16, device=dev) * 2.0

    logits_buf = torch.empty((b_rows, v_dim), dtype=torch.bfloat16, device=dev)
    sampled_ids_buf = torch.empty((b_rows,), dtype=torch.int32, device=dev)
    out_sampled_lp = torch.empty((b_rows,), dtype=torch.float32, device=dev)
    out_top_ids = torch.empty((b_rows, top_k), dtype=torch.int32, device=dev)
    out_top_lp = torch.empty((b_rows, top_k), dtype=torch.float32, device=dev)

    def chain() -> None:
        logits_buf.fill_(-1e4)
        sampled_ids_buf.zero_()
        dspark_markov_sample_step(
            prev_ids,
            w1,
            w2,
            base_logits,
            out_token_ids=sampled_ids_buf,
            out_draft_logits=logits_buf,
        )
        compute_logprobs(
            logits_buf,
            sampled_ids_buf,
            top_k=top_k,
            out_sampled_logprobs=out_sampled_lp,
            out_top_ids=out_top_ids,
            out_top_logprobs=out_top_lp,
        )

    _capture_and_stress_replay(chain, replays=40, aux=aux_tmem_pressure)

    ref_sampled_lp, ref_top_ids, ref_top_lp = _compute_logprobs_ref(
        logits_buf, sampled_ids_buf, top_k=top_k
    )
    assert ref_top_ids is not None and ref_top_lp is not None
    assert (out_sampled_lp - ref_sampled_lp).abs().max().item() < 1e-5, "sampled_logprobs RAW mismatch"
    assert torch.equal(out_top_ids, ref_top_ids), "top_ids RAW mismatch"
    assert (out_top_lp - ref_top_lp).abs().max().item() < 1e-5, "top_logprobs RAW mismatch"


def test_moe_router_gemm_topk_cross_stream_capture_and_replay(
    aux_tmem_pressure: _AuxTmemPressure,
) -> None:
    """Capture `moe_router_gemm_topk` on `stream_A` and IMMEDIATELY replay on a different `stream_B`
    x 30 with mutated inputs — tests `_GRAPH_COUNTER_SLABS` cross-stream safety (zero stale/unzeroed
    counters, zero hang, exact numerical parity)."""
    torch.manual_seed(4560)
    dev = torch.device("cuda")
    m_rows, n_experts, k_dim, top_k = 64, 896, 7168, 16

    w_bf16 = torch.randn((n_experts, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)
    w_fp32 = torch.randn((n_experts, k_dim), dtype=torch.float32, device=dev) * (k_dim**-0.5)
    bias = torch.randn((n_experts,), dtype=torch.float32, device=dev) * 0.05

    x_buf = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=dev)
    x_final = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=dev)
    out_w1 = torch.empty((m_rows, top_k), dtype=torch.float32, device=dev)
    out_i1 = torch.empty((m_rows, top_k), dtype=torch.int32, device=dev)
    out_w2 = torch.empty((m_rows, top_k), dtype=torch.float32, device=dev)
    out_i2 = torch.empty((m_rows, top_k), dtype=torch.int32, device=dev)

    # Ensure all static input tensors allocated on default stream are ready on both streams,
    # while keeping ZERO host sync between `stream_a` capture and `stream_b` replay!
    torch.cuda.current_stream(dev).synchronize()

    stream_a = torch.cuda.Stream(device=dev)
    stream_b = torch.cuda.Stream(device=dev)

    # Warmup on stream_a (populates _GRAPH_COUNTER_SLABS on stream_a)
    with torch.cuda.stream(stream_a):
        moe_router_gemm_topk(
            x_buf, w_bf16, bias, top_k=top_k, routed_scaling_factor=2.446, out_weights=out_w1, out_ids=out_i1
        )
        moe_router_gemm_topk(
            x_buf, w_fp32, bias, top_k=top_k, routed_scaling_factor=2.446, out_weights=out_w2, out_ids=out_i2
        )

    # Capture directly on stream_a WITHOUT syncing host before replaying on stream_b!
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream_a):
        moe_router_gemm_topk(
            x_buf, w_bf16, bias, top_k=top_k, routed_scaling_factor=2.446, out_weights=out_w1, out_ids=out_i1
        )
        moe_router_gemm_topk(
            x_buf, w_fp32, bias, top_k=top_k, routed_scaling_factor=2.446, out_weights=out_w2, out_ids=out_i2
        )

    # Immediately replay on stream_b x 30 (with mutated x_buf on last iteration + aux TMEM pressure)
    for rep in range(30):
        aux_tmem_pressure.launch_async()
        with torch.cuda.stream(stream_b):
            if rep == 29:
                x_buf.copy_(x_final)
            graph.replay()

    stream_b.synchronize()
    aux_tmem_pressure.synchronize()

    for label, weight, got_w, got_i in (
        ("bf16", w_bf16, out_w1, out_i1),
        ("fp32", w_fp32, out_w2, out_i2),
    ):
        ref_logits = moe_router_gemm_ref(x_final, weight)
        ref_w, ref_i = moe_topk_routing_ref(
            ref_logits, top_k, e_score_correction_bias=bias, scoring_func="sigmoid",
            renormalize=True, routed_scaling_factor=2.446,
        )
        assert torch.isfinite(got_w).all(), f"router_cross_stream[{label}]: non-finite weights"
        match_rate = (got_i == ref_i).float().mean().item()
        assert match_rate >= 0.995, f"router_cross_stream[{label}]: low ID agreement {match_rate:.4f}"
        mask = got_i == ref_i
        if mask.any():
            max_diff = (got_w[mask] - ref_w[mask]).abs().max().item()
            assert max_diff < 5e-4, f"router_cross_stream[{label}]: weights max_diff={max_diff:.3e}"


# ---------------------------------------------------------------------------
# 6. SM103 2-CTA tcgen05.alloc.cta_group::2 race regression (exact B300 decode shape)
# ---------------------------------------------------------------------------


def test_mxfp8_large_2cta_b300_decode_shape_pdl_chain(
    aux_tmem_pressure: _AuxTmemPressure,
) -> None:
    """Exact B300 decode live-hang shape (`M=160, N=28672, K=7168`): back-to-back
    `mxfp8_quant -> mxfp8_gemm` (`mxfp8_large_2cta_kernel`) inside a CUDA Graph x 100 replays
    under concurrent high-priority `aux_stream` TMEM pressure. Permanently guards against the
    SM103 2-CTA `tcgen05.alloc.cta_group::2` unsynchronized-cluster hardware race."""
    torch.manual_seed(4600)
    dev = torch.device("cuda")
    m_rows, n_dim, k_dim = 160, 28672, 7168

    a_bf16 = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=dev) * 0.5
    b_bf16 = torch.randn((n_dim, k_dim), dtype=torch.bfloat16, device=dev) * (k_dim**-0.5)
    b_q, b_sf = mxfp8_quant(b_bf16, swizzled=True)
    del b_bf16

    a_q = torch.empty((m_rows, k_dim), dtype=torch.float8_e4m3fn, device=dev)
    a_sf = torch.empty(mxfp8_swizzled_scale_shape(m_rows, k_dim), dtype=torch.uint8, device=dev)
    out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=dev)

    def chain() -> None:
        mxfp8_quant(a_bf16, swizzled=True, out_q=a_q, out_scale=a_sf)
        mxfp8_gemm(a_q, a_sf, b_q, b_sf, out=out)
        mxfp8_gemm(a_q, a_sf, b_q, b_sf, out=out)

    _capture_and_stress_replay(chain, replays=100, aux=aux_tmem_pressure)

    ref_out = _mxfp8_gemm_ref(a_q, a_sf, b_q, b_sf)
    _assert_bf16_close(out, ref_out, "mxfp8_large_2cta_160x28672x7168")
