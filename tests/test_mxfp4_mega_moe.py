"""GPU verification & multi-GPU EP8 benchmark suite for `mxfp4_mega_moe`.

Covers:
1. Single-GPU (`EP=1`, pytest-runnable):
   - Numerical parity against `mxfp4_moe_decode` and `latent_moe_routed_ref` across
     `kBlockN` in `{16, 32, 64, 128, 192, 240}` (1-SM Decode & 2-SM Prefill), `SiTU` (with/without
     `linear_beta`) & `SiLU`, `int32`/`int64` `topk_ids`, `fp32`/`bf16` `topk_weights`,
     `is_padding`, `residual`, `routed_scaling_factor`, `T=0`, all-miss, and multi-layer reuse.
   - CUDA Graph capture + multi-replay with mutated inputs (GPU-resident generation).
   - Fail-fast contract checks and zero `cutlass` runtime import.
2. Multi-GPU NVLink EP2/EP4/EP8 (`torchrun --nproc_per_node=8 tests/test_mxfp4_mega_moe.py --distributed`):
   - Full distributed numerical parity across all ranks (both NVSwitch Multicast and direct P2P),
     multi-layer execution, and 8-GPU CUDA Graph capture + mutated replay.
3. Cold-L2 8-GPU EP8 Benchmark (`torchrun --nproc_per_node=8 tests/test_mxfp4_mega_moe.py --bench`):
   - Kimi K3.1-Pro EP8 (`E=896, E_local=112, K=16, H=3584, I=3072`) 2-slot rotating CUDA Graph
     (>3.9 GB weights >> 126 MiB L2), per-sample MAX across 8 ranks.
"""

from __future__ import annotations

import argparse
import sys
import time

import pytest
import torch
import torch.distributed as dist

import laoyao_ops as ops
from laoyao_ops.kernels.ref import latent_moe_routed_ref
from laoyao_ops.kernels.sm100.moe.mega_moe.mxfp4_mega_moe import mxfp4_mega_moe_workspace_bytes


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        return 1.0
    return torch.nn.functional.cosine_similarity(af, bf, dim=0).item()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    denom = bf.norm().item()
    if denom == 0.0:
        return af.norm().item()
    return (af - bf).norm().item() / denom


def _make_weights_pair(e_local: int, h: int, inter: int, dev: torch.device, seed: int):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    w1 = torch.randn((e_local, inter, h), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
    w3 = torch.randn((e_local, inter, h), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
    w2 = torch.randn((e_local, h, inter), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
    mega_w = ops.pack_mxfp4_moe_weights(w1, w3, w2, layout="mega_moe")
    std_w = ops.pack_mxfp4_moe_weights(w1, w3, w2, swizzled=True)
    return mega_w, std_w


def _make_weights(e_local: int, h: int, inter: int, dev: torch.device, seed: int):
    return _make_weights_pair(e_local, h, inter, dev, seed)[0]


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item() if a.numel() > 0 else 0.0


def _assert_parity(
    out: torch.Tensor,
    ref: torch.Tensor,
    label: str,
    cos_thr: float = 0.9999,
    l2_thr: float = 8e-3,
    max_abs_rel: float = 0.12,
    max_abs_floor: float = 3e-2,
) -> None:
    assert torch.isfinite(out).all(), f"{label}: non-finite output"
    cos = _cos_sim(out, ref)
    err = _rel_l2(out, ref)
    mabs = _max_abs(out, ref)
    ref_peak = ref.float().abs().max().item() if ref.numel() > 0 else 0.0
    mabs_thr = max(max_abs_floor, max_abs_rel * ref_peak)
    assert cos > cos_thr and err < l2_thr and mabs < mabs_thr, (
        f"{label}: cos={cos:.6f} rel_l2={err:.5f} (thr={l2_thr}) "
        f"max_abs={mabs:.5f} (thr={mabs_thr:.5f}, peak={ref_peak:.4f})"
    )


def _assert_ref_parity(out: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    _assert_parity(out, ref, label, cos_thr=0.999, l2_thr=3.5e-2, max_abs_rel=0.30, max_abs_floor=6e-2)


def _decode_ref(
    x: torch.Tensor,
    ids: torch.Tensor,
    ws: torch.Tensor,
    std_w: tuple[torch.Tensor, ...],
    *,
    expert_offset: int = 0,
    num_global_experts: int | None = None,
    activation: str = "situ",
    beta: float = 4.0,
    linear_beta: float | None = 25.0,
    routed_scaling_factor: float = 1.0,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    kw = dict(
        topk_weights=ws,
        expert_offset=expert_offset,
        activation=activation,
        beta=beta,
        linear_beta=linear_beta,
        combine=True,
        routed_scaling_factor=routed_scaling_factor,
        residual=residual,
    )
    if num_global_experts is not None:
        kw["num_global_experts"] = num_global_experts
    return ops.mxfp4_moe_decode(x, ids, *std_w, **kw)


def _sample_from_probs(probs: torch.Tensor, t: int, top_k: int, dev: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    u = torch.rand((t, probs.numel()), device=dev, generator=g).clamp_(1e-6, 1.0 - 1e-6)
    log_p = torch.where(probs > 0, torch.log(probs.clamp_min(1e-30)), torch.full_like(probs, -1e9))
    return (log_p.unsqueeze(0) - torch.log(-torch.log(u))).topk(top_k, dim=-1).indices.to(torch.int32).contiguous()


def _sample_zipf_topk(
    t: int, e_total: int, top_k: int, alpha: float, dev: torch.device, seed: int, tail_hot: bool = False
) -> torch.Tensor:
    probs = 1.0 / (torch.arange(1, e_total + 1, dtype=torch.float32, device=dev) ** alpha)
    if tail_hot:
        probs = torch.flip(probs, dims=[0])
    return _sample_from_probs(probs / probs.sum(), t, top_k, dev, seed)


def _extreme_hot_ids(t: int, e_local: int, top_k: int, dev: torch.device) -> torch.Tensor:
    return torch.arange(e_local - top_k, e_local, dtype=torch.int32, device=dev).unsqueeze(0).expand(t, top_k).contiguous()


def _run_concurrent_stream_stress(
    cases: tuple[tuple[int, int, int | None], ...],
    mega_w: tuple[torch.Tensor, ...],
    symm_buf,
    dev: torch.device,
    e_global: int,
    top_k: int,
    h: int,
    *,
    distributed: bool = False,
    rank: int = 0,
    ep: int = 1,
) -> None:
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    ga = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gb = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gc = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
    cos_thr = 0.9999 if distributed else 0.99999
    l2_thr = 8e-3 if distributed else 6e-3

    for t, bn, max_ctas in cases:
        x = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.4
        ids = torch.randint(0, e_global, (t, top_k), dtype=torch.int32, device=dev)
        ws = torch.softmax(torch.randn((t, top_k), dtype=torch.float32, device=dev), dim=-1)
        out = torch.empty_like(x)
        ref = ops.mxfp4_mega_moe(x, ids, ws, *mega_w, symm_buf, block_n_override=bn, max_ctas=max_ctas).clone()
        torch.cuda.synchronize()
        if distributed:
            dist.barrier()

        for _ in range(20):
            with torch.cuda.stream(aux_stream):
                torch.mm(ga, gb, out=gc)
            ops.mxfp4_mega_moe(x, ids, ws, *mega_w, symm_buf, out=out, block_n_override=bn, max_ctas=max_ctas)
        torch.cuda.synchronize()
        if distributed:
            dist.barrier()
        _assert_parity(
            out, ref, f"EP={ep} rank={rank} eager concurrent bn={bn} max_ctas={max_ctas}",
            cos_thr=cos_thr, l2_thr=l2_thr,
        )

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ops.mxfp4_mega_moe(x, ids, ws, *mega_w, symm_buf, out=out, block_n_override=bn, max_ctas=max_ctas)
        torch.cuda.synchronize()
        if distributed:
            dist.barrier()
        for _ in range(20):
            with torch.cuda.stream(aux_stream):
                torch.mm(ga, gb, out=gc)
            g.replay()
        torch.cuda.synchronize()
        if distributed:
            dist.barrier()
        _assert_parity(
            out, ref, f"EP={ep} rank={rank} graph concurrent bn={bn} max_ctas={max_ctas}",
            cos_thr=cos_thr, l2_thr=l2_thr,
        )


def test_mxfp4_mega_moe_ep1_parity_and_features() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    e_local, h, inter, top_k = 16, 512, 256, 4
    (w13_q, w13_sf, w2_q, w2_sf), (dw13_q, dw13_sf, dw2_q, dw2_sf) = _make_weights_pair(
        e_local, h, inter, dev, seed=101
    )
    # Verify DeepGEMM-compatible UTCCP MN-major strides explicitly
    assert w13_sf.dtype == torch.int32 and w13_sf.shape == (e_local, 2 * inter, h // 128)
    assert w13_sf.stride() == (2 * inter * (h // 128), 1, 2 * inter)
    assert w2_sf.dtype == torch.int32 and w2_sf.shape == (e_local, h, inter // 128)
    assert w2_sf.stride() == (h * (inter // 128), 1, h)
    # Test all kBlockN regimes (1-SM: 16, 32; 2-SM: 64, 128, 192) + SiTU/SiLU + 16-CTA partitioned routing
    symm_buf = ops.create_mxfp4_mega_moe_buffer(
        None,
        max_num_tokens=2200,
        hidden_size=h,
        intermediate_size=inter,
        num_local_experts=e_local,
        top_k=top_k,
        device=dev,
    )

    cases = [
        (1, "situ", 4.0, 25.0, torch.int32, torch.float32, 16, False, False, 1.0),
        (12, "situ", 4.0, 25.0, torch.int64, torch.bfloat16, 16, True, True, 2.446),
        (48, "situ", 4.0, None, torch.int32, torch.float32, 32, True, False, 1.5),
        (96, "silu", 4.0, None, torch.int64, torch.float32, 64, False, True, 1.0),
        (160, "situ", 4.0, 25.0, torch.int32, torch.bfloat16, 64, True, True, 0.75),
        (512, "situ", 4.0, 25.0, torch.int32, torch.float32, 128, True, True, 1.0),
        (680, "silu", 4.0, None, torch.int64, torch.bfloat16, 128, False, True, 0.85),
        (720, "situ", 4.0, 25.0, torch.int32, torch.float32, 192, True, True, 1.25),
        (1500, "situ", 4.0, 25.0, torch.int32, torch.float32, 240, True, True, 1.25),
        (2176, "situ", 4.0, 25.0, torch.int32, torch.float32, 240, True, True, 1.25),
    ]
    for t, act, beta, lb, id_dt, w_dt, bn, use_pad, use_res, scale in cases:
        x = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.5
        logits = torch.randn((t, e_local), dtype=torch.float32, device=dev)
        topk_w, topk_ids = ops.moe_topk_routing(logits, top_k, scoring_func="sigmoid", renormalize=True)
        is_pad = None
        if use_pad:
            is_pad = (torch.arange(t, device=dev) % 5 == 0)
        res = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.3 if use_res else None

        out = ops.mxfp4_mega_moe(
            x,
            topk_ids.to(id_dt),
            topk_w.to(w_dt),
            w13_q,
            w13_sf,
            w2_q,
            w2_sf,
            symm_buf,
            is_padding=is_pad,
            activation=act,
            beta=beta,
            linear_beta=lb,
            routed_scaling_factor=scale,
            residual=res,
            block_n_override=bn,
        )

        # Reference via mxfp4_moe_decode (same FP32 FC1 -> activation -> MXFP8 -> FC2 precision)
        ref_ids = topk_ids.clone()
        ref_w = topk_w.to(w_dt).clone()
        if is_pad is not None:
            ref_ids[is_pad] = -1
            ref_w[is_pad] = 0.0
        dec = _decode_ref(
            x,
            ref_ids,
            ref_w,
            (dw13_q, dw13_sf, dw2_q, dw2_sf),
            activation=act,
            beta=beta,
            linear_beta=lb,
            routed_scaling_factor=scale,
            residual=res,
        )
        _assert_parity(out, dec, f"EP1 T={t} act={act} bn={bn} vs decode")

        # Also cross-check against PyTorch reference
        ref = latent_moe_routed_ref(
            x,
            ref_ids,
            ref_w.float(),
            dw13_q,
            dw13_sf,
            dw2_q,
            dw2_sf,
            expert_offset=0,
            activation=act,
            beta=beta,
            linear_beta=lb,
            swizzled=True,
        )
        ref = (ref.float() * scale + (res.float() if res is not None else 0.0)).to(torch.bfloat16)
        _assert_ref_parity(out, ref, f"EP1 T={t} act={act} bn={bn} vs ref")

    # Non-divisible T_local sweep against FP32 latent_moe_routed_ref (rel_l2 + max_abs)
    for t_nd in (1, 3, 7, 17, 63, 65, 127, 193, 289):
        x_nd = torch.randn((t_nd, h), dtype=torch.bfloat16, device=dev) * 0.5
        logits_nd = torch.randn((t_nd, e_local), dtype=torch.float32, device=dev)
        tw_nd, tid_nd = ops.moe_topk_routing(logits_nd, top_k, scoring_func="sigmoid", renormalize=True)
        out_nd = ops.mxfp4_mega_moe(
            x_nd, tid_nd, tw_nd, w13_q, w13_sf, w2_q, w2_sf, symm_buf, block_n_override=0
        )
        ref_nd = latent_moe_routed_ref(
            x_nd, tid_nd, tw_nd, dw13_q, dw13_sf, dw2_q, dw2_sf, expert_offset=0, swizzled=True
        )
        _assert_ref_parity(out_nd, ref_nd, f"EP1 non-divisible T={t_nd} vs ref")

    # All-padded is_padding (both 1-SM bn=16 and 2-SM bn=64, with and without residual)
    for bn_pad in (16, 64):
        x_ap = torch.randn((32, h), dtype=torch.bfloat16, device=dev) * 0.5
        ids_ap = torch.randint(0, e_local, (32, top_k), dtype=torch.int32, device=dev)
        ws_ap = torch.full((32, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
        all_pad = torch.ones((32,), dtype=torch.bool, device=dev)
        out_ap0 = ops.mxfp4_mega_moe(
            x_ap, ids_ap, ws_ap, w13_q, w13_sf, w2_q, w2_sf, symm_buf,
            is_padding=all_pad, block_n_override=bn_pad,
        )
        assert (out_ap0 == 0).all(), f"All-padded bn={bn_pad} without residual must be exact 0"
        res_ap = torch.randn((32, h), dtype=torch.bfloat16, device=dev) * 0.3
        out_apr = ops.mxfp4_mega_moe(
            x_ap, ids_ap, ws_ap, w13_q, w13_sf, w2_q, w2_sf, symm_buf,
            is_padding=all_pad, residual=res_ap, block_n_override=bn_pad,
        )
        assert torch.equal(out_apr, res_ap), f"All-padded bn={bn_pad} with residual must equal residual"

    # Edge cases: T=0, all-miss (topk_ids == -1), int32 is_padding
    out_empty = ops.mxfp4_mega_moe(
        torch.empty((0, h), dtype=torch.bfloat16, device=dev),
        torch.empty((0, top_k), dtype=torch.int32, device=dev),
        torch.empty((0, top_k), dtype=torch.float32, device=dev),
        w13_q,
        w13_sf,
        w2_q,
        w2_sf,
        symm_buf,
    )
    assert out_empty.shape == (0, h)

    x_miss = torch.randn((8, h), dtype=torch.bfloat16, device=dev)
    res_miss = torch.randn((8, h), dtype=torch.bfloat16, device=dev)
    out_miss = ops.mxfp4_mega_moe(
        x_miss,
        torch.full((8, top_k), -1, dtype=torch.int32, device=dev),
        torch.ones((8, top_k), dtype=torch.float32, device=dev),
        w13_q,
        w13_sf,
        w2_q,
        w2_sf,
        symm_buf,
        residual=res_miss,
    )
    assert torch.equal(out_miss, res_miss), "All-miss with residual must equal residual exactly"

    # Non-512-multiple H (tests fallback 128B dispatch & 1-stage SF gather)
    h_small = 384
    mega_w_s, std_w_s = _make_weights_pair(4, h_small, 128, dev, seed=303)
    symm_s = ops.create_mxfp4_mega_moe_buffer(
        None, max_num_tokens=64, hidden_size=h_small, intermediate_size=128, num_local_experts=4, top_k=2, device=dev
    )
    xs = torch.randn((32, h_small), dtype=torch.bfloat16, device=dev) * 0.5
    ids_s = torch.randint(0, 4, (32, 2), dtype=torch.int32, device=dev)
    w_s = torch.full((32, 2), 0.5, dtype=torch.float32, device=dev)
    for bn_s in (16, 64):
        out_s = ops.mxfp4_mega_moe(xs, ids_s, w_s, *mega_w_s, symm_s, block_n_override=bn_s)
        _assert_parity(out_s, _decode_ref(xs, ids_s, w_s, std_w_s), f"H=384 bn={bn_s}")

    # Duplicate expert IDs in a single token (tests cnt > 1 within same expert/v-block!)
    x_dup = torch.randn((4, h), dtype=torch.bfloat16, device=dev) * 0.5
    ids_dup = torch.tensor([[3, 3, 3, 5], [0, 1, 0, 1], [7, 7, 7, 7], [2, -1, 2, -1]], dtype=torch.int32, device=dev)
    w_dup = torch.full((4, top_k), 0.25, dtype=torch.float32, device=dev)
    out_dup = ops.mxfp4_mega_moe(x_dup, ids_dup, w_dup, w13_q, w13_sf, w2_q, w2_sf, symm_buf, block_n_override=16)
    _assert_parity(out_dup, _decode_ref(x_dup, ids_dup, w_dup, (dw13_q, dw13_sf, dw2_q, dw2_sf)), "Duplicate topk_ids")


def test_mxfp4_mega_moe_ep1_zipf_and_extreme_skew() -> None:
    """Verify 1-SM and 2-SM adaptive <64,128> / LPT parity under Zipf, extreme-skew, and dynamic graph replay."""
    torch.manual_seed(2027)
    dev = torch.device("cuda")
    e_local, h, inter, top_k = 64, 512, 256, 8
    mega_w, std_w = _make_weights_pair(e_local, h, inter, dev, seed=707)
    symm_buf = ops.create_mxfp4_mega_moe_buffer(
        None,
        max_num_tokens=640,
        hidden_size=h,
        intermediate_size=inter,
        num_local_experts=e_local,
        top_k=top_k,
        device=dev,
    )

    def _check_parity(x: torch.Tensor, ids: torch.Tensor, ws: torch.Tensor, act: str, label: str) -> None:
        lb = 25.0 if act == "situ" else None
        out = ops.mxfp4_mega_moe(x, ids, ws, *mega_w, symm_buf, activation=act, linear_beta=lb, block_n_override=0)
        dec = _decode_ref(x, ids, ws, std_w, activation=act, linear_beta=lb)
        _assert_parity(out, dec, f"EP1 Zipf {label}")

    # 1. 1-SM LPT (T=48 -> slots=384, bn=16/32) & 2-SM adapt<64,128> (T=224 -> slots/E=28) & 2-SM bn=128/192 (T=640)
    for t in (48, 224, 640):
        x = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.4
        ws = torch.full((t, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
        ids_zipf = _sample_zipf_topk(t, e_local, top_k, alpha=1.4, dev=dev, seed=100 + t, tail_hot=True)
        _check_parity(x, ids_zipf, ws, "situ", f"T={t} zipf_tail_1.4 situ")
        _check_parity(x, ids_zipf, ws, "silu", f"T={t} zipf_tail_1.4 silu")
        _check_parity(x, _extreme_hot_ids(t, e_local, top_k, dev), ws, "situ", f"T={t} extreme_hot situ")

    # 2. CUDA Graph replay dynamically flipping 3-regime adapt<32, 64, 2-phase 128->64> and all-miss!
    t_g = 224
    xg = torch.randn((t_g, h), dtype=torch.bfloat16, device=dev) * 0.4
    idsg = torch.randint(0, e_local, (t_g, top_k), dtype=torch.int32, device=dev)
    wsg = torch.full((t_g, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
    resg = torch.randn((t_g, h), dtype=torch.bfloat16, device=dev) * 0.2
    yg = torch.empty_like(xg)

    ops.mxfp4_mega_moe(xg, idsg, wsg, *mega_w, symm_buf, residual=resg, out=yg, block_n_override=0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops.mxfp4_mega_moe(xg, idsg, wsg, *mega_w, symm_buf, residual=resg, out=yg, block_n_override=0)

    # Exact 28 tokens/expert (<= 32 -> bn=32 mode=0) vs random uniform (bn=64 mode=1) vs Zipf (2-phase 128->64 mode=2)
    balanced_bn32 = (
        (torch.arange(t_g, device=dev, dtype=torch.int32)[:, None] * top_k + torch.arange(top_k, device=dev, dtype=torch.int32))
        % e_local
    ).contiguous()
    patterns = [
        ("balanced_bn32", balanced_bn32),
        ("uniform_bn64", torch.randint(0, e_local, (t_g, top_k), dtype=torch.int32, device=dev)),
        ("zipf_1.5_2phase", _sample_zipf_topk(t_g, e_local, top_k, alpha=1.5, dev=dev, seed=888, tail_hot=True)),
        ("all_miss", torch.full((t_g, top_k), -1, dtype=torch.int32, device=dev)),
        ("extreme_hot", _extreme_hot_ids(t_g, e_local, top_k, dev)),
        ("balanced_bn32_2", balanced_bn32),
    ]
    for pname, pat_ids in patterns:
        xg.normal_(0.0, 0.4)
        idsg.copy_(pat_ids)
        g.replay()
        torch.cuda.synchronize()
        g_out = yg.clone()
        if pname == "all_miss":
            assert torch.equal(g_out, resg), "Graph replay all-miss inside adapt<32,64,128> must equal residual exactly"
        else:
            _assert_parity(g_out, _decode_ref(xg, idsg, wsg, std_w, residual=resg), f"EP1 Graph regime flip {pname}")

    # 3. `max_ctas` parity across 1-SM (16/32) and 2-SM (adapt 32/64/2-phase-128, 128, odd-rounding, >SM clamp)
    for t_mc, bn_mc, mc_vals in (
        (16, 16, (1, 16, 128)),
        (48, 32, (1, 32, 136)),
        (224, 0, (2, 16, 129, 138, 1024)),
        (640, 128, (2, 64, 136)),
    ):
        x_mc = torch.randn((t_mc, h), dtype=torch.bfloat16, device=dev) * 0.4
        ws_mc = torch.full((t_mc, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
        ids_mc = _sample_zipf_topk(t_mc, e_local, top_k, alpha=1.2, dev=dev, seed=300 + t_mc)
        ref_mc = _decode_ref(x_mc, ids_mc, ws_mc, std_w)
        for mc in mc_vals:
            out_mc = ops.mxfp4_mega_moe(
                x_mc, ids_mc, ws_mc, *mega_w, symm_buf, block_n_override=bn_mc, max_ctas=mc
            )
            _assert_parity(out_mc, ref_mc, f"EP1 max_ctas={mc} T={t_mc} bn={bn_mc}")


    # 4. 2-SM ring-wrap ABA regression (K3.1p dims H=3584, I=3072, bn=240, num_v >> act_ring_blocks=48)
    e_ring, h_ring, i_ring, k_ring, t_ring = 112, 3584, 3072, 16, 4096
    mega_wr, std_wr = _make_weights_pair(e_ring, h_ring, i_ring, dev, seed=709)
    symm_ring = ops.create_mxfp4_mega_moe_buffer(
        None,
        max_num_tokens=t_ring,
        hidden_size=h_ring,
        intermediate_size=i_ring,
        num_local_experts=e_ring,
        top_k=k_ring,
        device=dev,
    )
    xr = torch.randn((t_ring, h_ring), dtype=torch.bfloat16, device=dev) * 0.4
    wsr = torch.full((t_ring, k_ring), 1.0 / k_ring, dtype=torch.float32, device=dev)
    idsr = _sample_zipf_topk(t_ring, e_ring, k_ring, alpha=1.4, dev=dev, seed=909, tail_hot=True)
    for _ in range(20):
        outr = ops.mxfp4_mega_moe(
            xr, idsr, wsr, *mega_wr, symm_ring,
            activation="situ", beta=4.0, linear_beta=25.0, block_n_override=240, max_ctas=136,
        )
    torch.cuda.synchronize()
    _assert_parity(outr, _decode_ref(xr, idsr, wsr, std_wr, activation="situ", linear_beta=25.0), "EP1 2-SM ring-wrap bn=240")


def test_mxfp4_mega_moe_ep1_cuda_graph_and_multilayer() -> None:
    torch.manual_seed(77)
    dev = torch.device("cuda")
    e_local, h, inter, top_k, t = 16, 512, 256, 4, 24
    layers = [_make_weights(e_local, h, inter, dev, seed=200 + i) for i in range(4)]
    symm_buf = ops.create_mxfp4_mega_moe_buffer(
        None,
        max_num_tokens=t,
        hidden_size=h,
        intermediate_size=inter,
        num_local_experts=e_local,
        top_k=top_k,
        device=dev,
    )

    x = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.4
    ids = torch.randint(0, e_local, (t, top_k), dtype=torch.int32, device=dev)
    ws = torch.softmax(torch.randn((t, top_k), dtype=torch.float32, device=dev), dim=-1)
    y_buf = torch.empty_like(x)

    def _run_4_layers() -> None:
        cur = x
        for w13_q, w13_sf, w2_q, w2_sf in layers:
            ops.mxfp4_mega_moe(cur, ids, ws, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=y_buf)
            cur = y_buf

    _run_4_layers()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_4_layers()

    for step in range(5):
        x.normal_(0.0, 0.4)
        ids.random_(0, e_local)
        g.replay()
        torch.cuda.synchronize()
        graph_out = y_buf.clone()

        _run_4_layers()
        torch.cuda.synchronize()
        assert _cos_sim(graph_out, y_buf) > 0.99999 and torch.allclose(graph_out, y_buf, atol=2e-2, rtol=2e-2), (
            f"CUDA Graph replay {step} mismatch: cos={_cos_sim(graph_out, y_buf)}"
        )


def test_mxfp4_mega_moe_fail_fast_and_zero_cutlass() -> None:
    # Verify workspace budget stays tightly bounded at large Prefill max_num_tokens (no 1-SM bn=16/32 over-alloc)
    ws_ep8_4096 = mxfp4_mega_moe_workspace_bytes(8, 4096, 16, 112, 3584, 3072)
    assert ws_ep8_4096 < 128 * 1024 * 1024, (
        f"EP=8 max_T=4096 workspace unexpectedly large: {ws_ep8_4096 / (1024 * 1024):.2f} MiB"
    )
    dev = torch.device("cuda")
    symm_buf = ops.create_mxfp4_mega_moe_buffer(
        None, max_num_tokens=16, hidden_size=256, intermediate_size=128, num_local_experts=4, top_k=2, device=dev
    )
    w13_q, w13_sf, w2_q, w2_sf = _make_weights(4, 256, 128, dev, seed=9)
    with pytest.raises(ValueError, match="exceeds symm_buf.max_num_tokens"):
        ops.mxfp4_mega_moe(
            torch.randn((32, 256), dtype=torch.bfloat16, device=dev),
            torch.zeros((32, 2), dtype=torch.int32, device=dev),
            torch.ones((32, 2), dtype=torch.float32, device=dev),
            w13_q,
            w13_sf,
            w2_q,
            w2_sf,
            symm_buf,
        )
    x_ok = torch.randn((8, 256), dtype=torch.bfloat16, device=dev)
    ids_ok = torch.zeros((8, 2), dtype=torch.int32, device=dev)
    ws_ok = torch.ones((8, 2), dtype=torch.float32, device=dev)
    for bad_mc in (0, -4, True, 1.5):
        with pytest.raises(ValueError, match="max_ctas"):
            ops.mxfp4_mega_moe(x_ok, ids_ok, ws_ok, w13_q, w13_sf, w2_q, w2_sf, symm_buf, max_ctas=bad_mc)
    with pytest.raises(RuntimeError, match="max_ctas >= 2"):
        ops.mxfp4_mega_moe(
            x_ok, ids_ok, ws_ok, w13_q, w13_sf, w2_q, w2_sf, symm_buf, block_n_override=64, max_ctas=1
        )
    with pytest.raises(ValueError, match="top_k"):
        ops.create_mxfp4_mega_moe_buffer(
            None, max_num_tokens=16, hidden_size=256, intermediate_size=128, num_local_experts=4, top_k=5, device=dev
        )
    # 8-byte-only aligned (16B-misaligned) x / out / residual must fail fast with ValueError (no CUDA crash!)
    x_pad = torch.randn((8, 260), dtype=torch.bfloat16, device=dev)
    x_misalign_ptr = x_pad[:1, 4:260]  # data_ptr % 16 == 8
    x_misalign_stride = x_pad[:, :256]  # stride(0) == 260 (% 8 == 4)
    assert (x_misalign_ptr.data_ptr() & 15) == 8
    for bad_x in (x_misalign_ptr, x_misalign_stride):
        t_b = bad_x.shape[0]
        with pytest.raises(ValueError, match="aligned|divisible"):
            ops.mxfp4_mega_moe(
                bad_x, ids_ok[:t_b], ws_ok[:t_b], w13_q, w13_sf, w2_q, w2_sf, symm_buf
            )
    for bad_res in (x_misalign_ptr, x_misalign_stride):
        t_b = bad_res.shape[0]
        with pytest.raises(ValueError, match="aligned|divisible"):
            ops.mxfp4_mega_moe(
                x_ok[:t_b], ids_ok[:t_b], ws_ok[:t_b], w13_q, w13_sf, w2_q, w2_sf, symm_buf, residual=bad_res
            )
    for bad_out in (x_misalign_ptr, x_misalign_stride):
        t_b = bad_out.shape[0]
        with pytest.raises(ValueError, match="aligned|divisible"):
            ops.mxfp4_mega_moe(
                x_ok[:t_b], ids_ok[:t_b], ws_ok[:t_b], w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=bad_out
            )
    assert "cutlass" not in sys.modules, "cutlass must NEVER be imported at runtime!"


def test_mxfp4_mega_moe_2sm_ring_deadlock_and_wraparound() -> None:
    """Regressions for 2-SM ring-buffer backpressure (H=256,I=2048 & H=512,I=3072) and bar_seq/gen wraparound."""
    torch.manual_seed(2030)
    dev = torch.device("cuda")
    aux_stream = torch.cuda.Stream(device=dev, priority=-1)
    ga = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gb = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gc = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)

    # 1. High I/H ratio 2-SM shapes where old scheduler could lap ring_blocks and deadlock on l2_empty
    for h_r, i_r in ((256, 2048), (512, 3072)):
        e_r, k_r, t_r = 16, 8, 2048
        mega_w, std_w = _make_weights_pair(e_r, h_r, i_r, dev, seed=1100 + h_r)
        symm = ops.create_mxfp4_mega_moe_buffer(
            None, max_num_tokens=t_r, hidden_size=h_r, intermediate_size=i_r,
            num_local_experts=e_r, top_k=k_r, device=dev,
        )
        x = torch.randn((t_r, h_r), dtype=torch.bfloat16, device=dev) * 0.4
        ids = _sample_zipf_topk(t_r, e_r, k_r, alpha=1.3, dev=dev, seed=1200 + h_r, tail_hot=True)
        ws = torch.full((t_r, k_r), 1.0 / k_r, dtype=torch.float32, device=dev)
        for _ in range(5):
            with torch.cuda.stream(aux_stream):
                torch.mm(ga, gb, out=gc)
            out = ops.mxfp4_mega_moe(x, ids, ws, *mega_w, symm, block_n_override=64)
        torch.cuda.synchronize()
        ref = latent_moe_routed_ref(x, ids, ws, *std_w, expert_offset=0, swizzled=True)
        _assert_ref_parity(out, ref, f"2-SM ring backpressure H={h_r} I={i_r} vs ref")

    # 2. 32-bit bar_seq wraparound (0xFFFFFFF8 -> 0x0000000x) and 64-bit gen carry (0xFFFFFFFF -> 0x100000000)
    e_w, h_w, i_w, k_w = 16, 512, 256, 4
    mega_ww, std_ww = _make_weights_pair(e_w, h_w, i_w, dev, seed=1300)
    symm_w = ops.create_mxfp4_mega_moe_buffer(
        None, max_num_tokens=128, hidden_size=h_w, intermediate_size=i_w,
        num_local_experts=e_w, top_k=k_w, device=dev,
    )
    x_w = torch.randn((128, h_w), dtype=torch.bfloat16, device=dev) * 0.4
    ids_w = torch.randint(0, e_w, (128, k_w), dtype=torch.int32, device=dev)
    ws_w = torch.softmax(torch.randn((128, k_w), dtype=torch.float32, device=dev), dim=-1)
    ref_w = latent_moe_routed_ref(x_w, ids_w, ws_w, *std_ww, expert_offset=0, swizzled=True)

    # Seed bar_seq = 0xFFFFFFF8 (-8), gen = 0x00000000_FFFFFFFE (low=-2, high=0)
    symm_w.local_state[1] = -8
    symm_w.local_state[2] = -2
    symm_w.local_state[3] = 0
    torch.cuda.synchronize()
    for step, bn_w in enumerate((16, 64, 16, 64, 32, 64)):
        out_w = ops.mxfp4_mega_moe(x_w, ids_w, ws_w, *mega_ww, symm_w, block_n_override=bn_w)
        torch.cuda.synchronize()
        _assert_ref_parity(out_w, ref_w, f"bar_seq/gen wrap step={step} bn={bn_w}")
    # After 6 calls from gen=0xFFFFFFFE, gen must be 0x100000004 (high word == 1, low word == 4)!
    assert symm_w.local_state[3].item() == 1 and symm_w.local_state[2].item() == 4, (
        f"Expected 64-bit gen carry to (low=4, high=1), got {symm_w.local_state[:4].tolist()}"
    )


def test_mxfp4_mega_moe_ep1_concurrent_stream_no_deadlock() -> None:
    """Verify cooperative 1-SM & 2-SM kernels never deadlock under concurrent aux-stream heavy GEMMs."""
    torch.manual_seed(909)
    dev = torch.device("cuda")
    e_local, h, inter, top_k = 16, 512, 256, 4
    mega_w = _make_weights(e_local, h, inter, dev, seed=909)
    symm_buf = ops.create_mxfp4_mega_moe_buffer(
        None,
        max_num_tokens=1500,
        hidden_size=h,
        intermediate_size=inter,
        num_local_experts=e_local,
        top_k=top_k,
        device=dev,
    )
    _run_concurrent_stream_stress(
        ((16, 16, None), (224, 0, 136), (512, 128, 128), (1500, 240, None)),
        mega_w,
        symm_buf,
        dev,
        e_local,
        top_k,
        h,
    )


def _run_distributed_parity() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    ep = dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    e_local, h, inter, top_k = 16, 512, 256, 4
    e_global = ep * e_local
    mega_w, std_w = _make_weights_pair(e_local, h, inter, dev, seed=500 + rank)

    def _dist_ref(
        x: torch.Tensor,
        ids: torch.Tensor,
        ws: torch.Tensor,
        res: torch.Tensor,
        *,
        is_pad: torch.Tensor | None = None,
        activation: str = "situ",
        linear_beta: float | None = 25.0,
        scale: float = 1.0,
    ) -> torch.Tensor:
        ids_eff, w_eff = ids.clone(), ws.clone()
        if is_pad is not None:
            ids_eff[is_pad] = -1
            w_eff[is_pad] = 0.0
        x_all = [torch.empty_like(x) for _ in range(ep)]
        ids_all = [torch.empty_like(ids_eff) for _ in range(ep)]
        w_all = [torch.empty_like(w_eff) for _ in range(ep)]
        dist.all_gather(x_all, x)
        dist.all_gather(ids_all, ids_eff)
        dist.all_gather(w_all, w_eff)
        local_partial = _decode_ref(
            torch.cat(x_all, dim=0),
            torch.cat(ids_all, dim=0),
            torch.cat(w_all, dim=0),
            std_w,
            expert_offset=rank * e_local,
            num_global_experts=e_global,
            activation=activation,
            beta=4.0,
            linear_beta=linear_beta,
            routed_scaling_factor=scale,
        ).float()
        dist.all_reduce(local_partial, op=dist.ReduceOp.SUM)
        t_loc = x.shape[0]
        return (local_partial[rank * t_loc : (rank + 1) * t_loc] + res.float()).to(torch.bfloat16)

    for use_mc in (True, False):
        symm_buf = ops.create_mxfp4_mega_moe_buffer(
            dist.group.WORLD,
            max_num_tokens=640,
            hidden_size=h,
            intermediate_size=inter,
            num_local_experts=e_local,
            top_k=top_k,
            device=dev,
            use_multicast=use_mc,
        )

        # Covers sk2>1 (T=1), 1-SM Decode (16/32), and 2-SM Prefill (64/128/192/240) + 16-CTA partitioned routing.
        for t_local, act, lb, bn in (
            (1, "situ", 25.0, 16),
            (4, "situ", 25.0, 16),
            (24, "situ", 25.0, 32),
            (48, "silu", None, 32),
            (64, "situ", None, 64),
            (128, "situ", 25.0, 64),
            (288, "situ", 25.0, 128),
            (512, "silu", None, 192),
            (640, "situ", 25.0, 240),
        ):
            torch.manual_seed(1000 + t_local * 17 + rank)
            x = torch.randn((t_local, h), dtype=torch.bfloat16, device=dev) * 0.5
            logits = torch.randn((t_local, e_global), dtype=torch.float32, device=dev)
            topk_w, topk_ids = ops.moe_topk_routing(logits, top_k, scoring_func="sigmoid", renormalize=True)
            is_pad = (torch.arange(t_local, device=dev) == t_local - 1) if t_local > 4 else None
            res = torch.randn((t_local, h), dtype=torch.bfloat16, device=dev) * 0.2

            out = ops.mxfp4_mega_moe(
                x, topk_ids, topk_w, *mega_w, symm_buf,
                is_padding=is_pad, activation=act, beta=4.0, linear_beta=lb,
                routed_scaling_factor=2.0, residual=res, block_n_override=bn,
            )
            ref = _dist_ref(x, topk_ids, topk_w, res, is_pad=is_pad, activation=act, linear_beta=lb, scale=2.0)
            _assert_parity(out, ref, f"EP={ep} rank={rank} mc={use_mc} T={t_local} act={act} bn={bn}")

        # Cross-rank asymmetric Zipf skew & extreme skew parity (block_n_override=0):
        # Rank 0 heavy Zipf (bn=128 in adapt<64,128>), middle ranks uniform (bn=64), last rank 0 tokens (when ep>=3).
        for t_skew in (24, 128, 512):
            torch.manual_seed(3000 + t_skew * 13 + rank)
            xs_k = torch.randn((t_skew, h), dtype=torch.bfloat16, device=dev) * 0.4
            ws_k = torch.full((t_skew, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
            res_k = torch.randn((t_skew, h), dtype=torch.bfloat16, device=dev) * 0.2
            if ep >= 3:
                probs = torch.zeros(e_global, dtype=torch.float32, device=dev)
                probs[e_local - 4 : e_local] = torch.tensor([0.08, 0.12, 0.18, 0.30], device=dev)
                probs[e_local : (ep - 1) * e_local] = 0.32 / ((ep - 2) * e_local)
            else:
                probs = 1.0 / (torch.arange(1, e_global + 1, dtype=torch.float32, device=dev) ** 1.4)
            ids_k = _sample_from_probs(probs / probs.sum(), t_skew, top_k, dev, 4000 + t_skew * 19 + rank)

            out_k = ops.mxfp4_mega_moe(
                xs_k, ids_k, ws_k, *mega_w, symm_buf,
                activation="situ", beta=4.0, linear_beta=25.0, residual=res_k, block_n_override=0,
            )
            ref_k = _dist_ref(xs_k, ids_k, ws_k, res_k)
            _assert_parity(out_k, ref_k, f"EP={ep} rank={rank} mc={use_mc} skewed T={t_skew}")

        # Multi-replay 8-GPU CUDA Graph test (1-SM 2-layer back-to-back)
        t_g = 24
        xg = torch.randn((t_g, h), dtype=torch.bfloat16, device=dev) * 0.4
        idsg = torch.randint(0, e_global, (t_g, top_k), dtype=torch.int32, device=dev)
        wg = torch.softmax(torch.randn((t_g, top_k), dtype=torch.float32, device=dev), dim=-1)
        yg = torch.empty_like(xg)

        ops.mxfp4_mega_moe(xg, idsg, wg, *mega_w, symm_buf, out=yg)
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ops.mxfp4_mega_moe(xg, idsg, wg, *mega_w, symm_buf, out=yg)
            ops.mxfp4_mega_moe(yg, idsg, wg, *mega_w, symm_buf, out=yg)

        for rep in range(6):
            xg.normal_(0.0, 0.4)
            idsg.random_(0, e_global)
            g.replay()
            torch.cuda.synchronize()
            g_out = yg.clone()

            ops.mxfp4_mega_moe(xg, idsg, wg, *mega_w, symm_buf, out=yg)
            ops.mxfp4_mega_moe(yg, idsg, wg, *mega_w, symm_buf, out=yg)
            torch.cuda.synchronize()
            _assert_parity(g_out, yg, f"EP={ep} rank={rank} mc={use_mc} CUDA Graph rep={rep}", 0.99999, 5e-3)

        # Multi-replay 8-GPU 2-SM CUDA Graph test: 2 back-to-back calls flipping uniform (bn=64) <-> Zipf (bn=128)
        t_g2 = 128
        xg2_a = torch.randn((t_g2, h), dtype=torch.bfloat16, device=dev) * 0.4
        xg2_b = torch.randn((t_g2, h), dtype=torch.bfloat16, device=dev) * 0.4
        ids2_a = torch.randint(0, e_global, (t_g2, top_k), dtype=torch.int32, device=dev)
        ids2_b = _sample_zipf_topk(t_g2, e_global, top_k, alpha=1.4, dev=dev, seed=5100 + rank, tail_hot=True)
        wg2 = torch.softmax(torch.randn((t_g2, top_k), dtype=torch.float32, device=dev), dim=-1)
        yg2_a, yg2_b = torch.empty_like(xg2_a), torch.empty_like(xg2_b)

        ops.mxfp4_mega_moe(xg2_a, ids2_a, wg2, *mega_w, symm_buf, out=yg2_a, block_n_override=0)
        torch.cuda.synchronize()
        dist.barrier()

        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            ops.mxfp4_mega_moe(xg2_a, ids2_a, wg2, *mega_w, symm_buf, out=yg2_a, block_n_override=0)
            ops.mxfp4_mega_moe(xg2_b, ids2_b, wg2, *mega_w, symm_buf, out=yg2_b, block_n_override=0)

        for rep in range(4):
            xg2_a.normal_(0.0, 0.4)
            xg2_b.normal_(0.0, 0.4)
            u_pat = torch.randint(0, e_global, (t_g2, top_k), dtype=torch.int32, device=dev)
            z_pat = _sample_zipf_topk(t_g2, e_global, top_k, alpha=1.4, dev=dev, seed=5200 + rep * 17 + rank, tail_hot=True)
            ids2_a.copy_(u_pat if rep % 2 == 0 else z_pat)
            ids2_b.copy_(z_pat if rep % 2 == 0 else u_pat)
            g2.replay()
            torch.cuda.synchronize()
            ga_out, gb_out = yg2_a.clone(), yg2_b.clone()

            ops.mxfp4_mega_moe(xg2_a, ids2_a, wg2, *mega_w, symm_buf, out=yg2_a, block_n_override=0)
            ops.mxfp4_mega_moe(xg2_b, ids2_b, wg2, *mega_w, symm_buf, out=yg2_b, block_n_override=0)
            torch.cuda.synchronize()
            for tag, go, eo in (("a", ga_out, yg2_a), ("b", gb_out, yg2_b)):
                _assert_parity(go, eo, f"EP={ep} rank={rank} mc={use_mc} 2-SM Graph rep={rep}/{tag}")

        # Distributed concurrent auxiliary-stream deadlock stress test (1-SM Decode + 2-SM max_ctas/Prefill, Eager & Graph)
        if use_mc:
            _run_concurrent_stream_stress(
                ((8, 16, None), (128, 0, 136), (640, 240, 128)),
                mega_w,
                symm_buf,
                dev,
                e_global,
                top_k,
                h,
                distributed=True,
                rank=rank,
                ep=ep,
            )

    if rank == 0:
        print(
            f"[PASS] Distributed EP={ep} parity (MC=True/False) + 2-layer CUDA Graph x6 + "
            f"concurrent-stream 1-SM/2-SM stress x20!"
        )
    dist.barrier()
    dist.destroy_process_group()


def _run_ep8_cold_l2_benchmark() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    ep = dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    e_local, h, inter, top_k = 112, 3584, 3072, 16
    e_global = ep * e_local
    max_t_local = 4096

    # 2 independent weight slots (>3.9 GB per rank >> 126.5 MiB L2, DeepGEMM UTCCP MN-major SF)
    w_slots = []
    for _ in range(2):
        w13_q = torch.randint(0, 256, (e_local, 2 * inter, h // 2), dtype=torch.uint8, device=dev)
        w13_sf = torch.full((e_local, h // 128, 2 * inter), 0x7D7D7D7D, dtype=torch.int32, device=dev).transpose(1, 2)
        w2_q = torch.randint(0, 256, (e_local, h, inter // 2), dtype=torch.uint8, device=dev)
        w2_sf = torch.full((e_local, inter // 128, h), 0x7D7D7D7D, dtype=torch.int32, device=dev).transpose(1, 2)
        w_slots.append((w13_q, w13_sf, w2_q, w2_sf))

    symm_buf = ops.create_mxfp4_mega_moe_buffer(
        dist.group.WORLD,
        max_num_tokens=max_t_local,
        hidden_size=h,
        intermediate_size=inter,
        num_local_experts=e_local,
        top_k=top_k,
        device=dev,
        use_multicast=True,
    )

    # Warm GPU boost clocks before first timed case
    _warm = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    for _ in range(20):
        _warm = _warm @ _warm * 0.001
    del _warm
    torch.cuda.synchronize()
    dist.barrier()

    if rank == 0:
        print(
            f"=== Cold-L2 Rotating 8-GPU CUDA Graph Benchmark: laoyao mxfp4_mega_moe "
            f"(EP={ep}, E={e_global}/{e_local}, K={top_k}, H={h}, I={inter}, mc={hex(symm_buf.mc_base)}) ==="
        )

    def bench_one(label: str, t_local: int, active_global_experts: int, bn: int = 0) -> None:
        torch.manual_seed(42 + rank)
        x = torch.randn((t_local, h), dtype=torch.bfloat16, device=dev) * 0.5
        # Construct deterministic routing across `active_global_experts` distributed evenly across all EP ranks
        per_rank_active = min(e_local, max(1, active_global_experts // ep))
        pool = torch.cat(
            [torch.arange(r * e_local, r * e_local + per_rank_active, dtype=torch.int32, device=dev) for r in range(ep)]
        )
        perm_idx = torch.rand((t_local, pool.numel()), device=dev).topk(top_k, dim=-1).indices
        ids = pool[perm_idx]
        ws = torch.full((t_local, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
        out = torch.empty((t_local, h), dtype=torch.bfloat16, device=dev)

        for i in range(4):
            w13_q, w13_sf, w2_q, w2_sf = w_slots[i & 1]
            ops.mxfp4_mega_moe(x, ids, ws, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=out, block_n_override=bn)
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for s in range(2):
                w13_q, w13_sf, w2_q, w2_sf = w_slots[s]
                ops.mxfp4_mega_moe(x, ids, ws, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=out, block_n_override=bn)
        torch.cuda.synchronize()
        dist.barrier()

        samples = []
        n_replays = 3 if t_local >= 1024 else 10
        for _ in range(5):
            if t_local >= 1024:
                time.sleep(0.35)
            dist.barrier()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_replays):
                g.replay()
            ev1.record()
            torch.cuda.synchronize()
            us_local = torch.tensor(
                [ev0.elapsed_time(ev1) * 1000.0 / (2.0 * n_replays)], dtype=torch.float32, device=dev
            )
            dist.all_reduce(us_local, op=dist.ReduceOp.MAX)
            samples.append(us_local.item())
        samples.sort()
        med_us = samples[len(samples) // 2]
        if rank == 0:
            t_recv = t_local * ep
            flops_per_rank = (t_recv * top_k / ep) * (6.0 * h * inter)
            tflops = flops_per_rank / (med_us * 1e-6) / 1e12
            print(
                f"{label:42s} | T_loc={t_local:4d} (T_recv={t_recv:5d}) | actE/r={per_rank_active:3d} "
                f"| bn={bn:3d} | {med_us:7.1f} us (92L={med_us*92/1000:6.2f} ms) | {tflops:6.1f} TF/r"
            )

    # Decode regimes
    bench_one("v6  sparse (actE=12/r)", 6, 96, 0)
    bench_one("v6  random (actE=80/r)", 6, 640, 0)
    bench_one("v24 sparse (actE=20/r)", 24, 160, 0)
    bench_one("v24 random (actE=96/r)", 24, 768, 0)
    bench_one("v48 sparse (actE=25/r)", 48, 200, 0)
    bench_one("v48 medium (actE=60/r)", 48, 480, 0)
    bench_one("v48 random (actE=112/r)", 48, 896, 0)
    bench_one("B=104 (T_loc=78, actE=112/r)", 78, 896, 0)
    bench_one("B=128 (T_loc=96, hot_448)", 96, 448, 0)
    bench_one("B=128 (T_loc=96, actE=112/r)", 96, 896, 0)
    bench_one("B=160 (T_loc=120, actE=112/r)", 120, 896, 0)
    bench_one("B=256 (T_loc=192, hot_448)", 192, 448, 0)
    bench_one("B=256 (T_loc=192, actE=112/r)", 192, 896, 0)
    # Prefill & MTP Decode regimes
    bench_one("Prefill T_loc=256  (T_recv=2048)", 256, 896, 0)
    bench_one("MTP-Dec T_loc=288  (T_recv=2304)", 288, 896, 0)
    bench_one("MTP-Dec T_loc=384  (T_recv=3072)", 384, 896, 0)
    bench_one("Prefill T_loc=512  (T_recv=4096)", 512, 896, 0)
    bench_one("Prefill T_loc=1024 (T_recv=8192)", 1024, 896, 0)
    bench_one("Prefill T_loc=2048 (T_recv=16384)", 2048, 896, 0)
    bench_one("Prefill T_loc=4096 (T_recv=32768)", 4096, 896, 0)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if args.distributed:
        _run_distributed_parity()
    elif args.bench:
        _run_ep8_cold_l2_benchmark()
    else:
        test_mxfp4_mega_moe_ep1_parity_and_features()
        test_mxfp4_mega_moe_ep1_zipf_and_extreme_skew()
        test_mxfp4_mega_moe_ep1_cuda_graph_and_multilayer()
        test_mxfp4_mega_moe_fail_fast_and_zero_cutlass()
        test_mxfp4_mega_moe_2sm_ring_deadlock_and_wraparound()
        test_mxfp4_mega_moe_ep1_concurrent_stream_no_deadlock()
        print("ALL EP1 MXFP4 MEGA MOE TESTS PASSED!")
