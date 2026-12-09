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
        dec = ops.mxfp4_moe_decode(
            x,
            ref_ids,
            dw13_q,
            dw13_sf,
            dw2_q,
            dw2_sf,
            topk_weights=ref_w,
            expert_offset=0,
            activation=act,
            beta=beta,
            linear_beta=lb,
            combine=True,
            routed_scaling_factor=scale,
            residual=res,
        )
        cos_d = _cos_sim(out, dec)
        err_d = _rel_l2(out, dec)
        assert cos_d > 0.9999 and err_d < 8e-3, (
            f"EP1 T={t} act={act} bn={bn}: vs decode cos={cos_d:.6f} rel_l2={err_d:.5f}"
        )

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
        assert _cos_sim(out, ref) > 0.999, f"EP1 T={t} act={act} bn={bn}: vs ref cos={_cos_sim(out, ref):.6f}"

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
    (w13_q_s, w13_sf_s, w2_q_s, w2_sf_s), (dw13_q_s, dw13_sf_s, dw2_q_s, dw2_sf_s) = _make_weights_pair(
        4, h_small, 128, dev, seed=303
    )
    symm_s = ops.create_mxfp4_mega_moe_buffer(
        None, max_num_tokens=64, hidden_size=h_small, intermediate_size=128, num_local_experts=4, top_k=2, device=dev
    )
    xs = torch.randn((32, h_small), dtype=torch.bfloat16, device=dev) * 0.5
    ids_s = torch.randint(0, 4, (32, 2), dtype=torch.int32, device=dev)
    w_s = torch.full((32, 2), 0.5, dtype=torch.float32, device=dev)
    for bn_s in (16, 64):
        out_s = ops.mxfp4_mega_moe(xs, ids_s, w_s, w13_q_s, w13_sf_s, w2_q_s, w2_sf_s, symm_s, block_n_override=bn_s)
        dec_s = ops.mxfp4_moe_decode(
            xs,
            ids_s,
            dw13_q_s,
            dw13_sf_s,
            dw2_q_s,
            dw2_sf_s,
            topk_weights=w_s,
            expert_offset=0,
            activation="situ",
            combine=True,
        )
        assert _cos_sim(out_s, dec_s) > 0.9999 and _rel_l2(out_s, dec_s) < 8e-3, f"H=384 bn={bn_s} parity failed"

    # Duplicate expert IDs in a single token (tests cnt > 1 within same expert/v-block!)
    x_dup = torch.randn((4, h), dtype=torch.bfloat16, device=dev) * 0.5
    ids_dup = torch.tensor([[3, 3, 3, 5], [0, 1, 0, 1], [7, 7, 7, 7], [2, -1, 2, -1]], dtype=torch.int32, device=dev)
    w_dup = torch.full((4, top_k), 0.25, dtype=torch.float32, device=dev)
    out_dup = ops.mxfp4_mega_moe(x_dup, ids_dup, w_dup, w13_q, w13_sf, w2_q, w2_sf, symm_buf, block_n_override=16)
    dec_dup = ops.mxfp4_moe_decode(
        x_dup,
        ids_dup,
        dw13_q,
        dw13_sf,
        dw2_q,
        dw2_sf,
        topk_weights=w_dup,
        expert_offset=0,
        activation="situ",
        combine=True,
    )
    assert _cos_sim(out_dup, dec_dup) > 0.9999 and _rel_l2(out_dup, dec_dup) < 8e-3, "Duplicate topk_ids parity failed"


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
    assert "cutlass" not in sys.modules, "cutlass must NEVER be imported at runtime!"


def test_mxfp4_mega_moe_ep1_concurrent_stream_no_deadlock() -> None:
    """Verify cooperative 1-SM & 2-SM kernels never deadlock under concurrent aux-stream heavy GEMMs."""
    torch.manual_seed(909)
    dev = torch.device("cuda")
    e_local, h, inter, top_k = 16, 512, 256, 4
    w13_q, w13_sf, w2_q, w2_sf = _make_weights(e_local, h, inter, dev, seed=909)
    symm_buf = ops.create_mxfp4_mega_moe_buffer(
        None,
        max_num_tokens=1500,
        hidden_size=h,
        intermediate_size=inter,
        num_local_experts=e_local,
        top_k=top_k,
        device=dev,
    )
    aux_stream = torch.cuda.Stream(device=dev)
    ga = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gb = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    gc = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)

    for t, bn in ((16, 16), (512, 128), (1500, 240)):
        x = torch.randn((t, h), dtype=torch.bfloat16, device=dev) * 0.4
        ids = torch.randint(0, e_local, (t, top_k), dtype=torch.int32, device=dev)
        ws = torch.softmax(torch.randn((t, top_k), dtype=torch.float32, device=dev), dim=-1)
        out = torch.empty_like(x)
        ref = ops.mxfp4_mega_moe(x, ids, ws, w13_q, w13_sf, w2_q, w2_sf, symm_buf, block_n_override=bn).clone()
        torch.cuda.synchronize()

        # Eager concurrent stress (20 iterations)
        for _ in range(20):
            with torch.cuda.stream(aux_stream):
                torch.mm(ga, gb, out=gc)
            ops.mxfp4_mega_moe(x, ids, ws, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=out, block_n_override=bn)
        torch.cuda.synchronize()
        assert _cos_sim(out, ref) > 0.99999, f"EP1 eager concurrent bn={bn} cos={_cos_sim(out, ref):.6f}"

        # CUDA Graph concurrent stress (20 iterations)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ops.mxfp4_mega_moe(x, ids, ws, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=out, block_n_override=bn)
        torch.cuda.synchronize()
        for _ in range(20):
            with torch.cuda.stream(aux_stream):
                torch.mm(ga, gb, out=gc)
            g.replay()
        torch.cuda.synchronize()
        assert _cos_sim(out, ref) > 0.99999, f"EP1 graph concurrent bn={bn} cos={_cos_sim(out, ref):.6f}"


def _run_distributed_parity() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    ep = dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)

    e_local, h, inter, top_k = 16, 512, 256, 4
    e_global = ep * e_local
    (w13_q, w13_sf, w2_q, w2_sf), (dw13_q, dw13_sf, dw2_q, dw2_sf) = _make_weights_pair(
        e_local, h, inter, dev, seed=500 + rank
    )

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
                x,
                topk_ids,
                topk_w,
                w13_q,
                w13_sf,
                w2_q,
                w2_sf,
                symm_buf,
                is_padding=is_pad,
                activation=act,
                beta=4.0,
                linear_beta=lb,
                routed_scaling_factor=2.0,
                residual=res,
                block_n_override=bn,
            )

            # Exact distributed reference: all-gather (x, topk_ids, topk_w), run local mxfp4_moe_decode, all-reduce!
            x_all = [torch.empty_like(x) for _ in range(ep)]
            ids_eff = topk_ids.clone()
            w_eff = topk_w.clone()
            if is_pad is not None:
                ids_eff[is_pad] = -1
                w_eff[is_pad] = 0.0
            ids_all = [torch.empty_like(ids_eff) for _ in range(ep)]
            w_all = [torch.empty_like(w_eff) for _ in range(ep)]
            dist.all_gather(x_all, x)
            dist.all_gather(ids_all, ids_eff)
            dist.all_gather(w_all, w_eff)
            x_cat = torch.cat(x_all, dim=0)
            ids_cat = torch.cat(ids_all, dim=0)
            w_cat = torch.cat(w_all, dim=0)

            local_partial = ops.mxfp4_moe_decode(
                x_cat,
                ids_cat,
                dw13_q,
                dw13_sf,
                dw2_q,
                dw2_sf,
                topk_weights=w_cat,
                expert_offset=rank * e_local,
                num_global_experts=e_global,
                activation=act,
                beta=4.0,
                linear_beta=lb,
                combine=True,
                routed_scaling_factor=2.0,
            ).float()
            dist.all_reduce(local_partial, op=dist.ReduceOp.SUM)
            ref = (local_partial[rank * t_local : (rank + 1) * t_local] + res.float()).to(torch.bfloat16)

            cos = _cos_sim(out, ref)
            err = _rel_l2(out, ref)
            assert cos > 0.9999 and err < 8e-3, (
                f"EP={ep} rank={rank} mc={use_mc} T={t_local} act={act} bn={bn}: cos={cos:.6f} rel_l2={err:.5f}"
            )

        # Multi-replay 8-GPU CUDA Graph test
        t_g = 24
        xg = torch.randn((t_g, h), dtype=torch.bfloat16, device=dev) * 0.4
        idsg = torch.randint(0, e_global, (t_g, top_k), dtype=torch.int32, device=dev)
        wg = torch.softmax(torch.randn((t_g, top_k), dtype=torch.float32, device=dev), dim=-1)
        yg = torch.empty_like(xg)

        ops.mxfp4_mega_moe(xg, idsg, wg, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=yg)
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ops.mxfp4_mega_moe(xg, idsg, wg, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=yg)
            ops.mxfp4_mega_moe(yg, idsg, wg, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=yg)

        for rep in range(6):
            xg.normal_(0.0, 0.4)
            idsg.random_(0, e_global)
            g.replay()
            torch.cuda.synchronize()
            g_out = yg.clone()

            ops.mxfp4_mega_moe(xg, idsg, wg, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=yg)
            ops.mxfp4_mega_moe(yg, idsg, wg, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=yg)
            torch.cuda.synchronize()
            assert _cos_sim(g_out, yg) > 0.99999 and _rel_l2(g_out, yg) < 5e-3, (
                f"EP={ep} rank={rank} mc={use_mc} CUDA Graph rep={rep} mismatch: "
                f"cos={_cos_sim(g_out, yg):.7f} rel_l2={_rel_l2(g_out, yg):.6f}"
            )

        # Distributed concurrent auxiliary-stream deadlock stress test (1-SM Decode + 2-SM Prefill, Eager & Graph)
        if use_mc:
            aux_stream = torch.cuda.Stream(device=dev)
            ga = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
            gb = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
            gc = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)
            for t_s, bn_s in ((8, 16), (640, 240)):
                xs = torch.randn((t_s, h), dtype=torch.bfloat16, device=dev) * 0.4
                idss = torch.randint(0, e_global, (t_s, top_k), dtype=torch.int32, device=dev)
                ws_s = torch.softmax(torch.randn((t_s, top_k), dtype=torch.float32, device=dev), dim=-1)
                ys = torch.empty_like(xs)
                ref_s = ops.mxfp4_mega_moe(
                    xs, idss, ws_s, w13_q, w13_sf, w2_q, w2_sf, symm_buf, block_n_override=bn_s
                ).clone()
                torch.cuda.synchronize()
                dist.barrier()

                for _ in range(20):
                    with torch.cuda.stream(aux_stream):
                        torch.mm(ga, gb, out=gc)
                    ops.mxfp4_mega_moe(
                        xs, idss, ws_s, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=ys, block_n_override=bn_s
                    )
                torch.cuda.synchronize()
                dist.barrier()
                assert _cos_sim(ys, ref_s) > 0.9999, (
                    f"EP={ep} rank={rank} eager concurrent bn={bn_s} cos={_cos_sim(ys, ref_s):.6f}"
                )

                gs = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gs):
                    ops.mxfp4_mega_moe(
                        xs, idss, ws_s, w13_q, w13_sf, w2_q, w2_sf, symm_buf, out=ys, block_n_override=bn_s
                    )
                torch.cuda.synchronize()
                dist.barrier()
                for _ in range(20):
                    with torch.cuda.stream(aux_stream):
                        torch.mm(ga, gb, out=gc)
                    gs.replay()
                torch.cuda.synchronize()
                dist.barrier()
                assert _cos_sim(ys, ref_s) > 0.9999, (
                    f"EP={ep} rank={rank} graph concurrent bn={bn_s} cos={_cos_sim(ys, ref_s):.6f}"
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
        test_mxfp4_mega_moe_ep1_cuda_graph_and_multilayer()
        test_mxfp4_mega_moe_fail_fast_and_zero_cutlass()
        test_mxfp4_mega_moe_ep1_concurrent_stream_no_deadlock()
        print("ALL EP1 MXFP4 MEGA MOE TESTS PASSED!")
