"""Public Blackwell SM100/SM103 Unified Fused EP MegaMoE API (`mxfp4_mega_moe`).

Covers BOTH Decode (`T_local = 1..256`) and Prefill (`T_local = 256..4096+`) across `EP in [1..8]`:
- Small/Mid Decode (`kBlockN in {16, 32}`): single-launch persistent 1-SM kernel fusing
  512B/warp coalesced MXFP8 input quantization + NVSwitch Multicast / P2P Dispatch,
  partitioned local routing, direct TMA `gather4` Swap-AB `tcgen05` MXFP4xMXFP8 FC1 +
  SiTU/SiLU + online MXFP8 requantization, dynamic-N FC2 with 100% overlapped NVLink P2P
  FP32-v4 atomic combine into L2-hot `combine_buf`, and 128-bit vectorized BF16 output.
- Large Decode & Prefill (`kBlockN in {64, 128, 192, 240}`): single-launch persistent cooperative
  2-SM Cluster (`cta_group::2`, M=256, 16 warps: 4 pull-dispatch + 4 decoupled TMA/MMA/sched + 8 epi)
  fusing Phase 0 local quant, overlapped NVLink 1D-TMA pull-dispatch into L2-hot `l1_x`/`act` rings,
  dual-die interleaved FC1/FC2, 256B-coalesced `red.v4.bf16x2` NVLink combine, EP Barrier #2, and BF16 output.

100% CUDA Graph capture/replay safe (zero CPU sync) and accepts DeepGEMM-compatible
8-row interleaved `[gate:8, up:8]` MXFP4 weights + UTCCP MN-major `int32` scale factors
(bit-exact with `deep_gemm.transform_weights_for_mega_moe_inference` and
`pack_mxfp4_moe_weights(..., layout="mega_moe")`) for zero-copy weight sharing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops.api.moe import (
    _check_f32_scalar,
    _check_int,
    _check_row_major_2d,
)
from laoyao_ops.kernels.sm100.moe.mega_moe.mxfp4_mega_moe import (
    MAX_EP_SIZE,
    mxfp4_mega_moe_symm_bytes,
    mxfp4_mega_moe_workspace_bytes,
)

__all__ = [
    "MegaMoESymmBuffer",
    "create_mxfp4_mega_moe_buffer",
    "mxfp4_mega_moe",
]

_MEGA_MOE_KEYS: dict[str, StaticKey] = {
    "situ": canonicalize_key(activation="situ"),
    "silu": canonicalize_key(activation="silu"),
}
_AOT_FN_CACHE: dict[tuple[str, int], Any] = register_kernel_cache({})
_FP4_X2_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)
_WEIGHT_Q_DTYPES = (torch.uint8, _FP4_X2_DTYPE) if _FP4_X2_DTYPE is not None else (torch.uint8,)


def _check_utccp_sf(
    name: str, sf: torch.Tensor, dev: torch.device, e_local: int, n_dim: int, k_dim: int
) -> torch.Tensor:
    k_pack = k_dim >> 7
    if (
        not isinstance(sf, torch.Tensor)
        or not sf.is_cuda
        or sf.device != dev
        or sf.dtype is not torch.int32
        or sf.ndim != 3
        or sf.shape != (e_local, n_dim, k_pack)
    ):
        raise ValueError(
            f"mxfp4_mega_moe: {name} must be CUDA int32 UTCCP MN-major {(e_local, n_dim, k_pack)}, "
            f"got {getattr(sf, 'dtype', None)} {getattr(sf, 'shape', type(sf))}"
        )
    st0, st1, st2 = sf.stride()
    if st1 != 1 or (k_pack > 1 and st2 != n_dim) or (e_local > 1 and st0 != n_dim * k_pack):
        raise ValueError(
            f"mxfp4_mega_moe: {name} must have MN-major UTCCP strides "
            f"({n_dim * k_pack}, 1, {n_dim}), got {sf.stride()}"
        )
    return sf


def _validate_mega_moe_weights_and_act(
    dev: torch.device,
    h: int,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    activation: str,
    beta: float,
    linear_beta: Optional[float],
) -> tuple[int, int, float, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if activation not in _MEGA_MOE_KEYS:
        raise ValueError(f"mxfp4_mega_moe: activation must be 'situ' or 'silu', got {activation!r}")
    beta_f = _check_f32_scalar("beta", beta, positive=True) if activation == "situ" else 0.0
    if linear_beta is None:
        linear_beta_f = 0.0
    else:
        if activation != "situ":
            raise ValueError("mxfp4_mega_moe: linear_beta is only valid when activation='situ'")
        linear_beta_f = _check_f32_scalar("linear_beta", linear_beta, positive=True)

    if (
        not isinstance(w13_q, torch.Tensor)
        or not w13_q.is_cuda
        or w13_q.device != dev
        or w13_q.dtype not in _WEIGHT_Q_DTYPES
        or w13_q.ndim != 3
        or not w13_q.is_contiguous()
    ):
        raise ValueError("mxfp4_mega_moe: w13_q must be contiguous 3D CUDA uint8/fp4x2 tensor")
    if (
        not isinstance(w2_q, torch.Tensor)
        or not w2_q.is_cuda
        or w2_q.device != dev
        or w2_q.dtype not in _WEIGHT_Q_DTYPES
        or w2_q.ndim != 3
        or not w2_q.is_contiguous()
    ):
        raise ValueError("mxfp4_mega_moe: w2_q must be contiguous 3D CUDA uint8/fp4x2 tensor")

    e_local, two_i, h_half = w13_q.shape
    if e_local < 1 or h_half != h // 2 or two_i < 256 or (two_i % 256) != 0:
        raise ValueError(
            f"mxfp4_mega_moe: invalid w13_q shape {tuple(w13_q.shape)} for H={h} (requires 2*I % 256 == 0)"
        )
    inter = two_i // 2
    if w2_q.shape != (e_local, h, inter // 2):
        raise ValueError(f"mxfp4_mega_moe: w2_q shape {tuple(w2_q.shape)} != {(e_local, h, inter // 2)}")

    w13_sf_checked = _check_utccp_sf("w13_sf", w13_sf, dev, e_local, two_i, h)
    w2_sf_checked = _check_utccp_sf("w2_sf", w2_sf, dev, e_local, h, inter)
    w13_q_u8 = w13_q if w13_q.dtype is torch.uint8 else w13_q.view(torch.uint8)
    w2_q_u8 = w2_q if w2_q.dtype is torch.uint8 else w2_q.view(torch.uint8)
    return e_local, inter, beta_f, linear_beta_f, w13_q_u8, w13_sf_checked, w2_q_u8, w2_sf_checked


@dataclass
class MegaMoESymmBuffer:
    """Reusable double-buffered NVLink symmetric memory handle for `mxfp4_mega_moe`.

    One buffer is shared across all MoE layers in a model and safely supports infinite
    consecutive layers and CUDA Graph capture/replays via GPU-resident monotonic generation.
    """

    ep_rank: int
    ep_size: int
    max_num_tokens: int
    hidden_size: int
    intermediate_size: int
    num_local_experts: int
    top_k: int
    device: torch.device
    peer_ptrs_cpu: torch.Tensor   # CPU int64[ep_size], 1024B aligned
    mc_base: int                  # NVSwitch multicast base (1024B aligned) or 0
    local_state: torch.Tensor     # CUDA int32[8]: [0]=grid_cnt, [1]=phase_flag, [2..3]=uint64 gen
    workspace: torch.Tensor       # CUDA uint8[ws_bytes]
    _raw_symm: torch.Tensor       # keeps symmetric allocation alive
    _symm_hdl: Any                # keeps PyTorch symmetric memory handle alive
    _dummy_u8: torch.Tensor       # 1-byte CUDA dummy for optional is_padding
    _dummy_bf16: torch.Tensor     # 1-elem CUDA dummy for optional residual


def create_mxfp4_mega_moe_buffer(
    ep_group: Optional[dist.ProcessGroup],
    *,
    max_num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
    device: Optional[torch.device] = None,
    use_multicast: bool = True,
) -> MegaMoESymmBuffer:
    """Allocate a double-buffered NVLink symmetric buffer + local workspace for `mxfp4_mega_moe`.

    Args:
        ep_group: PyTorch distributed process group spanning the EP ranks (`world_size in [1..8]`).
            Pass `None` for single-GPU (`ep_size=1`).
        max_num_tokens: Maximum local tokens per rank passed to `mxfp4_mega_moe`.
        hidden_size: Model hidden dimension `H` (positive multiple of 128).
        intermediate_size: Per-expert local intermediate dimension `I` (positive multiple of 128).
        num_local_experts: Local experts owned by each EP rank.
        top_k: Number of routed experts per token.
        device: Target CUDA device (defaults to current CUDA device).
        use_multicast: Enable Blackwell NVSwitch `multimem.st` broadcast when supported by hardware.
    """
    max_num_tokens = _check_int("max_num_tokens", max_num_tokens, lo=1)
    hidden_size = _check_int("hidden_size", hidden_size, lo=128)
    intermediate_size = _check_int("intermediate_size", intermediate_size, lo=128)
    num_local_experts = _check_int("num_local_experts", num_local_experts, lo=1)
    top_k = _check_int("top_k", top_k, lo=1)
    if (hidden_size % 128) != 0 or (intermediate_size % 128) != 0:
        raise ValueError(
            f"create_mxfp4_mega_moe_buffer: hidden_size ({hidden_size}) and "
            f"intermediate_size ({intermediate_size}) must be multiples of 128"
        )

    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"create_mxfp4_mega_moe_buffer requires a CUDA device, got {dev}")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())

    if ep_group is None:
        ep_rank, ep_size = 0, 1
    else:
        ep_size = dist.get_world_size(ep_group)
        ep_rank = dist.get_rank(ep_group)
    if ep_size < 1 or ep_size > MAX_EP_SIZE:
        raise ValueError(f"create_mxfp4_mega_moe_buffer: ep_size={ep_size} must be in [1, {MAX_EP_SIZE}]")
    e_glob = ep_size * num_local_experts
    if top_k > e_glob:
        raise ValueError(
            f"create_mxfp4_mega_moe_buffer: top_k ({top_k}) must be <= ep_size * num_local_experts ({e_glob})"
        )

    symm_bytes = mxfp4_mega_moe_symm_bytes(ep_size, max_num_tokens, hidden_size, top_k, num_local_experts)
    ws_bytes = mxfp4_mega_moe_workspace_bytes(
        ep_size, max_num_tokens, top_k, num_local_experts, hidden_size, intermediate_size
    )

    local_state = torch.zeros((8,), dtype=torch.int32, device=dev)
    workspace = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)
    dummy_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
    dummy_bf16 = torch.empty((1, 1), dtype=torch.bfloat16, device=dev)

    if ep_size == 1:
        raw_symm = torch.zeros((symm_bytes + 1024,), dtype=torch.uint8, device=dev)
        torch.cuda.synchronize(dev)
        base0 = raw_symm.data_ptr()
        pad = (1024 - (base0 & 1023)) & 1023
        peer_ptrs_cpu = torch.tensor([base0 + pad], dtype=torch.int64, device="cpu")
        mc_base = 0
        symm_hdl = None
    else:
        import torch.distributed._symmetric_memory as symm_mem

        raw_symm = symm_mem.empty((symm_bytes + 1024,), dtype=torch.uint8, device=dev)
        symm_hdl = symm_mem.rendezvous(raw_symm, group=ep_group)
        raw_symm.zero_()
        torch.cuda.synchronize(dev)
        dist.barrier(group=ep_group)

        raw_ptrs = list(symm_hdl.buffer_ptrs)
        if len(raw_ptrs) != ep_size:
            raise RuntimeError(
                f"create_mxfp4_mega_moe_buffer: expected {ep_size} peer buffer_ptrs, got {len(raw_ptrs)}"
            )
        pad = (1024 - (raw_ptrs[0] & 1023)) & 1023
        aligned_ptrs = [p + pad for p in raw_ptrs]
        for r, p in enumerate(aligned_ptrs):
            if (p & 1023) != 0:
                raise RuntimeError(
                    f"create_mxfp4_mega_moe_buffer: peer rank {r} symmetric ptr {hex(p)} not 1024B aligned"
                )
        peer_ptrs_cpu = torch.tensor(aligned_ptrs, dtype=torch.int64, device="cpu")
        raw_mc = int(symm_hdl.multicast_ptr)
        mc_base = (raw_mc + pad) if (use_multicast and raw_mc != 0 and ((raw_mc + pad) & 1023) == 0) else 0

    return MegaMoESymmBuffer(
        ep_rank=ep_rank,
        ep_size=ep_size,
        max_num_tokens=max_num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_local_experts,
        top_k=top_k,
        device=dev,
        peer_ptrs_cpu=peer_ptrs_cpu,
        mc_base=mc_base,
        local_state=local_state,
        workspace=workspace,
        _raw_symm=raw_symm,
        _symm_hdl=symm_hdl,
        _dummy_u8=dummy_u8,
        _dummy_bf16=dummy_bf16,
    )


def mxfp4_mega_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    symm_buf: MegaMoESymmBuffer,
    *,
    expert_offset: Optional[int] = None,
    is_padding: Optional[torch.Tensor] = None,
    activation: str = "situ",
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
    routed_scaling_factor: float = 1.0,
    residual: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    block_n_override: int = 0,
    max_ctas: Optional[int] = None,
) -> torch.Tensor:
    """Fused EP NVLink + Blackwell SM100/SM103 `tcgen05` MXFP4xMXFP8 MegaMoE (Decode + Prefill).

    All EP ranks in `symm_buf`'s process group must invoke `mxfp4_mega_moe` collectively
    with the same `T_local = x.shape[0]` (padded ranks pass `is_padding`).

    `max_ctas`: Optional upper bound on launched CTAs so remaining SMs stay free for concurrent
        side-stream kernels (e.g., Shared Expert `gate_up + SiTU`). When `None`, uses all SMs on
        the device. For 2-SM regimes, must be `>= 2` and is rounded down to an even CTA count
        `<= device_2sm_grid`; for 1-SM regimes, clamped to `[1, sm_count]`.
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("mxfp4_mega_moe requires CUDA bfloat16 input x [T_local, H]")
    _check_row_major_2d("mxfp4_mega_moe", "x", x, align_bytes=16, stride_div=8)
    dev = x.device
    if dev != symm_buf.device:
        raise ValueError(f"mxfp4_mega_moe: x device {dev} != symm_buf.device {symm_buf.device}")

    t_local, h = x.shape
    if h != symm_buf.hidden_size:
        raise ValueError(f"mxfp4_mega_moe: x hidden_size={h} != symm_buf.hidden_size={symm_buf.hidden_size}")
    if t_local > symm_buf.max_num_tokens:
        raise ValueError(f"mxfp4_mega_moe: T_local={t_local} exceeds symm_buf.max_num_tokens={symm_buf.max_num_tokens}")

    if (
        not isinstance(topk_ids, torch.Tensor)
        or not topk_ids.is_cuda
        or topk_ids.device != dev
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_ids.ndim != 2
        or not topk_ids.is_contiguous()
        or topk_ids.shape != (t_local, symm_buf.top_k)
    ):
        raise ValueError(
            f"mxfp4_mega_moe: topk_ids must be contiguous CUDA int32/int64 {(t_local, symm_buf.top_k)}"
        )

    if (
        not isinstance(topk_weights, torch.Tensor)
        or not topk_weights.is_cuda
        or topk_weights.device != dev
        or topk_weights.dtype not in (torch.float32, torch.bfloat16)
        or topk_weights.ndim != 2
        or not topk_weights.is_contiguous()
        or topk_weights.shape != (t_local, symm_buf.top_k)
    ):
        raise ValueError(
            f"mxfp4_mega_moe: topk_weights must be contiguous CUDA fp32/bf16 {(t_local, symm_buf.top_k)}"
        )

    num_local_experts, inter, beta_f, linear_beta_f, w13_q_u8, w13_sf_kn, w2_q_u8, w2_sf_kn = (
        _validate_mega_moe_weights_and_act(dev, h, w13_q, w13_sf, w2_q, w2_sf, activation, beta, linear_beta)
    )
    if num_local_experts != symm_buf.num_local_experts or inter != symm_buf.intermediate_size:
        raise ValueError(
            f"mxfp4_mega_moe: weights (E_local={num_local_experts}, I={inter}) do not match "
            f"symm_buf (E_local={symm_buf.num_local_experts}, I={symm_buf.intermediate_size})"
        )

    if expert_offset is None:
        eff_offset = symm_buf.ep_rank * num_local_experts
    else:
        eff_offset = _check_int("expert_offset", expert_offset, lo=0)

    scale_f = _check_f32_scalar("routed_scaling_factor", routed_scaling_factor)
    max_ctas_i = 0 if max_ctas is None else _check_int("max_ctas", max_ctas, lo=1)

    if is_padding is not None:
        if (
            not isinstance(is_padding, torch.Tensor)
            or not is_padding.is_cuda
            or is_padding.device != dev
            or is_padding.dtype not in (torch.bool, torch.uint8, torch.int32)
            or is_padding.ndim != 1
            or not is_padding.is_contiguous()
            or is_padding.shape[0] != t_local
        ):
            raise ValueError(f"mxfp4_mega_moe: is_padding must be contiguous CUDA bool/uint8/int32 [{t_local}]")
        pad_arg = is_padding.view(torch.uint8) if is_padding.dtype == torch.bool else is_padding
        has_pad = 1
    else:
        pad_arg = symm_buf._dummy_u8
        has_pad = 0

    if residual is not None:
        if not isinstance(residual, torch.Tensor) or not residual.is_cuda or residual.device != dev or residual.dtype != torch.bfloat16:
            raise ValueError("mxfp4_mega_moe: residual must be CUDA bfloat16 [T_local, H]")
        _check_row_major_2d("mxfp4_mega_moe", "residual", residual, align_bytes=16, stride_div=8)
        if residual.shape != (t_local, h):
            raise ValueError(f"mxfp4_mega_moe: residual shape {tuple(residual.shape)} != {(t_local, h)}")
        res_arg = residual
        has_res = 1
    else:
        res_arg = symm_buf._dummy_bf16
        has_res = 0

    if out is None:
        out_t = torch.empty((t_local, h), dtype=torch.bfloat16, device=dev)
    else:
        if not isinstance(out, torch.Tensor) or not out.is_cuda or out.device != dev or out.dtype != torch.bfloat16:
            raise ValueError("mxfp4_mega_moe: out must be CUDA bfloat16 [T_local, H]")
        _check_row_major_2d("mxfp4_mega_moe", "out", out, align_bytes=16, stride_div=8, is_output=True)
        if out.shape != (t_local, h):
            raise ValueError(f"mxfp4_mega_moe: out shape {tuple(out.shape)} != {(t_local, h)}")
        out_t = out

    fn_key = (activation, dev.index)
    fn = _AOT_FN_CACHE.get(fn_key)
    if fn is None:
        fn = require_aot_kernel("mxfp4_mega_moe", _MEGA_MOE_KEYS[activation], device_index=dev.index)
        _AOT_FN_CACHE[fn_key] = fn
    if t_local == 0:
        return out_t

    fn(
        x,
        topk_ids,
        topk_weights,
        pad_arg,
        res_arg,
        w13_q_u8,
        w13_sf_kn,
        w2_q_u8,
        w2_sf_kn,
        out_t,
        symm_buf.peer_ptrs_cpu,
        symm_buf.local_state,
        symm_buf.workspace,
        symm_buf.mc_base,
        symm_buf.ep_rank,
        symm_buf.ep_size,
        symm_buf.max_num_tokens,
        eff_offset,
        has_pad,
        has_res,
        block_n_override,
        max_ctas_i,
        scale_f,
        beta_f,
        linear_beta_f,
    )
    return out_t
