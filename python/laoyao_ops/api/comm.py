"""Public Blackwell SM100/SM103 MNNVL Lamport Collective APIs (`lamport_all_gather`, `lamport_reduce_scatter`).

High-bandwidth NVLink/NVSwitch collectives built over PyTorch symmetric memory
(`torch.distributed._symmetric_memory`), aligned with `MegaMoESymmBuffer`:
- Three size-specialized regimes sharing the same symmetric buffer (`num_stages=3` default,
  or `num_stages=2` MC-only mode saving 1/3 symmetric memory):
  1. Direct symmetric multicast (`out_mc_ptr` set): 1-pass zero-entry-barrier 256-bit
     `STG.E.NA.EFL2.256` NVSwitch multicast + single fused exit barrier + Blackwell PDL.
  2. Direct 3-stage lock-free Lamport (`total_bytes <= stage_bytes`, Decode & medium payloads):
     fine-grained 1-pack/thread CTAs (role-specialized RS), zero entry barrier, zero exit system
     fence (`red.async.release.global.gpu`), early Blackwell PDL trigger, and ready-first polling.
  3. Single-launch CTA-major large-payload path (`total_bytes > stage_bytes`):
     L2-resident 1-Hop Latin-Square TMA AG (with optional fused Direct-Scatter) /
     1-Hop Peer-Burst exact-FP32 RS.
- Zero CPU sync (100% Full CUDA Graph capture/replay safe, freely interleaving Direct & Large).
- Automatic 16B-aligned chunking with no max tensor size limit.
- Supports `world_size in {2, 4, 6, 8}` and `dtype in {bfloat16, float16, float32}`
  (non-negative `int32` metadata may reuse `lamport_all_gather` via `.view(torch.float32)`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional

import torch
import torch.distributed as dist

from laoyao_ops._core.loader import register_kernel_cache, require_aot_kernel
from laoyao_ops._core.registry import StaticKey, canonicalize_key
from laoyao_ops._core.workspace import get_dummy_tensor
from laoyao_ops.kernels.sm100.comm.lamport_comm import SUPPORTED_WORLD_SIZES

__all__ = [
    "LamportCommBuffer",
    "create_lamport_comm_buffer",
    "lamport_all_gather",
    "lamport_reduce_scatter",
]

_ALIGN_BYTES = 256
_SENTINEL_I32 = -0x80000000  # 0x80000000U
_MAX_STAGE_PACKS = 0xFFFFFFFF
_LARGE_FLAG_BYTES = 96 * 24 * 128  # 96 CTAs x 24 128B-isolated uint32 flags (288 KiB)
_MC_GEMM_RS_FLAG_BYTES = 16384 * 4  # 16,384 int32 flags (64 KiB) for NVSwitch multimem GEMM-RS
_NUM_EPOCH_WORDS = 7               # [cur_stage, cta_done, dirty0..2, large_epoch, last_was_large]
_NUM_MC_BARRIER_SLOTS = 8          # Direct MC AG isolated exit barrier slots [0..7]

_AG_KEY: StaticKey = canonicalize_key()
_RS_DTYPE_KEYS: dict[torch.dtype, StaticKey] = {
    torch.bfloat16: canonicalize_key(dtype="bf16"),
    torch.float16: canonicalize_key(dtype="fp16"),
    torch.float32: canonicalize_key(dtype="fp32"),
}
_AOT_FN_CACHE: dict[tuple[str, StaticKey, int], Any] = register_kernel_cache({})


def _get_empty_i32(device: torch.device) -> torch.Tensor:
    return get_dummy_tensor(device, torch.int32, (0,))


def _get_aot_fn(op_name: str, key: StaticKey, device_index: int) -> Any:
    cache_key = (op_name, key, device_index)
    fn = _AOT_FN_CACHE.get(cache_key)
    if fn is None:
        fn = require_aot_kernel(op_name, key, device_index=device_index)
        _AOT_FN_CACHE[cache_key] = fn
    return fn


def _validate_max_ctas(op_name: str, max_ctas: Optional[int]) -> int:
    if max_ctas is None:
        return 0
    if isinstance(max_ctas, bool) or not isinstance(max_ctas, int) or max_ctas < 1:
        raise ValueError(f"{op_name}: max_ctas must be a positive int, got {max_ctas!r}")
    return max_ctas


def _validate_barrier_slot(op_name: str, barrier_slot: int) -> int:
    if (
        isinstance(barrier_slot, bool)
        or not isinstance(barrier_slot, int)
        or not (0 <= barrier_slot < _NUM_MC_BARRIER_SLOTS)
    ):
        raise ValueError(
            f"{op_name}: barrier_slot must be an int in [0, {_NUM_MC_BARRIER_SLOTS - 1}], "
            f"got {barrier_slot!r}"
        )
    return barrier_slot


def _validate_dst_row_indices(
    op_name: str,
    dst_row_indices: torch.Tensor,
    dev: torch.device,
    world_size: int,
    rows_per_rank: int,
    out_buffers: tuple[torch.Tensor, ...],
) -> int:
    if not isinstance(dst_row_indices, torch.Tensor) or not dst_row_indices.is_cuda:
        raise ValueError(f"{op_name}: dst_row_indices must be a CUDA tensor")
    if dst_row_indices.device != dev:
        raise ValueError(f"{op_name}: dst_row_indices device {dst_row_indices.device} != {dev}")
    if dst_row_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"{op_name}: dst_row_indices dtype must be int32 or int64, got {dst_row_indices.dtype}"
        )
    if not dst_row_indices.is_contiguous():
        raise ValueError(f"{op_name}: dst_row_indices must be contiguous")
    m_total = world_size * rows_per_rank
    if m_total > 0x7FFFFFFF:
        raise ValueError(
            f"{op_name}: total rows ({m_total}) exceeds int32 limit for dst_row_indices"
        )
    idx_shape = tuple(dst_row_indices.shape)
    if idx_shape == (m_total,) or idx_shape == (world_size, rows_per_rank):
        return 1
    if idx_shape == (rows_per_rank,):
        return 2
    raise ValueError(
        f"{op_name}: dst_row_indices shape {idx_shape} must be "
        f"({m_total},), ({world_size}, {rows_per_rank}), or ({rows_per_rank},)"
    )


def _validate_comm_input(
    op_name: str,
    x: torch.Tensor,
    comm_buf: LamportCommBuffer,
) -> tuple[torch.device, int]:
    if not isinstance(comm_buf, LamportCommBuffer):
        raise ValueError(f"{op_name}: comm_buf must be a LamportCommBuffer")
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError(f"{op_name}: x must be a CUDA tensor")
    dev = x.device
    if dev != comm_buf.device:
        raise ValueError(f"{op_name}: x device {dev} != comm_buf.device {comm_buf.device}")
    if x.dtype not in _RS_DTYPE_KEYS:
        raise ValueError(
            f"{op_name}: x.dtype must be bfloat16, float16, or float32, got {x.dtype}"
        )
    if x.ndim < 1 or not x.is_contiguous():
        raise ValueError(
            f"{op_name}: x must be a contiguous >=1D CUDA tensor, "
            f"got ndim={x.ndim}, contiguous={x.is_contiguous()}"
        )
    if x.numel() > 0 and (x.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: x data_ptr must be 16-byte aligned")
    return dev, comm_buf.world_size


def _prepare_out_tensor(
    op_name: str,
    x: torch.Tensor,
    out_shape: tuple[int, ...],
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    if out is None:
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    if (
        not isinstance(out, torch.Tensor)
        or not out.is_cuda
        or out.device != x.device
        or out.dtype != x.dtype
        or tuple(out.shape) != out_shape
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"{op_name}: out must be contiguous CUDA {x.dtype} tensor of shape {out_shape} "
            f"on {x.device}"
        )
    if out.numel() > 0 and (out.data_ptr() & 15) != 0:
        raise ValueError(f"{op_name}: out data_ptr must be 16-byte aligned")
    return out


@dataclass
class LamportCommBuffer:
    """Reusable NVLink/NVSwitch symmetric buffer for Lamport AG / RS & `gemm_reduce_scatter`.

    Supports two modes:
    - `num_stages=3` (default): full 3-stage Direct Lamport + Large AG/RS + `gemm_reduce_scatter`
      + direct multicast `lamport_all_gather(..., out_mc_ptr=...)` on a single shared buffer.
    - `num_stages=2` (MC-only): saves 1/3 symmetric memory for NVSwitch multicast `gemm_reduce_scatter`
      and `lamport_all_gather(..., out_mc_ptr=...)` (requires `use_multicast=True` and NVSwitch).
    """

    rank: int
    world_size: int
    stage_bytes: int
    device: torch.device
    peer_ptrs_cpu: torch.Tensor  # CPU int64[world_size], 256B aligned
    mc_base: int                 # NVSwitch multicast base (256B aligned) or 0
    epochs: torch.Tensor         # CUDA int32[7]: [cur_stage, cta_done, dirty[0..2], large_ep, was_large]
    _raw_symm: torch.Tensor      # keeps symmetric allocation alive
    _symm_hdl: Any               # keeps PyTorch symmetric memory handle alive
    num_stages: int = 3          # 3 (full) or 2 (MC-only)
    _self_base: int = field(init=False)
    _dev_idx: int = field(init=False)

    def __post_init__(self) -> None:
        self._self_base = int(self.peer_ptrs_cpu[self.rank].item())
        self._dev_idx = int(self.device.index)

    @property
    def use_multicast(self) -> bool:
        return self.mc_base != 0

    @property
    def total_bytes(self) -> int:
        return self.num_stages * self.stage_bytes


def create_lamport_comm_buffer(
    group: dist.ProcessGroup,
    *,
    stage_bytes: int = 64 * 1024 * 1024,
    device: Optional[torch.device] = None,
    use_multicast: bool = True,
    num_stages: int = 3,
) -> LamportCommBuffer:
    """Allocate and rendezvous an MNNVL Lamport symmetric communication buffer.

    Args:
        group: Single-node NVLink process group with `world_size in {2, 4, 6, 8}`.
        stage_bytes: Capacity in bytes of a single stage (total `num_stages * stage_bytes`
            per rank; must be divisible by 16 and `>= world_size * 16`).
        device: Target CUDA device (defaults to current CUDA device).
        use_multicast: Enable NVSwitch multicast when supported (required for `num_stages=2`).
        num_stages: Number of stages (`3` for full Direct+Large+MC support, `2` for MC-only
            `gemm_reduce_scatter` & `lamport_all_gather(..., out_mc_ptr=...)`).
    """
    if group is None:
        raise ValueError("create_lamport_comm_buffer: group must be a valid ProcessGroup")
    if not isinstance(use_multicast, bool):
        raise ValueError(f"create_lamport_comm_buffer: use_multicast must be bool, got {use_multicast!r}")
    if isinstance(num_stages, bool) or not isinstance(num_stages, int) or num_stages not in (2, 3):
        raise ValueError(
            f"create_lamport_comm_buffer: num_stages must be 2 or 3, got {num_stages!r}"
        )
    if num_stages == 2 and not use_multicast:
        raise ValueError(
            "create_lamport_comm_buffer: num_stages=2 (MC-only mode) requires use_multicast=True"
        )

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"create_lamport_comm_buffer: world_size={world_size} not in {SUPPORTED_WORLD_SIZES}"
        )

    if isinstance(stage_bytes, bool) or not isinstance(stage_bytes, int):
        raise ValueError(f"create_lamport_comm_buffer: stage_bytes must be int, got {stage_bytes!r}")
    if stage_bytes < world_size * 16 or (stage_bytes % 16) != 0 or (stage_bytes // 16) > _MAX_STAGE_PACKS:
        raise ValueError(
            f"create_lamport_comm_buffer: stage_bytes ({stage_bytes}) must be divisible by 16 "
            f"and in [{world_size * 16}, {_MAX_STAGE_PACKS * 16}]"
        )

    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"create_lamport_comm_buffer: requires a CUDA device, got {dev}")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())

    import torch.distributed._symmetric_memory as symm_mem

    total_bytes = num_stages * stage_bytes
    flag_bytes = _LARGE_FLAG_BYTES + _MC_GEMM_RS_FLAG_BYTES
    raw_symm = symm_mem.empty(
        (total_bytes + flag_bytes + _ALIGN_BYTES,), dtype=torch.uint8, device=dev
    )
    symm_hdl = symm_mem.rendezvous(raw_symm, group=group)

    raw_ptrs = list(symm_hdl.buffer_ptrs)
    if len(raw_ptrs) != world_size:
        raise RuntimeError(
            f"create_lamport_comm_buffer: expected {world_size} peer buffer_ptrs, got {len(raw_ptrs)}"
        )

    pad = (_ALIGN_BYTES - (raw_ptrs[0] & (_ALIGN_BYTES - 1))) & (_ALIGN_BYTES - 1)
    aligned_ptrs = [p + pad for p in raw_ptrs]
    for r, p in enumerate(aligned_ptrs):
        if (p & (_ALIGN_BYTES - 1)) != 0:
            raise RuntimeError(
                f"create_lamport_comm_buffer: peer rank {r} symmetric ptr {hex(p)} not {_ALIGN_BYTES}B aligned"
            )

    raw_mc = int(symm_hdl.multicast_ptr)
    mc_base = (raw_mc + pad) if (use_multicast and raw_mc != 0 and ((raw_mc + pad) & (_ALIGN_BYTES - 1)) == 0) else 0
    if num_stages == 2 and mc_base == 0:
        raise RuntimeError(
            "create_lamport_comm_buffer: num_stages=2 (MC-only mode) requires NVSwitch multicast support"
        )

    if num_stages == 3:
        raw_symm[pad : pad + total_bytes].view(torch.int32).fill_(_SENTINEL_I32)
    raw_symm[pad + total_bytes : pad + total_bytes + flag_bytes].zero_()
    epochs = torch.zeros((_NUM_EPOCH_WORDS,), dtype=torch.int32, device=dev)
    if num_stages == 2:
        epochs[6] = 1  # last_was_large=1: first gemm_reduce_scatter hits zero-barrier fast path
    torch.cuda.synchronize(dev)
    dist.barrier(group=group)

    peer_ptrs_cpu = torch.tensor(aligned_ptrs, dtype=torch.int64, device="cpu")

    return LamportCommBuffer(
        rank=rank,
        world_size=world_size,
        stage_bytes=stage_bytes,
        device=dev,
        peer_ptrs_cpu=peer_ptrs_cpu,
        mc_base=mc_base,
        epochs=epochs,
        _raw_symm=raw_symm,
        _symm_hdl=symm_hdl,
        num_stages=num_stages,
    )


def lamport_all_gather(
    x: torch.Tensor,
    comm_buf: LamportCommBuffer,
    *,
    out: Optional[torch.Tensor] = None,
    dst_row_indices: Optional[torch.Tensor] = None,
    out_mc_ptr: Optional[int] = None,
    max_ctas: Optional[int] = None,
    barrier_slot: int = 0,
) -> torch.Tensor:
    """Lock-free MNNVL Lamport AllGather along dim 0 (`[M, ...] -> [W * M, ...]`).

    Supports three converged execution regimes:
    - Direct symmetric output multicast (`out_mc_ptr` set): 1-pass NVSwitch `multimem.st`
      directly into the caller's multicast-mapped symmetric output with zero entry barrier,
      single fused NVSwitch exit barrier, Blackwell PDL, and zero index comm even for local
      `dst_row_indices` (`(M,)`); compatible with both `num_stages=2` and `num_stages=3`.
    - Direct 3-stage Lamport multicast (`out_mc_ptr is None`, `total_bytes <= stage_bytes`).
    - Single-launch L2-resident large-payload staging (`out_mc_ptr is None`, `total_bytes > stage_bytes`).

    Args:
        x: Contiguous CUDA tensor (`bf16`/`fp16`/`fp32`) of shape `[M, ...]`.
        comm_buf: Reusable `LamportCommBuffer` shared across ranks.
        out: Optional pre-allocated contiguous output tensor of shape `[W * M, ...]`
            (required when `out_mc_ptr` is provided).
        dst_row_indices: Optional fused Direct-Scatter row map (`int32` or `int64` contiguous
            CUDA tensor on `x.device`; requires per-row byte size divisible by 16):
            - Global map of shape `(W * M,)` or `(W, M)`: `out[dst_row_indices[src * M + r]]`
              receives rank `src`'s row `r` (zero index comm).
            - Per-rank local map of shape `(M,)`: `dst_row_indices[r]` gives rank `my_rank`'s
              output row index in `[0, W * M)` (zero index comm when `out_mc_ptr` is set;
              automatically gathered across ranks otherwise).
        out_mc_ptr: Optional 16-byte aligned NVSwitch multicast base address of `out`
            (enables 1-pass zero-entry-barrier direct hardware multicast into `out`).
        max_ctas: Optional positive int capping launched CTAs (e.g. `24` or `32` to reserve
            SMs for a concurrent compute stream; must match across all ranks in `comm_buf`).
            `None` uses the regime default.
        barrier_slot: Isolated NVSwitch exit barrier slot in `[0, 7]` for Direct MC AG
            (`out_mc_ptr` set), enabling concurrent multi-stream Direct MC collectives on the
            same `comm_buf` without barrier cross-talk (default `0`).
    """
    op_name = "lamport_all_gather"
    dev, world_size = _validate_comm_input(op_name, x, comm_buf)
    max_ctas_i = _validate_max_ctas(op_name, max_ctas)
    barrier_slot_i = _validate_barrier_slot(op_name, barrier_slot)
    if comm_buf.num_stages not in (2, 3):
        raise ValueError(f"{op_name}: unsupported comm_buf.num_stages={comm_buf.num_stages}")
    if out_mc_ptr is not None:
        if (
            isinstance(out_mc_ptr, bool)
            or not isinstance(out_mc_ptr, int)
            or out_mc_ptr <= 0
            or (out_mc_ptr & 15) != 0
        ):
            raise ValueError(
                f"{op_name}: out_mc_ptr must be a positive 16-byte aligned int, got {out_mc_ptr!r}"
            )
        if out is None:
            raise ValueError(f"{op_name}: out must be provided when out_mc_ptr is set")
        if comm_buf.mc_base == 0:
            raise ValueError(
                f"{op_name}: out_mc_ptr requires NVSwitch multicast comm_buf (mc_base != 0)"
            )
    elif comm_buf.num_stages != 3:
        raise ValueError(
            f"{op_name}: requires comm_buf.num_stages == 3 when out_mc_ptr is None "
            f"(got num_stages={comm_buf.num_stages})"
        )

    if (x.nbytes % 16) != 0:
        raise ValueError(f"{op_name}: x.nbytes ({x.nbytes}) must be divisible by 16")

    out_shape = (world_size * x.shape[0], *x.shape[1:])
    out_buf = _prepare_out_tensor(op_name, x, out_shape, out)

    idx_mode = 0
    if dst_row_indices is not None:
        row_nbytes = math.prod(x.shape[1:]) * x.element_size()
        if row_nbytes == 0 or (row_nbytes % 16) != 0:
            raise ValueError(
                f"{op_name}: Direct-Scatter requires row_nbytes ({row_nbytes}) > 0 and divisible by 16"
            )
        idx_mode = _validate_dst_row_indices(
            op_name, dst_row_indices, dev, world_size, int(x.shape[0]), (out_buf,)
        )

    fn = _get_aot_fn(op_name, _AG_KEY, dev.index)
    if x.numel() == 0:
        return out_buf

    empty_i32 = _get_empty_i32(dev)
    if idx_mode == 0:
        idx_tensor = empty_i32
        idx_ws = empty_i32
    elif idx_mode == 1 or out_mc_ptr is not None:
        idx_tensor = dst_row_indices
        idx_ws = empty_i32
    else:
        idx_tensor = dst_row_indices
        idx_ws = torch.empty((world_size * x.shape[0],), dtype=torch.int32, device=dev)

    fn(
        x,
        out_buf,
        comm_buf.peer_ptrs_cpu,
        comm_buf.epochs,
        idx_tensor,
        idx_ws,
        idx_mode,
        comm_buf.mc_base,
        comm_buf.rank,
        world_size,
        comm_buf.stage_bytes,
        0 if out_mc_ptr is None else out_mc_ptr,
        comm_buf.num_stages,
        max_ctas_i,
        barrier_slot_i,
    )
    return out_buf


def lamport_reduce_scatter(
    x: torch.Tensor,
    comm_buf: LamportCommBuffer,
    *,
    out: Optional[torch.Tensor] = None,
    max_ctas: Optional[int] = None,
) -> torch.Tensor:
    """Lock-free 3-stage MNNVL Lamport ReduceScatter(SUM) along dim 0 (`[W * M, ...] -> [M, ...]`).

    Accumulates across ranks in FP32 and converts back to `x.dtype`; automatically chunks
    payloads larger than `comm_buf.stage_bytes` with zero temporary copies. Optional `max_ctas`
    caps launched CTAs on both Direct and Large paths (must match across all ranks).
    """
    op_name = "lamport_reduce_scatter"
    dev, world_size = _validate_comm_input(op_name, x, comm_buf)
    max_ctas_i = _validate_max_ctas(op_name, max_ctas)
    if comm_buf.num_stages != 3:
        raise ValueError(
            f"{op_name}: requires comm_buf.num_stages == 3 (got num_stages={comm_buf.num_stages})"
        )
    if (x.shape[0] % world_size) != 0:
        raise ValueError(
            f"{op_name}: x.shape[0] ({x.shape[0]}) must be divisible by world_size ({world_size})"
        )
    shard_nbytes = x.nbytes // world_size
    if (shard_nbytes % 16) != 0:
        raise ValueError(
            f"{op_name}: shard nbytes ({shard_nbytes}) must be divisible by 16"
        )

    out_shape = (x.shape[0] // world_size, *x.shape[1:])
    out_buf = _prepare_out_tensor(op_name, x, out_shape, out)
    fn = _get_aot_fn(op_name, _RS_DTYPE_KEYS[x.dtype], dev.index)
    if x.numel() == 0:
        return out_buf

    fn(
        x,
        out_buf,
        comm_buf.peer_ptrs_cpu,
        comm_buf.epochs,
        comm_buf.mc_base,
        comm_buf.rank,
        world_size,
        comm_buf.stage_bytes,
        max_ctas_i,
    )
    return out_buf
