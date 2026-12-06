"""Per-(device, stream) grow-only workspace allocator avoiding per-step fragmentation."""

from __future__ import annotations

import torch

_WORKSPACES: dict[tuple[str, int, int], torch.Tensor] = {}


def get_workspace(
    name: str,
    num_bytes: int,
    device: torch.device,
    *,
    zero_init: bool = False,
) -> torch.Tensor:
    """Return a 256B-aligned contiguous uint8 scratch buffer for the current CUDA stream.

    When `zero_init=True`, the backing buffer is zero-initialized once upon allocation
    (or growth), suitable for self-resetting GPU atomic arrival counters under CUDA Graphs.
    """
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (name, dev_idx, stream_ptr)
    buf = _WORKSPACES.get(key)
    aligned = max(256, ((num_bytes + 255) // 256) * 256)
    if buf is None or buf.numel() < aligned:
        alloc_fn = torch.zeros if zero_init else torch.empty
        buf = alloc_fn((aligned,), dtype=torch.uint8, device=dev)
        _WORKSPACES[key] = buf
    return buf[:num_bytes]


def get_typed_workspace(
    name: str,
    num_elems: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    zero_init: bool = False,
) -> torch.Tensor:
    """Return a 1D typed view of length `num_elems` from the per-(device, stream) workspace cache."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    raw = get_workspace(name, num_elems * elem_bytes, device, zero_init=zero_init)
    return raw.view(dtype)[:num_elems]


def clear_workspaces() -> None:
    _WORKSPACES.clear()
