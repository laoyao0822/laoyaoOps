"""Per-(device, stream) grow-only workspace allocator avoiding per-step fragmentation."""

from __future__ import annotations

import torch

_WORKSPACES: dict[tuple[str, int, int], tuple[torch.Tensor, bool]] = {}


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
    During CUDA Graph capture, newly required buffers are allocated directly in the
    graph's private pool and NOT inserted into the global stream cache (preventing
    dangling-pointer reuse after ephemeral capture streams are destroyed).
    """
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (name, dev_idx, stream_ptr)
    aligned = max(256, ((num_bytes + 255) // 256) * 256)

    entry = _WORKSPACES.get(key)
    if entry is not None:
        buf, was_zero_init = entry
        if buf.numel() >= aligned:
            if zero_init and not was_zero_init:
                buf.zero_()
                _WORKSPACES[key] = (buf, True)
            return buf[:num_bytes]

    alloc_fn = torch.zeros if zero_init else torch.empty
    buf = alloc_fn((aligned,), dtype=torch.uint8, device=dev)
    if not torch.cuda.is_current_stream_capturing():
        _WORKSPACES[key] = (buf, zero_init)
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
    raw = get_workspace(name, num_elems * dtype.itemsize, device, zero_init=zero_init)
    return raw.view(dtype)[:num_elems]


def clear_workspaces() -> None:
    _WORKSPACES.clear()
