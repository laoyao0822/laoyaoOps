"""Runtime GPU architecture detection and naming helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from typing import Optional

import torch


@dataclass(frozen=True)
class ArchInfo:
    major: int
    minor: int

    @property
    def sm_number(self) -> int:
        return self.major * 10 + self.minor

    @property
    def arch_tag(self) -> str:
        """Architecture tag used for AOT compilation and _compiled/<arch_tag>/ lookup.

        Hopper+ (SM90+) architecture-accelerated instructions (wgmma, tcgen05, TMA)
        require arch-specific cubins with the `a` suffix (e.g. sm_103a, sm_100a, sm_90a).
        """
        suffix = "a" if self.major >= 9 else ""
        return f"sm_{self.major}{self.minor}{suffix}"

    @property
    def is_blackwell(self) -> bool:
        return self.major == 10

    @property
    def is_hopper(self) -> bool:
        return self.major == 9

    @property
    def supports_pdl(self) -> bool:
        return self.major >= 9


@lru_cache(maxsize=16)
def get_device_arch(device_index: Optional[int] = None) -> ArchInfo:
    override = os.environ.get("LAOYAO_OPS_TARGET_ARCH")
    if override:
        tag = override.strip().lower().removeprefix("sm_").rstrip("af")
        if len(tag) >= 2 and tag.isdigit():
            return ArchInfo(major=int(tag[:-1]), minor=int(tag[-1]))
        raise ValueError(f"Invalid LAOYAO_OPS_TARGET_ARCH: {override!r}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required to query GPU architecture")
    idx = torch.cuda.current_device() if device_index is None else int(device_index)
    major, minor = torch.cuda.get_device_capability(idx)
    return ArchInfo(major=major, minor=minor)


def get_arch_tag(device_index: Optional[int] = None) -> str:
    return get_device_arch(device_index).arch_tag
