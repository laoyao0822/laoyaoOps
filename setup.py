"""Setuptools shim marking wheels as platform-specific when AOT .so binaries are bundled."""

from __future__ import annotations

from pathlib import Path
from setuptools import Distribution, setup


class _BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        compiled_root = Path(__file__).parent / "python" / "laoyao_ops" / "_compiled"
        return compiled_root.exists() and any(compiled_root.rglob("*.so"))


setup(distclass=_BinaryDistribution)
