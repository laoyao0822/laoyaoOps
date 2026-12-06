"""Offline AOT compiler: CuTe DSL -> ELF .o -> standalone liblaoyao_ops.so + manifest.json."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional

from laoyao_ops._core.arch import get_arch_tag
from laoyao_ops._core.registry import PROFILE_REGISTRY


def _find_cuda_dialect_static_lib() -> Path:
    """Locate libcuda_dialect_runtime_static.a shipped with nvidia-cutlass-dsl."""
    import cutlass.cute as cute

    for raw in cute.runtime.find_runtime_libraries(enable_tvm_ffi=True):
        cand = Path(raw).parent / "libcuda_dialect_runtime_static.a"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "libcuda_dialect_runtime_static.a not found alongside CuTe DSL runtime libraries"
    )


def _find_cuda_lib_dirs() -> list[str]:
    dirs: list[str] = []
    for base in (Path("/usr/local/cuda/lib64"), Path("/usr/local/cuda/lib64/stubs")):
        if base.is_dir():
            dirs.append(str(base))
    return dirs


def _detect_cuda_version() -> str:
    import torch

    return str(torch.version.cuda or "unknown")


def build_profile(
    profile_name: str,
    *,
    arch_tag: Optional[str] = None,
    output_root: Optional[Path] = None,
    cxx: str = "g++",
    verbose: bool = True,
) -> Path:
    """Compile all CuTe DSL specs in `profile_name` and link a standalone TVM-FFI .so."""
    # Ensure profile modules are registered.
    import laoyao_ops.aot.profiles  # noqa: F401
    import cutlass
    import tvm_ffi

    specs = list(PROFILE_REGISTRY.get(profile_name))
    if not specs:
        raise ValueError(f"AOT profile {profile_name!r} produced no kernel specs")

    tag = arch_tag or get_arch_tag()
    out_root = output_root or (Path(__file__).resolve().parents[1] / "_compiled")
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    static_rt = _find_cuda_dialect_static_lib()
    cxx_path = shutil.which(cxx)
    if cxx_path is None:
        raise RuntimeError(f"C++ linker {cxx!r} not found in PATH")

    manifest_kernels: dict[str, dict[str, str]] = {}
    t_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"laoyao_aot_{profile_name}_") as td:
        work_dir = Path(td)
        obj_files: list[Path] = []

        for idx, spec in enumerate(specs, start=1):
            t0 = time.monotonic()
            if verbose:
                print(f"[{idx}/{len(specs)}] Compiling {spec.manifest_key} -> {spec.symbol_name} ({tag}) ...")
            compiled = spec.compile_fn(tag)
            obj_path = work_dir / f"{spec.symbol_name}.o"
            compiled.export_to_c(
                object_file_path=str(obj_path),
                function_name=spec.symbol_name,
            )
            if not obj_path.is_file():
                raise RuntimeError(f"export_to_c did not emit expected object file: {obj_path}")
            obj_files.append(obj_path)
            manifest_kernels[spec.manifest_key] = {
                "op_name": spec.op_name,
                "symbol": spec.symbol_name,
                "description": spec.description,
            }
            if verbose:
                print(
                    f"    done in {time.monotonic() - t0:.2f}s "
                    f"({obj_path.stat().st_size / 1024:.1f} KiB)"
                )

        # Link all object files + tiny static CUDA dialect runtime into one standalone .so.
        # TVM-FFI symbols (TVMFFI*) resolve dynamically from the already-loaded libtvm_ffi.so
        # in the host Python process, making liblaoyao_ops.so relocatable across machines.
        tmp_so = out_dir / ".liblaoyao_ops.so.tmp"
        final_so = out_dir / "liblaoyao_ops.so"
        link_cmd = [
            cxx_path,
            "-shared",
            "-fPIC",
            "-o",
            str(tmp_so),
            *[str(p) for p in obj_files],
            str(static_rt),
            *[f"-L{d}" for d in _find_cuda_lib_dirs()],
            "-lcuda",
            "-lcudart",
            "-Wl,--allow-shlib-undefined",
        ]
        if verbose:
            print(f"Linking {final_so.name} ({len(obj_files)} object(s)) ...")
        subprocess.run(link_cmd, check=True)
        tmp_so.replace(final_so)

    manifest = {
        "schema_version": 1,
        "profile": profile_name,
        "arch": tag,
        "host": f"{sys.platform}-{platform.machine()}",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "cuda_version": _detect_cuda_version(),
        "cutlass_version": str(cutlass.__version__),
        "tvm_ffi_version": str(tvm_ffi.__version__),
        "kernels": manifest_kernels,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if verbose:
        elapsed = time.monotonic() - t_start
        print(
            f"Built {final_so} ({final_so.stat().st_size / 1024:.1f} KiB) + {manifest_path.name} "
            f"in {elapsed:.2f}s"
        )
    return final_so
