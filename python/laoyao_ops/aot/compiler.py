"""Offline AOT compiler: CuTe DSL -> ELF .o -> standalone liblaoyao_ops.so + manifest.json."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional

from laoyao_ops._core.arch import get_arch_tag
from laoyao_ops._core.registry import CudaAotSpec, PROFILE_REGISTRY

# Standalone C++ shim resolving cutlass >= 4.8.0 TVM-FFI CUDA error helpers without
# linking the 41MB libcute_dsl_runtime.so, keeping liblaoyao_ops.so zero-dependency
# on nvidia-cutlass-dsl at runtime.
_CUTEDSL_ERROR_SHIM_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cuda_runtime_api.h>

extern "C" {

typedef void (*CuteDSLRT_TVMFFIErrorSetRaisedFromCStrPartsFn)(
    const char *kind, const char **parts, int32_t num_parts);

__attribute__((visibility("default")))
void CuteDSLRT_TVMFFISetRaisedCudaError(
    CuteDSLRT_TVMFFIErrorSetRaisedFromCStrPartsFn set_error, int32_t code) {
  const char *name = cudaGetErrorName(static_cast<cudaError_t>(code));
  const char *desc = cudaGetErrorString(static_cast<cudaError_t>(code));
  const char *parts[3] = {
      name ? name : "cudaError",
      ": ",
      desc ? desc : "unknown CUDA error",
  };
  set_error("RuntimeError", parts, 3);
}

__attribute__((visibility("default")))
void CuteDSLRT_TVMFFISetRaisedCudaLaunchError(
    CuteDSLRT_TVMFFIErrorSetRaisedFromCStrPartsFn set_error,
    int32_t grid_x, int32_t grid_y, int32_t grid_z,
    int32_t block_x, int32_t block_y, int32_t block_z,
    int32_t block_threads, int64_t dynamic_smem, int32_t device,
    int32_t max_threads, int32_t max_block_x, int32_t max_block_y,
    int32_t max_block_z, int32_t max_grid_x, int32_t max_grid_y,
    int32_t max_grid_z, int32_t max_smem, int32_t max_smem_optin,
    const char *violation, const char *source_file,
    int32_t source_line, int32_t source_col, int32_t source_end_col) {
  (void)block_threads; (void)max_threads; (void)max_block_x; (void)max_block_y;
  (void)max_block_z; (void)max_grid_x; (void)max_grid_y; (void)max_grid_z;
  (void)max_smem; (void)max_smem_optin; (void)source_file; (void)source_line;
  (void)source_col; (void)source_end_col;
  char buf[256];
  std::snprintf(
      buf, sizeof(buf),
      "CUDA launch preflight failed (%s) on dev %d: grid=(%d,%d,%d) block=(%d,%d,%d) smem=%lld",
      violation ? violation : "invalid config", device,
      grid_x, grid_y, grid_z, block_x, block_y, block_z,
      static_cast<long long>(dynamic_smem));
  const char *parts[1] = {buf};
  set_error("RuntimeError", parts, 1);
}

}  // extern "C"
"""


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


def _cuda_toolkit_root() -> Path:
    import os

    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home and Path(env_home).is_dir():
        return Path(env_home)
    nvcc = shutil.which("nvcc")
    if nvcc:
        cand = Path(nvcc).resolve().parent.parent
        if (cand / "include").is_dir():
            return cand
    return Path("/usr/local/cuda")


def _find_cuda_lib_dirs() -> list[str]:
    root = _cuda_toolkit_root()
    dirs: list[str] = []
    for base in (root / "lib64", root / "lib64" / "stubs"):
        if base.is_dir():
            dirs.append(str(base))
    return dirs


def _find_cuda_include_dirs() -> list[str]:
    root = _cuda_toolkit_root()
    inc = root / "include"
    return [str(inc)] if inc.is_dir() else []


def _find_nvcc() -> str:
    root_nvcc = _cuda_toolkit_root() / "bin" / "nvcc"
    for cand in (str(root_nvcc), "/usr/local/cuda/bin/nvcc", shutil.which("nvcc")):
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("nvcc not found in CUDA_HOME, /usr/local/cuda/bin, or PATH")


def _find_tvm_ffi_include_dir() -> str:
    import tvm_ffi

    inc = Path(tvm_ffi.__file__).resolve().parent / "include"
    if not inc.is_dir():
        raise FileNotFoundError(f"tvm_ffi include dir not found at {inc}")
    return str(inc)


def _detect_cuda_version() -> str:
    import torch

    return str(torch.version.cuda or "unknown")


def _spec_cache_key(spec, tag: str) -> str:
    h = hashlib.sha256()
    h.update(f"v1|{tag}|{spec.symbol_name}|{spec.manifest_key}".encode())
    if isinstance(spec, CudaAotSpec):
        src_path = Path(spec.source_path).resolve()
        h.update(str(spec.extra_nvcc_flags).encode())
        h.update(src_path.read_bytes())
        for hdr in sorted(src_path.parent.glob("*.cuh")) + sorted(src_path.parent.glob("*.h")):
            h.update(hdr.name.encode())
            h.update(hdr.read_bytes())
    else:
        fn = spec.compile_fn
        target_fn = getattr(fn, "func", fn)
        mod_file = inspect.getsourcefile(target_fn)
        if mod_file and Path(mod_file).is_file():
            h.update(Path(mod_file).read_bytes())
        ptx_file = Path(__file__).resolve().parents[1] / "kernels" / "sm100" / "_utils" / "ptx.py"
        if ptx_file.is_file():
            h.update(ptx_file.read_bytes())
    return f"{spec.symbol_name}_{h.hexdigest()[:16]}.o"


def _compile_single_spec(
    spec,
    tag: str,
    obj_path: Path,
) -> tuple[str, float, int]:
    t0 = time.monotonic()
    if isinstance(spec, CudaAotSpec):
        nvcc_path = _find_nvcc()
        tvm_inc = _find_tvm_ffi_include_dir()
        src_path = Path(spec.source_path).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"CUDA AOT source not found: {src_path}")
        arch_flag = (
            f"-gencode=arch=compute_{tag[3:]},code={tag}"
            if tag.startswith("sm_")
            else f"-arch={tag}"
        )
        nvcc_cmd = [
            nvcc_path,
            arch_flag,
            "-O3",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC",
            f"-I{tvm_inc}",
            f"-I{src_path.parent}",
            *[f"-I{d}" for d in spec.include_dirs],
            f"-DLAOYAO_EXPORT_SYMBOL={spec.symbol_name}",
            *spec.extra_nvcc_flags,
            "-c",
            str(src_path),
            "-o",
            str(obj_path),
        ]
        subprocess.run(nvcc_cmd, check=True)
    else:
        compiled = spec.compile_fn(tag)
        compiled.export_to_c(
            object_file_path=str(obj_path),
            function_name=spec.symbol_name,
        )
    if not obj_path.is_file():
        raise RuntimeError(f"AOT build did not emit expected object file: {obj_path}")
    return spec.manifest_key, time.monotonic() - t0, obj_path.stat().st_size


def _compile_spec_worker(
    profile_name: str,
    spec_idx: int,
    tag: str,
    obj_path_str: str,
) -> tuple[int, str, float, int]:
    import laoyao_ops.aot.profiles  # noqa: F401

    specs = list(PROFILE_REGISTRY.get(profile_name))
    spec = specs[spec_idx]
    mkey, dt, sz = _compile_single_spec(spec, tag, Path(obj_path_str))
    return spec_idx, mkey, dt, sz


def build_profile(
    profile_name: str,
    *,
    arch_tag: Optional[str] = None,
    output_root: Optional[Path] = None,
    cxx: str = "g++",
    jobs: int = 1,
    obj_cache_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Path:
    """Compile all CuTe DSL specs in `profile_name` and link a standalone TVM-FFI .so."""
    # Ensure profile modules are registered.
    import laoyao_ops.aot.profiles  # noqa: F401
    import cutlass
    import tvm_ffi

    if jobs < 1:
        raise ValueError(f"jobs must be >= 1, got {jobs}")

    specs = list(PROFILE_REGISTRY.get(profile_name))
    if not specs:
        raise ValueError(f"AOT profile {profile_name!r} produced no kernel specs")

    tag = arch_tag or get_arch_tag()
    out_root = output_root or (Path(__file__).resolve().parents[1] / "_compiled")
    out_dir = Path(out_root).expanduser().resolve() / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    static_rt = _find_cuda_dialect_static_lib()
    cxx_path = shutil.which(cxx)
    if cxx_path is None:
        raise RuntimeError(f"C++ linker {cxx!r} not found in PATH")

    manifest_kernels: dict[str, dict[str, str]] = {}
    seen_symbols: set[str] = set()
    for spec in specs:
        if spec.manifest_key in manifest_kernels:
            raise ValueError(f"Duplicate AOT manifest key in profile {profile_name!r}: {spec.manifest_key}")
        if spec.symbol_name in seen_symbols:
            raise ValueError(f"Duplicate AOT C symbol in profile {profile_name!r}: {spec.symbol_name}")
        seen_symbols.add(spec.symbol_name)
        manifest_kernels[spec.manifest_key] = {
            "op_name": spec.op_name,
            "symbol": spec.symbol_name,
            "description": spec.description,
        }

    t_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"laoyao_aot_{profile_name}_") as td:
        work_dir = Path(td)
        obj_paths = [work_dir / f"{spec.symbol_name}.o" for spec in specs]
        cache_dir = Path(obj_cache_dir).expanduser().resolve() if obj_cache_dir is not None else None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

        to_compile: list[tuple[int, Path, Optional[Path]]] = []
        cached_hits = 0
        for idx, (spec, obj_path) in enumerate(zip(specs, obj_paths)):
            if cache_dir is not None:
                cpath = cache_dir / _spec_cache_key(spec, tag)
                if cpath.is_file():
                    shutil.copy2(cpath, obj_path)
                    cached_hits += 1
                    continue
                to_compile.append((idx, obj_path, cpath))
            else:
                to_compile.append((idx, obj_path, None))

        if verbose and cache_dir is not None:
            print(
                f"Obj cache ({cache_dir}): {cached_hits}/{len(specs)} hit(s), "
                f"{len(to_compile)} kernel(s) to compile"
            )

        eff_jobs = min(jobs, max(1, len(to_compile)), os.cpu_count() or 1)
        if not to_compile:
            pass
        elif eff_jobs == 1:
            for pos, (idx, obj_path, cpath) in enumerate(to_compile, start=1):
                spec = specs[idx]
                if verbose:
                    print(f"[{pos}/{len(to_compile)}] Compiling {spec.manifest_key} -> {spec.symbol_name} ({tag}) ...")
                _, dt, sz = _compile_single_spec(spec, tag, obj_path)
                if cpath is not None:
                    tmp_c = cpath.with_suffix(".o.tmp")
                    shutil.copy2(obj_path, tmp_c)
                    tmp_c.replace(cpath)
                if verbose:
                    print(f"    done in {dt:.2f}s ({sz / 1024:.1f} KiB)")
        else:
            if verbose:
                print(f"Compiling {len(to_compile)} kernel(s) for {tag} with {eff_jobs} parallel worker(s) ...")
            ctx = multiprocessing.get_context("spawn")
            done_count = 0
            cpath_by_idx = {idx: cpath for idx, _, cpath in to_compile}
            obj_by_idx = {idx: obj_path for idx, obj_path, _ in to_compile}
            with ProcessPoolExecutor(max_workers=eff_jobs, mp_context=ctx) as pool:
                futs = [
                    pool.submit(_compile_spec_worker, profile_name, idx, tag, str(obj_path))
                    for idx, obj_path, _ in to_compile
                ]
                for fut in as_completed(futs):
                    spec_idx, mkey, dt, sz = fut.result()
                    cpath = cpath_by_idx[spec_idx]
                    if cpath is not None:
                        tmp_c = cpath.with_suffix(".o.tmp")
                        shutil.copy2(obj_by_idx[spec_idx], tmp_c)
                        tmp_c.replace(cpath)
                    done_count += 1
                    if verbose:
                        print(
                            f"[{done_count}/{len(to_compile)}] {mkey} -> {specs[spec_idx].symbol_name} "
                            f"({dt:.2f}s, {sz / 1024:.1f} KiB)"
                        )

        obj_files: list[Path] = list(obj_paths)

        # Compile standalone error shim (resolves cutlass >= 4.8.0 symbols without libcute_dsl_runtime.so).
        shim_cpp = work_dir / "cutedsl_err_shim.cpp"
        shim_obj = work_dir / "cutedsl_err_shim.o"
        shim_cpp.write_text(_CUTEDSL_ERROR_SHIM_CPP, encoding="utf-8")
        subprocess.run(
            [
                cxx_path,
                "-O2",
                "-fPIC",
                "-c",
                str(shim_cpp),
                *[f"-I{d}" for d in _find_cuda_include_dirs()],
                "-o",
                str(shim_obj),
            ],
            check=True,
        )
        obj_files.append(shim_obj)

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
            print(f"Linking {final_so.name} ({len(specs)} kernel(s)) ...")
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
