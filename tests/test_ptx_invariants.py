"""Static PTX & CUDA/CuTe-DSL invariant tests for Blackwell SM100/SM103 kernels.

Fast (<2s) CPU-only static analysis suite scanning ALL `.cu`, `.cuh`, and `.py` files under
`python/laoyao_ops/kernels/sm100/` to permanently prevent:
1. TMEM-vs-PDL circular hardware deadlocks (`tcgen05.alloc` before CTA-uniform `pdl_wait`).
2. Premature dependent launches (`pdl_launch_dependents` before `tcgen05.dealloc`, across
   warps without an intervening CTA barrier, or in 2-CTA kernels without a CTA-uniform
   `cluster_sync()` between `tmem_dealloc_2cta` and `pdl_launch_dependents`).
3. Inverted PDL ordering (`pdl_trigger_secondary` / `pdl_launch_dependents` before `pdl_wait`).
4. 2-CTA (`cta_group::2`) cluster mbarrier scope regressions (`.cta` or `.relaxed.cluster` on
   remote `shared::cluster` arrives, or losing `.acquire.cluster` on cluster waits).
5. CUDA Graph capture-unsafe runtime calls (`cudaMalloc`, `cudaFree`, `cudaStreamSynchronize`,
   `cudaDeviceSynchronize`, `cudaEventQuery`) and non-per-device `static bool ... smem_configured`.
6. SM103 2-CTA `tcgen05.alloc.cta_group::2` hardware race: every 2-CTA TMEM kernel MUST execute
   a cluster mbarrier init fence + CTA-uniform cluster barrier strictly BEFORE its first 2-CTA
   TMEM allocation.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

SM100_ROOT = Path(__file__).resolve().parent.parent / "python" / "laoyao_ops" / "kernels" / "sm100"

# ---------------------------------------------------------------------------
# Regex definitions
# ---------------------------------------------------------------------------

_CPP_COMMENT_OR_STR_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*[\s\S]*?\*/|//[^\n]*'
)

_TMEM_ALLOC_CALL_RE = re.compile(
    r'\b(?:tcgen05\.alloc|tmem_alloc\w*|tmem_allocate|tcgen05_alloc\w*|TCGen05::alloc)\s*[<(]'
)
_TMEM_ALLOC_2CTA_RE = re.compile(
    r'\b(?:tmem_alloc_2cta|tcgen05_alloc_2sm)\s*[<(]|\btcgen05\.alloc\.cta_group::2\b'
)
_TMEM_DEALLOC_CALL_RE = re.compile(
    r'\b(?:tcgen05\.dealloc|tmem_dealloc\w*|tmem_free|tcgen05_dealloc\w*|TCGen05::dealloc)\s*[<(]'
)
_TMEM_DEALLOC_2CTA_RE = re.compile(
    r'\b(?:tmem_dealloc_2cta|tcgen05_dealloc_2sm)\s*[<(]|\btcgen05\.dealloc\.cta_group::2\b'
)
_PDL_WAIT_RE = re.compile(
    r'\b(?:pdl_wait\w*|griddepcontrol\.wait|griddepcontrol_wait)\b'
)
_PDL_TRIGGER_RE = re.compile(
    r'\b(?:pdl_launch_dependents|pdl_trigger_secondary|griddepcontrol\.launch_dependents|griddepcontrol_launch_dependents)\b'
)
_CTA_BARRIER_RE = re.compile(
    r'\b(?:__syncthreads|cluster_sync|bar_sync\w*|sync_cluster\w*)\s*\('
)
_CLUSTER_BARRIER_RE = re.compile(
    r'\b(?:cluster_sync|sync_cluster\w*)\s*\(|\bbarrier\.cluster\.wait\b'
)
_CLUSTER_MBAR_FENCE_RE = re.compile(
    r'\b(?:fence_barrier_init|mbarrier_init_fence)\s*\(|\bfence\.mbarrier_init\.release\.cluster\b'
)
_ONE_CTA_ONLY_COND_RE = re.compile(r'\bkCtaGroup\s*==\s*1u?\b')
_WARP_DIVERGENT_COND_RE = re.compile(
    r'\b(?:warp|warp_id|wid|tid|threadIdx|lane|lane_id|elect_one\w*|wg)\b'
)
_WARP0_COND_RE = re.compile(
    r'(?:\b(?:wid|warp|warp_id)\s*==\s*0u?\b|\b(?:tid|threadIdx\.x)\s*==\s*0u?\b|\b(?:tid|threadIdx\.x)\s*<\s*32u?\b)'
)
_NON_WARP0_COND_RE = re.compile(
    r'\b(?:wid|warp|warp_id)\s*==\s*(?!0u?\b)[^\s\)]'
)
_CAPTURE_UNSAFE_RT_RE = re.compile(
    r'\b(cudaMalloc|cudaFree|cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventQuery)\b'
)
_NON_PER_DEVICE_SMEM_RE = re.compile(r'\bstatic\s+bool\b[^;\n]*smem_configured')


@dataclass(frozen=True)
class CudaFunc:
    rel_path: str
    name: str
    qual: str  # "global" or "device"
    sig_line: int
    body_start_line: int
    end_line: int
    body: str  # comment-stripped text inside { ... }


# ---------------------------------------------------------------------------
# C++ / CUDA parsing helpers (cached for <1s total suite runtime)
# ---------------------------------------------------------------------------


def _strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving exact 1-based line numbers and string literals."""

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        return tok

    return _CPP_COMMENT_OR_STR_RE.sub(_repl, src)


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string literals while preserving exact line counts."""

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("//"):
            return ""
        return "\n" * tok.count("\n")

    return _CPP_COMMENT_OR_STR_RE.sub(_repl, src)


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Find matching '}' for '{' at `open_idx`, ignoring string/char literals."""
    depth = 0
    i = open_idx
    n = len(text)
    in_str: str | None = None
    while i < n:
        ch = text[i]
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _extract_func_name(header: str, qual: str) -> str:
    cleaned = re.sub(r'__(?:launch_bounds|cluster_dims)__\s*\([^)]*\)', " ", header)
    paren = cleaned.find("(")
    prefix = cleaned[:paren] if paren != -1 else cleaned
    if qual == "global":
        m = re.search(r'\bvoid\s+([A-Za-z_]\w*)\s*$', prefix)
        if m:
            return m.group(1)
    tokens = re.findall(r'[A-Za-z_]\w*', prefix)
    return tokens[-1] if tokens else "<unnamed>"


@lru_cache(maxsize=None)
def _read_clean_cpp(path: Path) -> str:
    return _strip_cpp_comments(path.read_text(encoding="utf-8", errors="ignore"))


@lru_cache(maxsize=None)
def _extract_cuda_functions(path: Path) -> tuple[CudaFunc, ...]:
    """Extract all `__global__` and `__device__` function definitions from a `.cu`/`.cuh` file."""
    rel = str(path.relative_to(SM100_ROOT))
    clean = _read_clean_cpp(path)
    funcs: list[CudaFunc] = []
    seen_bodies: set[int] = set()

    for m in re.finditer(r'(?<!__host__\s)\b(__(?:global|device)__)\b', clean):
        qual = "global" if m.group(1) == "__global__" else "device"
        start = m.start()
        line_start = clean.rfind("\n", 0, start) + 1
        if "__host__" in clean[line_start:start]:
            continue

        idx = m.end()
        n = len(clean)
        paren_depth = 0
        seen_param_list = False
        brace_idx = -1
        while idx < n:
            ch = clean[idx]
            if ch == ";" and paren_depth == 0:
                break
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
                if paren_depth == 0:
                    seen_param_list = True
            elif ch == "{" and paren_depth == 0 and seen_param_list:
                brace_idx = idx
                break
            idx += 1

        if brace_idx == -1 or brace_idx in seen_bodies:
            continue

        end_brace = _find_matching_brace(clean, brace_idx)
        if end_brace == -1:
            continue
        seen_bodies.add(brace_idx)

        header = clean[start:brace_idx]
        last_qual = header.rfind(m.group(1))
        if last_qual > 0:
            header = header[last_qual:]

        name = _extract_func_name(header, qual)
        funcs.append(
            CudaFunc(
                rel_path=rel,
                name=name,
                qual=qual,
                sig_line=_line_of_offset(clean, start),
                body_start_line=_line_of_offset(clean, brace_idx),
                end_line=_line_of_offset(clean, end_brace),
                body=clean[brace_idx + 1 : end_brace],
            )
        )
    return tuple(funcs)


def _is_raw_ptx_wrapper(fn: CudaFunc) -> bool:
    """True for small `__device__` inline-asm wrappers defining `tmem_alloc`/`pdl_wait`/etc."""
    return fn.qual == "device" and (fn.end_line - fn.sig_line) <= 18 and "asm volatile" in fn.body


def _extract_host_functions(clean: str) -> list[tuple[str, str]]:
    """Extract top-level / namespace host functions `(name, body)` from comment-stripped C++."""
    host_fns: list[tuple[str, str]] = []
    # Match host function signatures (void / inline / static / cudaLaunchConfig_t)
    pat = re.compile(
        r'^[ \t]*(?:template\s*<[^>]*>\s*)?(?:inline\s+|static\s+)*'
        r'(?:void|cudaLaunchConfig_t|bool|int|uint32_t)\s+([A-Za-z_]\w*)\s*\(',
        re.MULTILINE,
    )
    seen: set[int] = set()
    for m in pat.finditer(clean):
        line_start = clean.rfind("\n", 0, m.start()) + 1
        prefix = clean[line_start : m.end()]
        if "__global__" in prefix or "__device__" in prefix:
            continue
        # Find closing ')' then '{'
        idx = m.end() - 1
        n = len(clean)
        pdepth = 0
        brace_idx = -1
        while idx < n:
            ch = clean[idx]
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
                if pdepth == 0:
                    # Skip optional const/noexcept/whitespace until '{' or ';'
                    k = idx + 1
                    while k < n and clean[k] not in "{;":
                        k += 1
                    if k < n and clean[k] == "{":
                        brace_idx = k
                    break
            idx += 1
        if brace_idx == -1 or brace_idx in seen:
            continue
        end_brace = _find_matching_brace(clean, brace_idx)
        if end_brace == -1:
            continue
        seen.add(brace_idx)
        host_fns.append((m.group(1), clean[brace_idx + 1 : end_brace]))
    return host_fns


@lru_cache(maxsize=1)
def _find_pdl_launched_kernels() -> dict[str, frozenset[str]]:
    """Map each directory relative path -> frozenset of `__global__` kernel names launched with
    `ProgrammaticStreamSerialization`.

    Handles direct `cudaLaunchKernelEx(&cfg, kernel<...>, ...)`, local alias `auto kfn = kernel<...>;`,
    and helper launch wrappers (`make_pdl_cfg`, `launch_pdl*`, etc.) within the same directory.
    """
    all_cu = sorted(p for p in SM100_ROOT.rglob("*") if p.suffix in (".cu", ".cuh"))
    by_dir: dict[Path, list[Path]] = {}
    for p in all_cu:
        by_dir.setdefault(p.parent, []).append(p)

    pdl_by_dir: dict[str, frozenset[str]] = {}
    for parent, files in by_dir.items():
        dir_key = str(parent.relative_to(SM100_ROOT))
        global_names = {
            fn.name for f in files for fn in _extract_cuda_functions(f) if fn.qual == "global"
        }
        if not global_names:
            pdl_by_dir[dir_key] = frozenset()
            continue

        combined = "\n".join(_read_clean_cpp(f) for f in files)
        host_fns = _extract_host_functions(combined)

        # Compute fixed-point set of host helpers that enable ProgrammaticStreamSerialization
        pdl_helpers: set[str] = {
            hname for hname, hbody in host_fns if "ProgrammaticStreamSerialization" in hbody
        }
        changed = True
        while changed:
            changed = False
            for hname, hbody in host_fns:
                if hname in pdl_helpers:
                    continue
                if any(re.search(rf'\b{re.escape(p)}\s*[<(]', hbody) for p in pdl_helpers):
                    # Only propagate config/launch helpers, not whole dispatchers that also call
                    # non-PDL launchers (distinguish via `cudaLaunchKernelEx` or `cudaLaunchConfig_t`
                    # or `make_pdl` / `launch_pdl` in helper name/body).
                    if "cudaLaunchKernelEx" in hbody or "pdl" in hname.lower():
                        pdl_helpers.add(hname)
                        changed = True

        # A global kernel is PDL-launched iff a host function that launches via PDL references it
        # in a launch context (`cudaLaunchKernelEx` or `auto kfn = ...` or `launch_*` call).
        launched_pdl: set[str] = set()
        for hname, hbody in host_fns:
            uses_pdl = "ProgrammaticStreamSerialization" in hbody or any(
                re.search(rf'\b{re.escape(p)}\s*[<(]', hbody)
                for p in pdl_helpers
                if "make_pdl" in p.lower() or "launch_pdl" in p.lower() or "pdl_cfg" in p.lower()
            )
            if not uses_pdl:
                continue
            for kname in global_names:
                if kname in hbody and re.search(rf'\b{re.escape(kname)}\b', hbody):
                    launched_pdl.add(kname)

        pdl_by_dir[dir_key] = frozenset(launched_pdl)
    return pdl_by_dir


@dataclass(frozen=True)
class _ScopedEvent:
    kind: str  # "alloc", "dealloc", "pdl_wait", "pdl_trigger", "barrier", "return"
    line: int
    offset: int
    line_text: str
    enclosing_if_conds: tuple[str, ...]
    enclosing_blocks: tuple[tuple[int, int, str], ...]  # (open_off, close_off, header_cond)
    implicit_warp0: bool = False


def _scan_scoped_events(
    body: str,
    body_start_line: int,
    extra_trigger_helpers: dict[str, bool] | None = None,
) -> list[_ScopedEvent]:
    """Scan a C++ function body tracking brace-scoped `if (...)` guards for each event.

    `extra_trigger_helpers`: mapping `{helper_name: is_warp0_guarded_internally}`.
    """
    events: list[_ScopedEvent] = []
    open_stack: list[tuple[int, str]] = []
    brace_ranges: list[tuple[int, int, str]] = []

    i = 0
    n = len(body)
    in_str: str | None = None
    while i < n:
        ch = body[i]
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch == "{":
            prefix = body[max(0, i - 240) : i].rstrip()
            cond = ""
            if prefix.endswith(")"):
                pdepth = 0
                j = len(prefix) - 1
                while j >= 0:
                    if prefix[j] == ")":
                        pdepth += 1
                    elif prefix[j] == "(":
                        pdepth -= 1
                        if pdepth == 0:
                            break
                    j -= 1
                if j >= 0:
                    kw_pre = prefix[:j].rstrip()
                    if re.search(r'\bif(?:\s+constexpr)?$', kw_pre):
                        cond = prefix[j + 1 : -1].strip()
            open_stack.append((i, cond))
        elif ch == "}":
            if open_stack:
                o_idx, cond = open_stack.pop()
                brace_ranges.append((o_idx, i, cond))
        i += 1

    def _enclosing(off: int, line_text: str) -> tuple[tuple[str, ...], tuple[tuple[int, int, str], ...]]:
        blocks = [b for b in brace_ranges if b[0] < off < b[1]]
        blocks.sort(key=lambda b: b[0])
        conds = [b[2] for b in blocks if b[2]]
        m_inline_if = re.match(r'\s*(?:else\s+)?if(?:\s+constexpr)?\s*\(([^)]+)\)', line_text)
        if m_inline_if and "{" not in line_text:
            conds.append(m_inline_if.group(1).strip())
        return tuple(conds), tuple(blocks)

    helper_pat = None
    if extra_trigger_helpers:
        helper_pat = re.compile(
            r'\b(' + "|".join(re.escape(h) for h in sorted(extra_trigger_helpers)) + r')\s*[<(]'
        )

    line_offset = 0
    for idx, raw_line in enumerate(body.splitlines(keepends=True)):
        ln = body_start_line + idx
        s = raw_line.strip()
        if s and not s.startswith("#"):
            line_matches: list[tuple[int, str, bool]] = []
            for m in _TMEM_ALLOC_CALL_RE.finditer(raw_line):
                line_matches.append((m.start(), "alloc", False))
            for m in _TMEM_ALLOC_2CTA_RE.finditer(raw_line):
                line_matches.append((m.start(), "alloc_2cta", False))
            for m in _TMEM_DEALLOC_CALL_RE.finditer(raw_line):
                line_matches.append((m.start(), "dealloc", False))
            for m in _TMEM_DEALLOC_2CTA_RE.finditer(raw_line):
                line_matches.append((m.start(), "dealloc_2cta", False))
            for m in _PDL_WAIT_RE.finditer(raw_line):
                line_matches.append((m.start(), "pdl_wait", False))
            for m in _PDL_TRIGGER_RE.finditer(raw_line):
                line_matches.append((m.start(), "pdl_trigger", False))
            if helper_pat is not None and extra_trigger_helpers is not None:
                for m in helper_pat.finditer(raw_line):
                    line_matches.append((m.start(), "pdl_trigger", extra_trigger_helpers[m.group(1)]))
            for m in _CTA_BARRIER_RE.finditer(raw_line):
                line_matches.append((m.start(), "barrier", False))
            for m in _CLUSTER_BARRIER_RE.finditer(raw_line):
                line_matches.append((m.start(), "cluster_barrier", False))
            for m in _CLUSTER_MBAR_FENCE_RE.finditer(raw_line):
                line_matches.append((m.start(), "cluster_mbar_fence", False))
            for m in re.finditer(r'\breturn\b', raw_line):
                line_matches.append((m.start(), "return", False))

            line_matches.sort(key=lambda x: x[0])
            for pos, kind, imp_w0 in line_matches:
                off = line_offset + pos
                conds, blocks = _enclosing(off, raw_line)
                events.append(_ScopedEvent(kind, ln, off, s, conds, blocks, imp_w0))
        line_offset += len(raw_line)
    return events


def _is_early_return_block(ev: _ScopedEvent, all_events: list[_ScopedEvent]) -> bool:
    """True if `ev` sits inside an `if (...) { ... return; }` block that returns before any
    subsequent `pdl_wait` inside the same block."""
    for _b_open, b_close, cond in reversed(ev.enclosing_blocks):
        if not cond:
            continue
        tail = [e for e in all_events if ev.offset < e.offset < b_close]
        if any(e.kind == "pdl_wait" for e in tail):
            return False
        if any(e.kind == "return" for e in tail):
            return True
    return False


def _same_warp_dealloc_and_trigger(dealloc: _ScopedEvent, trig: _ScopedEvent) -> bool:
    """Return True if `dealloc` and `trig` are guaranteed to execute on the same warp."""
    # Case 1: `trig` is inside the exact same warp-guarded brace block as `dealloc`
    dealloc_warp_blocks = [
        (b[0], b[1]) for b in dealloc.enclosing_blocks if b[2] and _WARP_DIVERGENT_COND_RE.search(b[2])
    ]
    trig_blocks = {(b[0], b[1]) for b in trig.enclosing_blocks}
    if dealloc_warp_blocks and all(wb in trig_blocks for wb in dealloc_warp_blocks):
        return True

    # Case 2: Both `dealloc` and `trig` are guarded exclusively on warp 0 / thread 0
    dealloc_cond_str = " && ".join(dealloc.enclosing_if_conds)
    trig_cond_str = " && ".join(trig.enclosing_if_conds)
    dealloc_is_w0 = bool(_WARP0_COND_RE.search(dealloc_cond_str)) and not bool(
        _NON_WARP0_COND_RE.search(dealloc_cond_str)
    )
    trig_is_w0 = (
        trig.implicit_warp0
        or (
            bool(_WARP0_COND_RE.search(trig_cond_str))
            and not bool(_NON_WARP0_COND_RE.search(trig_cond_str))
        )
    )
    return dealloc_is_w0 and trig_is_w0


# ---------------------------------------------------------------------------
# Python CuTe-DSL AST helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PyKernelEvent:
    kind: str  # "alloc", "dealloc", "pdl_wait", "pdl_trigger", "barrier"
    line: int
    warp_guarded: bool
    enclosing_if_tests: tuple[str, ...]


def _collect_cute_kernel_events(fn_node: ast.FunctionDef) -> list[_PyKernelEvent]:
    events: list[_PyKernelEvent] = []

    def _visit(node: ast.AST, if_tests: list[str]) -> None:
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            for stmt in node.body:
                _visit(stmt, [*if_tests, test_src])
            for stmt in node.orelse:
                _visit(stmt, [*if_tests, f"not ({test_src})"])
            return
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            warp_guarded = any(
                re.search(r'\b(?:warp_idx|tidx|lane|elect_one)\b', t) for t in if_tests
            )
            if callee.endswith(".allocate") and "tmem" in callee:
                events.append(_PyKernelEvent("alloc", node.lineno, warp_guarded, tuple(if_tests)))
            elif callee.endswith(".free") and "tmem" in callee:
                events.append(_PyKernelEvent("dealloc", node.lineno, warp_guarded, tuple(if_tests)))
            elif "griddepcontrol_wait" in callee:
                events.append(_PyKernelEvent("pdl_wait", node.lineno, warp_guarded, tuple(if_tests)))
            elif "griddepcontrol_launch_dependents" in callee:
                events.append(_PyKernelEvent("pdl_trigger", node.lineno, warp_guarded, tuple(if_tests)))
            elif callee.endswith("cute.arch.barrier") or callee.endswith(".arrive_and_wait"):
                events.append(_PyKernelEvent("barrier", node.lineno, warp_guarded, tuple(if_tests)))
            elif (
                callee.endswith("pipeline_init_wait")
                or callee.endswith("cluster_wait")
                or callee.endswith("sync_cluster")
            ):
                events.append(_PyKernelEvent("cluster_barrier", node.lineno, warp_guarded, tuple(if_tests)))
            elif callee.endswith("pipeline_init_arrive") or callee.endswith("mbarrier_init_fence"):
                events.append(_PyKernelEvent("cluster_mbar_fence", node.lineno, warp_guarded, tuple(if_tests)))
        for child in ast.iter_child_nodes(node):
            _visit(child, if_tests)

    for stmt in fn_node.body:
        _visit(stmt, [])
    events.sort(key=lambda e: e.line)
    return events


def _is_cute_2cta_tmem_kernel(fn_node: ast.FunctionDef) -> bool:
    """Return True if a `@cute.kernel` configures 2-CTA TMEM allocation (`is_two_cta=True`
    or `tcgen05.alloc.cta_group::2`)."""
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "is_two_cta" and not (
                    isinstance(kw.value, ast.Constant) and kw.value.value is False
                ):
                    return True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "tcgen05.alloc.cta_group::2" in node.value:
                return True
    return False


@lru_cache(maxsize=1)
def _iter_cute_kernels() -> tuple[tuple[str, str, ast.FunctionDef, bool], ...]:
    """Return `(rel_path, qual_name, fn_node, uses_pdl)` for every `@cute.kernel` under `sm100/`."""
    results: list[tuple[str, str, ast.FunctionDef, bool]] = []
    for path in sorted(SM100_ROOT.rglob("*.py")):
        src = path.read_text(encoding="utf-8", errors="ignore")
        if "cute.kernel" not in src:
            continue
        tree = ast.parse(src, filename=str(path))
        rel = str(path.relative_to(SM100_ROOT))

        def _walk(node: ast.AST, cls_name: str | None = None) -> None:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    _walk(item, node.name)
                return
            if isinstance(node, ast.FunctionDef):
                is_cute_kernel = any("cute.kernel" in ast.unparse(d) for d in node.decorator_list)
                if is_cute_kernel:
                    qname = f"{cls_name}.{node.name}" if cls_name else node.name
                    uses_pdl = "griddepcontrol" in ast.unparse(node) or "use_pdl" in src
                    results.append((rel, qname, node, uses_pdl))

        for item in tree.body:
            _walk(item)
    return tuple(results)


@lru_cache(maxsize=1)
def _collect_tmem_cuda_units() -> tuple[tuple[CudaFunc, CudaFunc, dict[str, bool], bool], ...]:
    """Return `(entry_global_kernel, tmem_body_func, trigger_helpers, is_pdl_launched)` for every
    TMEM-allocating `__global__` kernel under `sm100/`.
    """
    pdl_launched = _find_pdl_launched_kernels()
    units: list[tuple[CudaFunc, CudaFunc, dict[str, bool], bool]] = []

    for path in sorted(p for p in SM100_ROOT.rglob("*") if p.suffix in (".cu", ".cuh")):
        dir_key = str(path.parent.relative_to(SM100_ROOT))
        funcs = _extract_cuda_functions(path)
        non_wrapper_device = {
            f.name: f for f in funcs if f.qual == "device" and not _is_raw_ptx_wrapper(f)
        }
        trigger_helpers: dict[str, bool] = {}
        for name, fn in non_wrapper_device.items():
            if _PDL_TRIGGER_RE.search(fn.body) and not _TMEM_ALLOC_CALL_RE.search(fn.body):
                hev = _scan_scoped_events(fn.body, fn.body_start_line)
                htrigs = [e for e in hev if e.kind == "pdl_trigger"]
                all_w0 = bool(htrigs) and all(
                    bool(_WARP0_COND_RE.search(" && ".join(t.enclosing_if_conds)))
                    and not bool(_NON_WARP0_COND_RE.search(" && ".join(t.enclosing_if_conds)))
                    for t in htrigs
                )
                trigger_helpers[name] = all_w0

        tmem_device_helpers = {
            name for name, fn in non_wrapper_device.items() if _TMEM_ALLOC_CALL_RE.search(fn.body)
        }

        for fn in funcs:
            if fn.qual != "global":
                continue
            is_pdl = fn.name in pdl_launched.get(dir_key, frozenset())
            if _TMEM_ALLOC_CALL_RE.search(fn.body):
                units.append((fn, fn, trigger_helpers, is_pdl))
            else:
                for hname in sorted(tmem_device_helpers):
                    if re.search(rf'\b{re.escape(hname)}\s*[<(]', fn.body):
                        units.append((fn, non_wrapper_device[hname], trigger_helpers, is_pdl))
    return tuple(units)


# ---------------------------------------------------------------------------
# Invariant 1: TMEM allocation strictly after CTA-uniform PDL wait
# ---------------------------------------------------------------------------


def test_tmem_alloc_strictly_after_pdl_wait() -> None:
    """Every PDL-launched TMEM kernel MUST execute a CTA-uniform `pdl_wait` strictly BEFORE
    `tcgen05.alloc` / `tmem_alloc` / `tmem.allocate`.

    Note: `mxfp4_mega_moe_kernel` (1-SM) is NOT launched with `ProgrammaticStreamSerialization`
    (verified explicitly below); `mxfp4_mega_moe_2sm_kernel` IS launched with PDL and checked.
    """
    pdl_launched = _find_pdl_launched_kernels()
    mega_dir = "moe/mega_moe"
    assert "mxfp4_mega_moe_kernel" not in pdl_launched.get(mega_dir, frozenset()), (
        "Expected 1-SM `mxfp4_mega_moe_kernel` NOT to be launched with "
        "ProgrammaticStreamSerialization (if PDL was enabled on it, add CTA-uniform pdl_wait before alloc!)"
    )
    assert "mxfp4_mega_moe_2sm_kernel" in pdl_launched.get(mega_dir, frozenset()), (
        "Expected 2-SM `mxfp4_mega_moe_2sm_kernel` to be launched with ProgrammaticStreamSerialization"
    )

    violations: list[str] = []
    checked = 0

    for entry_fn, body_fn, trigger_helpers, is_pdl in _collect_tmem_cuda_units():
        if not is_pdl:
            continue
        checked += 1
        events = _scan_scoped_events(body_fn.body, body_fn.body_start_line, trigger_helpers)
        allocs = [e for e in events if e.kind == "alloc"]
        waits = [e for e in events if e.kind == "pdl_wait"]
        assert allocs, f"Internal error: expected TMEM alloc in {body_fn.rel_path}:{body_fn.name}"

        first_alloc = allocs[0]
        uniform_waits_before = [
            w
            for w in waits
            if w.offset < first_alloc.offset
            and not any(_WARP_DIVERGENT_COND_RE.search(c) for c in w.enclosing_if_conds)
        ]
        if not uniform_waits_before:
            wait_desc = (
                f"first pdl_wait at L{waits[0].line} (conds={waits[0].enclosing_if_conds})"
                if waits
                else "NO pdl_wait found"
            )
            violations.append(
                f"{body_fn.rel_path}:{entry_fn.name} (body {body_fn.name}): "
                f"TMEM alloc at L{first_alloc.line} is NOT preceded by a CTA-uniform pdl_wait "
                f"({wait_desc})"
            )

    for rel, qname, fn_node, uses_pdl in _iter_cute_kernels():
        events = _collect_cute_kernel_events(fn_node)
        allocs = [e for e in events if e.kind == "alloc"]
        if not allocs or not uses_pdl:
            continue
        checked += 1
        waits = [e for e in events if e.kind == "pdl_wait"]
        first_alloc = allocs[0]
        uniform_waits_before = [
            w for w in waits if w.line < first_alloc.line and not w.warp_guarded
        ]
        if not uniform_waits_before:
            wait_desc = (
                f"first griddepcontrol_wait at L{waits[0].line} (warp_guarded={waits[0].warp_guarded})"
                if waits
                else "NO griddepcontrol_wait found"
            )
            violations.append(
                f"{rel}:{qname}: tmem.allocate at L{first_alloc.line} is NOT preceded by a "
                f"CTA-uniform griddepcontrol_wait ({wait_desc})"
            )

    assert checked >= 40, f"Expected >= 40 PDL TMEM kernels scanned, got only {checked}"
    assert not violations, "TMEM alloc before CTA-uniform pdl_wait violations:\n  " + "\n  ".join(
        violations
    )


# ---------------------------------------------------------------------------
# Invariant 2: PDL launch_dependents strictly after TMEM dealloc (+ warp safety)
# ---------------------------------------------------------------------------


def test_pdl_launch_dependents_strictly_after_tmem_dealloc() -> None:
    """Every TMEM kernel calling `pdl_launch_dependents` / `pdl_trigger_secondary` /
    `griddepcontrol_launch_dependents` (excluding early-exit paths returning strictly BEFORE
    TMEM alloc) MUST fire it strictly AFTER TMEM deallocation and NEVER from a different warp
    without an intervening CTA barrier (`__syncthreads` / `cluster_sync` / `bar_sync`).
    """
    violations: list[str] = []
    checked = 0

    for entry_fn, body_fn, trigger_helpers, _is_pdl in _collect_tmem_cuda_units():
        events = _scan_scoped_events(body_fn.body, body_fn.body_start_line, trigger_helpers)
        allocs = [e for e in events if e.kind == "alloc"]
        deallocs = [e for e in events if e.kind == "dealloc"]
        triggers = [e for e in events if e.kind == "pdl_trigger"]
        if not triggers:
            continue
        checked += 1

        first_alloc = allocs[0]
        for trig in triggers:
            if trig.offset < first_alloc.offset and _is_early_return_block(trig, events):
                continue

            if not deallocs:
                violations.append(
                    f"{body_fn.rel_path}:{entry_fn.name}: PDL trigger at L{trig.line} "
                    f"in TMEM kernel with NO TMEM dealloc"
                )
                continue

            prior_deallocs = [d for d in deallocs if d.offset < trig.offset]
            if not prior_deallocs:
                violations.append(
                    f"{body_fn.rel_path}:{entry_fn.name}: PDL trigger at L{trig.line} "
                    f"appears BEFORE TMEM dealloc at L{deallocs[0].line}"
                )
                continue

            last_prior_dealloc = prior_deallocs[-1]
            intervening_barriers = [
                e
                for e in events
                if e.kind == "barrier" and last_prior_dealloc.offset < e.offset < trig.offset
            ]
            if not intervening_barriers and not _same_warp_dealloc_and_trigger(
                last_prior_dealloc, trig
            ):
                violations.append(
                    f"{body_fn.rel_path}:{entry_fn.name}: cross-warp race between TMEM dealloc "
                    f"at L{last_prior_dealloc.line} (conds={last_prior_dealloc.enclosing_if_conds}) "
                    f"and PDL trigger at L{trig.line} (conds={trig.enclosing_if_conds}) "
                    f"with NO intervening __syncthreads()/cluster_sync()"
                )

    for rel, qname, fn_node, _uses_pdl in _iter_cute_kernels():
        events = _collect_cute_kernel_events(fn_node)
        allocs = [e for e in events if e.kind == "alloc"]
        deallocs = [e for e in events if e.kind == "dealloc"]
        triggers = [e for e in events if e.kind == "pdl_trigger"]
        if not allocs or not triggers:
            continue
        checked += 1
        first_alloc = allocs[0]
        for trig in triggers:
            if trig.line < first_alloc.line:
                continue
            prior_deallocs = [d for d in deallocs if d.line < trig.line]
            if not prior_deallocs:
                dealloc_line = deallocs[0].line if deallocs else -1
                violations.append(
                    f"{rel}:{qname}: griddepcontrol_launch_dependents at L{trig.line} "
                    f"appears BEFORE tmem.free at L{dealloc_line}"
                )

    assert checked >= 35, f"Expected >= 35 TMEM kernels with PDL trigger scanned, got only {checked}"
    assert not violations, (
        "PDL launch_dependents before/unsynced with TMEM dealloc violations:\n  "
        + "\n  ".join(violations)
    )


def test_2cta_tmem_dealloc_cluster_sync_before_pdl_launch() -> None:
    """Every active 2-CTA `.cu`/`.cuh` kernel calling both 2-CTA TMEM dealloc
    (`tmem_dealloc_2cta` / `tcgen05_dealloc_2sm` / `tcgen05.dealloc.cta_group::2`) and a PDL
    trigger (`pdl_launch_dependents()` directly or via a `finish_*` helper) MUST execute a
    CTA-uniform `cluster_sync()` strictly BETWEEN the 2-CTA TMEM dealloc and the PDL trigger so
    CTA 0 cannot launch dependents before CTA 1 finishes `tcgen05.dealloc.cta_group::2`.
    """
    violations: list[str] = []
    checked = 0

    for entry_fn, body_fn, trigger_helpers, _is_pdl in _collect_tmem_cuda_units():
        if "1-CTA only" in body_fn.body:
            continue
        events = _scan_scoped_events(body_fn.body, body_fn.body_start_line, trigger_helpers)
        deallocs_2cta = [e for e in events if e.kind == "dealloc_2cta"]
        triggers = [e for e in events if e.kind == "pdl_trigger"]
        if not deallocs_2cta or not triggers:
            continue
        checked += 1

        allocs_2cta = [e for e in events if e.kind == "alloc_2cta"]
        first_alloc_off = allocs_2cta[0].offset if allocs_2cta else -1
        for trig in triggers:
            if first_alloc_off != -1 and trig.offset < first_alloc_off and _is_early_return_block(
                trig, events
            ):
                continue

            prior_deallocs = [d for d in deallocs_2cta if d.offset < trig.offset]
            if not prior_deallocs:
                violations.append(
                    f"{body_fn.rel_path}:{entry_fn.name}: PDL trigger at L{trig.line} "
                    f"appears BEFORE 2-CTA TMEM dealloc at L{deallocs_2cta[0].line}"
                )
                continue

            last_dealloc = prior_deallocs[-1]
            intervening_cluster_syncs = [
                e
                for e in events
                if e.kind == "cluster_barrier"
                and last_dealloc.offset < e.offset < trig.offset
                and not any(_WARP_DIVERGENT_COND_RE.search(c) for c in e.enclosing_if_conds)
            ]
            if not intervening_cluster_syncs:
                violations.append(
                    f"{body_fn.rel_path}:{entry_fn.name}: missing CTA-uniform cluster_sync() "
                    f"between 2-CTA TMEM dealloc at L{last_dealloc.line} and PDL trigger at L{trig.line}"
                )

    assert checked >= 12, (
        f"Expected >= 12 active 2-CTA CUDA kernels with dealloc+PDL trigger scanned, got {checked}"
    )
    assert not violations, (
        "2-CTA TMEM dealloc -> cluster_sync() -> pdl_launch_dependents violations:\n  "
        + "\n  ".join(violations)
    )


# ---------------------------------------------------------------------------
# Invariant 3: No kernel calls pdl_trigger_secondary / pdl_launch_dependents before pdl_wait
# ---------------------------------------------------------------------------


def test_pdl_trigger_never_before_pdl_wait() -> None:
    """No kernel may execute `pdl_trigger_secondary()` / `pdl_launch_dependents()` /
    `griddepcontrol_launch_dependents()` BEFORE its own `pdl_wait()` / `pdl_wait_primary()` /
    `griddepcontrol_wait()` on the same execution path.
    """
    violations: list[str] = []
    checked = 0

    for path in sorted(p for p in SM100_ROOT.rglob("*") if p.suffix in (".cu", ".cuh")):
        for fn in _extract_cuda_functions(path):
            if fn.qual != "global":
                continue
            events = _scan_scoped_events(fn.body, fn.body_start_line)
            waits = [e for e in events if e.kind == "pdl_wait"]
            triggers = [e for e in events if e.kind == "pdl_trigger"]
            if not waits or not triggers:
                continue
            checked += 1

            for trig in triggers:
                if _is_early_return_block(trig, events):
                    continue

                trig_block_set = {(b[0], b[1]) for b in trig.enclosing_blocks}
                later_same_path_waits = []
                for w in waits:
                    if w.offset <= trig.offset:
                        continue
                    w_blocks = {(b[0], b[1]) for b in w.enclosing_blocks}
                    if w_blocks == trig_block_set or w_blocks.issubset(trig_block_set):
                        between_returns = [
                            r
                            for r in events
                            if r.kind == "return"
                            and trig.offset < r.offset < w.offset
                            and {(b[0], b[1]) for b in r.enclosing_blocks}.issubset(trig_block_set)
                        ]
                        if not between_returns:
                            later_same_path_waits.append(w)

                if later_same_path_waits:
                    violations.append(
                        f"{fn.rel_path}:{fn.name}: PDL trigger at L{trig.line} precedes "
                        f"pdl_wait at L{later_same_path_waits[0].line} on the same path"
                    )

    for path in sorted(SM100_ROOT.rglob("*.py")):
        src = path.read_text(encoding="utf-8", errors="ignore")
        if "griddepcontrol" not in src:
            continue
        tree = ast.parse(src, filename=str(path))
        rel = str(path.relative_to(SM100_ROOT))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            events = _collect_cute_kernel_events(node)
            waits = [e for e in events if e.kind == "pdl_wait"]
            triggers = [e for e in events if e.kind == "pdl_trigger"]
            if not waits or not triggers:
                continue
            checked += 1
            if triggers[0].line < waits[0].line:
                violations.append(
                    f"{rel}:{node.name}: griddepcontrol_launch_dependents at L{triggers[0].line} "
                    f"precedes griddepcontrol_wait at L{waits[0].line}"
                )

    assert checked >= 50, f"Expected >= 50 PDL kernels scanned, got only {checked}"
    assert not violations, "PDL trigger before pdl_wait violations:\n  " + "\n  ".join(violations)


# ---------------------------------------------------------------------------
# Invariant 4: 2-CTA cluster mbarriers preserve `.cluster` scope
# ---------------------------------------------------------------------------


def test_2cta_cluster_mbarriers_preserve_cluster_scope() -> None:
    """All `cta_group::2` files MUST preserve `.release.cluster` on remote `shared::cluster`
    arrives and `.acquire.cluster` on cluster waits.
    """
    expected_2cta_basenames = {
        "mxfp4_mega_moe_2sm.cuh",
        "mxfp8_gemm.cu",
        "skinny_bf16_gemm.cu",
        "gemm_rs.cu",
        "mxfp8_gemm_rs.cu",
        "router_gemm_tcgen05.cu",
        "router_gemm_topk.cu",
    }

    discovered_2cta_files: list[Path] = []
    for path in sorted(p for p in SM100_ROOT.rglob("*") if p.suffix in (".cu", ".cuh")):
        if "cta_group::2" in _read_clean_cpp(path):
            discovered_2cta_files.append(path)

    discovered_basenames = {p.name for p in discovered_2cta_files}
    missing = expected_2cta_basenames - discovered_basenames
    assert not missing, f"Expected 2-CTA files missing `cta_group::2`: {sorted(missing)}"

    violations: list[str] = []
    mbar_arrive_cluster_re = re.compile(r'mbarrier\.arrive[^\n"]*shared::cluster[^\n"]*')
    mbar_wait_cluster_re = re.compile(r'mbarrier\.try_wait\.parity\.acquire\.cluster\b')
    mbar_wait_cta_re = re.compile(r'mbarrier\.try_wait\.parity\.acquire\.cta\b')

    for path in discovered_2cta_files:
        rel = str(path.relative_to(SM100_ROOT))
        clean = _read_clean_cpp(path)

        # 1. Remote/cross-CTA arrives (`shared::cluster`) must NEVER use `.cta`, and non-expect_tx
        #    remote arrives must use `.release.cluster` (NEVER `.relaxed.cluster`).
        for m in mbar_arrive_cluster_re.finditer(clean):
            instr = m.group(0)
            ln = _line_of_offset(clean, m.start())
            if ".cta." in instr:
                violations.append(f"{rel}:L{ln}: cross-CTA mbarrier arrive uses .cta scope: {instr}")
            elif ".expect_tx." not in instr:
                if ".release.cluster." not in instr:
                    violations.append(
                        f"{rel}:L{ln}: cross-CTA mbarrier arrive must use .release.cluster "
                        f"(got: {instr})"
                    )
                if ".relaxed.cluster." in instr:
                    violations.append(
                        f"{rel}:L{ln}: cross-CTA mbarrier arrive must NOT use .relaxed.cluster: {instr}"
                    )

        # 2. All 2-CTA files with mbarrier waits must retain `.acquire.cluster` waits
        if path.name in expected_2cta_basenames:
            if not mbar_wait_cluster_re.search(clean):
                violations.append(
                    f"{rel}: 2-CTA file is missing `mbarrier.try_wait.parity.acquire.cluster`"
                )

        # 3. `mxfp4_mega_moe_2sm.cuh` strict checks: `.acquire.cluster` on ALL cluster waits,
        #    and `.release.cluster` on `mbar_arrive_cta0` and `mbar_arrive_cluster_release`.
        if path.name == "mxfp4_mega_moe_2sm.cuh":
            for m in mbar_wait_cta_re.finditer(clean):
                ln = _line_of_offset(clean, m.start())
                violations.append(
                    f"{rel}:L{ln}: 2-SM MegaMoE wait must use .acquire.cluster, not .acquire.cta"
                )
            funcs = {f.name: f for f in _extract_cuda_functions(path)}
            for required_fn in ("mbar_arrive_cta0", "mbar_arrive_cluster_release"):
                fn = funcs.get(required_fn)
                if fn is None:
                    violations.append(f"{rel}: missing required helper `{required_fn}`")
                elif "mbarrier.arrive.release.cluster." not in fn.body:
                    violations.append(
                        f"{rel}:L{fn.sig_line}: `{required_fn}` must use `mbarrier.arrive.release.cluster`"
                    )

        # 4. In files with split cluster vs CTA wait helpers, verify every active 2-CTA kernel
        #    uses a cluster-scope wait (either direct `*_cluster(...)` or templated `mbar_wait_sleep<...>`).
        if path.name in ("mxfp8_gemm.cu", "gemm_rs.cu", "mxfp8_gemm_rs.cu", "router_gemm_topk.cu"):
            for fn in _extract_cuda_functions(path):
                if fn.qual != "global":
                    continue
                if "1-CTA only" in fn.body:
                    continue
                if "tmem_alloc_2cta" in fn.body and not re.search(
                    r'\bmbar_wait\w*cluster\s*[<(]|\bmbar_wait_sleep\s*<', fn.body
                ):
                    violations.append(
                        f"{rel}:{fn.name}: 2-CTA kernel does not call a cluster-scope mbarrier wait"
                    )

    assert not violations, "2-CTA cluster mbarrier scope violations:\n  " + "\n  ".join(violations)


# ---------------------------------------------------------------------------
# Invariant 5: Zero capture-unsafe CUDA runtime calls or non-per-device SMEM flags
# ---------------------------------------------------------------------------


def test_no_capture_unsafe_runtime_calls_or_non_per_device_smem_flags() -> None:
    """Assert ZERO capture-unsafe runtime calls (`cudaMalloc`, `cudaFree`,
    `cudaStreamSynchronize`, `cudaDeviceSynchronize`, `cudaEventQuery`) and ZERO
    non-per-device `static bool ... smem_configured` flags anywhere under `kernels/sm100/`.
    """
    violations: list[str] = []
    file_count = 0

    for path in sorted(p for p in SM100_ROOT.rglob("*") if p.suffix in (".cu", ".cuh", ".py")):
        file_count += 1
        rel = str(path.relative_to(SM100_ROOT))
        raw = path.read_text(encoding="utf-8", errors="ignore")

        if path.suffix in (".cu", ".cuh"):
            clean = _strip_cpp_comments_and_strings(raw)
        else:
            clean = "\n".join(line.split("#", 1)[0] for line in raw.splitlines())

        for m in _CAPTURE_UNSAFE_RT_RE.finditer(clean):
            ln = _line_of_offset(clean, m.start())
            violations.append(f"{rel}:L{ln}: capture-unsafe CUDA runtime call `{m.group(1)}`")

        if path.suffix in (".cu", ".cuh"):
            for m in _NON_PER_DEVICE_SMEM_RE.finditer(clean):
                ln = _line_of_offset(clean, m.start())
                violations.append(
                    f"{rel}:L{ln}: non-per-device static bool smem flag: `{m.group(0).strip()}`"
                )

    assert file_count >= 50, f"Expected >= 50 files scanned under kernels/sm100/, got {file_count}"
    assert not violations, (
        "Capture-unsafe runtime call / non-per-device smem flag violations:\n  "
        + "\n  ".join(violations)
    )


# ---------------------------------------------------------------------------
# Invariant 6: 2-CTA TMEM alloc strictly preceded by cluster mbarrier fence + cluster_sync
# ---------------------------------------------------------------------------


def test_2cta_tmem_alloc_preceded_by_cluster_sync() -> None:
    """Every active 2-CTA TMEM kernel (`.cu`, `.cuh`, `.py`) MUST execute a cluster mbarrier init
    fence (`fence_barrier_init()` / `mbarrier_init_fence` / `pipeline_init_arrive` /
    `fence.mbarrier_init.release.cluster`) followed by a CTA-uniform cluster barrier
    (`cluster_sync()` / `sync_cluster()` / `pipeline_init_wait` / `barrier.cluster.wait`)
    strictly BEFORE its first 2-CTA TMEM allocation (`tmem_alloc_2cta` / `tcgen05_alloc_2sm` /
    `tcgen05.alloc.cta_group::2` / `TmemAllocator(..., is_two_cta=True)`).

    Permanently prevents the SM103 2-CTA `tcgen05.alloc.cta_group::2` hardware race when peer
    CTAs in a 2-CTA cluster enter `tcgen05.alloc` unsynchronized.
    """
    violations: list[str] = []
    checked = 0
    seen_cuda: set[tuple[str, str]] = set()

    def _check_cuda_2cta_fn(entry_name: str, body_fn: CudaFunc, trigger_helpers: dict[str, bool]) -> None:
        nonlocal checked
        if "1-CTA only" in body_fn.body:
            return
        key = (body_fn.rel_path, entry_name)
        if key in seen_cuda:
            return
        events = _scan_scoped_events(body_fn.body, body_fn.body_start_line, trigger_helpers)
        allocs_2cta = [e for e in events if e.kind == "alloc_2cta"]
        if not allocs_2cta:
            return
        seen_cuda.add(key)
        checked += 1

        first_alloc = allocs_2cta[0]
        uniform_cluster_bars = [
            e
            for e in events
            if e.kind == "cluster_barrier"
            and e.offset < first_alloc.offset
            and not any(_WARP_DIVERGENT_COND_RE.search(c) for c in e.enclosing_if_conds)
        ]
        if not uniform_cluster_bars:
            violations.append(
                f"{body_fn.rel_path}:{entry_name}: 2-CTA TMEM alloc at L{first_alloc.line} "
                f"is NOT preceded by a CTA-uniform cluster_sync()/sync_cluster()"
            )
            return

        # Require a 2-CTA-path cluster mbarrier init fence strictly before a CTA-uniform
        # cluster barrier preceding the first 2-CTA TMEM alloc.
        valid_pairs = [
            b
            for b in uniform_cluster_bars
            if any(
                f.kind == "cluster_mbar_fence"
                and f.offset < b.offset
                and not any(_WARP_DIVERGENT_COND_RE.search(c) for c in f.enclosing_if_conds)
                and not any(_ONE_CTA_ONLY_COND_RE.search(c) for c in f.enclosing_if_conds)
                for f in events
            )
        ]
        if not valid_pairs:
            violations.append(
                f"{body_fn.rel_path}:{entry_name}: CTA-uniform cluster_sync() at "
                f"L{uniform_cluster_bars[0].line} before 2-CTA TMEM alloc at L{first_alloc.line} "
                f"is NOT preceded by a CTA-uniform fence_barrier_init()/mbarrier_init_fence"
            )

    for entry_fn, body_fn, trigger_helpers, _is_pdl in _collect_tmem_cuda_units():
        _check_cuda_2cta_fn(entry_fn.name, body_fn, trigger_helpers)

    # Also catch any `__global__` using raw inline PTX `tcgen05.alloc.cta_group::2` directly.
    for path in sorted(p for p in SM100_ROOT.rglob("*") if p.suffix in (".cu", ".cuh")):
        for fn in _extract_cuda_functions(path):
            if fn.qual == "global" and _TMEM_ALLOC_2CTA_RE.search(fn.body):
                _check_cuda_2cta_fn(fn.name, fn, {})

    for rel, qname, fn_node, _uses_pdl in _iter_cute_kernels():
        if not _is_cute_2cta_tmem_kernel(fn_node):
            continue
        events = _collect_cute_kernel_events(fn_node)
        allocs = [e for e in events if e.kind == "alloc"]
        if not allocs:
            continue
        checked += 1

        first_alloc = allocs[0]
        uniform_cluster_bars = [
            e for e in events if e.kind == "cluster_barrier" and e.line < first_alloc.line and not e.warp_guarded
        ]
        if not uniform_cluster_bars:
            violations.append(
                f"{rel}:{qname}: 2-CTA tmem.allocate at L{first_alloc.line} is NOT preceded by "
                f"a CTA-uniform pipeline_init_wait / cluster_wait"
            )
            continue

        valid_pairs = [
            b
            for b in uniform_cluster_bars
            if any(
                f.kind == "cluster_mbar_fence" and f.line < b.line and not f.warp_guarded
                for f in events
            )
        ]
        if not valid_pairs:
            violations.append(
                f"{rel}:{qname}: cluster barrier at L{uniform_cluster_bars[0].line} before 2-CTA "
                f"tmem.allocate at L{first_alloc.line} is NOT preceded by pipeline_init_arrive / "
                f"mbarrier_init_fence"
            )

    assert checked >= 15, f"Expected >= 15 active 2-CTA TMEM kernels scanned, got only {checked}"
    assert not violations, (
        "2-CTA TMEM alloc missing preceding fence_barrier_init + cluster_sync violations:\n  "
        + "\n  ".join(violations)
    )
