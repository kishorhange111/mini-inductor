"""Build the generated C with gcc and run it through ctypes.

``compile(fn)`` traces on the first call for each set of input shapes, schedules and
generates one C file, compiles it with ``gcc -O3 -march=native -fopenmp`` into a shared
library (cached on disk by source hash), and returns results as numpy arrays. Matmuls
run as extern calls to ``numpy.matmul`` (BLAS), between the generated kernels.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .codegen import (
    HEADER,
    Extern,
    GenericReduce,
    RowKernel,
    emit_generic_reduce,
    emit_row_kernel,
    schedule,
)
from .trace import Graph, trace

CFLAGS = ["-O3", "-march=native", "-fopenmp", "-fno-math-errno", "-shared"]
_dll_dirs = []


def _cache_dir():
    d = os.environ.get("MINDUCTOR_CACHE") or os.path.join(tempfile.gettempdir(), "minductor")
    os.makedirs(d, exist_ok=True)
    return d


def build(source: str, flags=CFLAGS):
    """Compile ``source`` to a shared library (cached) and load it."""
    cc = os.environ.get("CC") or shutil.which("gcc")
    if cc is None:
        raise RuntimeError("minductor needs gcc on PATH (or $CC)")
    if sys.platform == "win32" and not _dll_dirs:  # MinGW's libgomp lives next to gcc
        _dll_dirs.append(os.add_dll_directory(os.path.dirname(os.path.abspath(cc))))
    flags = list(flags) + ([] if sys.platform == "win32" else ["-fPIC"])
    key = hashlib.sha256((source + " ".join(flags)).encode()).hexdigest()[:20]
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib = os.path.join(_cache_dir(), f"k_{key}{ext}")
    if not os.path.exists(lib):
        src = lib[: -len(ext)] + ".c"
        with open(src, "w") as f:
            f.write(source)
        tmp = f"{lib}.{os.getpid()}.tmp"
        r = subprocess.run([cc, *flags, "-o", tmp, src, "-lm"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"gcc failed:\n{r.stderr}\n--- source ---\n{source}")
        os.replace(tmp, lib)
    return ctypes.CDLL(lib)


class Compiled:
    """One traced graph, scheduled and compiled for fixed input shapes."""

    def __init__(self, graph: Graph, fuse=True):
        self.graph, self.fuse = graph, fuse
        self.steps, self.realized = schedule(graph, fuse)
        self._assign_buffers()
        self.source = self._generate()
        self.lib = build(self.source)
        self._kernels = [getattr(self.lib, f"kernel{i}") if not isinstance(s, Extern) else None
                         for i, s in enumerate(self.steps)]  # fmt: skip
        for k in self._kernels:
            if k is not None:
                k.argtypes, k.restype = [ctypes.POINTER(ctypes.c_void_p)], None
        out_ids = {o.id for o in graph.outputs}
        self._scratch = {i: np.empty(n.shape, np.float32) for i, n in self.buffers.items()
                         if n.kind != "input" and n.id not in out_ids}  # fmt: skip

    # -- which realized values need memory, and where
    def _step_loads(self, s):
        if isinstance(s, Extern):
            return [(a, None) for a in s.node.args]
        if isinstance(s, GenericReduce):
            return s.loads
        return [ld for it in s.items for ld in it.loads]

    def _assign_buffers(self):
        g = self.graph
        owner = {}
        for k, s in enumerate(self.steps):
            for n in [it.node for it in s.items] if isinstance(s, RowKernel) else [s.node]:
                owner[n.id] = k
        need = {n.id for n in g.inputs} | {o.id for o in g.outputs}
        for k, s in enumerate(self.steps):
            for m, _ in self._step_loads(s):
                if owner.get(m.id) != k:
                    need.add(m.id)
            if not isinstance(s, RowKernel):
                need.add(s.node.id)
            else:
                need.update(it.node.id for it in s.items if it.role == "full")
        self.stored = need
        order = [n for n in g.inputs] + [n for n in g.nodes if n.id in need and n.kind != "input"]
        self.buffers = {n.id: n for n in order}
        self.slot = {n.id: j for j, n in enumerate(order)}

    def _generate(self):
        bufname = lambda n: f"B{self.slot[n.id]}"
        parts = [HEADER]
        for i, s in enumerate(self.steps):
            if isinstance(s, Extern):
                parts.append(f"/* step {i}: extern matmul %{s.node.id} (numpy / BLAS) */\n")
                continue
            if isinstance(s, RowKernel):
                lines = emit_row_kernel(s, f"kernel{i}", self.realized, bufname, self.stored)
            else:
                lines = emit_generic_reduce(s, f"kernel{i}", self.realized, bufname)
            text = "\n".join(lines)
            used = sorted({int(x) for x in re.findall(r"\bB(\d+)\b", text)})
            ptrs = "\n".join(f"  float* restrict B{j} = (float*)b[{j}];" for j in used)
            parts.append(text.replace("@PTRS@", ptrs) + "\n")
        return "\n".join(parts)

    # -- execution
    def set_threads(self, n: int):
        self.lib.set_threads(int(n))

    def __call__(self, *arrays):
        g = self.graph
        if len(arrays) != len(g.inputs):
            raise TypeError(f"expected {len(g.inputs)} inputs, got {len(arrays)}")
        bufs = {}
        for n, a in zip(g.inputs, arrays, strict=True):
            a = np.ascontiguousarray(a, dtype=np.float32)
            if a.shape != n.shape:
                raise ValueError(f"input {n.attrs['index']}: shape {a.shape} != traced {n.shape}")
            bufs[n.id] = a
        for o in g.outputs:
            if o.id not in bufs:
                bufs[o.id] = np.empty(o.shape, np.float32)
        for i, arr in self._scratch.items():
            bufs.setdefault(i, arr)
        table = (ctypes.c_void_p * len(self.slot))()
        for i, j in self.slot.items():
            table[j] = bufs[i].ctypes.data
        for s, k in zip(self.steps, self._kernels, strict=True):
            if k is None:
                a, b = s.node.args
                np.matmul(bufs[a.id], bufs[b.id], out=bufs[s.node.id])
            else:
                k(table)
        outs = [bufs[o.id] for o in g.outputs]
        return outs[0] if g.single_output else tuple(outs)

    # -- introspection
    def stats(self):
        """Kernel count and a memory-traffic model (bytes read + written per kernel)."""
        n_kernels = sum(not isinstance(s, Extern) for s in self.steps)
        traffic = 0
        for s in self.steps:
            reads = {m.id for m, _ in self._step_loads(s) if m.id in self.stored}
            if isinstance(s, RowKernel):
                own = {it.node.id for it in s.items}
                reads -= own
                writes = {i for i in own if i in self.stored}
            else:
                writes = {s.node.id}
            traffic += 4 * sum(math.prod(self.graph.nodes[i].shape) for i in reads | writes)
        return {"kernels": n_kernels, "externs": len(self.steps) - n_kernels,
                "bytes": traffic, "buffers": len(self.slot) - len(self.graph.inputs)}  # fmt: skip


def eager_stats(g: Graph):
    """The same traffic model for op-by-op execution: every op reads its inputs and
    writes its output (views are free), as in numpy or eager PyTorch."""

    def base(n):
        while n.kind == "view":
            n = n.args[0]
        return n

    ops, traffic = 0, 0
    for n in g.nodes:
        if n.kind in ("input", "view"):
            continue
        ops += 1
        reads = {base(a).id: base(a) for a in n.inputs()}
        traffic += 4 * (sum(m.numel for m in reads.values()) + n.numel)
    return {"ops": ops, "bytes": traffic}


def compile(fn=None, *, fuse=True):  # noqa: A001 - torch.compile-style name
    """Decorator: ``@compile`` or ``compile(fn, fuse=False)``."""

    def wrap(f):
        cache = {}

        def run(*arrays):
            shapes = tuple(tuple(np.shape(a)) for a in arrays)
            c = cache.get(shapes)
            if c is None:
                c = cache[shapes] = Compiled(trace(f, *shapes), fuse=fuse)
            return c(*arrays)

        def compiled_for(*shapes):
            key = tuple(map(tuple, shapes))
            if key not in cache:
                cache[key] = Compiled(trace(f, *shapes), fuse=fuse)
            return cache[key]

        run.compiled_for = compiled_for
        run.__name__ = getattr(f, "__name__", "compiled")
        return run

    return wrap(fn) if fn is not None else wrap
