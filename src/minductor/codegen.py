"""Lowering, fusion and C code generation.

**Lowering (define-by-run IR).** Each node is lowered to a function of an index:
``value(ctx, node, idx)`` returns a C expression for ``node[idx]``. A pointwise node
computes this from its arguments' values at the broadcast index. A view rewrites the
index (permute reorders it, reshape goes through the flat offset), so views never
copy. A *realized* node (input, reduction, matmul, graph output) is loaded from a
buffer instead. Every other node is inlined into whatever reads it, which is
vertical fusion of pointwise chains.

**Scheduling.** Realized nodes run in topological order. A run of consecutive nodes that
share a *row domain* (outer ``rows``, inner length ``C``) goes into one kernel. The
domain is that of a reduction over the last axis, of a full pointwise output
``rows + (C,)``, or of a per-row value ``rows`` / ``rows + (1,)``. Inside the kernel,
each row:

- runs one or more inner loops over ``c``. Independent work shares a loop, so two
  reductions or several outputs are computed in a single pass;
- keeps per-row results (e.g. a softmax's max and sum) in registers. They are written to
  memory only if a later kernel or the caller needs them.

So softmax, layernorm or a cross-entropy loss becomes one kernel that writes one tensor.
A node may join a kernel only if everything it reads from the kernel is at its own
row. Rows run in parallel, so reading another row would be a race; such a node starts
a new kernel instead. Reductions over other axes get their own kernel, and matmul is
an "extern" library call, as in Inductor.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .trace import BINARY, TERNARY, UNARY, Graph, Node

INIT = {"sum": "0.0f", "max": "-INFINITY", "min": "INFINITY"}
COMBINE = {"sum": "{a} + {v}", "max": "mi_max({a}, {v})", "min": "mi_min({a}, {v})"}
OMP_RED = {"sum": "+", "max": "max", "min": "min"}


def strides(shape):
    s, acc = [], 1
    for d in reversed(shape):
        s.append(acc)
        acc *= d
    return list(reversed(s))


def flat(idx, shape):
    """Row-major offset of ``idx`` in a contiguous buffer of ``shape``, as C."""
    terms = []
    for i, d, s in zip(idx, shape, strides(shape), strict=True):
        if d == 1 or i == "0":
            continue
        terms.append(i if s == 1 else f"{i}*{s}")
    return " + ".join(terms) or "0"


def literal(x: float) -> str:
    if math.isinf(x):
        return "INFINITY" if x > 0 else "-INFINITY"
    if math.isnan(x):
        return "NAN"
    return f"{float(x)!r}f"


def broadcast_idx(idx, out_shape, in_shape):
    k = len(out_shape) - len(in_shape)
    return ["0" if d == 1 else idx[j + k] for j, d in enumerate(in_shape)]


def view_idx(n: Node, idx):
    src = n.args[0]
    if n.fn == "permute":
        out = [None] * len(idx)
        for k, p in enumerate(n.attrs["perm"]):
            out[p] = idx[k]
        return out
    # reshape: if only size-1 dims were added or removed, map dims directly
    keep_out = [i for i, d in zip(idx, n.shape, strict=True) if d != 1]
    if [d for d in n.shape if d != 1] == [d for d in src.shape if d != 1]:
        it = iter(keep_out)
        return ["0" if d == 1 else next(it) for d in src.shape]
    off = flat(idx, n.shape)
    res = []
    for j, (d, s) in enumerate(zip(src.shape, strides(src.shape), strict=True)):
        if d == 1:
            res.append("0")
            continue
        q = f"({off})" if s == 1 else f"(({off}) / {s})"
        res.append(q if j == 0 else f"({q} % {d})")
    return res


def value(ctx, n: Node, idx, top=False):
    """C expression (a CSE'd variable name) for ``n[idx]`` in context ``ctx``."""
    if not top and ctx.realized(n):
        return ctx.load(n, list(idx))
    if n.kind == "pointwise":
        args = []
        for a in n.args:
            if isinstance(a, Node):
                args.append(value(ctx, a, broadcast_idx(idx, n.shape, a.shape)))
            else:
                args.append(literal(a))
        tmpl = UNARY.get(n.fn) or BINARY.get(n.fn) or TERNARY[n.fn]
        return ctx.emit(tmpl.format(*args))
    if n.kind == "view":
        return value(ctx, n.args[0], view_idx(n, idx))
    raise AssertionError(f"{n} must be realized")


# ---------------------------------------------------------------- scheduling


def is_row_reduction(n: Node):
    return n.kind == "reduce" and n.attrs["axes"] == (len(n.args[0].shape) - 1,)


@dataclass
class Item:
    node: Node
    role: str  # "full" | "reduce" | "row"
    loads: list = field(default_factory=list)  # (node, idx) read from buffers / registers


@dataclass
class RowKernel:
    rows: tuple
    C: int
    items: list = field(default_factory=list)

    def row_idx(self):
        return ["0" if d == 1 else f"r{j}" for j, d in enumerate(self.rows)]

    def out_idx(self, n: Node, role):
        r = self.row_idx()
        if role == "full":
            return r + ["c"]
        return r + ["0"] if len(n.shape) == len(self.rows) + 1 else r

    def role_for(self, n: Node):
        rows, C = self.rows, self.C
        if n.kind == "reduce":
            s = n.args[0].shape
            ok = is_row_reduction(n) and s[:-1] == rows and s[-1] == C
            return "reduce" if ok else None
        if n.shape == rows + (C,):
            return "full"
        if n.shape in (rows + (1,), rows):
            return "row"
        return None


@dataclass
class GenericReduce:
    node: Node
    loads: list = field(default_factory=list)


@dataclass
class Extern:
    node: Node


def domain_of(n: Node):
    if n.kind == "reduce":
        s = n.args[0].shape
        return s[:-1], s[-1]
    return (n.shape[:-1], n.shape[-1]) if n.shape else ((), 1)


class _Recorder:
    """A dry-run context: records which realized values an expression reads."""

    def __init__(self, realized):
        self._realized, self.loads = realized, []

    def realized(self, n):
        return n.id in self._realized

    def load(self, n, idx):
        self.loads.append((n, tuple(idx)))
        return "x"

    def emit(self, expr):
        return "x"


def realized_set(g: Graph, fuse: bool):
    R = {n.id for n in g.inputs} | {o.id for o in g.outputs}
    for n in g.nodes:
        if n.kind in ("reduce", "matmul"):
            R.add(n.id)
        if n.kind == "matmul":
            R.update(a.id for a in n.args)  # the library call needs contiguous buffers
        if not fuse and n.kind == "pointwise":
            R.add(n.id)
    return R


def schedule(g: Graph, fuse=True):
    R = realized_set(g, fuse)
    steps, cur = [], None

    def loads_of(n, role, k):
        rec = _Recorder(R)
        if role == "reduce":
            value(rec, n.args[0], k.row_idx() + ["c"])
        else:
            value(rec, n, k.out_idx(n, role), top=True)
        return rec.loads

    for n in g.nodes:
        if n.id not in R or n.kind == "input":
            continue
        if n.kind == "matmul" or (n.kind == "reduce" and not is_row_reduction(n)):
            cur = None
            if n.kind == "matmul":
                steps.append(Extern(n))
            else:
                rec = _Recorder(R)
                gr = GenericReduce(n)
                value(rec, n.args[0], [f"i{j}" for j in range(len(n.args[0].shape))])
                gr.loads = rec.loads
                steps.append(gr)
            continue
        role = cur.role_for(n) if (cur is not None and fuse) else None
        if role is not None:
            loads = loads_of(n, role, cur)
            mine = {it.node.id: it for it in cur.items}
            if all(m.id not in mine or idx == tuple(cur.out_idx(m, mine[m.id].role))
                   for m, idx in loads):  # fmt: skip
                cur.items.append(Item(n, role, loads))
                continue
        cur = RowKernel(*domain_of(n))
        role = cur.role_for(n)
        cur.items.append(Item(n, role, loads_of(n, role, cur)))
        steps.append(cur)
    return steps, R


# ---------------------------------------------------------------- C emission


_VAR = re.compile(r"\b(?:t|acc)\d+\b")
_LOOP_INDEX = re.compile(r"\bc\b")


class Body:
    """Lines of one scope, with common-subexpression elimination and loop-invariant code
    motion: an expression in an inner loop that reads neither the loop index nor a value
    defined inside the loop is emitted once in the enclosing scope instead."""

    def __init__(self, counter, parent=None):
        self.lines, self.cse, self.parent, self.counter = [], {}, parent, counter
        self.defined = set()

    def visible(self, name):
        b = self
        while b is not None:
            if name in b.defined:
                return True
            b = b.parent
        return False

    def lookup(self, expr):
        b = self
        while b is not None:
            if expr in b.cse:
                return b.cse[expr]
            b = b.parent
        return None

    def emit(self, expr):
        v = self.lookup(expr)
        if v is not None:
            return v
        p = self.parent
        if (p is not None and not _LOOP_INDEX.search(expr)
                and all(p.visible(x) for x in _VAR.findall(expr))):  # fmt: skip
            return p.emit(expr)
        v = f"t{self.counter[0]}"
        self.counter[0] += 1
        self.lines.append(f"const float {v} = {expr};")
        self.cse[expr] = v
        self.defined.add(v)
        return v


class KernelCtx:
    def __init__(self, realized, bufname, regs, body):
        self._realized, self.bufname, self.regs, self.body = realized, bufname, regs, body

    def realized(self, n):
        return n.id in self._realized

    def load(self, n, idx):
        r = self.regs.get(n.id)
        if r is not None and tuple(idx) == r[1]:
            return r[0]
        return self.body.emit(f"{self.bufname(n)}[{flat(idx, n.shape)}]")

    def emit(self, expr):
        return self.body.emit(expr)


def emit_row_kernel(k: RowKernel, name, R, bufname, stored):
    counter = [0]
    rb = Body(counter)
    regs = {}  # node id -> (register, canonical idx)
    loop = None  # dict(pre, body, post, reds)
    out = []

    def close():
        nonlocal loop
        if loop is None:
            return
        reds = " ".join(f"reduction({OMP_RED[op]}:{a})" for op, a in loop["accs"])
        rb.lines.extend(loop["pre"])
        rb.lines.append(f"#pragma omp simd {reds}".rstrip())
        rb.lines.append(f"for (long c = 0; c < {k.C}; c++) {{")
        rb.lines.extend("  " + ln for ln in loop["body"].lines)
        rb.lines.append("}")
        rb.lines.extend(loop["post"])
        rb.defined.update(a for _, a in loop["accs"])
        loop = None

    for it in k.items:
        n = it.node
        deps = {m.id for m, _ in it.loads}
        if loop is not None and deps & loop["reds"]:
            close()
        if it.role == "row":
            v = value(KernelCtx(R, bufname, regs, rb), n, k.out_idx(n, "row"), top=True)
            regs[n.id] = (v, tuple(k.out_idx(n, "row")))
            if n.id in stored:
                rb.lines.append(f"{bufname(n)}[{flat(k.out_idx(n, 'row'), n.shape)}] = {v};")
            continue
        if loop is None:
            loop = {"pre": [], "body": Body(counter, rb), "post": [], "reds": set(), "accs": []}
        ctx = KernelCtx(R, bufname, regs, loop["body"])
        if it.role == "full":
            idx = k.out_idx(n, "full")
            v = value(ctx, n, idx, top=True)
            loop["body"].lines.append(f"{bufname(n)}[{flat(idx, n.shape)}] = {v};")
        else:
            acc = f"acc{counter[0]}"
            counter[0] += 1
            loop["pre"].append(f"float {acc} = {INIT[n.fn]};")
            v = value(ctx, n.args[0], k.row_idx() + ["c"])
            loop["body"].lines.append(f"{acc} = {COMBINE[n.fn].format(a=acc, v=v)};")
            loop["reds"].add(n.id)
            loop["accs"].append((n.fn, acc))
            ridx = k.out_idx(n, "reduce")
            regs[n.id] = (acc, tuple(ridx))
            if n.id in stored:
                loop["post"].append(f"{bufname(n)}[{flat(ridx, n.shape)}] = {acc};")
    close()

    nrows = math.prod(k.rows)
    ids = ", ".join(f"%{it.node.id}:{it.role}" for it in k.items)
    out.append(f"/* fused: {ids} | rows {list(k.rows)} x C {k.C} */")
    out.append(f"EXPORT void {name}(float* const* b) {{")
    out.append("@PTRS@")
    if nrows > 1:
        out.append("  #pragma omp parallel for schedule(static)")
    out.append(f"  for (long r = 0; r < {nrows}; r++) {{")
    for j, (d, s) in enumerate(zip(k.rows, strides(k.rows), strict=True)):
        if d == 1:
            continue
        e = "r" if s == 1 else f"(r / {s})"
        out.append(f"    const long r{j} = {e if j == 0 else f'{e} % {d}'};")
    out.extend("    " + ln for ln in rb.lines)
    out.append("  }")
    out.append("}")
    return out


def emit_generic_reduce(gr: GenericReduce, name, R, bufname):
    n = gr.node
    src, axes = n.args[0], n.attrs["axes"]
    kept = [i for i in range(len(src.shape)) if i not in axes]
    kshape = [src.shape[i] for i in kept]
    counter = [0]
    out = [f"/* reduce %{n.id}: {n.fn} over axes {list(axes)} of {list(src.shape)} */",
           f"EXPORT void {name}(float* const* b) {{", "@PTRS@",
           "  #pragma omp parallel for schedule(static)",
           f"  for (long o = 0; o < {max(1, math.prod(kshape))}; o++) {{"]  # fmt: skip
    idx = ["0"] * len(src.shape)
    for j, (i, d, s) in enumerate(zip(kept, kshape, strides(kshape), strict=True)):
        e = "o" if s == 1 else f"(o / {s})"
        out.append(f"    const long k{j} = {e if j == 0 else f'{e} % {d}'};")
        idx[i] = f"k{j}"
    acc = "acc"
    out.append(f"    float {acc} = {INIT[n.fn]};")
    ind = "    "
    for j, a in enumerate(axes):
        out.append(f"{ind}for (long a{j} = 0; a{j} < {src.shape[a]}; a{j}++) {{")
        idx[a] = f"a{j}"
        ind += "  "
    body = Body(counter)
    v = value(KernelCtx(R, bufname, {}, body), src, idx)
    out.extend(ind + ln for ln in body.lines)
    out.append(f"{ind}{acc} = {COMBINE[n.fn].format(a=acc, v=v)};")
    for _ in axes:
        ind = ind[:-2]
        out.append(f"{ind}}}")
    out.append(f"    {bufname(n)}[o] = {acc};")
    out.append("  }")
    out.append("}")
    return out


HEADER = """#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* Vectorisable math. gcc will not vectorise a loop that calls libm's expf, floorf or
   fmaxf (they are scalar calls, or keep strict NaN semantics), so the kernels use
   branch-free versions. mi_max / mi_min do not propagate NaN, unlike numpy.

   mi_exp is Cephes-style: exp(x) = 2^n * exp(r), n = round(x / ln 2), |r| <= ln(2)/2,
   and a degree-6 polynomial for exp(r). ln 2 is split into a short high part and a
   correction, so n * ln 2 is exact. n is rounded with the 1.5 * 2^23 trick (no floorf),
   and 2^n is built from the exponent bits. Inputs are clamped to the finite range. */
static inline float mi_max(float a, float b) { return a > b ? a : b; }
static inline float mi_min(float a, float b) { return a < b ? a : b; }

static inline float mi_exp(float x) {
  x = mi_min(mi_max(x, -87.33f), 88.37f);
  const float n = (x * 1.44269504088896341f + 12582912.0f) - 12582912.0f;
  const float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const float y = p * r * r + r + 1.0f;
  union { int i; float f; } s;
  s.i = ((int)n + 127) << 23;
  return y * s.f;
}

static inline float mi_tanh(float x) {
  const float t = mi_exp(-2.0f * fabsf(x));
  return copysignf((1.0f - t) / (1.0f + t), x);
}

EXPORT void set_threads(int n) {
#ifdef _OPENMP
  omp_set_num_threads(n);
#endif
}
"""
