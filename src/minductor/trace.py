"""Graph capture: run a Python function on proxy tensors and record every op.

The traced function uses numpy-like syntax on ``Tensor`` proxies (operators, ``.sum``,
``.reshape``, ``@`` and the functions in ``minductor.ops``). Shapes are fixed at trace
time, as in a static-shape ``torch.compile`` graph. Nodes are appended in execution
order, so ``Graph.nodes`` is already topologically sorted.

Node kinds:
- ``input``: a graph argument;
- ``pointwise``: an elementwise function of its arguments (numpy broadcasting);
- ``reduce``: sum / max / min over some axes;
- ``view``: ``reshape`` or ``permute``. It only changes indexing and never copies;
- ``matmul``: an "extern" op, run by a library call rather than generated code.
"""

from __future__ import annotations

import math

import numpy as np

UNARY = {
    "neg": "(-{0})",
    "exp": "mi_exp({0})",
    "log": "logf({0})",
    "tanh": "mi_tanh({0})",
    "sqrt": "sqrtf({0})",
    "rsqrt": "(1.0f / sqrtf({0}))",
    "abs": "fabsf({0})",
    "sigmoid": "(1.0f / (1.0f + mi_exp(-{0})))",
    "relu": "mi_max({0}, 0.0f)",
    "recip": "(1.0f / {0})",
}
BINARY = {
    "add": "({0} + {1})",
    "sub": "({0} - {1})",
    "mul": "({0} * {1})",
    "div": "({0} / {1})",
    "maximum": "mi_max({0}, {1})",
    "minimum": "mi_min({0}, {1})",
    "pow": "powf({0}, {1})",
    "gt": "(float)({0} > {1})",
    "lt": "(float)({0} < {1})",
    "ge": "(float)({0} >= {1})",
    "le": "(float)({0} <= {1})",
    "eq": "(float)({0} == {1})",
}
TERNARY = {"where": "({0} != 0.0f ? {1} : {2})"}
NUMPY = {
    "neg": np.negative,
    "exp": np.exp,
    "log": np.log,
    "tanh": np.tanh,
    "sqrt": np.sqrt,
    "rsqrt": lambda x: 1 / np.sqrt(x),
    "abs": np.abs,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "relu": lambda x: np.maximum(x, 0),
    "recip": lambda x: 1 / x,
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "pow": np.power,
    "gt": lambda a, b: (a > b).astype(np.float32),
    "lt": lambda a, b: (a < b).astype(np.float32),
    "ge": lambda a, b: (a >= b).astype(np.float32),
    "le": lambda a, b: (a <= b).astype(np.float32),
    "eq": lambda a, b: (a == b).astype(np.float32),
    "where": lambda c, a, b: np.where(c != 0, a, b),
}


class Node:
    __slots__ = ("id", "kind", "fn", "args", "shape", "attrs")

    def __init__(self, id, kind, fn, args, shape, attrs=None):
        self.id, self.kind, self.fn, self.args = id, kind, fn, list(args)
        self.shape, self.attrs = tuple(shape), dict(attrs or {})

    @property
    def numel(self):
        return math.prod(self.shape)

    def inputs(self):
        return [a for a in self.args if isinstance(a, Node)]

    def __repr__(self):
        args = ", ".join(f"%{a.id}" if isinstance(a, Node) else repr(a) for a in self.args)
        extra = f" {self.attrs}" if self.attrs else ""
        return f"%{self.id} = {self.kind}.{self.fn}({args}) {list(self.shape)}{extra}"


class Graph:
    def __init__(self):
        self.nodes: list[Node] = []
        self.inputs: list[Node] = []
        self.outputs: list[Node] = []

    def add(self, kind, fn, args, shape, attrs=None):
        n = Node(len(self.nodes), kind, fn, args, shape, attrs)
        self.nodes.append(n)
        return n

    def users(self):
        u = {n.id: [] for n in self.nodes}
        for n in self.nodes:
            for a in n.inputs():
                u[a.id].append(n)
        return u

    def __repr__(self):
        body = "\n".join(f"  {n!r}" for n in self.nodes)
        outs = ", ".join(f"%{o.id}" for o in self.outputs)
        return f"graph(\n{body}\n  return {outs}\n)"


def _norm_axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    return tuple(sorted(a % ndim for a in axes))


class Tensor:
    """A proxy for an intermediate value while tracing."""

    __array_priority__ = 1000  # make ``2.0 * t`` call our __rmul__, not numpy's

    def __init__(self, graph: Graph, node: Node):
        self.graph, self.node = graph, node

    @property
    def shape(self):
        return self.node.shape

    @property
    def ndim(self):
        return len(self.node.shape)

    # -- construction helpers
    def _pointwise(self, fn, *others):
        args, shapes = [self.node], [self.shape]
        for o in others:
            if isinstance(o, Tensor):
                args.append(o.node)
                shapes.append(o.shape)
            else:
                args.append(float(o))
        shape = np.broadcast_shapes(*shapes)
        return Tensor(self.graph, self.graph.add("pointwise", fn, args, shape))

    def _reduce(self, fn, axis, keepdims):
        axes = _norm_axes(axis, self.ndim)
        shape = [1 if i in axes else d for i, d in enumerate(self.shape)]
        if not keepdims:
            shape = [d for i, d in enumerate(shape) if i not in axes]
        n = self.graph.add("reduce", fn, [self.node], shape, {"axes": axes, "keepdims": keepdims})
        return Tensor(self.graph, n)

    # -- arithmetic
    def __add__(self, o):
        return self._pointwise("add", o)

    def __radd__(self, o):
        return self._pointwise("add", o)

    def __sub__(self, o):
        return self._pointwise("sub", o)

    def __rsub__(self, o):
        return (-self)._pointwise("add", o)

    def __mul__(self, o):
        return self._pointwise("mul", o)

    def __rmul__(self, o):
        return self._pointwise("mul", o)

    def __truediv__(self, o):
        return self._pointwise("div", o)

    def __rtruediv__(self, o):
        return self._pointwise("recip")._pointwise("mul", o)

    def __pow__(self, o):
        if o == 2:
            return self * self
        return self._pointwise("pow", o)

    def __neg__(self):
        return self._pointwise("neg")

    def __gt__(self, o):
        return self._pointwise("gt", o)

    def __lt__(self, o):
        return self._pointwise("lt", o)

    def __ge__(self, o):
        return self._pointwise("ge", o)

    def __le__(self, o):
        return self._pointwise("le", o)

    def __matmul__(self, o):
        a, b = self.shape, o.shape
        if len(a) != len(b) or len(a) not in (2, 3) or a[-1] != b[-2] or a[:-2] != b[:-2]:
            raise ValueError(f"matmul supports (..., M, K) @ (..., K, N), got {a} @ {b}")
        shape = (*a[:-1], b[-1])
        return Tensor(self.graph, self.graph.add("matmul", "matmul", [self.node, o.node], shape))

    # -- reductions
    def sum(self, axis=None, keepdims=False):
        return self._reduce("sum", axis, keepdims)

    def max(self, axis=None, keepdims=False):
        return self._reduce("max", axis, keepdims)

    def min(self, axis=None, keepdims=False):
        return self._reduce("min", axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        axes = _norm_axes(axis, self.ndim)
        return self.sum(axis, keepdims) * (1.0 / math.prod(self.shape[a] for a in axes))

    # -- views
    def reshape(self, *shape):
        shape = tuple(shape[0]) if len(shape) == 1 and not isinstance(shape[0], int) else shape
        if -1 in shape:
            known = math.prod(d for d in shape if d != -1)
            shape = tuple(self.node.numel // known if d == -1 else d for d in shape)
        if math.prod(shape) != self.node.numel:
            raise ValueError(f"cannot reshape {self.shape} to {shape}")
        return Tensor(self.graph, self.graph.add("view", "reshape", [self.node], shape))

    def transpose(self, *perm):
        perm = tuple(perm[0]) if len(perm) == 1 else perm
        perm = perm or tuple(reversed(range(self.ndim)))
        shape = tuple(self.shape[p] for p in perm)
        n = self.graph.add("view", "permute", [self.node], shape, {"perm": perm})
        return Tensor(self.graph, n)

    @property
    def T(self):
        return self.transpose()


def trace(fn, *shapes) -> Graph:
    """Trace ``fn`` on proxies with the given input shapes."""
    g = Graph()
    proxies = []
    for i, s in enumerate(shapes):
        n = g.add("input", "input", [], s, {"index": i})
        g.inputs.append(n)
        proxies.append(Tensor(g, n))
    out = fn(*proxies)
    outs = out if isinstance(out, (tuple, list)) else (out,)
    for o in outs:
        if not isinstance(o, Tensor):
            raise TypeError("traced functions must return Tensors")
    g.outputs = [o.node for o in outs]
    g.single_output = not isinstance(out, (tuple, list))
    return g


def interpret(g: Graph, *arrays):
    """Reference semantics: run the graph op by op with numpy (the eager baseline)."""
    env = {}
    for n in g.nodes:
        a = [env[x.id] if isinstance(x, Node) else np.float32(x) for x in n.args]
        if n.kind == "input":
            v = np.asarray(arrays[n.attrs["index"]], dtype=np.float32)
        elif n.kind == "pointwise":
            v = NUMPY[n.fn](*a)
        elif n.kind == "reduce":
            f = {"sum": np.sum, "max": np.max, "min": np.min}[n.fn]
            v = f(a[0], axis=n.attrs["axes"], keepdims=n.attrs["keepdims"])
        elif n.kind == "view":
            v = a[0].reshape(n.shape) if n.fn == "reshape" else a[0].transpose(n.attrs["perm"])
        else:
            v = np.matmul(a[0], a[1])
        env[n.id] = np.asarray(v, dtype=np.float32)
    outs = [env[o.id] for o in g.outputs]
    return outs[0] if g.single_output else tuple(outs)
