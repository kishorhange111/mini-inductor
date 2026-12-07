"""Benchmark: numpy eager vs generated C, unfused (one kernel per op) and fused.

    python -m minductor.bench --out results/bench.json

For each workload: wall time (median of repeats), kernel count, and the traffic model
(bytes read + written). "Unfused" runs the same generated C with one kernel per
op, so it isolates the effect of fusion from that of compiling to C. The C runs on 1
thread and on all cores. numpy is single-threaded for elementwise ops and reductions,
so the 1-thread column is the like-for-like one.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np

from . import ops
from .runtime import compile, eager_stats
from .trace import interpret


def softmax(x):
    m = x.max(-1, keepdims=True)
    e = ops.exp(x - m)
    return e / e.sum(-1, keepdims=True)


def layernorm(x, w, b):
    mu = x.mean(-1, keepdims=True)
    d = x - mu
    var = (d * d).mean(-1, keepdims=True)
    return d * ops.rsqrt(var + 1e-5) * w + b


def rmsnorm(x, w):
    return x * ops.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w


def gelu(x):
    return 0.5 * x * (1.0 + ops.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def cross_entropy(logits, onehot):
    m = logits.max(-1, keepdims=True)
    lse = ops.log(ops.exp(logits - m).sum(-1, keepdims=True)) + m
    return ((lse - logits) * onehot).sum(-1).mean()


def mlp(x, w1, b1, w2):
    return gelu(x @ w1 + b1) @ w2


def attention(q, k, v):
    s = (q @ k.transpose(0, 2, 1)) * (1.0 / 8.0)
    return softmax(s) @ v


WORKLOADS = {
    "softmax": (softmax, [(4096, 2048)]),
    "layernorm": (layernorm, [(4096, 2048), (2048,), (2048,)]),
    "rmsnorm": (rmsnorm, [(4096, 2048), (2048,)]),
    "gelu": (gelu, [(4096, 2048)]),
    "cross_entropy": (cross_entropy, [(1024, 32000), (1024, 32000)]),
    "mlp": (mlp, [(512, 1024), (1024, 4096), (4096,), (4096, 1024)]),
    "attention": (attention, [(16, 512, 64), (16, 512, 64), (16, 512, 64)]),
}


def timeit(f, repeat):
    f()  # warm-up (also first-touch of scratch buffers)
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bench.json")
    ap.add_argument("--repeat", type=int, default=15)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    cores = os.cpu_count()
    rows = []
    for name, (fn, shapes) in WORKLOADS.items():
        if a.only and name not in a.only:
            continue
        xs = [rng.standard_normal(s).astype(np.float32) for s in shapes]
        if name == "cross_entropy":
            xs[1] = np.eye(shapes[1][1], dtype=np.float32)[rng.integers(0, shapes[1][1], 1024)]
        fused = compile(fn).compiled_for(*shapes)
        unfused = compile(fn, fuse=False).compiled_for(*shapes)
        g = fused.graph
        ref = interpret(g, *xs)
        for c in (fused, unfused):
            out = c(*xs)
            err = float(np.max(np.abs(np.asarray(out) - ref)) / (np.max(np.abs(ref)) + 1e-30))
            assert err < 1e-3, (name, err)
        row = {"workload": name, "shapes": shapes, "eager": eager_stats(g),
               "unfused": unfused.stats(), "fused": fused.stats()}  # fmt: skip
        row["numpy_ms"] = 1e3 * timeit(lambda g=g, xs=xs: interpret(g, *xs), a.repeat)
        for label, c in (("unfused", unfused), ("fused", fused)):
            for t in (1, cores):
                c.set_threads(t)
                row[f"{label}_ms_{t}t"] = 1e3 * timeit(lambda c=c, xs=xs: c(*xs), a.repeat)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "shapes"}), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    meta = {"cpu": platform.processor(), "cores": cores, "numpy": np.__version__,
            "platform": platform.platform()}  # fmt: skip
    json.dump({"meta": meta, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
