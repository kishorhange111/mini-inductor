import numpy as np
import pytest

import minductor as mi
from minductor import ops

rng = np.random.default_rng(0)


def rand(*shape, pos=False):
    x = rng.standard_normal(shape).astype(np.float32)
    return np.abs(x) + 0.1 if pos else x


def check(fn, *arrays, fuse=True, rtol=1e-5, atol=1e-5):
    c = mi.compile(fn, fuse=fuse).compiled_for(*[a.shape for a in arrays])
    out, ref = c(*arrays), mi.interpret(c.graph, *arrays)
    outs = out if isinstance(out, tuple) else (out,)
    refs = ref if isinstance(ref, tuple) else (ref,)
    for o, r in zip(outs, refs, strict=True):
        assert o.shape == r.shape
        np.testing.assert_allclose(o, r, rtol=rtol, atol=atol)
    return c


# ---------------------------------------------------------------- building blocks


def softmax(x):
    m = x.max(-1, keepdims=True)
    e = ops.exp(x - m)
    return e / e.sum(-1, keepdims=True)


def layernorm(x, w, b):
    mu = x.mean(-1, keepdims=True)
    d = x - mu
    var = (d * d).mean(-1, keepdims=True)
    return d * ops.rsqrt(var + 1e-5) * w + b


def gelu(x):
    return 0.5 * x * (1.0 + ops.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def cross_entropy(logits, onehot):
    m = logits.max(-1, keepdims=True)
    lse = ops.log(ops.exp(logits - m).sum(-1, keepdims=True)) + m
    return ((lse - logits) * onehot).sum(-1).mean()


@pytest.mark.parametrize("fuse", [True, False])
def test_reference_models_match_numpy(fuse):
    x = rand(33, 70)
    check(softmax, x, fuse=fuse)
    check(layernorm, x, rand(70), rand(70), fuse=fuse, rtol=1e-4, atol=1e-4)
    check(gelu, x, fuse=fuse)
    onehot = np.eye(70, dtype=np.float32)[rng.integers(0, 70, 33)]
    check(cross_entropy, x, onehot, fuse=fuse, rtol=1e-4)


def test_fusion_kernel_counts():
    shapes = {"softmax": ((64, 96),), "layernorm": ((64, 96), (96,), (96,)),
              "gelu": ((64, 96),), "cross_entropy": ((64, 96), (64, 96))}  # fmt: skip
    for f in (softmax, layernorm, gelu, cross_entropy):
        s = shapes[f.__name__]
        fused = mi.compile(f).compiled_for(*s).stats()
        unfused = mi.compile(f, fuse=False).compiled_for(*s).stats()
        eager = mi.eager_stats(mi.trace(f, *s))
        assert unfused["kernels"] == eager["ops"]
        assert fused["bytes"] < unfused["bytes"] <= eager["bytes"]
        # cross-entropy: per-row reductions in one kernel, the mean over rows in a second
        assert fused["kernels"] == (2 if f is cross_entropy else 1), f.__name__


def test_softmax_keeps_row_statistics_in_registers():
    c = mi.compile(softmax).compiled_for((8, 16))
    assert c.stats()["buffers"] == 1  # only the output is allocated
    assert c.source.count("#pragma omp simd") == 3  # max pass, sum pass, write pass


def test_layernorm_reductions_share_a_pass_when_independent():
    def two_moments(x):
        return x.sum(-1, keepdims=True), (x * x).sum(-1, keepdims=True), x.max(-1)

    c = check(two_moments, rand(16, 50), rtol=1e-4)
    assert c.stats()["kernels"] == 1
    assert c.source.count("for (long c = 0;") == 1  # three reductions, one loop


# ---------------------------------------------------------------- ops, broadcasting, views


@pytest.mark.parametrize("fn", ["exp", "tanh", "sigmoid", "relu", "abs", "neg"])
def test_unary(fn):
    f = (lambda x: -x) if fn == "neg" else (lambda x: getattr(ops, fn)(x))
    check(f, rand(7, 9))


def test_unary_positive_domain():
    check(lambda x: ops.log(x) + ops.sqrt(x) * ops.rsqrt(x), rand(5, 6, pos=True))


def test_binary_broadcasting_and_scalars():
    a, b, c = rand(4, 5, 6), rand(5, 1), rand(6)
    check(lambda a, b, c: (a + b) * c - 2.0, a, b, c)
    check(lambda a, b, c: ops.maximum(a, b) / (ops.abs(c) + 1.0) + 3.0 / (ops.abs(c) + 1.0),
          a, b, c)  # fmt: skip
    check(lambda a, b, c: ops.where(a > b, a, c) + (a <= 0.0), a, b, c)
    check(lambda a: a**2 + a**3.0, rand(4, 5, pos=True), rtol=1e-4)


def test_views_are_index_rewrites():
    x = rand(6, 8, 10)
    check(lambda x: x.transpose(2, 0, 1) * 2.0, x)
    check(lambda x: x.reshape(48, 10) + 1.0, x)
    check(lambda x: x.reshape(8, 6, 10).transpose(1, 2, 0) - x.transpose(0, 2, 1), x)
    check(lambda x: x.reshape(-1).reshape(10, 48).T.sum(-1), x, rtol=1e-4)
    check(lambda x: x.reshape(6, 1, 80) * x.reshape(1, 6, 80).sum(0), x, rtol=1e-4)
    c = mi.compile(lambda x: x.T.reshape(-1) * 2.0).compiled_for((6, 8))
    assert c.stats()["kernels"] == 1


@pytest.mark.parametrize("axis", [0, 1, 2, (0, 2), (1, 2), None])
@pytest.mark.parametrize("fn", ["sum", "max", "min", "mean"])
@pytest.mark.parametrize("keepdims", [True, False])
def test_reductions_on_any_axes(axis, fn, keepdims):
    x = rand(5, 7, 9)
    check(lambda x: getattr(x * 1.5 + 1.0, fn)(axis, keepdims=keepdims), x, rtol=1e-4)


def test_matmul_is_extern_with_fused_epilogue():
    def mlp(x, w1, b1, w2):
        return gelu(x @ w1 + b1) @ w2

    c = check(mlp, rand(16, 32), rand(32, 64), rand(64), rand(64, 8), rtol=1e-4, atol=1e-4)
    st = c.stats()
    assert st["externs"] == 2 and st["kernels"] == 1  # bias + gelu fused into one kernel
    check(lambda a, b: (a @ b).sum(-1), rand(3, 4, 5), rand(3, 5, 6), rtol=1e-4)
    check(lambda a, b: a @ b.T, rand(4, 5), rand(6, 5), rtol=1e-4)  # transposed input is copied


def test_multiple_outputs_share_one_loop():
    c = check(lambda x: (ops.exp(x), ops.exp(x) * 2.0, x.sum(-1)), rand(8, 12), rtol=1e-5)
    assert c.stats()["kernels"] == 1
    kernels = c.source[c.source.index("/* fused") :]
    assert kernels.count("mi_exp(") == 1  # common subexpression shared by both outputs


def test_cross_row_reads_are_not_fused():
    # y.T reads other rows of y; fusing it into y's row-parallel kernel would be a race
    def f(x):
        y = ops.exp(x)
        return y, y.T + x

    c = check(f, rand(16, 16))
    assert c.stats()["kernels"] == 2


def test_input_validation():
    c = mi.compile(softmax)
    c(rand(3, 4))
    with pytest.raises(ValueError):
        mi.compile(lambda x: x.reshape(5)).compiled_for((2, 3))
    with pytest.raises(ValueError):
        mi.compile(lambda a, b: a @ b).compiled_for((2, 3), (4, 5))


# ---------------------------------------------------------------- random graphs


UN = ["exp", "tanh", "sigmoid", "relu", "abs"]


def random_graph(seed, n_ops=12):
    g = np.random.default_rng(seed)

    def f(x, row, col):
        pool = [x, x, row, col]
        for _ in range(n_ops):
            k = g.integers(0, 6)
            a = pool[g.integers(0, len(pool))]
            b = pool[g.integers(0, len(pool))]
            if k == 0:
                v = getattr(ops, UN[g.integers(0, len(UN))])(a * 0.5)
            elif k == 1:
                v = a + b
            elif k == 2:
                v = a * b
            elif k == 3:
                v = ops.maximum(a, b) - 0.25
            elif k == 4 and a.shape == (12, 20):
                v = getattr(a, ["sum", "max", "mean"][g.integers(0, 3)])(-1, keepdims=True)
            elif k == 5 and a.shape == (12, 20):
                v = a.sum(0, keepdims=True) * 0.1
            else:
                v = a - b
            pool.append(v)
        return pool[-1], pool[-3] + x

    return f


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("fuse", [True, False])
def test_random_graphs(seed, fuse):
    check(random_graph(seed), rand(12, 20), rand(12, 1), rand(1, 20), fuse=fuse,
          rtol=1e-4, atol=1e-4)  # fmt: skip
