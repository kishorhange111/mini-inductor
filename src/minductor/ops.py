"""Elementwise functions for traced tensors (numpy-style names)."""

from __future__ import annotations

from .trace import Tensor


def _unary(fn):
    def f(x: Tensor) -> Tensor:
        return x._pointwise(fn)

    f.__name__ = fn
    return f


exp = _unary("exp")
log = _unary("log")
tanh = _unary("tanh")
sqrt = _unary("sqrt")
rsqrt = _unary("rsqrt")
abs = _unary("abs")  # noqa: A001 - mirrors numpy's name
sigmoid = _unary("sigmoid")
relu = _unary("relu")


def maximum(a: Tensor, b) -> Tensor:
    return a._pointwise("maximum", b) if isinstance(a, Tensor) else b._pointwise("maximum", a)


def minimum(a: Tensor, b) -> Tensor:
    return a._pointwise("minimum", b) if isinstance(a, Tensor) else b._pointwise("minimum", a)


def where(cond: Tensor, a, b) -> Tensor:
    return cond._pointwise("where", a, b)
