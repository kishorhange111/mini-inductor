"""mini-inductor: a small tensor compiler. Trace, fuse, and generate OpenMP C."""

from . import ops
from .runtime import Compiled, compile, eager_stats
from .trace import Graph, Tensor, interpret, trace

__all__ = ["Compiled", "Graph", "Tensor", "compile", "eager_stats", "interpret", "ops", "trace"]
