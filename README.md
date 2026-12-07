# mini-inductor

A small tensor compiler built the way TorchInductor is: it **captures a graph** from
numpy-style Python, **lowers** every op to a function of an index (a define-by-run loop
IR), **fuses** pointwise and reduction ops into row-parallel kernels, and **generates C
with OpenMP and SIMD**, compiled by gcc and run through `ctypes`. Matmuls are "extern"
library calls (numpy / BLAS), with their epilogues fused into generated code.

```python
import numpy as np
import minductor as mi
from minductor import ops


@mi.compile
def softmax(x):
    m = x.max(-1, keepdims=True)
    e = ops.exp(x - m)
    return e / e.sum(-1, keepdims=True)


y = softmax(np.random.randn(4096, 2048).astype(np.float32))  # traced, compiled, cached
```

That softmax becomes **one kernel**. Each row makes three cache-hot passes (max, sum of
exp, write). The row max and row sum never leave registers, and only the output tensor
is allocated. The generated code, simplified (the real output names every temporary):

```c
/* fused: %1:reduce, %4:reduce, %5:full | rows [4096] x C 2048 */
#pragma omp parallel for schedule(static)
for (long r = 0; r < 4096; r++) {
  float acc0 = -INFINITY;
  #pragma omp simd reduction(max:acc0)
  for (long c = 0; c < 2048; c++) { acc0 = mi_max(acc0, B0[r0*2048 + c]); }
  float acc2 = 0.0f;
  #pragma omp simd reduction(+:acc2)
  for (long c = 0; c < 2048; c++) { acc2 = acc2 + mi_exp(B0[r0*2048 + c] - acc0); }
  #pragma omp simd
  for (long c = 0; c < 2048; c++) { B1[r0*2048 + c] = mi_exp(B0[r0*2048 + c] - acc0) / acc2; }
}
```

## How it works

| stage | file | what it does |
|---|---|---|
| graph capture | [`trace.py`](src/minductor/trace.py) | Runs the function on proxy `Tensor`s with static shapes. Records `input`, `pointwise` (numpy broadcasting), `reduce`, `view` (reshape / permute) and `matmul` nodes. `interpret` is the op-by-op numpy reference. |
| lowering | [`codegen.py`](src/minductor/codegen.py) `value()` | Each node is a function of an index that returns a C expression. Pointwise ops compose their arguments' expressions at the broadcast index. **Views are index rewrites**, so a permute reorders indices and a reshape goes through the flat offset with `/` and `%`; they never copy. A node that is not realized is inlined into every reader, which is vertical fusion. |
| realization | `realized_set` | Only inputs, outputs, reductions, matmuls and matmul operands get a value of their own. In `fuse=False` mode, every op does, which gives the one-kernel-per-op baseline. |
| scheduling | `schedule` | Realized nodes in topological order are grouped into kernels by **row domain** `(rows, C)`: row reductions over the last axis, full outputs `rows + (C,)` and per-row values join the same kernel. A node that reads another row of a value produced in the same kernel would race under row parallelism, so it starts a new kernel. A dry run of the lowering records every read to check this. |
| per-row codegen | `emit_row_kernel` | Each row runs a sequence of `c` loops. Independent work shares a loop (two reductions, several outputs). A loop closes only when something needs a reduction it is still computing. Per-row results stay in **registers** and are stored only if another kernel or the caller reads them. |
| optimizations | `Body` | **CSE** inside a scope. **Loop-invariant code motion**: an expression that reads neither `c` nor a loop-local value is emitted once per row (e.g. `log(sum) + max` in cross-entropy). |
| vector math | `HEADER` | gcc will not vectorize a loop that calls libm's `expf`, `floorf` or `fmaxf`. These are scalar calls or keep strict NaN rules, so `exp` alone ran at 131 ms on 8M floats. A Cephes-style `mi_exp` fixes this: exact range reduction, degree-6 polynomial, rounding with the 1.5·2²³ trick, and 2ⁿ built from exponent bits. Branch-free `mi_max`/`mi_min` complete it, and the loop then runs in **24 ms**, against 43 ms for numpy. `mi_exp` has a maximum relative error of **8.3e-8** over [−87, 88], against 1.9e-7 for `np.exp` in float32. |
| runtime | [`runtime.py`](src/minductor/runtime.py) | One C file per graph. `gcc -O3 -march=native -fopenmp`, cached by source hash. Buffers are passed as a pointer table. Externs run between kernels. Intermediates are allocated once; outputs are allocated per call. |

## Results

Single-precision workloads on an Intel Core i5-1135G7 (4 cores / 8 threads, Windows 11,
MinGW gcc 16, numpy 2.4). The median of 15 runs is reported, from
[`results/bench.json`](results/bench.json), produced by
`python -m minductor.bench`. *numpy* is op-by-op eager execution (numpy is
single-threaded for elementwise ops and reductions; its matmuls use multi-threaded
BLAS). *Unfused* is the same generated C with one kernel per op, which isolates the gain
from fusion from the gain from compiling. *Traffic* is the model of bytes read and
written by all kernels.

| workload | shape | eager ops → fused kernels | traffic eager → fused | numpy | unfused 1T | **fused 1T** | unfused 8T | **fused 8T** |
|---|---|---|---|---|---|---|---|---|
| softmax | 4096×2048 | 5 → 1 | 269 → 67 MB | 96.5 ms | 44.7 | **33.3** | 19.1 | **13.7** |
| layernorm (+ affine) | 4096×2048 | 11 → 1 | 403 → 67 MB | 120.9 ms | 51.2 | **23.2** | 28.2 | **10.7** |
| RMSNorm | 4096×2048 | 7 → 1 | 235 → 67 MB | 74.1 ms | 33.9 | **20.5** | 18.6 | **9.5** |
| GELU (tanh) | 4096×2048 | 9 → 1 | 738 → 67 MB | 227.4 ms | 87.2 | **29.6** | 44.5 | **11.9** |
| cross-entropy (mean) | 1024×32000 | 11 → 2 | 1573 → 262 MB | 469.9 ms | 161.9 | **61.1** | 77.5 | **16.0** |
| MLP `gelu(xW₁+b)W₂` | 512×1024→4096 | 12 → 1 + 2 extern | 256 → 71 MB | 175.4 ms | 105.7 | **96.3** | 104.3 | **83.5** |
| attention `softmax(QKᵀ/8)V` | 16×512×64 | 8 → 2 + 2 extern | 210 → 80 MB | 95.2 ms | 46.1 | **42.6** | 28.2 | **21.9** |

**What this shows**

- **Fusion is mostly a memory-traffic win.** For memory-bound ops, fused time tracks the
  traffic model. GELU's nine ops move 738 MB eagerly but 67 MB fused (one read, one
  write), and fusion alone takes the same generated C from 87 to 30 ms on one thread.
  Cross-entropy goes from 1.57 GB to 262 MB, and from 470 ms (numpy) to 61 ms on one
  thread and 16 ms on eight. That is **29×**.
- **Compiling without fusing already helps** (numpy → unfused 1T: 1.7–2.9×). Most of it
  is vectorized transcendental math and no Python dispatch between ops. Fusion then
  adds 1.1–3× on top.
- **Matmul-bound graphs gain little.** In the MLP, BLAS takes most of the time, and the
  fused bias + GELU epilogue saves only about 10–20%. Attention at this size gains about
  2× from the fused scale-softmax, plus the transposed-K copy kernel the BLAS call
  needs.
- **Softmax gains the least from fusion** (44.7 → 33.3 ms), because the fused kernel
  recomputes `exp` in its third pass instead of storing it. Inductor makes the same
  recompute-versus-store trade-off; here compute is cheap enough that it still wins.
- 8 threads give a further 2–4× on 4 physical cores, until DRAM bandwidth caps it.

## Correctness

`pytest` runs 146 checks that compare the compiled output with the numpy interpreter:

- every unary and binary op, and broadcasting with scalars;
- permute and reshape chains (including reshape → permute → reshape);
- sum/max/min/mean on every axis combination, with and without keepdims;
- batched matmul, and matmul of a transposed operand;
- multiple outputs;
- 80 randomly generated graphs, fused and unfused.

Structural tests pin the compiler's behaviour:

- softmax, layernorm and GELU each compile to one kernel;
- softmax allocates only its output;
- three independent reductions share one loop;
- a shared `exp` is computed once for two outputs;
- `y.T + x` after `y` is split into two kernels, because a fused version would read rows
  that other threads are still writing.

## Limits

- float32 only, with static shapes (as in `torch.compile(dynamic=False)`).
- No autotuning, no tiling of non-last-axis reductions, no backward pass.
- Matmul always goes through numpy.
- `mi_max`/`mi_min` do not propagate NaN, and `mi_exp` clamps its input to [−87.33, 88.37].

```
pip install -e ".[dev]"   # needs gcc on PATH (MinGW-w64 on Windows)
pytest -q
python -m minductor.bench --out results/bench.json
```
