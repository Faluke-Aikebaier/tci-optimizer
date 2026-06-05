# tci-optimize

Global optimization via **Tensor Cross Interpolation (TCI)** plus local refinement.

`tci_minimize` learns a low-rank *quantics tensor-train* surrogate of an objective
function, uses the points TCI sampled as candidate basins, and polishes the best of
them with a local optimizer on the true function. It returns not only the optimum but
the **learned tensor train itself** — which can be integrated, re-evaluated, or reused.

> **Status:** research code. The benchmark numbers below are *preliminary*
> (see [Caveats](#caveats)). Contributions and independent benchmarking welcome.

---

## Requirements

This package depends on **[`xfacpy`](https://github.com/tensor4all/xfac)**, the Python
binding of the `xfac` C++ tensor-cross-interpolation library. `xfacpy` is **not on PyPI**;
you must build it yourself:

```bash
git clone https://github.com/tensor4all/xfac.git
cd xfac
cmake -S . -B build -D CMAKE_BUILD_TYPE=Release -D XFAC_BUILD_PYTHON=ON
cmake --build build -j 4
# then put build/python on your PYTHONPATH, e.g.:
export PYTHONPATH="$PWD/build/python:$PYTHONPATH"
```

Other dependencies: `numpy`, `scipy` (and optionally `cma` for the CMA-ES comparison).

```bash
pip install numpy scipy cma
```

---

## Quickstart

```python
import numpy as np
from tci_optimize import tci_minimize

def rastrigin(p):
    p = np.asarray(p)
    return 10.0 * p.size + np.sum(p**2 - 10.0 * np.cos(2 * np.pi * p))

res = tci_minimize(rastrigin, dim=5, bounds=(-5.12, 5.12))

print(res["fmin"], res["xmin"])      # the optimum (refined on the true f)
print(res["rank"])                   # tensor-train rank (compressibility)
print(res["integrate"]())            # integral of f over the box (near-free)
print(res["surrogate"]([0.1]*5))     # cheap surrogate evaluation
```

The returned dict also contains `qtci`, `tt`, `grid`, the full sample `cache`,
the candidate `topk` basins, and convergence diagnostics (`pivot_error`,
`n_tci_evals`, `n_refine_evals`, `n_total_evals`).

---

## How it works

1. **Learn.** TCI builds a quantics tensor-train approximation of `f` on a
   `2**R`-point-per-axis grid, sampling only a tiny fraction of the grid and
   caching every evaluation. Two-site TCI lets the bond dimension (rank) adapt to
   the function.
2. **Locate basins.** The best `top_k` *distinct* sampled points are taken as
   candidate basins (deduplicated by rounding).
3. **Refine.** Each candidate is polished with `scipy.optimize.minimize` on the
   **true** `f`; the best result is returned. Refining on the true function (not the
   surrogate) keeps the reported optimum accurate even where the surrogate is locally
   imperfect.

**What governs success is the tensor-train rank, not the number of local minima.**
A function can have astronomically many minima yet be low-rank (hence easy for TCI)
if it is smooth / separable / built from a small set of primitives. Conversely, a
genuinely high-rank (noise-like) function will not compress and the method degrades.
The `pivot_error` tail is the built-in diagnostic: if it does not fall near machine
precision, the surrogate did not compress well and results are less trustworthy.

---

## Comparison with classical optimizers

We compared `tci_minimize` against **Dual Annealing**, **Differential Evolution**
(SciPy), and **CMA-ES** on standard 5-D benchmarks. The fair common currency is the
**number of function evaluations** to reach the global minimum.

### Preliminary single-seed results (5-D)

| Problem            | Method          | Found global min? | Total evals |
|--------------------|-----------------|-------------------|-------------|
| Rastrigin          | TCI             | ✅                | ~38,000     |
|                    | Dual Annealing  | ✅                | ~4,400      |
|                    | Diff. Evolution | ✅                | ~9,700      |
|                    | CMA-ES (×5)     | ✅                | ~6,200      |
| Rotated Rastrigin  | TCI             | ✅                | ~128,000    |
|                    | Dual Annealing  | ✅                | ~4,600      |
|                    | Diff. Evolution | ❌ (trapped)      | ~11,400     |
|                    | CMA-ES (×5)     | ✅                | ~8,900      |
| Schwefel           | TCI             | ✅                | ~58,000     |
|                    | Dual Annealing  | ✅                | ~5,000      |
|                    | Diff. Evolution | ❌ (wrong basin)  | ~10,600     |
|                    | CMA-ES (×5)     | ❌ (deceptive)    | ~12,300     |
| Styblinski–Tang    | TCI             | ✅                | ~36,000     |
|                    | Dual Annealing  | ✅                | ~4,900      |
|                    | Diff. Evolution | ✅                | ~8,200      |
|                    | CMA-ES (×5)     | ✅                | ~7,200      |

### What this does and does not show

- **As a pure optimizer, TCI is not the cheapest.** Dual Annealing reached every
  minimum in roughly 5–25× fewer evaluations. If you only need the location of the
  optimum of a cheap-to-evaluate function, a mature global optimizer is the better
  default.
- **TCI was the most robust here, tied with Dual Annealing** (no misses across the
  four problems), whereas single-seed Differential Evolution and CMA-ES missed on the
  deceptive / coupled cases. TCI explores globally *by construction* (it learns the
  whole function), so deceptiveness and multimodality do not trap it the way a
  trajectory-following sampler can be trapped.
- **TCI's evaluations buy more than the optimum.** They build a reusable
  tensor-train surrogate that can be integrated, resampled, differentiated, or
  re-optimized under perturbation. The honest accounting is to amortize TCI's cost
  over those downstream uses. Classical optimizers return only a single point.

### When to use which

| Situation | Recommended |
|-----------|-------------|
| Just need the global min of a cheap function | Dual Annealing (faster, reliable) |
| Evaluations are expensive **and** you will reuse the function (integrate / re-optimize / sweep parameters) | TCI — the surrogate amortizes |
| Deceptive / coupled landscape, need a high hit rate | TCI or Dual Annealing |

---

## Reproducing the comparison

The numbers above are **single-seed**. Differential Evolution and CMA-ES are
stochastic, so a rigorous comparison requires multiple seeds reporting *success rate*
and *median* evaluations. The benchmark script does exactly that:

```bash
python examples/benchmark_compare.py --dim 5 --seeds 10
```

Please run it yourself and open an issue/PR with results — multi-seed statistics will
replace the preliminary table above.

---

## Caveats

- **Benchmark numbers are preliminary** (single-seed). Treat the table as indicative,
  not definitive.
- **The surrogate is reliable for global structure and integration, not for pointwise
  values near sharp features.** The optimizer refines on the true `f`, so the reported
  optimum is unaffected.
- **Validate `integrate()`** against a Monte Carlo reference on first use for your
  function; the `deltaVolume`/weight convention has been checked on the bundled
  benchmarks but may warrant a sanity check elsewhere.
- **Method novelty:** tensor-train / maxvol-based optimization has prior art in the
  literature (and `xfac` lists "function optimization" among its applications). This
  repository packages and characterizes a specific TCI + local-refinement pipeline;
  it does not claim to introduce TT-based optimization. If citing, please also cite
  the underlying TCI work (below).

---

## Acknowledgements & references

This work builds entirely on the `xfac` / TCI ecosystem:

- Y. Núñez Fernández, M. K. Ritter, M. Jeannin, J.-W. Li, T. Kloss, O. Parcollet,
  J. von Delft, H. Shinaoka, X. Waintal, *Learning low-rank tensor train
  representations: new algorithms and libraries* (2024).
- `xfac` library: https://github.com/tensor4all/xfac
- Background lecture notes: X. Waintal, C.-H. Huang, C. W. Groth,
  *Who can compete with quantum computers? Lecture notes on quantum-inspired tensor
  networks* (arXiv:2601.03035).

## License

MIT — see [LICENSE](LICENSE).
