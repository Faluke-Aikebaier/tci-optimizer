"""Compare tci_minimize against classical global optimizers.

Runs each method on the benchmark suite over multiple seeds and reports
success rate (reached the true global minimum within a tolerance) and the
median number of function evaluations.

Classical methods: Dual Annealing, Differential Evolution (scipy), and CMA-ES
(optional; `pip install cma`).

Usage:
    python examples/benchmark_compare.py --dim 5 --seeds 10
"""

import argparse
import numpy as np
from scipy.optimize import dual_annealing, differential_evolution

from tci_optimize import tci_minimize
from tci_optimize.benchmarks import benchmarks

try:
    import cma
    HAVE_CMA = True
except ImportError:
    HAVE_CMA = False


class Counter:
    """Wrap an objective to count evaluations."""
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x):
        self.n += 1
        return float(self.f(np.asarray(x)))


def run_dual_annealing(f, dim, bounds, seed):
    c = Counter(f)
    r = dual_annealing(c, [bounds] * dim, seed=seed, maxiter=1000)
    return r.fun, c.n


def run_diff_evolution(f, dim, bounds, seed):
    c = Counter(f)
    r = differential_evolution(c, [bounds] * dim, seed=seed, tol=1e-8, polish=True)
    return r.fun, c.n


def run_cma(f, dim, bounds, seed, restarts=3):
    lo, hi = bounds
    c = Counter(f)
    best = np.inf
    for s in range(restarts):
        x0 = np.random.default_rng(seed * 100 + s).uniform(lo, hi, dim)
        es = cma.CMAEvolutionStrategy(
            x0, 0.3 * (hi - lo),
            {"bounds": [lo, hi], "seed": seed * 100 + s,
             "verbose": -9, "maxfevals": 20000},
        )
        es.optimize(c)
        best = min(best, es.result.fbest)
    return best, c.n


def run_tci(f, dim, bounds, seed):
    # TCI is deterministic given params; seed unused but kept for a uniform API.
    res = tci_minimize(f, dim, bounds, verbose=False)
    return res["fmin"], res["n_total_evals"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tol", type=float, default=1e-2,
                    help="how close to true fmin counts as success")
    args = ap.parse_args()

    methods = {
        "TCI": run_tci,
        "DualAnnealing": run_dual_annealing,
        "DiffEvolution": run_diff_evolution,
    }
    if HAVE_CMA:
        methods["CMA-ES"] = run_cma
    else:
        print("(install `cma` to include CMA-ES)\n")

    suite = benchmarks(args.dim)

    for name, P in suite.items():
        print(f"\n===== {name}  (dim={args.dim}, true fmin={P['fmin']:.4f}) =====")
        print(f"{'method':<16}{'success':>10}{'median_evals':>16}{'median_err':>14}")
        for mname, runner in methods.items():
            errs, evals = [], []
            n_seeds = 1 if mname == "TCI" else args.seeds  # TCI deterministic
            for s in range(n_seeds):
                fbest, n = runner(P["f"], P["dim"], P["bounds"], s)
                errs.append(abs(fbest - P["fmin"]))
                evals.append(n)
            succ = np.mean([e < args.tol for e in errs])
            print(f"{mname:<16}{succ:>9.0%}{int(np.median(evals)):>16}"
                  f"{np.median(errs):>14.2e}")

    print("\nNotes:")
    print(" - TCI is deterministic for fixed params, so it is run once per problem.")
    print(" - DE / CMA-ES are stochastic; success rate is over the seeds.")
    print(" - 'evals' includes refinement calls for TCI and all calls for others.")
    print(" - TCI's evaluations also build a full surrogate (integrable, reusable);")
    print("   classical methods return only the optimum.")


if __name__ == "__main__":
    main()
