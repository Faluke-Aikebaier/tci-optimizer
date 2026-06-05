"""Minimal quickstart for tci_minimize."""

import numpy as np
from tci_optimize import tci_minimize


def rastrigin(p):
    p = np.asarray(p)
    return 10.0 * p.size + np.sum(p ** 2 - 10.0 * np.cos(2 * np.pi * p))


if __name__ == "__main__":
    res = tci_minimize(rastrigin, dim=5, bounds=(-5.12, 5.12))

    print("\nminimum value   :", res["fmin"])
    print("minimum location:", np.round(res["xmin"], 5))
    print("TT rank         :", res["rank"])
    print("total f evals   :", res["n_total_evals"])

    # The learned tensor train is a reusable product:
    print("integral over box:", res["integrate"]())
    print("surrogate sample :", res["surrogate"]([0.1, -0.2, 0.0, 0.3, -0.1]))
