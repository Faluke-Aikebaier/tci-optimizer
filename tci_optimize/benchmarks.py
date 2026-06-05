"""Standard global-optimization benchmark functions (single-point convention).

Each ``f(p)`` takes a 1-D array ``p`` of length ``dim`` and returns a scalar.
``BENCHMARKS`` lists known global minima and standard domains for testing.
"""

import numpy as np


def rastrigin(p):
    p = np.asarray(p)
    return 10.0 * p.size + np.sum(p ** 2 - 10.0 * np.cos(2 * np.pi * p))


def schwefel(p):
    p = np.asarray(p)
    return 418.9829 * p.size - np.sum(p * np.sin(np.sqrt(np.abs(p))))


def styblinski_tang(p):
    p = np.asarray(p)
    return 0.5 * np.sum(p ** 4 - 16 * p ** 2 + 5 * p)


def make_rotated(base_f, dim, seed=0):
    """Return a rotated version of ``base_f`` (breaks separability, raises rank).

    The global minimum location transforms by the rotation; for functions whose
    minimum is at the origin (e.g. rastrigin) the origin is rotation-invariant.
    """
    Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((dim, dim)))[0]

    def f(p):
        return base_f(Q @ np.asarray(p))

    f.rotation = Q
    return f


# name -> dict(f, dim, bounds, fmin)  (per-dim minima scaled where separable)
def benchmarks(dim=5):
    return {
        "rastrigin": dict(f=rastrigin, dim=dim, bounds=(-5.12, 5.12), fmin=0.0),
        "rot_rastrigin": dict(f=make_rotated(rastrigin, dim, 0), dim=dim,
                              bounds=(-5.12, 5.12), fmin=0.0),
        "schwefel": dict(f=schwefel, dim=dim, bounds=(-500.0, 500.0), fmin=0.0),
        "styblinski_tang": dict(f=styblinski_tang, dim=dim, bounds=(-5.0, 5.0),
                                fmin=-39.16599 * dim),
    }
