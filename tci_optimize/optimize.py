"""
tci_optimize.optimize
======================

Global optimization via Tensor Cross Interpolation (TCI) + local refinement.

The single public entry point is :func:`tci_minimize`.

Method
------
1. TCI learns a low-rank *quantics tensor-train* surrogate of the objective ``f``,
   sampling only a small fraction of the ``2**(R*dim)`` grid. Every sampled point
   is cached.
2. The best ``top_k`` *distinct* sampled points (candidate basins) are each
   polished with a local optimizer on the TRUE ``f``; the best result wins.

The approach works well when ``f`` is smooth / low-rank (compressible). Empirically
it tolerates strong multimodality and variable coupling: what governs success is the
*rank* of the function as a tensor train, not the number of local minima. Genuinely
high-rank (noise-like) functions are NOT compressible and the method degrades --
check ``result['rank']`` and ``result['pivot_error'][-1]``.

Requires the ``xfacpy`` library (https://github.com/tensor4all/xfac).
"""

import numpy as np
from scipy.optimize import minimize

try:
    import xfacpy
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "tci_optimize requires the 'xfacpy' library. "
        "Build it from https://github.com/tensor4all/xfac and ensure its "
        "python bindings are on your PYTHONPATH."
    ) from _e


def tci_minimize(
    f,
    dim,
    bounds,
    R=16,
    bond_dim=300,
    reltol=1e-8,
    top_k=30,
    refine_method="Nelder-Mead",
    max_tci_iters=500,
    maximize=False,
    dedup_decimals=3,
    verbose=True,
):
    """Globally optimize ``f`` over a box via TCI surrogate + local refinement.

    Parameters
    ----------
    f : callable
        Objective. Called as ``f(x)`` with ``x`` a 1-D ``np.ndarray`` of length
        ``dim``, returning a scalar (single-point convention).
    dim : int
        Number of variables.
    bounds : tuple (lo, hi)
        Uniform box bounds applied to every axis.
    R : int, optional
        Quantics bits per axis. Resolution per axis = (hi-lo)/2**R. Larger
        domains need larger R.
    bond_dim : int, optional
        Maximum TT bond dimension (rank cap) allowed during learning.
    reltol : float, optional
        TCI relative tolerance.
    top_k : int, optional
        Number of best distinct sampled points to locally refine. Raise it for
        landscapes with many competing basins.
    refine_method : str, optional
        ``scipy.optimize.minimize`` method used for local polishing.
    max_tci_iters : int, optional
        Safety cap on TCI sweeps.
    maximize : bool, optional
        If True, maximize instead of minimize.
    dedup_decimals : int, optional
        Round candidate coordinates to this many decimals to skip refining
        duplicate basins (saves refinement evaluations).
    verbose : bool, optional
        Print a short convergence/summary report.

    Returns
    -------
    dict
        Keys: ``fmin``, ``xmin``, ``qtci``, ``tt``, ``grid``, ``param``,
        ``cache``, ``topk``, ``surrogate`` (callable), ``integrate`` (callable),
        ``delta_volume``, ``n_legs``, ``rank``, ``pivot_error``, ``tci_iters``,
        ``n_tci_evals``, ``n_refine_evals``, ``n_total_evals``.

    Notes
    -----
    The optimum (``fmin``/``xmin``) is refined on the *true* ``f`` and is
    accurate. The ``surrogate`` reads the tensor train pointwise: it is reliable
    for global structure and integration but can be inaccurate near sharp
    features. Validate ``integrate()`` against a Monte Carlo reference on first
    use.
    """
    lo, hi = bounds
    sign = -1.0 if maximize else 1.0  # internal logic always minimizes

    # --- TCI learning with caching -----------------------------------
    cache = {}

    def g(coords):
        key = tuple(coords)
        if key in cache:
            return cache[key]
        v = sign * float(f(np.array(list(coords))))
        cache[key] = v
        return v

    grid = xfacpy.QuanticsGrid(a=lo, b=hi, nBit=R, dim=dim)
    param = xfacpy.TensorCI2Param()
    param.reltol = reltol
    param.bondDim = bond_dim

    qtci = xfacpy.QTensorCI(g, grid, param)
    it = 0
    while not qtci.isDone():
        qtci.iterate(nIter=1, dmrg_type=2)  # two-site: rank can grow
        it += 1
        if it >= max_tci_iters:
            if verbose:
                print(f"[tci_minimize] hit max_tci_iters={max_tci_iters} "
                      f"(may not be fully converged)")
            break
    qtci.makeCanonical()
    tt_obj = qtci.tt
    n_tci_evals = len(cache)

    # --- Stage 1: top-k distinct candidate basins --------------------
    items = sorted(cache.items(), key=lambda kv: kv[1])  # ascending (internal min)
    seen, topk = set(), []
    for coords, val in items:
        tag = tuple(round(c, dedup_decimals) for c in coords)
        if tag in seen:
            continue
        seen.add(tag)
        topk.append((coords, val))
        if len(topk) >= top_k:
            break

    # --- Stage 2: local refinement on the continuous TRUE objective --
    refine_count = [0]

    def f_internal(x):
        refine_count[0] += 1
        return sign * float(f(np.array(x)))

    best = None
    for coords, _ in topk:
        r = minimize(f_internal, x0=np.array(coords), method=refine_method,
                     options={"maxiter": 5000})
        if best is None or r.fun < best.fun:
            best = r

    xmin = best.x
    fmin = sign * best.fun  # convert back to original sign

    # --- surrogate + integration products ----------------------------
    # tensorLen, deltaVolume are ATTRIBUTES (not methods) on QuanticsGrid.
    n_legs = grid.tensorLen
    delta_volume = grid.deltaVolume

    def surrogate(x):
        """Evaluate the learned TT at continuous point ``x``.

        Reliable for global structure / integration; NOT reliable pointwise
        near sharp features. Falls back to true ``f`` for the optimum.
        """
        bits = grid.coord_to_id(list(np.atleast_1d(x)))
        return sign * float(tt_obj.eval(bits))

    def integrate():
        """Integral of ``f`` over the box (uniform/Riemann weights).

        Returns ``(weighted grid sum) * cell volume``. Validate against Monte
        Carlo on first use; if off by a constant factor the deltaVolume
        convention may differ for your build.
        """
        weights = [[1.0, 1.0]] * n_legs  # weight 1 per binary value, each leg
        grid_sum = float(tt_obj.sum(weights))
        return sign * grid_sum * delta_volume

    pivot_error = list(qtci.pivotError)
    result = {
        "fmin": fmin,
        "xmin": xmin,
        "qtci": qtci,
        "tt": tt_obj,
        "grid": grid,
        "param": param,
        "cache": cache,
        "topk": topk,
        "surrogate": surrogate,
        "integrate": integrate,
        "delta_volume": delta_volume,
        "n_legs": n_legs,
        "rank": len(pivot_error),
        "pivot_error": pivot_error,
        "tci_iters": it,
        "n_tci_evals": n_tci_evals,
        "n_refine_evals": refine_count[0],
        "n_total_evals": n_tci_evals + refine_count[0],
    }

    if verbose:
        kind = "max" if maximize else "min"
        print(f"[tci_minimize] {kind} f = {fmin:.6g} at "
              f"{np.round(xmin, 5).tolist()}")
        print(f"  TT rank = {result['rank']}, "
              f"pivotError tail = {pivot_error[-1]:.2e}, TCI iters = {it}")
        print(f"  evals: TCI={n_tci_evals}, refine={refine_count[0]}, "
              f"total={result['n_total_evals']}")
        conv = "converged" if pivot_error[-1] < 10 * reltol else "NOT fully converged"
        print(f"  surrogate {conv}")

    return result
