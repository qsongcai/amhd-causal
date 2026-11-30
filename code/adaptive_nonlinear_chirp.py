"""Gated nonlinear adaptive chirp decomposition.

The gate and the nonlinear fit are separated to control cost:
  1. A coarse nonlinear (p0,r,q) explained ratio is tested against phase
     surrogates. The coarse curvature grid makes the gate sensitive to
     nonlinear drift, including short-period variables.
  2. If the gate passes, one fine nonlinear grid search refines the fit.
     It runs only once on the observed series, not on every surrogate.
  3. If the gate fails, the series is only linearly detrended.
"""

from __future__ import annotations

import numpy as np

from adaptive_chirp import _detrend, _phase_surrogates
from nonlinear_chirp_fit import (
    nonlinear_grid_fit,
    nonlinear_explained,
)


# Fine curvature grid: step 0.1 keeps short-period off-grid bias at the
# oracle level in validation.
FINE_Q = tuple(np.round(np.arange(0.5, 3.01, 0.1), 2))


def nonlinear_adaptive_residual(series, alpha=0.01, K=100, seed=0,
                                q_grid=FINE_Q, return_params=False):
    y = np.asarray(series, dtype=float)
    _, z = _detrend(y)
    rng = np.random.RandomState(seed)

    real_expl = nonlinear_explained(y)
    null = np.array([nonlinear_explained(s)
                     for s in _phase_surrogates(z, K, rng)])
    pval = (1 + np.sum(null >= real_expl)) / (K + 1)

    if pval >= alpha:
        if return_params:
            return _detrend(y)[1], None
        return _detrend(y)[1]

    _, params, resid = nonlinear_grid_fit(y, q_grid)
    if return_params:
        return resid, params
    return resid


def nonlinear_adaptive_matrix(df, cols, seed=0, K=100,
                              q_grid=FINE_Q, return_params=False):
    out, params = [], {}
    for j, col in enumerate(cols):
        if return_params:
            resid, par = nonlinear_adaptive_residual(
                df[col], seed=seed + j, K=K, q_grid=q_grid,
                return_params=True)
            params[col] = par
        else:
            resid = nonlinear_adaptive_residual(
                df[col], seed=seed + j, K=K, q_grid=q_grid)
        out.append(resid)
    if return_params:
        return np.column_stack(out), params
    return np.column_stack(out)
