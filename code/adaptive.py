"""Adaptive decomposition for multi-period and period-drifting seasonality.

Two global-linear, mechanism-preserving variants extend the single-period
harmonic regression:

* ``multiperiod_residual`` : one OLS projection onto the union of several
  harmonic bases (handles overlapping cycles, S3).
* ``piecewise_residual``   : the series is split into blocks; each block fits
  its own trend and harmonics with a locally estimated period (handles
  period drift, S2).

Both remain linear projections, so they do not introduce the local LOESS
filtering artifacts observed with STL.
"""

from __future__ import annotations

import numpy as np

from dcd.core import find_optimal_stl_period


def _design(t, periods):
    cols = [np.ones_like(t), t]
    for p in periods:
        if p is None:
            continue
        cols += [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
    return np.column_stack(cols)


def _ols_resid(design, y):
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def multiperiod_residual(series, base_period, extra_divisors=(5, 3)):
    """Remove the base cycle together with shorter overlapping cycles."""
    y = np.asarray(series, dtype=float)
    t = np.arange(len(y))
    periods = []
    if base_period is not None:
        periods.append(base_period)
        for d in extra_divisors:
            short = max(4, int(round(base_period / d)))
            if short not in periods:
                periods.append(short)
    return _ols_resid(_design(t, periods), y)


def _local_period(block):
    # Reuse the variance-max selector on the block, guarding short blocks.
    if len(block) < 20:
        return None
    return find_optimal_stl_period(pd_series(block))


def pd_series(block):
    import pandas as pd

    return pd.Series(block)


def piecewise_residual(series, n_blocks=5):
    """Block-wise harmonic removal that tracks a drifting local period."""
    y = np.asarray(series, dtype=float)
    n = len(y)
    edges = np.linspace(0, n, n_blocks + 1, dtype=int)
    resid = np.zeros(n)
    for b in range(n_blocks):
        lo, hi = edges[b], edges[b + 1]
        block = y[lo:hi]
        t = np.arange(lo, hi)
        period = find_optimal_stl_period(_Series(y[lo:hi]))
        design = _design(t, [period] if period is not None else [])
        resid[lo:hi] = _ols_resid(design, block)
    return resid


def _Series(block):
    import pandas as pd

    return pd.Series(block)
