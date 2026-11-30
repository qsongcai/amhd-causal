"""Instantaneous-frequency (chirp) decomposition for drifting seasonality, S2.

The fixed-period harmonic basis and fine block splitting both fail to recover
the innovations of a chirp season. This module fits a linear chirp whose
instantaneous period grows linearly, and returns the residual as a nonlinear
least-squares fit. Variables without a significant seasonal component are
detrended by ordinary linear projection.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from spectral import spectral_period


def _chirp_phase(n, p0, rate):
    t = np.arange(n)
    inst = p0 * (1.0 + rate * t / n)
    return 2.0 * np.pi * np.cumsum(1.0 / inst)


def _model(t, p0, rate, amp, phase, offset):
    n = len(t)
    return offset + amp * np.sin(_chirp_phase(n, p0, rate) + phase)


def _detrend(y):
    t = np.arange(len(y))
    D = np.column_stack([np.ones_like(t), t])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ beta


def chirp_residual(series, base_hint=None):
    """Fit a chirp season when present, otherwise remove the linear trend."""
    y = np.asarray(series, dtype=float)
    n = len(y)
    hint = base_hint if base_hint is not None else spectral_period(y)
    if hint is None:
        return _detrend(y)
    guess = [hint, 0.5, 1.0, 0.0, float(np.mean(y))]
    try:
        popt, _ = curve_fit(_model, np.arange(n), y, p0=guess, maxfev=20000)
        resid = y - _model(np.arange(n), *popt)
        # Reject a degenerate fit by falling back to detrending.
        if not np.isfinite(resid).all():
            return _detrend(y)
        return resid
    except Exception:
        return _detrend(y)


def chirp_matrix(df, cols, true_periods):
    out = []
    for col in cols:
        out.append(chirp_residual(df[col], true_periods.get(col)))
    return np.column_stack(out)
