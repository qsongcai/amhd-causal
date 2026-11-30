"""Mechanism-preserving adaptive chirp decomposition with a red-noise gate.

The nonlinear parameters (p0, rate) are found by global grid search, so the fit
does not depend on an initial guess. A phase-randomized surrogate gate preserves
the autocorrelation structure and decides whether a coherent chirp is present.
Variables that fail the gate are only linearly detrended. Every accepted fit is
a global linear projection, avoiding the local LOESS artifacts seen with STL.
"""

from __future__ import annotations

import numpy as np


def _detrend(y):
    n = len(y)
    t = np.arange(n)
    D = np.column_stack([np.ones(n), t])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ beta
    return np.sum(resid ** 2), resid


def _grid_fit(y):
    """Global grid search; return explained ratio, parameters, and residual."""
    n = len(y)
    t = np.arange(n)
    base_rss, _ = _detrend(y)
    best_rss, best_p0, best_rate = np.inf, None, None
    for p0 in np.arange(4.0, 61.0, 1.0):
        inst = p0 * (1.0 + 0.0 * t / n)
        for rate in np.arange(0.0, 1.51, 0.05):
            inst = p0 * (1.0 + rate * t / n)
            phase = 2.0 * np.pi * np.cumsum(1.0 / inst)
            D = np.column_stack([np.ones(n), t,
                                 np.sin(phase), np.cos(phase)])
            beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
            rss = np.sum((y - D @ beta) ** 2)
            if rss < best_rss:
                best_rss, best_p0, best_rate = rss, p0, rate
    inst = best_p0 * (1.0 + best_rate * t / n)
    phase = 2.0 * np.pi * np.cumsum(1.0 / inst)
    D = np.column_stack([np.ones(n), t, np.sin(phase), np.cos(phase)])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ beta
    explained = (base_rss - best_rss) / base_rss
    return explained, best_p0, best_rate, resid


def _phase_surrogates(z, K, rng):
    F = np.fft.rfft(z)
    mag = np.abs(F)
    out = []
    for _ in range(K):
        ph = rng.uniform(0, 2 * np.pi, len(F))
        S = mag * np.exp(1j * ph)
        S[0] = F[0]
        if len(z) % 2 == 0:
            S[-1] = F[-1]
        out.append(np.fft.irfft(S, len(z)))
    return out


def adaptive_chirp_residual(series, alpha=0.01, K=200, seed=0,
                            return_params=False):
    """Residual after the gated, globally searched chirp decomposition."""
    y = np.asarray(series, dtype=float)
    _, z = _detrend(y)
    rng = np.random.RandomState(seed)
    real_expl, p0, rate, resid = _grid_fit(y)
    null = np.array([_grid_fit(s)[0]
                     for s in _phase_surrogates(z, K, rng)])
    pval = (1 + np.sum(null >= real_expl)) / (K + 1)
    if pval >= alpha:
        if return_params:
            return _detrend(y)[1], None
        return _detrend(y)[1]
    if return_params:
        return resid, (p0, rate)
    return resid


def adaptive_chirp_matrix(df, cols, seed=0, K=100, return_params=False):
    out, params = [], {}
    for j, col in enumerate(cols):
        if return_params:
            resid, par = adaptive_chirp_residual(
                df[col], seed=seed + j, K=K, return_params=True)
            params[col] = par
        else:
            resid = adaptive_chirp_residual(df[col], seed=seed + j, K=K)
        out.append(resid)
    if return_params:
        return np.column_stack(out), params
    return np.column_stack(out)
