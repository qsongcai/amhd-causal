"""Stress-factor DGPs for the DCD decomposition test.

Every generator shares the same 6-variable mechanistic core (the innovation
causal chain) and the same ground-truth edge set, so results are comparable
across factors. A stress ``strength`` in [0, 1] controls how far the setting
is pushed from the baseline additive, stationary, single-period DCD DGP.

S1 multiplicative   : seasonal/trend act multiplicatively on the mechanism.
S2 drifting season   : period drifts over time (nonstationary seasonality).
S3 multi-period      : two overlapping seasonal cycles per variable.
S4 cross-frequency   : a slow seasonal driver directly causes a fast variable.
S5 small sample      : identical DGP, short n (handled by the runner).
S6 shared latent     : variables share a latent common seasonal driver.
S7 missing/irregular : observations are randomly dropped (irregular grid).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GT6 = [
    ("x1_lag1", "x2_lag0"),
    ("x2_lag2", "x3_lag0"),
    ("x3_lag1", "x4_lag0"),
    ("x4_lag1", "x4_lag0"),
    ("x4_lag0", "x5_lag0"),
    ("x5_lag1", "x6_lag0"),
]
BASE_PERIODS = {"x1": 30, "x2": 45, "x3": 15, "x4": None, "x5": None, "x6": 12}
COLS = ["x1", "x2", "x3", "x4", "x5", "x6"]


def _innovations(rng, n, innov_sd=0.1, ar4=0.8):
    e1 = rng.normal(0, 1, n)
    e2 = np.zeros(n)
    e3 = np.zeros(n)
    e4 = np.zeros(n)
    e5 = np.zeros(n)
    e6 = np.zeros(n)
    for t in range(1, n):
        e2[t] = 0.7 * e1[t - 1] + rng.normal(0, innov_sd)
    for t in range(2, n):
        e3[t] = 0.6 * e2[t - 2] + rng.normal(0, innov_sd)
    for t in range(1, n):
        e4[t] = 0.5 * e3[t - 1] + ar4 * e4[t - 1] + rng.normal(0, innov_sd)
    for t in range(1, n):
        e5[t] = 0.65 * e4[t] + rng.normal(0, innov_sd)
    for t in range(2, n):
        e6[t] = 0.75 * e5[t - 1] + rng.normal(0, innov_sd)
    return [e1, e2, e3, e4, e5, e6]


def _wrap(df, periods, keep_mask=None):
    out = df.copy()
    if keep_mask is not None:
        out = out.loc[keep_mask].reset_index(drop=True)
    return out, list(GT6), periods


def s1_multiplicative(n, seed=45, strength=0.5, **_):
    """Seasonal amplitude scales the mechanistic signal instead of adding."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    E = _innovations(rng, n)
    x = []
    for k, col in enumerate(COLS):
        p = BASE_PERIODS[col]
        e = E[k]
        if p is None:
            # trend still additive when no seasonal component
            trend = {3: 0.15, 4: 0.0, 1: 0.05, 5: 0.1}.get(k, 0.0)
            x.append(10 + trend * t + e)
        else:
            # blend additive baseline toward multiplicative modulation
            additive_season = np.sin(2 * np.pi * t / p)
            modulator = 1 + strength * additive_season
            additive = 10 + additive_season + e
            multiplicative = 10 * modulator + e * modulator
            x.append((1 - strength) * additive + strength * multiplicative)
    df = pd.DataFrame({"time": t, **{c: x[k] for k, c in enumerate(COLS)}})
    return _wrap(df, BASE_PERIODS)


def s2_drifting(n, seed=45, strength=0.5, **_):
    """Local period drifts linearly from the base period."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    E = _innovations(rng, n)

    def phase(p):
        inst = p * (1 + strength * t / n)
        return 2 * np.pi * np.cumsum(1.0 / inst)

    x = []
    for k, col in enumerate(COLS):
        p = BASE_PERIODS[col]
        e = E[k]
        if p is None:
            trend = {3: 0.15, 5: 0.1}.get(k, 0.0)
            x.append(10 + trend * t + e)
        else:
            x.append(10 + np.sin(phase(p)) + e)
    df = pd.DataFrame({"time": t, **{c: x[k] for k, c in enumerate(COLS)}})
    return _wrap(df, BASE_PERIODS)


def s3_multiperiod(n, seed=45, strength=0.5, **_):
    """Each seasonal variable carries a second, shorter overlapping cycle."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    E = _innovations(rng, n)
    x = []
    for k, col in enumerate(COLS):
        p = BASE_PERIODS[col]
        e = E[k]
        if p is None:
            trend = {3: 0.15, 5: 0.1}.get(k, 0.0)
            x.append(10 + trend * t + e)
        else:
            short = max(4, p // 5)
            season = np.sin(2 * np.pi * t / p) + strength * np.sin(
                2 * np.pi * t / short
            )
            x.append(10 + season + e)
    # second cycle becomes part of the seasonal structure; base period retained
    df = pd.DataFrame({"time": t, **{c: x[k] for k, c in enumerate(COLS)}})
    return _wrap(df, BASE_PERIODS)


def s4_cross_frequency(n, seed=45, strength=0.5, **_):
    """A slow seasonal driver leaks directly into a fast residual variable."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    E = _innovations(rng, n)
    slow = np.sin(2 * np.pi * t / 45)
    x = []
    for k, col in enumerate(COLS):
        p = BASE_PERIODS[col]
        e = E[k]
        extra = strength * slow if col == "x5" else 0.0
        if p is None:
            trend = 0.15 if col == "x4" else 0.0
            x.append(10 + trend * t + e + extra)
        else:
            x.append(10 + np.sin(2 * np.pi * t / p) + e)
    df = pd.DataFrame({"time": t, **{c: x[k] for k, c in enumerate(COLS)}})
    # x5 now carries a slow component although its base period is None
    periods = dict(BASE_PERIODS)
    periods["x5"] = 45
    return _wrap(df, periods)


def s5_baseline(n, seed=45, **_):
    """Reference additive DGP; small n is selected by the runner (S5)."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    E = _innovations(rng, n)
    x = []
    for k, col in enumerate(COLS):
        p = BASE_PERIODS[col]
        e = E[k]
        if p is None:
            trend = 0.15 if col == "x4" else 0.0
            x.append(10 + trend * t + e)
        else:
            x.append(10 + np.sin(2 * np.pi * t / p) + e)
    df = pd.DataFrame({"time": t, **{c: x[k] for k, c in enumerate(COLS)}})
    return _wrap(df, BASE_PERIODS)


def s6_shared_latent(n, seed=45, strength=0.8, **_):
    """Variables share one latent common seasonal factor with variable loads."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    E = _innovations(rng, n)
    shared = np.sin(2 * np.pi * t / 30)
    loads = rng.uniform(0.5, 1.0, size=6)
    x = []
    for k, col in enumerate(COLS):
        p = BASE_PERIODS[col]
        e = E[k]
        common = strength * loads[k] * shared
        if p is None:
            trend = 0.15 if col == "x4" else 0.0
            x.append(10 + trend * t + common + e)
        else:
            x.append(10 + np.sin(2 * np.pi * t / p) + common + e)
    df = pd.DataFrame({"time": t, **{c: x[k] for k, c in enumerate(COLS)}})
    periods = dict(BASE_PERIODS)
    for col in COLS:
        periods[col] = 30 if periods[col] is None else periods[col]
    return _wrap(df, periods)


def s7_missing(n, seed=45, strength=0.3, **_):
    """Randomly drop observations to create an irregular time grid."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    E = _innovations(rng, n)
    x = []
    for k, col in enumerate(COLS):
        p = BASE_PERIODS[col]
        e = E[k]
        if p is None:
            trend = 0.15 if col == "x4" else 0.0
            x.append(10 + trend * t + e)
        else:
            x.append(10 + np.sin(2 * np.pi * t / p) + e)
    df = pd.DataFrame({"time": t, **{c: x[k] for k, c in enumerate(COLS)}})
    keep = rng.uniform(size=n) > strength
    keep[0] = True
    return _wrap(df, BASE_PERIODS, keep_mask=keep)


STRESS_FUNCS = {
    "S1_multiplicative": s1_multiplicative,
    "S2_drifting": s2_drifting,
    "S3_multiperiod": s3_multiperiod,
    "S4_cross_frequency": s4_cross_frequency,
    "S5_baseline": s5_baseline,
    "S6_shared_latent": s6_shared_latent,
    "S7_missing": s7_missing,
}
