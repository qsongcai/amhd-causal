"""Nonlinear-drift robustness check (local, no tigramite).

The true local period follows an accelerating (nonlinear) drift,
  p(t) = p0 [1 + r (t/n)^q],
with q=1 the linear baseline and q>1 increasingly convex. The end-point drift is
fixed at r, so conditions share the same start/end periods and differ only in
path curvature. The adaptive method still fits a LINEAR chirp, so this measures
where the linear approximation breaks down. Residuals are compared against a
nonlinear oracle using the true phase.
"""

from __future__ import annotations

import numpy as np
from statsmodels.tsa.seasonal import STL

from stress_dgp import _innovations, BASE_PERIODS, COLS
from adaptive_chirp import adaptive_chirp_residual


def detrend(y):
    t = np.arange(len(y))
    D = np.column_stack([np.ones_like(t), t])
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ b


def harmonic_resid(series, period):
    t = np.arange(len(series))
    cols = [np.ones_like(t), t]
    if period is not None:
        cols += [np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period)]
    D = np.column_stack(cols)
    b, *_ = np.linalg.lstsq(D, series, rcond=None)
    return series - D @ b


def auto_period(series, cands=range(4, 61)):
    y = np.asarray(series, float)
    t = np.arange(len(y))
    best, best_v = None, -np.inf
    for p in cands:
        D = np.column_stack([np.sin(2 * np.pi * t / p),
                             np.cos(2 * np.pi * t / p)])
        b, *_ = np.linalg.lstsq(D, y, rcond=None)
        v = np.var(D @ b)
        if v > best_v:
            best_v, best = v, p
    return best


def nonlinear_oracle_resid(y, phase, n):
    D = np.column_stack([np.ones(n), np.arange(n),
                         np.sin(phase), np.cos(phase)])
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ b


def lag1_ac(x):
    x = x - x.mean()
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x * x))


def season_band_fraction(resid, base_period):
    r = detrend(np.asarray(resid, float))
    n = len(r)
    freqs = np.fft.rfftfreq(n)
    P = np.abs(np.fft.rfft(r)) ** 2
    m = (freqs >= 1.0 / (base_period * 1.2)) & \
        (freqs <= 1.0 / (base_period * 0.8))
    return float(P[m].sum() / P.sum())


def make_data(n, r, q, rng):
    E = _innovations(rng, n)
    data = {}
    for k, col in enumerate(COLS):
        p0 = BASE_PERIODS[col]
        e = E[k]
        if p0 is None:
            trend = {3: 0.15, 5: 0.1}.get(k, 0.0)
            data[col] = 10 + trend * np.arange(n) + e
        else:
            t = np.arange(n)
            inst = p0 * (1 + r * (t / n) ** q)
            phase = 2 * np.pi * np.cumsum(1.0 / inst)
            data[col] = 10 + np.sin(phase) + e
    return data


def main():
    n, r, seed = 1000, 0.5, 45
    rng = np.random.RandomState(seed)
    seasonal = [c for c in COLS if BASE_PERIODS[c] is not None]

    print("q        method        sd     lag1ac  season-band")
    for q in (1.0, 1.5, 2.0, 3.0):
        data = make_data(n, r, q, rng)
        agg = {k: np.zeros(3) for k in
               ["harmonic", "stl", "adaptive", "nl_oracle"]}
        for col in seasonal:
            y = np.asarray(data[col], float)
            p0 = BASE_PERIODS[col]
            t = np.arange(n)
            inst = p0 * (1 + r * (t / n) ** q)
            true_phase = 2 * np.pi * np.cumsum(1.0 / inst)

            r_h = harmonic_resid(y, auto_period(y))
            r_s = np.asarray(STL(y, period=auto_period(y),
                                 robust=True).fit().resid)
            r_a = adaptive_chirp_residual(y, seed=seed, K=100)
            r_o = nonlinear_oracle_resid(y, true_phase, n)

            for name, r_ in [("harmonic", r_h), ("stl", r_s),
                             ("adaptive", r_a), ("nl_oracle", r_o)]:
                agg[name] += np.array(
                    [r_.std(), lag1_ac(r_), season_band_fraction(r_, p0)])

        m = len(seasonal)
        for name in agg:
            sd, ac, band = agg[name] / m
            print(f"q={q:<4} {name:>10}  {sd:6.3f}  {ac:6.3f}  {band:7.4f}")
        print()


if __name__ == "__main__":
    main()
