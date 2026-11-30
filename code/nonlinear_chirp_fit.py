"""Nonlinear chirp grid fit: core concept validation (local).

Adds a curvature parameter q to the chirp design,
  p(t)=p0[1+r(t/n)^q],
and searches (p0,r,q) on a grid. Tests whether the extended estimator recovers
the nonlinear oracle on the q=1.5/2/3 DGPs, and reports the selected curvature.
Gate is intentionally bypassed here; these are strongly seasonal variables.
"""

from __future__ import annotations

import time

import numpy as np

from adaptive_chirp import _detrend
from stress_dgp import BASE_PERIODS, COLS
from nonlinear_drift_check import make_data, lag1_ac, season_band_fraction


Q_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


def chirp_phase(p0, r, q, n):
    t = np.arange(n)
    inst = p0 * (1 + r * (t / n) ** q)
    return 2 * np.pi * np.cumsum(1.0 / inst)


def nonlinear_grid_fit(y, q_grid=Q_GRID):
    n = len(y)
    t = np.arange(n)
    best = (np.inf, None, None)

    def consider(p0, r, q):
        nonlocal best
        phase = chirp_phase(p0, r, q, n)
        D = np.column_stack([np.ones(n), t, np.sin(phase), np.cos(phase)])
        b, *_ = np.linalg.lstsq(D, y, rcond=None)
        rss = np.sum((y - D @ b) ** 2)
        if rss < best[0]:
            best = (rss, (p0, round(r, 2), q), y - D @ b)

    for p0 in range(4, 61):
        consider(p0, 0.0, 1.0)
    for p0 in range(4, 61):
        for r in np.arange(0.05, 1.51, 0.05):
            for q in q_grid:
                consider(p0, float(r), q)
    return best


# Coarse grids for the lightweight gate statistic.
GATE_Q = (1.0, 2.0, 3.0)
# Upper bound aligned with the fine-fit r grid (up to 1.5) so that severe-drift
# conditions are not rejected by the gate before the fine fit can see them.
GATE_R = np.arange(0.1, 1.51, 0.1)


def nonlinear_explained(y, q_grid=GATE_Q, r_values=GATE_R):
    """Best explained ratio on a coarse grid. Lightweight gate statistic."""
    n = len(y)
    t = np.arange(n)
    _, z = _detrend(y)
    rss0 = z @ z
    best = np.inf

    def consider(p0, r, q):
        nonlocal best
        phase = chirp_phase(p0, r, q, n)
        D = np.column_stack([np.ones(n), t, np.sin(phase), np.cos(phase)])
        b, *_ = np.linalg.lstsq(D, y, rcond=None)
        rss = np.sum((y - D @ b) ** 2)
        if rss < best:
            best = rss

    for p0 in range(4, 61):
        consider(p0, 0.0, 1.0)
    for p0 in range(4, 61):
        for r in r_values:
            for q in q_grid:
                consider(p0, float(r), q)
    return 1.0 - best / rss0


def main():
    n, r, seed = 1000, 0.5, 45
    seasonal = [c for c in COLS if BASE_PERIODS[c] is not None]

    for q_true in (1.5, 2.0, 3.0):
        rng = np.random.RandomState(seed)
        data = make_data(n, r, q_true, rng)
        print(f"=== true q={q_true} ===")
        for col in seasonal:
            y = np.asarray(data[col], float)
            p0 = BASE_PERIODS[col]
            t0 = time.time()
            rss, params, resid = nonlinear_grid_fit(y)
            t = np.arange(n)
            inst = p0 * (1 + r * (t / n) ** q_true)
            true_phase = 2 * np.pi * np.cumsum(1.0 / inst)
            D = np.column_stack([np.ones(n), t, np.sin(true_phase),
                                 np.cos(true_phase)])
            b, *_ = np.linalg.lstsq(D, y, rcond=None)
            oracle = y - D @ b

            print(f"{col}: selected (p0,r,q)={params}  fit {time.time()-t0:.1f}s")
            print(f"   nonlinear-fit: sd={resid.std():.3f} ac={lag1_ac(resid):.3f} "
                  f"band={season_band_fraction(resid,p0):.4f}")
            print(f"   oracle:        sd={oracle.std():.3f} ac={lag1_ac(oracle):.3f} "
                  f"band={season_band_fraction(oracle,p0):.4f}")
        print()


if __name__ == "__main__":
    main()
