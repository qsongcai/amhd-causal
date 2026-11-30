"""Feasibility check: AR prewhitening makes the chirp gate robust to red noise.

For each variable we detrend, fit an AR(p), and prewhiten. A deterministic
chirp survives the linear AR filter and stays significant, while an AR noise
process becomes approximately white, so the chirp variance explained on the
prewhitened residual drops to near zero. We compare explained ratios before
and after prewhitening.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import _detrend, _chirp_fit, chirp_phase

N = 1000
SEEDS = range(45, 50)
P = 10


def prewhiten(z, p=P):
    n = len(z)
    X = np.column_stack([z[p - k - 1:n - k - 1] for k in range(p)])
    y = z[p:]
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


def explained_on(series):
    """Best chirp variance explained relative to a constant-only baseline."""
    w = np.asarray(series, float)
    base = w - w.mean()
    base_rss = np.sum(base ** 2)
    best = np.inf
    for p0 in np.arange(4.0, 61.0, 1.0):
        for rate in np.arange(0.0, 1.51, 0.05):
            rw = w.copy()
            rss, _ = _chirp_fit(rw, p0, rate)
            best = min(best, rss)
    return (base_rss - best) / base_rss


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    print("seed  var  true_p0  explained_raw  explained_prewhitened")
    for seed in SEEDS:
        df, _, _ = funcs(N, seed)
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            _, dt = _detrend(y)
            raw_expl = explained_on(dt)
            pw = prewhiten(dt)
            pw_expl = explained_on(pw)
            print("%4d  %s  %6s   %8.3f      %8.3f"
                  % (seed, col, str(BASE_PERIODS[col]), raw_expl, pw_expl))
        print()


if __name__ == "__main__":
    main()
