"""Surrogate gate using the same fine-grid search as the real estimator.

Phase-randomized surrogates preserve the autocorrelation. Both the real series
and every surrogate are scored with the identical coarse-to-fine grid, so the
null distribution is calibrated exactly to the estimator used in the method.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import _detrend, _chirp_fit

N = 1000
SEEDS = [45, 46]
K = 100


def fine_explained(y):
    base_rss, _ = _detrend(y)
    best_rss, bp, br = np.inf, None, None
    for p0 in np.arange(4.0, 61.0, 2.0):
        for rate in np.arange(0.0, 1.51, 0.1):
            rss, _ = _chirp_fit(y, p0, rate)
            if rss < best_rss:
                best_rss, bp, br = rss, p0, rate
    for p0 in np.arange(max(4.0, bp - 2.0), bp + 2.001, 0.25):
        for rate in np.arange(max(0.0, br - 0.1), br + 0.101, 0.02):
            rss, _ = _chirp_fit(y, p0, rate)
            if rss < best_rss:
                best_rss, bp, br = rss, p0, rate
    return (base_rss - best_rss) / base_rss


def phase_surrogates(z, K, rng):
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


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    for seed in SEEDS:
        df, _, _ = funcs(N, seed)
        rng = np.random.RandomState(2000 + seed)
        print("==== seed %d (fine-grid surrogate gate) ====" % seed)
        print("var true_p0 real  null_p95 null_p99 pval decision")
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            _, z = _detrend(y)
            real = fine_explained(y)
            null = np.array([fine_explained(s)
                             for s in phase_surrogates(z, K, rng)])
            pval = (1 + np.sum(null >= real)) / (K + 1)
            dec = "season" if pval < 0.05 else "none"
            print("%s  %5s %.3f  %.3f   %.3f  %.3f %s"
                  % (col, str(BASE_PERIODS[col]), real,
                     np.quantile(null, .95), np.quantile(null, .99),
                     pval, dec))
        print()


if __name__ == "__main__":
    main()
