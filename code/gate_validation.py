"""Parallel validation of the surrogate gate across all 30 seeds and 6 variables.

Each worker returns the true seasonality label and the gate p-value. The main
process reports the confusion matrix under several significance levels.
"""

from __future__ import annotations

import numpy as np
import multiprocessing as mp

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import _detrend, _chirp_fit

N = 1000
SEEDS = range(45, 75)
K = 200


def search_explained(y):
    base_rss, _ = _detrend(y)
    best = np.inf
    for p0 in np.arange(4.0, 61.0, 1.0):
        for rate in np.arange(0.0, 1.51, 0.1):
            rss, _ = _chirp_fit(y, p0, rate)
            if rss < best:
                best = rss
    return (base_rss - best) / base_rss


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


def worker(task):
    seed, col = task
    funcs = STRESS_FUNCS["S2_drifting"]
    df, _, _ = funcs(N, seed)
    y = np.asarray(df[col], dtype=float)
    _, z = _detrend(y)
    rng = np.random.RandomState(10_000 + seed * 7 + COLS.index(col))
    real = search_explained(y)
    null = np.array([search_explained(s)
                     for s in phase_surrogates(z, K, rng)])
    pval = (1 + np.sum(null >= real)) / (K + 1)
    true_season = BASE_PERIODS[col] is not None
    return col, true_season, pval


def main():
    tasks = [(s, c) for s in SEEDS for c in COLS]
    with mp.Pool(24) as pool:
        results = pool.map(worker, tasks)

    season_p = [p for _, t, p in results if t]
    nonseason_p = [p for _, t, p in results if not t]
    print("n seasonal vars: %d, n nonseasonal: %d"
          % (len(season_p), len(nonseason_p)))
    print("\nalpha   season_missed(FN)  nonseason_wrong(FP)")
    for alpha in (0.05, 0.01, 0.005):
        fn = sum(1 for p in season_p if p >= alpha)
        fp = sum(1 for p in nonseason_p if p < alpha)
        print("%5.3f      %3d                 %3d" % (alpha, fn, fp))

    print("\nseasonal p-value: min=%.4f p50=%.4f max=%.4f"
          % (np.min(season_p), np.median(season_p), np.max(season_p)))
    print("nonseasonal p-value: min=%.4f p50=%.4f max=%.4f"
          % (np.min(nonseason_p), np.median(nonseason_p),
             np.max(nonseason_p)))


if __name__ == "__main__":
    main()
