"""Gate K sensitivity: one surrogate pool, evaluated at K=50, 100, 200."""

from __future__ import annotations

import numpy as np
import multiprocessing as mp

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import _detrend, _grid_fit, _phase_surrogates

N = 1000
SEEDS = range(45, 75)
KMAX = 200


def worker(task):
    seed, col = task
    funcs = STRESS_FUNCS["S2_drifting"]
    df, _, _ = funcs(N, seed)
    y = np.asarray(df[col], dtype=float)
    _, z = _detrend(y)
    rng = np.random.RandomState(10_000 + seed * 7 + COLS.index(col))
    real = _grid_fit(y)[0]
    null = np.array([_grid_fit(s)[0]
                     for s in _phase_surrogates(z, KMAX, rng)])
    return BASE_PERIODS[col] is not None, real, null


def main():
    tasks = [(s, c) for s in SEEDS for c in COLS]
    with mp.Pool(24) as pool:
        results = pool.map(worker, tasks)

    for K in (50, 100, 200):
        alpha = 0.01
        fn = fp = 0
        for true_season, real, null in results:
            sub = null[:K]
            pval = (1 + np.sum(sub >= real)) / (K + 1)
            says_season = pval < alpha
            if true_season and not says_season:
                fn += 1
            if not true_season and says_season:
                fp += 1
        print("K=%3d alpha=.01  season_FN=%d  nonseason_FP=%d"
              % (K, fn, fp))


if __name__ == "__main__":
    main()
