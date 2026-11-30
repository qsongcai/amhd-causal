"""Parallel diagnosis of the failed rate=.25/.75 conditions.

Each (rate, seed, col) worker returns the gate p-value, the real explained
variance, the surrogate null p95, and the fitted parameters.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import multiprocessing as mp

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from adaptive_chirp import _detrend, _grid_fit, _phase_surrogates

N = 1000
K = 100


def worker(task):
    rate, seed, col = task
    df, _, _ = STRESS_FUNCS["S2_drifting"](N, seed, strength=rate)
    y = np.asarray(df[col], dtype=float)
    _, z = _detrend(y)
    rng = np.random.RandomState(seed * 13 + COLS.index(col))
    real_expl, p0, rate_hat, _ = _grid_fit(y)
    null = np.array([_grid_fit(s)[0]
                     for s in _phase_surrogates(z, K, rng)])
    pval = (1 + np.sum(null >= real_expl)) / (K + 1)
    return (rate, col, BASE_PERIODS[col] is not None, pval, real_expl,
            float(np.quantile(null, 0.95)), p0, rate_hat)


def main():
    tasks = [(r, s, c) for r in (0.25, 0.5, 0.75)
             for s in range(45, 53) for c in COLS]
    with mp.Pool(24) as pool:
        results = pool.map(worker, tasks)

    for rate in (0.25, 0.5, 0.75):
        rows = [x for x in results if x[0] == rate]
        print("================ true rate %.2f ================" % rate,
              flush=True)
        rejected = sum(1 for x in rows if x[2] and x[3] is not None
                       and x[3] >= 0.01)
        for col in COLS:
            cr = [x for x in rows if x[1] == col]
            true_season = cr[0][2]
            pvals = np.array([x[3] for x in cr])
            real = np.array([x[4] for x in cr])
            null95 = np.array([x[5] for x in cr])
            p0h = np.array([x[6] for x in cr])
            rateh = np.array([x[7] for x in cr])
            n_reject = np.sum(pvals >= 0.01)
            print("%s season=%s gate-rejected %d/8 | real_expl mean=%.3f "
                  "nullp95 mean=%.3f | hat p0=%.1f hat rate=%.2f"
                  % (col, true_season, n_reject, real.mean(), null95.mean(),
                     p0h.mean(), rateh.mean()), flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
