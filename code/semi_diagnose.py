"""Diagnose why the semi-synthetic oracle has high FDR.

Three checks:
  1. real prewhitened innovation pool: residual autocorrelation and extremes;
  2. oracle residuals under the real heavy-tailed pool;
  3. oracle residuals under a Gaussian control pool, same causal machinery.
The contrast separates a real-data feature problem from a code defect.
"""

import numpy as np

import semi_synthetic as S
from adaptive_chirp import _detrend


def acf(x, lags):
    x = x - x.mean()
    den = x @ x
    return [float(x[lag:] @ x[:-lag] / den) for lag in range(1, lags + 1)]


def oracle_residuals(df, r, q):
    out = []
    for col in S.COLS:
        y = df[col].to_numpy(float)
        p0 = S.BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
        else:
            out.append(S.oracle_resid(y, p0, r, q, 3))
    return np.column_stack(out)


def report(name, pool, shape, n=1000):
    print(f"--- {name} ---")
    print("pool AC lag1-5:", np.round(acf(pool, 5), 3))
    print("pool min/max=%.2f/%.2f  p1/p99=%.2f/%.2f  exkurt=%.1f"
          % (pool.min(), pool.max(), np.quantile(pool, .01),
             np.quantile(pool, .99), np.mean(pool ** 4) - 3))

    df = S.make_semi(n, shape, pool, seed=45, r=.5, q=2)
    R = oracle_residuals(df, .5, 2)
    print("oracle residual AC lag1:", np.round(
        [acf(R[:, j], 1)[0] for j in range(6)], 3))
    C = np.corrcoef(R.T)
    np.fill_diagonal(C, 0)
    print("max |contemporaneous residual corr|=%.3f" % np.abs(C).max())
    print()


shape14, pool14 = S.load_real(14)
report("real heavy-tailed pool (node14)", pool14, shape14)

rng = np.random.RandomState(0)
gauss_pool = rng.normal(size=7304)
report("Gaussian control pool", gauss_pool, shape14)
