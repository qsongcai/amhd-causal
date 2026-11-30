"""100-seed robust comparison with STL baselines added.

Same conditions and seeds as robust_harness.py:
  drift scan : n=1000, rate in {0, .25, .5, .75, 1.0}
  sample scan: rate=.5, n in {200, 500, 2000}
Five decompositions are compared through PCMCI+ (ParCorr):
  dcd_harm_auto, stl_auto, stl_oracle, adaptive_chirp, chirp_oracle.
The two auto variants use the same DCD period selector; stl_oracle is given the
true base period. Output is written to a new file so the original CSV is kept.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from multiprocessing import Pool

from statsmodels.tsa.seasonal import STL

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from methods import harmonic_matrix, discover, metrics
from adaptive_chirp import adaptive_chirp_matrix
from s2_chirp_diagnose import chirp_oracle_resid
from chirp import _detrend


def oracle_matrix(df, rate):
    out = []
    for col in COLS:
        y = np.asarray(df[col], dtype=float)
        p0t = BASE_PERIODS[col]
        if p0t is None:
            out.append(_detrend(y))
        else:
            out.append(chirp_oracle_resid(y, p0t, rate))
    return np.column_stack(out)


def stl_matrix(df, cols, oracle=False):
    """Residual matrix from STL, auto-selected or true base period."""
    if not oracle:
        from dcd.core import find_optimal_stl_period

    out = {}
    for col in cols:
        y = np.asarray(df[col], dtype=float)
        if oracle:
            period = BASE_PERIODS[col]
            if period is None:
                out[col] = _detrend(y)
                continue
        else:
            period = find_optimal_stl_period(df[col])
            if period is None:
                out[col] = _detrend(y)
                continue
            period = int(period)
        out[col] = np.asarray(
            STL(y, period=period, robust=True).fit().resid)
    return np.column_stack([out[c] for c in cols])


def worker(task):
    n, rate, seed = task
    df, gt, _ = STRESS_FUNCS["S2_drifting"](n, seed, strength=rate)
    mats = {
        "dcd_harm_auto": harmonic_matrix(
            df, COLS, "harmonic_auto", BASE_PERIODS),
        "stl_auto": stl_matrix(df, COLS),
        "stl_oracle": stl_matrix(df, COLS, oracle=True),
        "adaptive_chirp": adaptive_chirp_matrix(
            df, COLS, seed=seed * 13, K=100),
        "chirp_oracle": oracle_matrix(df, rate),
    }
    rows = []
    for method, data in mats.items():
        tpr, fdr, shd = metrics(discover(data, COLS, "parcorr"), gt)
        rows.append({"n": n, "rate": rate, "seed": seed,
                     "method": method, "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def main():
    conditions = [(1000, r) for r in (0.0, 0.25, 0.5, 0.75, 1.0)]
    conditions += [(n, 0.5) for n in (200, 500, 2000)]
    tasks = [(n, r, s) for (n, r) in conditions
             for s in range(45, 145)]
    print("total units=%d workers" % len(tasks), flush=True)

    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=2)

    df = pd.DataFrame([r for unit in nested for r in unit])
    df.to_csv("s2_robust_100seed_stl.csv", index=False)

    summary = df.groupby(["n", "rate", "method"]).agg(
        TPR_mean=("TPR", "mean"),
        FDR_mean=("FDR", "mean"),
        FDR_p50=("FDR", "median"),
        FDR_p90=("FDR", lambda x: np.quantile(x, 0.9)),
        FDR_p95=("FDR", lambda x: np.quantile(x, 0.95)),
        FDR_max=("FDR", "max"),
        SHD_mean=("SHD", "mean"),
        SHD_max=("SHD", "max"),
    )
    print(summary.round(3).to_string())
    print("\nsaved s2_robust_100seed_stl.csv")


if __name__ == "__main__":
    main()
