"""100-seed GPU comparison under nonlinear (curvature) drift.

The true local period follows
  p(t) = p0 [1 + r (t/n)^q],
with fixed end-point drift r and curvature q scanned. Five decompositions are
compared through PCMCI+ (ParCorr):
  dcd_harm_auto, stl_auto, linear adaptive_chirp, nonlinear adaptive,
  nonlinear oracle (true phase).
The nonlinear adaptive adds a curvature parameter and uses a coarse nonlinear
gate. Output is written to a new file; no prior CSV is overwritten.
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

from stress_dgp import GT6, BASE_PERIODS, COLS
from methods import discover, metrics
from adaptive_chirp import adaptive_chirp_matrix, _detrend
from adaptive_nonlinear_chirp import nonlinear_adaptive_matrix
from nonlinear_drift_check import (
    make_data,
    auto_period,
    harmonic_resid,
    nonlinear_oracle_resid,
)


def harmonic_auto_matrix(df):
    out = []
    for col in COLS:
        y = np.asarray(df[col], float)
        out.append(harmonic_resid(y, auto_period(y)))
    return np.column_stack(out)


def stl_auto_matrix(df):
    out = []
    for col in COLS:
        y = np.asarray(df[col], float)
        period = auto_period(y)
        out.append(np.asarray(
            STL(y, period=period, robust=True).fit().resid))
    return np.column_stack(out)


def worker(task):
    n, r, q, seed = task
    rng = np.random.RandomState(seed)
    df = make_data(n, r, q, rng)

    # oracle matrix needs the realized series; build phases here.
    oracle_resid = []
    t = np.arange(n)
    for col in COLS:
        y = np.asarray(df[col], float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            oracle_resid.append(_detrend(y)[1])
        else:
            inst = p0 * (1 + r * (t / n) ** q)
            phase = 2 * np.pi * np.cumsum(1.0 / inst)
            oracle_resid.append(nonlinear_oracle_resid(y, phase, n))

    mats = {
        "dcd_harm_auto": harmonic_auto_matrix(df),
        "stl_auto": stl_auto_matrix(df),
        "linear_adaptive": adaptive_chirp_matrix(
            df, COLS, seed=seed * 13, K=100),
        "nonlinear_adaptive": nonlinear_adaptive_matrix(
            df, COLS, seed=seed * 13, K=100),
        "nonlinear_oracle": np.column_stack(oracle_resid),
    }

    rows = []
    for method, data in mats.items():
        tpr, fdr, shd = metrics(discover(data, COLS, "parcorr"), GT6)
        rows.append({"n": n, "r": r, "q": q, "seed": seed,
                     "method": method, "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def main():
    conditions = [(1000, 0.5, q) for q in (1.0, 1.5, 2.0, 2.5, 3.0)]
    conditions += [(n, 0.5, 2.0) for n in (200, 500, 2000)]
    tasks = [(n, r, q, s) for (n, r, q) in conditions
             for s in range(45, 145)]
    print("total units=%d workers" % len(tasks), flush=True)

    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=2)

    df = pd.DataFrame([row for unit in nested for row in unit])
    df.to_csv("s2_nonlinear_100seed.csv", index=False)

    summary = df.groupby(["n", "q", "method"]).agg(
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
    print("\nsaved s2_nonlinear_100seed.csv")


if __name__ == "__main__":
    main()
