"""GPU semi-synthetic harness: real seasonal shape + real heavy-tailed
innovations, known GT6 causal chain, controlled drift.

Six decompositions are compared through PCMCI+ (ParCorr), forming a chain that
adds one capability at a time:
  dcd_harm_auto            : fixed harmonic, no drift
  stl_auto                 : STL, no drift
  linear_adaptive          : linear chirp, single harmonic
  nonlinear_single_adaptive: curvature chirp, single harmonic (exposes the
                             non-sinusoidal limitation)
  multiharm_adaptive       : curvature chirp, multi-harmonic (full method)
  multiharm_oracle         : true phase, multi-harmonic, upper reference
Real components are loaded from real_components.npz. Output is a new CSV; no
prior result file is overwritten.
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
from nonlinear_drift_check import auto_period, harmonic_resid
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
COMP = np.load(os.path.join(HERE, "real_components.npz"))


def get_components(shape_name):
    shape = COMP["shape" + shape_name]
    if os.environ.get("SEMI_POOL", "real") == "gauss":
        # deterministic Gaussian control, same length as the real pool
        ctrl = np.random.RandomState(2026).normal(size=COMP["innov" + shape_name].shape)
        return shape, ctrl
    return shape, COMP["innov" + shape_name]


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


def oracle_matrix(df, r, q, n_harm=3):
    out = []
    for col in COLS:
        y = np.asarray(df[col], float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
        else:
            out.append(S.oracle_resid(y, p0, r, q, n_harm))
    return np.column_stack(out)


def worker(task):
    n, r, q, seed, shape_name = task
    shape, pool = get_components(shape_name)
    df = S.make_semi(n, shape, pool, seed, r, q)

    mats = {
        "dcd_harm_auto": harmonic_auto_matrix(df),
        "stl_auto": stl_auto_matrix(df),
        "linear_adaptive": adaptive_chirp_matrix(
            df, COLS, seed=seed * 13, K=100),
        "nonlinear_single_adaptive": nonlinear_adaptive_matrix(
            df, COLS, seed=seed * 13, K=100),
        "multiharm_adaptive": S.semi_adaptive_matrix(
            df, COLS, n_harm=3, seed=seed * 13, K=100),
        "multiharm_oracle": oracle_matrix(df, r, q),
    }

    rows = []
    for method, data in mats.items():
        tpr, fdr, shd = metrics(discover(data, COLS, "parcorr"), GT6)
        rows.append({"n": n, "r": r, "q": q, "seed": seed,
                     "shape": shape_name, "method": method,
                     "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def build_tasks(smoke=False):
    if smoke:
        return [(1000, 0.5, 2.0, 45, "14")]
    # core curvature scan on both real skeletons
    tasks = [(1000, 0.5, q, s, name)
             for q in (1.0, 2.0, 3.0)
             for name in ("14", "13")
             for s in range(45, 145)]
    # sample-size scan on the node-14 skeleton only
    tasks += [(n, 0.5, 2.0, s, "14")
              for n in (200, 500, 2000)
              for s in range(45, 145)]
    return tasks


def summarize(df):
    return df.groupby(["shape", "n", "q", "method"]).agg(
        TPR_mean=("TPR", "mean"),
        FDR_mean=("FDR", "mean"),
        FDR_p50=("FDR", "median"),
        FDR_p90=("FDR", lambda x: np.quantile(x, 0.9)),
        FDR_p95=("FDR", lambda x: np.quantile(x, 0.95)),
        FDR_max=("FDR", "max"),
        SHD_mean=("SHD", "mean"),
        SHD_max=("SHD", "max"),
    )


def main():
    smoke = os.environ.get("SEMI_SMOKE", "0") == "1"
    tasks = build_tasks(smoke)
    print("total units=%d" % len(tasks), flush=True)

    if smoke:
        rows = worker(tasks[0])
        df = pd.DataFrame(rows)
        print(df.round(3).to_string())
        return

    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=2)

    df = pd.DataFrame([row for unit in nested for row in unit])
    df.to_csv("semi_synthetic_100seed.csv", index=False)
    print(summarize(df).round(3).to_string())
    print("\nsaved semi_synthetic_100seed.csv")


if __name__ == "__main__":
    main()
