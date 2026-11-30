"""GPU semi-synthetic harness with a real electricity backbone.

Real 24-hour daily shapes (clients 100, 200) and their prewhitened innovation
pools are combined with the known GT6 causal chain and controlled curvature
drift. Six decompositions are compared through PCMCI+ (ParCorr), the same
capability chain as the CausalRivers semi harness. Output is a new CSV; no prior
result is overwritten.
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
# Materialize into plain in-memory ndarrays and close the file before forking.
# A lazy NpzFile shared across fork causes concurrent reads on one ZipFile
# handle, which serializes workers or raises a BadZipFile error.
_elec_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_elec_raw[k]) for k in _elec_raw.files}
_elec_raw.close()


def get_components(client):
    return ELEC[f"shape{client}"], ELEC[f"innov{client}"]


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
    n, r, q, seed, client = task
    shape, pool = get_components(client)
    df = S.make_semi(n, shape, pool, seed, r, q)

    mats = {
        "dcd_harm_auto": harmonic_auto_matrix(df),
        "stl_auto": stl_auto_matrix(df),
        "linear_adaptive": adaptive_chirp_matrix(
            df, COLS, seed=seed * 13, K=100),
        "nonlinear_single_adaptive": nonlinear_adaptive_matrix(
            df, COLS, seed=seed * 13, K=100),
        "multiharm_adaptive": S.semi_adaptive_matrix(
            df, COLS, gate_harm=3, seed=seed * 13, K=100),
        "multiharm_oracle": oracle_matrix(df, r, q),
    }

    rows = []
    for method, data in mats.items():
        tpr, fdr, shd = metrics(discover(data, COLS, "parcorr"), GT6)
        rows.append({"n": n, "r": r, "q": q, "seed": seed,
                     "client": client, "method": method,
                     "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def build_tasks(smoke=False):
    if smoke:
        return [(1000, 0.5, 2.0, 45, "100")]
    tasks = [(1000, 0.5, q, s, client)
             for q in (1.0, 2.0, 3.0)
             for client in ("100", "200")
             for s in range(45, 145)]
    tasks += [(n, 0.5, 2.0, s, "100")
              for n in (200, 500, 2000)
              for s in range(45, 145)]
    return tasks


def summarize(df):
    return df.groupby(["client", "n", "q", "method"]).agg(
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
    smoke = os.environ.get("ELEC_SMOKE", "0") == "1"
    tasks = build_tasks(smoke)
    print("total units=%d" % len(tasks), flush=True)

    if smoke:
        print(pd.DataFrame(worker(tasks[0])).round(3).to_string())
        return

    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=2)

    df = pd.DataFrame([row for unit in nested for row in unit])
    df.to_csv("elec_semi_100seed.csv", index=False)
    print(summarize(df).round(3).to_string())
    print("\nsaved elec_semi_100seed.csv")


if __name__ == "__main__":
    main()
