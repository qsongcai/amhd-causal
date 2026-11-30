"""GPU grid harness: widen the phase zero-error claim across drift conditions.

The same four-oracle hierarchy as oracle_ablation_harness, run over a grid of
(n, r, q) conditions split into two zones:
  confirm : true (p0, r, q) lie on the search grids and the drift is moderate,
            so multiharm_adaptive is expected to equal phase_oracle_cvH run by
            run (zero phase-estimation error);
  break   : grid-boundary (r=1.5), off-grid (r=0.32/1.8, q=1.35/3.4), or short
            (n=300) conditions used to locate where the zero-error property
            breaks, rather than to assert universal recovery.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from multiprocessing import Pool

from stress_dgp import GT6, BASE_PERIODS, COLS
from methods import discover, metrics
from adaptive_chirp import _detrend
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()

SEEDS = tuple(range(45, 60))  # 15 independent seeds per condition
CLIENTS = ("100", "200")

# (n, r, q) conditions
CONFIRM = [
    (1000, 0.10, 2.0),
    (1000, 0.50, 2.0),
    (1000, 0.80, 2.0),
    (1000, 0.50, 0.5),
    (1000, 0.50, 3.0),
    (600, 0.50, 2.0),
    (2000, 0.50, 2.0),
]
BREAK = [
    (1000, 1.50, 2.0),    # on-grid upper bound but severe-drift phase ambiguity
    (1000, 0.32, 2.0),    # r off the 0.05 grid
    (1000, 1.80, 2.0),    # r beyond the search upper bound 1.5
    (1000, 0.50, 1.35),   # q off the 0.1 grid
    (1000, 0.50, 3.4),    # q beyond FINE_Q upper bound 3.0
    (300, 0.50, 2.0),     # short series
]


def get_components(client):
    return ELEC[f"shape{client}"], ELEC[f"innov{client}"]


def shape_oracle_matrix(df, shape, r, q):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
        else:
            out.append(S.shape_oracle_resid(y, shape, p0, r, q))
    return np.column_stack(out)


def phase_cv_matrix(df, r, q):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
        else:
            out.append(S.phase_oracle_cvH_resid(y, p0, r, q))
    return np.column_stack(out)


def oracle_h3_matrix(df, r, q):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
        else:
            out.append(S.oracle_resid(y, p0, r, q, 3))
    return np.column_stack(out)


def worker(task):
    n, r, q, seed, client, zone = task
    shape, pool = get_components(client)
    df = S.make_semi(n, shape, pool, seed, r, q)
    mats = {
        "shape_oracle": shape_oracle_matrix(df, shape, r, q),
        "phase_oracle_cvH": phase_cv_matrix(df, r, q),
        "multiharm_oracle_H3": oracle_h3_matrix(df, r, q),
        "multiharm_adaptive": S.semi_adaptive_matrix(
            df, COLS, gate_harm=3, seed=seed * 13, K=100),
    }
    rows = []
    for method, data in mats.items():
        tpr, fdr, shd = metrics(discover(data, COLS, "parcorr"), GT6)
        rows.append({"zone": zone, "n": n, "r": r, "q": q, "seed": seed,
                     "client": client, "method": method,
                     "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def build_tasks():
    tasks = []
    for zone, conds in (("confirm", CONFIRM), ("break", BREAK)):
        for (n, r, q) in conds:
            for client in CLIENTS:
                for seed in SEEDS:
                    tasks.append((n, r, q, seed, client, zone))
    return tasks


def main():
    tasks = build_tasks()
    print("total units=%d" % len(tasks), flush=True)
    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=1)
    out = pd.DataFrame([row for unit in nested for row in unit])
    out.to_csv("oracle_grid.csv", index=False)

    summ = out.groupby(["zone", "n", "r", "q", "method"]).agg(
        TPR_mean=("TPR", "mean"), FDR_mean=("FDR", "mean"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        FDR_max=("FDR", "max"), SHD_mean=("SHD", "mean"),
        SHD_max=("SHD", "max")).round(3)
    print(summ.to_string())
    print("\nsaved oracle_grid.csv")


if __name__ == "__main__":
    main()
