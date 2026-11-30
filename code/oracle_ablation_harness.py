"""GPU ablation harness: strict oracle hierarchy on the electricity semi data.

Runs PCMCI+ (ParCorr) on four decompositions ordered by strictness:
  shape_oracle        true shape at true phase (strictest upper bound)
  phase_oracle_cvH    true phase, blocked CV selects the harmonic order
  multiharm_oracle    true phase, fixed H=3 (current reference oracle)
  multiharm_adaptive fully data-driven (gate + phase fit + CV)
A fixed representative condition and multiple seeds isolate how the residual
quality ladder maps onto causal-discovery TPR/FDR/SHD.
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
    n, r, q, seed, client = task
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
        rows.append({"n": n, "r": r, "q": q, "seed": seed,
                     "client": client, "method": method,
                     "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def build_tasks():
    # representative condition, 30 seeds, both clients
    return [(1000, 0.5, 2.0, s, c)
            for c in ("100", "200") for s in range(45, 75)]


def main():
    tasks = build_tasks()
    print("total units=%d" % len(tasks), flush=True)
    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=1)
    out = pd.DataFrame([row for unit in nested for row in unit])
    out.to_csv("oracle_ablation.csv", index=False)
    summ = out.groupby(["client", "method"]).agg(
        TPR_mean=("TPR", "mean"), FDR_mean=("FDR", "mean"),
        FDR_p50=("FDR", "median"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        FDR_max=("FDR", "max"), SHD_mean=("SHD", "mean"),
        SHD_max=("SHD", "max")).round(3)
    print(summ.to_string())
    print("\nsaved oracle_ablation.csv")


if __name__ == "__main__":
    main()
