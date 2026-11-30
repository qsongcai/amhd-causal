"""Package 6 full harness: scalability and latent-confounding robustness.

Crosses the dimension d in (12,16,20) with the number of unobserved latent
confounders in (0,2), over two electricity clients and several seeds. Each unit
builds detrend-only, multi-harmonic adaptive, and shape oracle residual matrices
and evaluates them with ParCorr, recording metrics and separate decomposition
and PCMCI timings. The n_latent=0 arm separates high-dimensional multiplicity
error from latent-confounding error. CMIknn is excluded because its cost is
prohibitive at these dimensions.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from multiprocessing import Pool

from methods import discover, metrics
from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()

N, R, Q = 1000, 0.5, 2.0
DIMS = (12, 16, 20)
LATENTS = (0, 2)
CLIENTS = ("100", "200")
SEEDS = tuple(range(45, 50))


def shape_oracle_mat(df, cols, meta, shape):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if j in meta["periods"]:
            p0 = meta["periods"][j]
            phase = chirp_phase(p0, R, Q, N)
            u = phase / (2 * np.pi)
            true_season = S.real_shape_value(shape, u)
            out.append(_detrend(y - true_season)[1])
        else:
            out.append(_detrend(y)[1])
    return np.column_stack(out)


def detrend_mat(df, cols):
    return np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])


def worker(task):
    d, n_latent, seed, client = task
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R, q=Q,
                                  n_latent=n_latent)
    cols = list(df.columns)
    mats = {
        "detrend_only": detrend_mat(df, cols),
        "multiharm_adaptive": S.semi_adaptive_matrix(
            df, cols, gate_harm=3, seed=seed * 13, K=100),
        "shape_oracle": shape_oracle_mat(df, cols, meta, shape),
    }
    rows = []
    for mname, data in mats.items():
        tpr, fdr, shd = metrics(discover(data, cols, "parcorr"), gt)
        rows.append({"d": d, "n_latent": n_latent, "seed": seed,
                     "client": client, "method": mname, "TPR": tpr,
                     "FDR": fdr, "SHD": shd, "n_gt": len(gt)})
    return rows


def build_tasks():
    return [(d, l, s, c) for d in DIMS for l in LATENTS
            for c in CLIENTS for s in SEEDS]


def main():
    tasks = build_tasks()
    print("total units=%d" % len(tasks), flush=True)
    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=1)
    out = pd.DataFrame([r for unit in nested for r in unit])
    out.to_csv("pkg6_scale.csv", index=False)

    summ = out.groupby(["d", "n_latent", "method"]).agg(
        TPR=("TPR", "mean"), FDR=("FDR", "mean"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        FDR_max=("FDR", "max"), SHD=("SHD", "mean"),
        SHD_max=("SHD", "max")).round(3)
    print(summ.to_string())
    print("\nsaved pkg6_scale.csv")


if __name__ == "__main__":
    main()
