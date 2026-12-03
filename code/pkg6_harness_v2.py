"""Package 6 full harness v2: scalable, latent-confounding robustness with a
bounded PCMCI+ skeleton (max_conds_dim=4) and incremental writes.

Each unit builds detrend-only, multi-harmonic adaptive, and shape-oracle
residual matrices and evaluates them with ParCorr. Decomposition and PCMCI
times are recorded separately. Every finished unit is appended to the CSV
immediately, so a later failure cannot lose the completed units.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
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
MAX_CONDS = 4
OUT_CSV = "pkg6_scale_v2.csv"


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
    t0 = time.time()
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=n_latent)
    cols = list(df.columns)
    rows = []

    builders = [
        ("detrend_only", lambda: detrend_mat(df, cols)),
        ("multiharm_adaptive", lambda: S.semi_adaptive_matrix(
            df, cols, gate_harm=3, seed=seed * 13, K=100)),
        ("shape_oracle", lambda: shape_oracle_mat(df, cols, meta, shape)),
    ]
    for mname, build in builders:
        t0 = time.time()
        mat = build()
        build_s = time.time() - t0
        t0 = time.time()
        edges = discover(mat, cols, "parcorr", max_conds=MAX_CONDS)
        pcmci_s = time.time() - t0
        tpr, fdr, shd = metrics(edges, gt)
        rows.append({"d": d, "n_latent": n_latent, "seed": seed,
                     "client": client, "method": mname, "TPR": tpr,
                     "FDR": fdr, "SHD": shd, "n_gt": len(gt),
                     "decomp_s": round(build_s, 1),
                     "pcmci_s": round(pcmci_s, 1)})
    return rows


def build_tasks():
    return [(d, l, s, c) for d in DIMS for l in LATENTS
            for c in CLIENTS for s in SEEDS]


def main():
    tasks = build_tasks()
    print("total units=%d max_conds=%d" % (len(tasks), MAX_CONDS), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    n_workers = int(os.environ.get("PKG6_WORKERS", "24"))
    header = True
    done = 0
    with Pool(n_workers) as pool:
        for nested in pool.imap_unordered(worker, tasks):
            pd.DataFrame(nested).to_csv(OUT_CSV, mode="a", header=header,
                                        index=False)
            header = False
            done += 1
            print("unit %d/%d written" % (done, len(tasks)), flush=True)

    out = pd.read_csv(OUT_CSV)
    summ = out.groupby(["d", "n_latent", "method"]).agg(
        TPR=("TPR", "mean"), FDR=("FDR", "mean"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        FDR_max=("FDR", "max"), SHD=("SHD", "mean"),
        SHD_max=("SHD", "max"),
        decomp_s=("decomp_s", "mean"), pcmci_s=("pcmci_s", "mean")).round(3)
    print("\n" + summ.to_string())
    print("\nsaved", OUT_CSV)


if __name__ == "__main__":
    main()
