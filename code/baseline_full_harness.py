"""Full competitive-baseline harness on the d=12 semi-synthetic units.

Twenty units (two latent counts, two clients, five seeds) match the main d=12
table. Seven residual pipelines are compared through the same PCMCI+
(ParCorr, max_conds=4): detrend, the proposed adaptive estimator, shape
oracle, STL with auto and oracle periods, a fixed-period multi-harmonic fit
with an auto period, and a state-space seasonal model with the oracle period.
Each method is timed and results are written incrementally.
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

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.structural import UnobservedComponents

from methods import discover, metrics
from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from nonlinear_drift_check import auto_period
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()

D, N, Q, DRIFT, MAX_CONDS = 12, 1000, 2.0, 0.5, 4
LATENTS = (0, 2)
CLIENTS = ("100", "200")
SEEDS = tuple(range(45, 50))
OUT_CSV = "baseline_full.csv"


def shape_oracle_mat(df, cols, meta, shape):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if j in meta["periods"]:
            phase = chirp_phase(meta["periods"][j], DRIFT, Q, N)
            season = S.real_shape_value(
                shape, phase / (2 * np.pi))
            out.append(_detrend(y - season)[1])
        else:
            out.append(_detrend(y)[1])
    return np.column_stack(out)


def detrend_mat(df, cols):
    return np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])


def stl_mat(df, cols, meta, oracle):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if oracle and j in meta["periods"]:
            period = meta["periods"][j]
        else:
            period = auto_period(y)
        out.append(np.asarray(STL(y, period=period, robust=True).fit().resid))
    return np.column_stack(out)


def fixed_harmonic_mat(df, cols):
    out = []
    for col in cols:
        y = df[col].to_numpy(float)
        period = auto_period(y)
        phase = chirp_phase(period, 0.0, 1.0, N)
        hmax = min(5, period // 2)
        H, _ = S.cv_h_given_phase(
            y, phase, period, n_fold=5,
            h_candidates=tuple(h for h in (1, 2, 3, 4, 5) if h <= hmax))
        design = S.multi_design(phase, H)
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        out.append(y - design @ beta)
    return np.column_stack(out)


def statespace_mat(df, cols, meta):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if j in meta["periods"]:
            model = UnobservedComponents(
                y, level="local level", seasonal=meta["periods"][j])
        else:
            model = UnobservedComponents(y, level="local level")
        out.append(np.asarray(model.fit(disp=False).resid))
    return np.column_stack(out)


def worker(task):
    n_latent, client, seed = task
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    df, gt, meta = make_scale_data(
        D, N, shape, pool, seed=seed, r=DRIFT, q=Q, n_latent=n_latent)
    cols = list(df.columns)
    builders = {
        "detrend": lambda: detrend_mat(df, cols),
        "adaptive": lambda: S.semi_adaptive_matrix(
            df, cols, gate_harm=3, seed=seed * 13, K=100),
        "shape_oracle": lambda: shape_oracle_mat(df, cols, meta, shape),
        "stl_auto": lambda: stl_mat(df, cols, meta, False),
        "stl_oracle": lambda: stl_mat(df, cols, meta, True),
        "fixed_harmonic": lambda: fixed_harmonic_mat(df, cols),
        "statespace": lambda: statespace_mat(df, cols, meta),
    }
    rows = []
    for mname, build in builders.items():
        t0 = time.time()
        try:
            mat = build()
            tpr, fdr, shd = metrics(
                discover(mat, cols, "parcorr", max_conds=MAX_CONDS), gt)
            err = ""
        except Exception as exc:  # pragma: no cover - record and continue
            tpr, fdr, shd = np.nan, np.nan, np.nan
            err = str(exc)[:60]
        rows.append({"d": D, "n_latent": n_latent, "client": client,
                     "seed": seed, "method": mname, "TPR": tpr,
                     "FDR": fdr, "SHD": shd, "n_gt": len(gt),
                     "seconds": round(time.time() - t0, 1), "error": err})
    print(f"finished unit {task}", flush=True)
    return rows


def main():
    tasks = [(l, c, s) for l in LATENTS for c in CLIENTS for s in SEEDS]
    if os.environ.get("BASELINE_SMOKE", "0") == "1":
        tasks = tasks[:1]
    print("total units=%d" % len(tasks), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    header, done = True, 0
    with Pool(min(20, len(tasks))) as pool:
        for nested in pool.imap_unordered(worker, tasks):
            pd.DataFrame(nested).to_csv(OUT_CSV, mode="a", header=header,
                                        index=False)
            header = False
            done += 1
            print("written %d/%d" % (done, len(tasks)), flush=True)
    df = pd.read_csv(OUT_CSV)
    print("\n=== mean by latent count and method ===")
    print(df.groupby(["n_latent", "method"])[
        ["TPR", "FDR", "SHD", "seconds"]].mean().round(3))
    print("\nsaved", OUT_CSV)


if __name__ == "__main__":
    main()
