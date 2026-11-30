"""GPU check after widening GATE_R to 1.5.

Two parts:
  causal : rerun four-method PCMCI on r=1.5 (should now recover), r=1.8 (still
           beyond the fine-fit bound 1.5, expected hard failure), r=0.5 (no
           regression baseline), and r=0.32 (off-grid, unaffected by the gate
           range change);
  calib  : phase-surrogate gate type-I calibration on pure white and AR(1) red
           noise, where the pass rate should stay at the nominal alpha=0.01.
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

CLIENTS = ("100", "200")
SEEDS = tuple(range(45, 60))
CAUSAL_COND = [
    (1000, 1.50, 2.0),   # gate-range fix, expect recovery
    (1000, 1.80, 2.0),   # beyond fine-fit upper bound 1.5, hard boundary
    (1000, 0.50, 2.0),   # standard baseline, no regression
    (1000, 0.32, 2.0),   # off-grid discretization, unaffected
]
N_CALIB = 40
ALPHA = 0.01


def get_components(client):
    return ELEC[f"shape{client}"], ELEC[f"innov{client}"]


def shape_oracle_matrix(df, shape, r, q):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        out.append(_detrend(y)[1] if p0 is None
                   else S.shape_oracle_resid(y, shape, p0, r, q))
    return np.column_stack(out)


def phase_cv_matrix(df, r, q):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        out.append(_detrend(y)[1] if p0 is None
                   else S.phase_oracle_cvH_resid(y, p0, r, q))
    return np.column_stack(out)


def oracle_h3_matrix(df, r, q):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        out.append(_detrend(y)[1] if p0 is None
                   else S.oracle_resid(y, p0, r, q, 3))
    return np.column_stack(out)


def causal_worker(task):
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
        rows.append({"part": "causal", "n": n, "r": r, "q": q,
                     "seed": seed, "client": client, "method": method,
                     "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def calib_worker(task):
    kind, idx, n = task
    rng = np.random.RandomState(1000 + idx)
    e = rng.normal(size=n)
    if kind == "ar7":
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.7 * x[t - 1] + e[t]
        e = x
    # feed the same noise realization as all six columns
    df = pd.DataFrame({c: e for c in COLS})
    _, params = S.semi_adaptive_matrix(
        df, COLS, gate_harm=3, seed=idx * 13, K=100, return_params=True)
    n_pass = sum(1 for c in COLS if params[c] is not None)
    return [{"part": "calib", "kind": kind, "idx": idx, "n": n,
             "columns_passed": n_pass}]


def build_tasks():
    causal = [(n, r, q, s, c) for (n, r, q) in CAUSAL_COND
              for c in CLIENTS for s in SEEDS]
    calib = [(kind, i, 1000) for kind in ("white", "ar7")
             for i in range(N_CALIB)]
    return [("causal", t) for t in causal] + [("calib", t) for t in calib]


def dispatch(unit):
    tag, payload = unit
    return causal_worker(payload) if tag == "causal" else calib_worker(payload)


def main():
    units = build_tasks()
    print("total units=%d (causal=%d calib=%d)"
          % (len(units), 4 * len(CLIENTS) * len(SEEDS), 2 * N_CALIB),
          flush=True)
    with Pool(24) as pool:
        nested = pool.map(dispatch, units, chunksize=1)
    out = pd.DataFrame([r for unit in nested for r in unit])
    out.to_csv("gate_align_check.csv", index=False)

    causal = out[out.part == "causal"]
    print("\n=== causal: adaptive vs phase_oracle equality and means ===")
    cs = causal.groupby(["r", "method"]).agg(
        TPR=("TPR", "mean"), FDR=("FDR", "mean"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        SHD=("SHD", "mean"), SHD_max=("SHD", "max")).round(3)
    print(cs.to_string())

    calib = out[out.part == "calib"]
    print("\n=== gate type-I calibration (nominal alpha=0.01) ===")
    for kind, g in calib.groupby("kind"):
        realizations = len(g)
        passed = (g.columns_passed > 0).sum()
        col_rate = g.columns_passed.sum() / (realizations * len(COLS))
        print(f"{kind:6s}: realizations with any pass = {passed}/{realizations} "
              f"({passed/realizations:.3f}); per-column pass rate = {col_rate:.4f}")
    print("\nsaved gate_align_check.csv")


if __name__ == "__main__":
    main()
