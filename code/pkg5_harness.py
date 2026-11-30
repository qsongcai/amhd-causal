"""Package 5 full harness: nonlinear causal chain, ParCorr versus CMIknn.

The decomposition layer is unchanged from the production pipeline. This harness
only substitutes the PCMCI conditional-independence test and runs it against a
nonlinear transmission chain whose edge structure stays equal to GT6.

Each unit builds three residual matrices (detrend-only, multi-harmonic adaptive,
shape oracle) and evaluates both CI tests, so the decomposition effect and the
test effect are jointly identifiable. CMIknn uses workers=1 inside a 24-process
pool and keeps sig_samples=200 to match the smoke test.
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
from nonlinear_chirp_fit import chirp_phase
from nonlinear_chain import nonlinear_causal_chain
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()

N, R, Q = 1000, 0.5, 2.0
CLIENTS = ("100", "200")
SEEDS = tuple(range(45, 55))
SIG = 200


def make_nl(seed, client):
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    rng = np.random.RandomState(seed)
    t = np.arange(N)
    w = [S.bootstrap_innovations(pool, N, rng) for _ in range(6)]
    E = nonlinear_causal_chain(w, N, "mix")
    out = {}
    for k, col in enumerate(COLS):
        e = E[k]
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out[col] = 10 + (0.15 * t if col == "x4" else 0) + e
        else:
            phase = chirp_phase(p0, R, Q, N)
            u = phase / (2 * np.pi)
            out[col] = 10 + S.real_shape_value(shape, u) + e
    return pd.DataFrame(out), shape


def shape_oracle_mat(df, shape):
    out = []
    for col in COLS:
        y = df[col].to_numpy(float)
        p0 = BASE_PERIODS[col]
        if p0 is None:
            out.append(_detrend(y)[1])
            continue
        phase = chirp_phase(p0, R, Q, N)
        u = phase / (2 * np.pi)
        true_season = S.real_shape_value(shape, u)
        out.append(_detrend(y - true_season)[1])
    return np.column_stack(out)


def detrend_mat(df):
    return np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in COLS])


def worker(task):
    seed, client = task
    df, shape = make_nl(seed, client)
    mats = {
        "detrend_only": detrend_mat(df),
        "multiharm_adaptive": S.semi_adaptive_matrix(
            df, COLS, gate_harm=3, seed=seed * 13, K=100),
        "shape_oracle": shape_oracle_mat(df, shape),
    }
    rows = []
    for mname, data in mats.items():
        for test in ("parcorr", "cmiknn"):
            tpr, fdr, shd = metrics(
                discover(data, COLS, test, workers=1, sig_samples=SIG), GT6)
            rows.append({"seed": seed, "client": client, "matrix": mname,
                         "test": test, "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def build_tasks():
    return [(s, c) for c in CLIENTS for s in SEEDS]


def main():
    tasks = build_tasks()
    print("total units=%d" % len(tasks), flush=True)
    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=1)
    out = pd.DataFrame([r for unit in nested for r in unit])
    out.to_csv("pkg5_nonlinear.csv", index=False)

    summ = out.groupby(["matrix", "test"]).agg(
        TPR=("TPR", "mean"), FDR=("FDR", "mean"),
        FDR_p50=("FDR", "median"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        FDR_max=("FDR", "max"), SHD=("SHD", "mean"),
        SHD_max=("SHD", "max")).round(3)
    print(summ.to_string())
    print("\nsaved pkg5_nonlinear.csv")


if __name__ == "__main__":
    main()
