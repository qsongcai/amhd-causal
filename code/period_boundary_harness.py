"""GPU period-boundary harness (package 3).

Sweeps the seasonal period to locate the smallest period at which the gated
multi-harmonic decomposition still gives reliable PCMCI graphs, and quantifies
the Nyquist boundary H <= p//2 as an operating range.

All four seasonal variables share the tested period p so the per-period sample
count is the isolated factor; the non-sinusoidal real electricity shape is held
fixed and resampled at the chirp phase. x4/x5 stay non-seasonal. Drift is fixed
at the production setting r=0.5, q=2, n=1000.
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
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
_raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()

N, R, Q = 1000, 0.5, 2.0
CLIENTS = ("100", "200")
SEEDS = tuple(range(45, 60))
# Dense at the short-period end where the break is expected, sparse once stable.
PERIODS = (8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 30)


def get_components(client):
    return ELEC[f"shape{client}"], ELEC[f"innov{client}"]


def make_uniform_period(p, shape, pool, seed):
    """Six-variable semi data where every seasonal variable has period p."""
    rng = np.random.RandomState(seed)
    t = np.arange(N)
    w = [S.bootstrap_innovations(pool, N, rng) for _ in range(6)]
    chain = S.causal_chain(w, N)
    out = {}
    for k, col in enumerate(COLS):
        e = chain[k]
        if BASE_PERIODS[col] is None:
            out[col] = 10 + (0.15 * t if col == "x4" else 0) + e
        else:
            phase = chirp_phase(p, R, Q, N)
            u = phase / (2 * np.pi)
            out[col] = 10 + S.real_shape_value(shape, u) + e
    return pd.DataFrame(out)


def residual_matrix(df, p, shape, kind):
    """Build the residual matrix for one of the four oracle levels."""
    out = []
    phase = chirp_phase(p, R, Q, N)
    for col in COLS:
        y = df[col].to_numpy(float)
        if BASE_PERIODS[col] is None:
            out.append(_detrend(y)[1])
            continue
        if kind == "shape_oracle":
            u = phase / (2 * np.pi)
            true_season = S.real_shape_value(shape, u)
            out.append(_detrend(y - true_season)[1])
        elif kind == "phase_oracle_cvH":
            H, _ = S.cv_h_given_phase(y, phase, p)
            D = S.multi_design(phase, H)
            b, *_ = np.linalg.lstsq(D, y, rcond=None)
            out.append(y - D @ b)
        elif kind == "multiharm_oracle_H3":
            out.append(S.oracle_resid(y, p, R, Q, 3))
    return np.column_stack(out)


def worker(task):
    p, seed, client = task
    shape, pool = get_components(client)
    df = make_uniform_period(p, shape, pool, seed)
    mats = {
        "shape_oracle": residual_matrix(df, p, shape, "shape_oracle"),
        "phase_oracle_cvH": residual_matrix(df, p, shape, "phase_oracle_cvH"),
        "multiharm_oracle_H3": residual_matrix(df, p, shape,
                                               "multiharm_oracle_H3"),
        "multiharm_adaptive": S.semi_adaptive_matrix(
            df, COLS, gate_harm=3, seed=seed * 13, K=100),
    }
    rows = []
    for method, data in mats.items():
        tpr, fdr, shd = metrics(discover(data, COLS, "parcorr"), GT6)
        rows.append({"p": p, "seed": seed, "client": client,
                     "method": method, "TPR": tpr, "FDR": fdr, "SHD": shd})
    return rows


def build_tasks():
    return [(p, s, c) for p in PERIODS
            for c in CLIENTS for s in SEEDS]


def main():
    tasks = build_tasks()
    print("total units=%d" % len(tasks), flush=True)
    with Pool(24) as pool:
        nested = pool.map(worker, tasks, chunksize=1)
    out = pd.DataFrame([r for unit in nested for r in unit])
    out.to_csv("period_boundary.csv", index=False)

    summ = out.groupby(["p", "method"]).agg(
        TPR=("TPR", "mean"), FDR=("FDR", "mean"),
        FDR_p50=("FDR", "median"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        FDR_max=("FDR", "max"), SHD=("SHD", "mean"),
        SHD_max=("SHD", "max")).round(3)
    print(summ.to_string())
    print("\nsaved period_boundary.csv")


if __name__ == "__main__":
    main()
