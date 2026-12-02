"""P1 core harness for the d=6 seasonal stress experiments (E1, E3, E4, E5).

Each unit builds several residual matrices on the same generated data and
evaluates them with PCMCI+ (ParCorr). Decomposition and PCMCI wall times are
recorded separately. Every finished unit is appended to the CSV immediately.

The synthetic Gaussian core and sinusoidal seasonal components keep the run
self-contained and reproducible. The strict shape oracle projects off the true
seasonal component exposed by the DGP metadata.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool

# Locate the DCD package checked out alongside the harness directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
_DCD_SRC = os.path.abspath(os.path.join(_HERE, "..", "DCD", "src"))
if _DCD_SRC not in sys.path:
    sys.path.insert(0, _DCD_SRC)

from methods import discover, metrics
from adaptive_chirp import _detrend
import p1_dgp as P
import semi_synthetic as S

TAU_MAX = 2
PC_ALPHA = 0.05
MAX_CONDS = 4
OUT_CSV = "p1_core.csv"


def detrend_mat(df, cols):
    return np.column_stack([_detrend(df[c].to_numpy(float))[1] for c in cols])


def shape_oracle_mat(df, cols, season):
    out = []
    for j, c in enumerate(cols):
        y = df[c].to_numpy(float)
        if season[j] is None:
            out.append(_detrend(y)[1])
        else:
            out.append(_detrend(y - season[j])[1])
    return np.column_stack(out)


def phase_oracle_mat(df, cols):
    """E1 only: true off-grid phase supplied, harmonic order chosen by CV."""
    out = []
    for j, c in enumerate(cols):
        y = df[c].to_numpy(float)
        base = P.BASE_PERIODS[c]
        if base is None:
            out.append(_detrend(y)[1])
        else:
            p0 = P.OFFGRID_P[base]
            out.append(S.phase_oracle_cvH_resid(y, p0, P.OFFGRID_R[0],
                                                 P.OFFGRID_Q[0]))
    return np.column_stack(out)


def _score(mat, gt, cols):
    t0 = time.time()
    edges = discover(mat, cols, "parcorr", tau_max=TAU_MAX,
                     pc_alpha=PC_ALPHA, max_conds=MAX_CONDS)
    pcmci_s = time.time() - t0
    tpr, fdr, shd = metrics(edges, gt)
    return tpr, fdr, shd, pcmci_s


def worker(task):
    experiment, design, n, seed = task
    df, meta = P.P1_FUNCS[design](n, seed=seed, gaussian=True)
    cols = list(df.columns)
    gt = meta["gt"]
    season = meta["season"]

    method_names = ["detrend", "adaptive", "shape_oracle"]
    if design == "E1_offgrid":
        method_names = ["detrend", "adaptive", "phase_oracle", "shape_oracle"]

    rows = []
    for mname in method_names:
        t0 = time.time()
        if mname == "detrend":
            mat = detrend_mat(df, cols)
        elif mname == "adaptive":
            mat, params = S.semi_adaptive_matrix(
                df, cols, gate_harm=3, seed=seed * 13, K=100,
                return_params=True)
        elif mname == "shape_oracle":
            mat = shape_oracle_mat(df, cols, season)
        elif mname == "phase_oracle":
            mat = phase_oracle_mat(df, cols)
        decomp_s = time.time() - t0

        tpr, fdr, shd, pcmci_s = _score(mat, gt, cols)
        row = {"experiment": experiment, "design": design, "n": n,
               "seed": seed, "method": mname, "TPR": tpr, "FDR": fdr,
               "SHD": shd, "n_gt": len(gt), "decomp_s": round(decomp_s, 2),
               "pcmci_s": round(pcmci_s, 2)}
        rows.append(row)
    return rows


def build_tasks():
    tasks = []
    # E1: off-grid continuous phase, 100 seeds.
    tasks += [("E1", "E1_offgrid", 1000, s) for s in range(100)]
    # E3: three non-chirp / discontinuity designs, 100 seeds each.
    for design in ("E3_piecewise", "E3_phase_jump", "E3_nonmonotone"):
        tasks += [("E3", design, 1000, s) for s in range(100)]
    # E4: time-varying amplitude and waveform, 50 seeds each.
    for design in ("E4_amplitude", "E4_waveform"):
        tasks += [("E4", design, 1000, s) for s in range(50)]
    # E5: common and near common frequency, 100 seeds each.
    for design in ("E5_common", "E5_near"):
        tasks += [("E5", design, 1000, s) for s in range(100)]
    return tasks


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "28"))
    tasks = build_tasks()
    print("total units=%d workers=%d" % (len(tasks), n_workers), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    header, done = True, 0
    with Pool(n_workers) as pool:
        for nested in pool.imap_unordered(worker, tasks):
            pd.DataFrame(nested).to_csv(OUT_CSV, mode="a", header=header,
                                        index=False)
            header = False
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print("unit %d/%d written" % (done, len(tasks)), flush=True)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
