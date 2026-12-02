"""P1 scale harness for E8: latent-confounding robustness with PCMCI+ and
LPCMCI on the d=12 semi-synthetic system.

Each unit builds detrend, adaptive, and shape-oracle residuals. Every residual
is scored with PCMCI+ using the unified PAG parser. On the latent-confounding
units the adaptive residual is additionally evaluated with LPCMCI, so the two
discovery algorithms are compared on identical input. LPCMCI is wall-time
bounded because its cost grows sharply with dimension.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import signal
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
_DCD_SRC = os.path.abspath(os.path.join(_HERE, "..", "DCD", "src"))
if _DCD_SRC not in sys.path:
    sys.path.insert(0, _DCD_SRC)

from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
import semi_synthetic as S
from lpcmci_wrapper import (run_lpcmci, run_pcmciplus_graph, pag_metrics)

TAU_MAX = 2
PC_ALPHA = 0.05
MAX_CONDS = 4
LPCMCI_TIMEOUT = 420
OUT_CSV = "p1_scale_e8.csv"


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _Timeout()


def _load_elec():
    raw = np.load(os.path.join(_HERE, "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    return elec


def _shape_oracle_mat(df, cols, meta, shape, n):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if j in meta["periods"]:
            p0 = meta["periods"][j]
            phase = chirp_phase(p0, .5, 2.0, n)
            true_season = S.real_shape_value(shape, phase / (2 * np.pi))
            out.append(_detrend(y - true_season)[1])
        else:
            out.append(_detrend(y)[1])
    return np.column_stack(out)


def _score_graph(graph, gt, cols):
    m = pag_metrics(graph, gt, cols, TAU_MAX)
    return {k: m[k] for k in ("adj_tpr", "adj_fdr", "arrow_recall",
                              "arrow_precision", "contemp_errors")}


def worker(task):
    d, n_latent, seed, n = task
    elec = _load_elec()
    shape, pool = elec["shape100"], elec["innov100"]
    df, gt, meta = make_scale_data(d, n, shape, pool, seed=seed, r=.5,
                                   q=2.0, n_latent=n_latent)
    cols = list(df.columns)

    t0 = time.time()
    detrend = np.column_stack([_detrend(df[c].to_numpy(float))[1]
                               for c in cols])
    t_det = time.time() - t0
    t0 = time.time()
    adaptive = S.semi_adaptive_matrix(df, cols, gate_harm=3, seed=seed * 13,
                                      K=100)
    t_adp = time.time() - t0
    t0 = time.time()
    oracle = _shape_oracle_mat(df, cols, meta, shape, n)
    t_orc = time.time() - t0

    residuals = [("detrend", detrend, t_det),
                 ("adaptive", adaptive, t_adp),
                 ("shape_oracle", oracle, t_orc)]
    rows = []
    for decomp_name, mat, decomp_s in residuals:
        t0 = time.time()
        g_pcmci = run_pcmciplus_graph(mat, cols, TAU_MAX, PC_ALPHA, MAX_CONDS)
        pcmci_s = time.time() - t0
        scores = _score_graph(g_pcmci, gt, cols)
        rows.append({"d": d, "n": n, "n_latent": n_latent, "seed": seed,
                     "decomp": decomp_name, "discoverer": "pcmciplus",
                     "timed_out": 0, "decomp_s": round(decomp_s, 2),
                     "discover_s": round(pcmci_s, 2), **scores})

    # LPCMCI on the adaptive residual for latent units, with a hard timeout.
    if n_latent > 0:
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(LPCMCI_TIMEOUT)
        try:
            t0 = time.time()
            g_lpc = run_lpcmci(adaptive, cols, TAU_MAX, PC_ALPHA)
            lpc_s = time.time() - t0
            signal.alarm(0)
            scores = _score_graph(g_lpc, gt, cols)
            rows.append({"d": d, "n": n, "n_latent": n_latent, "seed": seed,
                         "decomp": "adaptive", "discoverer": "lpcmci",
                         "timed_out": 0, "decomp_s": round(t_adp, 2),
                         "discover_s": round(lpc_s, 2), **scores})
        except _Timeout:
            signal.alarm(0)
            rows.append({"d": d, "n": n, "n_latent": n_latent, "seed": seed,
                         "decomp": "adaptive", "discoverer": "lpcmci",
                         "timed_out": 1, "decomp_s": round(t_adp, 2),
                         "discover_s": LPCMCI_TIMEOUT,
                         "adj_tpr": np.nan, "adj_fdr": np.nan,
                         "arrow_recall": np.nan, "arrow_precision": np.nan,
                         "contemp_errors": np.nan})
    return rows


def build_tasks():
    n = 1000
    seeds = tuple(range(45, 70))  # 25 units per latent level
    tasks = []
    for n_latent in (0, 2):
        tasks += [(12, n_latent, s, n) for s in seeds]
    return tasks


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "24"))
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
            print("unit %d/%d written" % (done, len(tasks)), flush=True)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
