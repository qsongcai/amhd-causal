"""Sample-size sweep for the large-sample CI diagnostic.

On the same d=12 base system used by the n=10000 diagnostic, this script
records FDR and TPR for the un-decomposed and adaptive pipelines across
n = 1000, 3000, 10000, 30000. It tests the claim that the un-decomposed FDR is
a sample-size-independent plateau while adaptive pre-decomposition stays low.
Fewer seeds are used at the largest sizes because each PCMCI+ run is expensive.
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

import scale_dgp
from methods import discover, metrics
from adaptive_chirp import _detrend
import semi_synthetic as S

# n mapped to the number of independent seeds.
N_SEED = {1000: 20, 3000: 20, 10000: 10, 30000: 3}
UNIT_TIMEOUT = 1800
OUT_CSV = "p1_nsweep.csv"


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def worker(task):
    n, seed = task
    raw = np.load(os.path.join(_HERE, "elec_components.npz"))
    shape, pool = raw["shape100"], raw["innov100"]
    raw.close()
    df, gt, meta = scale_dgp.make_scale_data(
        12, n, shape, pool, seed=seed, r=.5, q=2.0,
        n_latent=0, p_cont=.10)
    cols = list(df.columns)

    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(UNIT_TIMEOUT)
    rows = []
    try:
        detrend_mat = np.column_stack(
            [_detrend(df[c].to_numpy(float))[1] for c in cols])
        adaptive_mat = S.semi_adaptive_matrix(
            df, cols, gate_harm=3, seed=seed * 13, K=100)
        for mname, mat in (("detrend", detrend_mat),
                           ("adaptive", adaptive_mat)):
            edges = discover(mat, cols, "parcorr", tau_max=2,
                             pc_alpha=.05, max_conds=4)
            tpr, fdr, shd = metrics(edges, gt)
            rows.append({"n": n, "seed": seed, "method": mname,
                         "TPR": tpr, "FDR": fdr, "SHD": shd,
                         "timed_out": 0})
        signal.alarm(0)
    except _Timeout:
        signal.alarm(0)
        for mname in ("detrend", "adaptive"):
            rows.append({"n": n, "seed": seed, "method": mname,
                         "TPR": np.nan, "FDR": np.nan, "SHD": np.nan,
                         "timed_out": 1})
    return rows


def build_tasks():
    return [(n, s) for n, k in N_SEED.items() for s in range(k)]


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "32"))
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
            print("unit %d/%d done" % (done, len(tasks)), flush=True)

    df = pd.read_csv(OUT_CSV)
    summ = df.groupby(["n", "method"]).agg(
        FDR_mean=("FDR", "mean"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        TPR_mean=("TPR", "mean"),
        timeouts=("timed_out", "sum")).round(3)
    print("\n", summ.to_string())
    print("\nsaved", OUT_CSV)


if __name__ == "__main__":
    main()
