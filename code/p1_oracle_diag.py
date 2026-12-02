"""P1 population-CI diagnostic for E9: locate the conditions under which the
bounded PCMCI+ skeleton cannot be sparsified, replacing generic pathology
language with concrete configuration-level results.

A large sample (n=10000) approximates the population conditional-independence
oracle. We sweep the contemporaneous edge density p_cont, the significance
level pc_alpha, the condition-cardinality cap, and the latent count, and record
TPR/FDR together with a timeout flag. The d=12 system gets the full sweep;
d=16 and d=20 are checked at a representative configuration.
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

from scale_dgp import make_scale_data
from methods import discover, metrics

N = 10000
PCMCI_TIMEOUT = 300
OUT_CSV = "p1_oracle_e9.csv"


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _Timeout()


def _load_elec():
    raw = np.load(os.path.join(_HERE, "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    return elec


def worker(task):
    d, n_latent, p_cont, pc_alpha, max_conds, seed = task
    elec = _load_elec()
    shape, pool = elec["shape100"], elec["innov100"]
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=.5,
                                   q=2.0, n_latent=n_latent, p_cont=p_cont)
    cols = list(df.columns)
    data = df.to_numpy()

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(PCMCI_TIMEOUT)
    t0 = time.time()
    try:
        edges = discover(data, cols, "parcorr", tau_max=2,
                         pc_alpha=pc_alpha, max_conds=max_conds)
        wall = time.time() - t0
        signal.alarm(0)
        tpr, fdr, shd = metrics(edges, gt)
        timed_out = 0
    except _Timeout:
        signal.alarm(0)
        tpr, fdr, shd, wall = np.nan, np.nan, np.nan, PCMCI_TIMEOUT
        timed_out = 1
    return {"d": d, "n_latent": n_latent, "p_cont": p_cont,
            "pc_alpha": pc_alpha,
            "max_conds": ("none" if max_conds is None else max_conds),
            "seed": seed, "TPR": tpr, "FDR": fdr, "SHD": shd,
            "timed_out": timed_out, "n_gt": len(gt),
            "pcmci_s": round(wall, 2)}


def build_tasks():
    tasks = []
    # Full sweep on d=12.
    for n_latent in (0, 2, 4):
        for p_cont in (.06, .10, .15):
            for pc_alpha in (.01, .05, .1):
                for max_conds in (3, 4, 5, None):
                    tasks.append((12, n_latent, p_cont, pc_alpha,
                                  max_conds, 45))
    # Representative points on d=16 and d=20.
    for d in (16, 20):
        for n_latent in (0, 2):
            tasks.append((d, n_latent, .10, .05, 4, 45))
    return tasks


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "24"))
    tasks = build_tasks()
    print("total configs=%d workers=%d" % (len(tasks), n_workers), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    header, done = True, 0
    with Pool(n_workers) as pool:
        for row in pool.imap_unordered(worker, tasks):
            pd.DataFrame([row]).to_csv(OUT_CSV, mode="a", header=header,
                                       index=False)
            header = False
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print("config %d/%d written" % (done, len(tasks)), flush=True)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
