"""P1 gate calibration: empirical size under no seasonality and power under a
controlled seasonal signal (review points 7 and 8, stop-loss R4).

The gate is the phase-randomized surrogate test embedded in the adaptive
decomposition. We evaluate it on controlled univariate series so that the
autocorrelation and seasonal amplitude are explicit. Each independent repeat
records whether the gate opens (rejects the no-seasonality null) and its
p-value. The empirical size should stay near the nominal alpha of 0.01; the
R4 stop-loss triggers at 0.03.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
_DCD_SRC = os.path.abspath(os.path.join(_HERE, "..", "DCD", "src"))
if _DCD_SRC not in sys.path:
    sys.path.insert(0, _DCD_SRC)

from adaptive_chirp import _detrend, _phase_surrogates
import semi_synthetic as S
from nonlinear_chirp_fit import chirp_phase

ALPHA = 0.01
K = 100
GATE_HARM = 3
OUT_CSV = "p1_gate.csv"


def gate_decision(y, seed, K=K, alpha=ALPHA):
    """Return (gate_open, pvalue) for one series without running fine fit."""
    y = np.asarray(y, float)
    _, z = _detrend(y)
    rng = np.random.RandomState(seed)
    real_expl = S.multi_harmonic_explained(y, GATE_HARM)
    null = np.array([S.multi_harmonic_explained(s, GATE_HARM)
                     for s in _phase_surrogates(z, K, rng)])
    pval = (1 + np.sum(null >= real_expl)) / (K + 1)
    return int(pval < alpha), float(pval)


def _ar1(n, ar, rng):
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = ar * x[t - 1] + e[t]
    return x


def _seasonal(n, amp, r, rng, ar=.5):
    noise = _ar1(n, ar, rng)
    phase = chirp_phase(30.0, r, 1.0, n)
    signal = amp * np.sin(np.asarray(phase))
    return signal + noise


def worker(task):
    kind, n, ar, amp, r, rep = task
    rng = np.random.RandomState(100000 + rep * 7 + n)
    if kind == "size":
        y = _ar1(n, ar, rng)
    else:
        y = _seasonal(n, amp, r, rng)
    opened, pval = gate_decision(y, seed=rep)
    return {"kind": kind, "n": n, "ar": ar, "amp": amp, "r": r,
            "rep": rep, "opened": opened, "pval": round(pval, 4)}


def build_tasks():
    tasks = []
    size_rep = int(os.environ.get("SIZE_REP", "200"))
    power_rep = int(os.environ.get("POWER_REP", "100"))
    # Size: AR(1) with no seasonality, four persistence levels and three n.
    for n in (500, 1000, 2000):
        for ar in (.3, .5, .7, .9):
            tasks += [("size", n, ar, 0.0, 0.0, rep)
                      for rep in range(size_rep)]
    # Power: controlled seasonal amplitude and drift.
    for n in (500, 1000, 2000):
        for amp in (.2, .5, .8, 1.0, 1.5):
            for r in (0.0, .5, 1.0):
                tasks += [("power", n, .5, amp, r, rep)
                          for rep in range(power_rep)]
    return tasks


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "28"))
    tasks = build_tasks()
    print("total repeats=%d workers=%d" % (len(tasks), n_workers), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    header, done = True, 0
    with Pool(n_workers) as pool:
        for row in pool.imap_unordered(worker, tasks):
            pd.DataFrame([row]).to_csv(OUT_CSV, mode="a", header=header,
                                       index=False)
            header = False
            done += 1
            if done % 200 == 0 or done == len(tasks):
                print("repeat %d/%d written" % (done, len(tasks)), flush=True)

    out = pd.read_csv(OUT_CSV)
    size = out[out.kind == "size"].groupby(["n", "ar"]).opened.mean()
    print("\nempirical size:\n", size.round(3).to_string())
    power = out[out.kind == "power"].groupby(
        ["n", "amp", "r"]).opened.mean()
    print("\nempirical power:\n", power.round(3).to_string())
    print("\nsaved", OUT_CSV)


if __name__ == "__main__":
    main()
