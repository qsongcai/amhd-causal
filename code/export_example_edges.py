"""Export the edge sets of one representative run for the graph-comparison figure."""

import os
import json

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, BASE_PERIODS
from methods import harmonic_matrix, discover, metrics
from adaptive_chirp import adaptive_chirp_matrix
from s2_chirp_diagnose import chirp_oracle_resid
from chirp import _detrend

N, RATE, SEED = 1000, 0.5, 45
df, gt, _ = STRESS_FUNCS["S2_drifting"](N, SEED, strength=RATE)


def oracle_matrix(frame, rate):
    out = []
    for col in COLS:
        y = np.asarray(frame[col], dtype=float)
        p0t = BASE_PERIODS[col]
        if p0t is None:
            out.append(_detrend(y))
        else:
            out.append(chirp_oracle_resid(y, p0t, rate))
    return np.column_stack(out)


mats = {
    "dcd": harmonic_matrix(df, COLS, "harmonic_auto", BASE_PERIODS),
    "adaptive": adaptive_chirp_matrix(df, COLS, seed=SEED * 13, K=100),
    "oracle": oracle_matrix(df, RATE),
}

result = {"gt": [list(e) for e in gt], "methods": {}}
for name, data in mats.items():
    edges = discover(data, COLS, "parcorr")
    tpr, fdr, shd = metrics(edges, gt)
    result["methods"][name] = {
        "edges": sorted(map(list, edges)),
        "tpr": tpr, "fdr": fdr, "shd": shd}
    print("%-9s edges=%2d TPR=%.2f FDR=%.2f SHD=%d"
          % (name, len(edges), tpr, fdr, shd))

with open("example_edges.json", "w") as fh:
    json.dump(result, fh, indent=1)
print("saved example_edges.json; GT edges:", len(gt))
