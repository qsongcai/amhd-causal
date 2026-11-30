"""Real-data qualitative check on UCI Bike Sharing (no ground-truth DAG).

Splits the hourly series into contiguous windows, independently decomposes and
runs PCMCI+ (ParCorr) in each, then reports each edge's window selection
frequency for the multi-harmonic adaptive method and for raw. Also checks the
weather-to-rental domain directions. Plausibility and reproducibility only.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from methods import discover
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "bike_real", "hour.csv")
BIKE = ["temp", "hum", "windspeed", "weathersit", "casual", "registered"]
WINDOW = 2000
N_WIN = 8


def load():
    return pd.read_csv(PATH)[BIKE]


def job(args):
    win_id, method, start = args
    df = load()
    sub = df.iloc[start:start + WINDOW]
    if method == "raw":
        data = np.column_stack(
            [(sub[c].to_numpy(float) - sub[c].mean()) for c in BIKE])
    else:
        data = S.semi_adaptive_matrix(sub, BIKE, gate_harm=3,
                                      seed=200 + win_id, K=100)
    edges = discover(data, BIKE, "parcorr", tau_max=2,
                     pc_alpha=0.05, workers=1)
    return win_id, method, sorted(str(e) for e in edges)


def main():
    starts = [k * WINDOW for k in range(N_WIN)]
    tasks = [(k, m, s) for k, s in enumerate(starts)
             for m in ("raw", "multiharm_adaptive")]
    results = {m: [None] * N_WIN for m in ("raw", "multiharm_adaptive")}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for win_id, method, edges in ex.map(job, tasks):
            results[method][win_id] = edges

    with open(os.path.join(HERE, "bike_window_edges.json"), "w") as f:
        json.dump(results, f, indent=1)

    for method in ("raw", "multiharm_adaptive"):
        freq = {}
        for edges in results[method]:
            for e in edges:
                freq[e] = freq.get(e, 0) + 1
        rows = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
        print("\n===== %s : edge window frequency (out of %d) ====="
              % (method, N_WIN))
        for e, c in rows:
            print("  %-44s %2d  %s" % (e, c, "#" * c))
        sizes = [len(e) for e in results[method]]
        print("  edges per window:", sizes, "mean=%.1f" % np.mean(sizes))

    # weather -> rental domain directions
    print("\n===== weather -> rental direction check (window frequency) =====")
    def has(method, src, lag, tgt):
        token = "('%s_lag%d', '%s_lag0')" % (src, lag, tgt)
        return sum(1 for edges in results[method] if token in edges)
    weather = ["temp", "hum", "windspeed", "weathersit"]
    rentals = ["casual", "registered"]
    print("  %-26s %6s %10s" % ("link", "raw", "adaptive"))
    for w in weather:
        for r in rentals:
            for lag in (0, 1):
                print("  %-26s %6d %10d" %
                      ("%s_l%d->%s" % (w, lag, r),
                       has("raw", w, lag, r),
                       has("multiharm_adaptive", w, lag, r)))


if __name__ == "__main__":
    main()
