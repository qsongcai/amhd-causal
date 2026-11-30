"""Real-data qualitative check on PRSA Aotizhongxin (no ground-truth DAG).

Splits the series into contiguous windows, independently decomposes and runs
PCMCI+ (ParCorr) in each, then reports each edge's window selection frequency
for the multi-harmonic adaptive method and for raw (no decomposition). Also
checks domain-expected directions. Plausibility and reproducibility, not truth.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from real_data import load_site
from methods import discover
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "prsa_real",
                    "PRSA_Data_Aotizhongxin_20130301-20170228.csv")
CORE = ["PM2.5", "NO2", "O3", "TEMP", "PRES", "WSPM"]
WINDOW = 4000
N_WIN = 8


def job(args):
    win_id, method, start = args
    df, _ = load_site(PATH)
    sub = df.iloc[start:start + WINDOW]
    if method == "raw":
        data = np.column_stack(
            [(sub[c].to_numpy(float) - sub[c].mean()) for c in CORE])
    else:
        data = S.semi_adaptive_matrix(sub, CORE, gate_harm=3,
                                      seed=100 + win_id, K=100)
    edges = discover(data, CORE, "parcorr", tau_max=2,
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

    with open(os.path.join(HERE, "prsa_window_edges.json"), "w") as f:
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

    # domain-expected direction check
    print("\n===== domain direction check (window frequency) =====")
    def has(method, src, lag, tgt):
        token = "('%s_lag%d', '%s_lag0')" % (src, lag, tgt)
        return sum(1 for edges in results[method] if token in edges)
    domain = [("TEMP", 0, "O3"), ("TEMP", 1, "O3"),
              ("WSPM", 0, "PM2.5"), ("WSPM", 1, "PM2.5"),
              ("PRES", 0, "PM2.5"), ("PRES", 1, "PM2.5"),
              ("NO2", 1, "O3"), ("NO2", 0, "O3")]
    print("  %-18s %6s %10s" % ("link", "raw", "adaptive"))
    for src, lag, tgt in domain:
        print("  %-18s %6d %10d" %
              ("%s_l%d->%s" % (src, lag, tgt),
               has("raw", src, lag, tgt),
               has("multiharm_adaptive", src, lag, tgt)))


if __name__ == "__main__":
    main()
