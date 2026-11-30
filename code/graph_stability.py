"""Cross-site graph stability on real data (core 6 vars, no DAG).

Each (site, method) pair is an independent PCMCI+ (ParCorr) job in a process
pool. Per method we report edge count, self-lag fraction, and pairwise Jaccard
agreement across the 12 sites. Stability evidence, not accuracy.
"""
from __future__ import annotations

import itertools
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from real_data import load_site, site_files, NUMERIC
from methods import discover
from spectral import spectral_period
from methods import harmonic_residual

METHODS = ["raw", "spectral", "multi_24_365"]
CORE = ["PM2.5", "NO2", "O3", "TEMP", "PRES", "WSPM"]


def multi_resid(x, periods):
    t = np.arange(len(x))
    design = [np.ones_like(t), t]
    for p in periods:
        design += [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
    design = np.column_stack(design)
    beta, _, _, _ = np.linalg.lstsq(design, x, rcond=None)
    return x - design @ beta


def residual_matrix(df, method):
    cols = []
    for col in CORE:
        x = df[col].values.astype(float)
        if method == "raw":
            cols.append(x - x.mean())
        elif method == "spectral":
            cols.append(harmonic_residual(x, spectral_period(x)))
        elif method == "multi_24_365":
            cols.append(multi_resid(x, [24, 8766]))
    return np.column_stack(cols)


def job(args):
    path, method = args
    df, station = load_site(path)
    data = residual_matrix(df, method)
    edges = discover(data, CORE, "parcorr", tau_max=2,
                     pc_alpha=0.05, workers=1)
    return station, method, sorted(edges)


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def is_self_lag(t):
    return t[0].split("_lag")[0] == t[1].split("_lag")[0]


def main(root):
    paths = site_files(root)
    stations = [load_site(p)[1] for p in paths]
    tasks = [(p, m) for p in paths for m in METHODS]
    from concurrent.futures import ProcessPoolExecutor

    results = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for station, method, edges in ex.map(job, tasks):
            results[(station, method)] = edges

    dump = {m: {s: results[(s, m)] for s in stations} for m in METHODS}
    with open("graph_stability_edges.json", "w") as f:
        json.dump(dump, f, indent=1)

    for m in METHODS:
        g = {s: results[(s, m)] for s in stations}
        sizes = [len(e) for e in g.values()]
        self_lag = [float(np.mean([is_self_lag(t) for t in e]))
                    if e else 0.0 for e in g.values()]
        pairs = [jaccard(g[a], g[b])
                 for a, b in itertools.combinations(stations, 2)]
        print("=== %s ===" % m)
        print(" edges mean=%.1f (range %d-%d), self-lag frac=%.2f, "
              "Jaccard mean=%.3f min=%.3f p10=%.3f"
              % (np.mean(sizes), min(sizes), max(sizes),
                 np.mean(self_lag), np.mean(pairs), np.min(pairs),
                 np.percentile(pairs, 10)))
        print(" per-site edges:",
              ", ".join("%s=%d" % (s[:4], len(g[s])) for s in stations))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
