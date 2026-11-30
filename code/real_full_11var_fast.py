"""Lightweight full-variable graph check on six representative stations.

This is the fast companion to real_full_11var.py. It restricts the lag horizon
to one and selects six geographically dispersed stations, so the twelve jobs
(six stations by two decompositions) run one per worker. It returns edge counts,
cross-site Jaccard agreement, and the domain direction checks quickly, while the
full twenty-four-job run continues in the background.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from multiprocessing import Pool

from real_data import site_files
from methods import discover
from real_full_11var import (
    load_full, decompose, jaccard, domain_hits,
)

FAST_STATIONS = {
    "Aotizhongxin", "Changping", "Gucheng",
    "Huairou", "Tiantan", "Wanshouxigong",
}


def worker(path):
    df, station = load_full(path)
    out = {"station": station}
    for method in ("raw", "multi"):
        data = decompose(df, method)
        cols = list(data.columns)
        edges = discover(data.values, cols, "parcorr",
                         tau_max=1, pc_alpha=0.05, workers=1)
        self_loops = sum(1 for a, b in edges
                         if a.split("_lag")[0] == b.split("_lag")[0])
        out[method] = {"edges": sorted(edges),
                       "n_edges": len(edges),
                       "n_self": self_loops,
                       "domain": domain_hits(edges)}
    return out


def main(root):
    paths = [p for p in site_files(root)
             if any(s in p for s in FAST_STATIONS)]
    with Pool(12) as pool:
        results = pool.map(worker, paths)

    with open("full11var_fast_edges.json", "w") as fh:
        json.dump(results, fh, indent=1)

    for method in ("raw", "multi"):
        print("\n=== %s ===" % method)
        edge_sets = []
        for r in results:
            u = r[method]
            print("%-14s edges=%2d self-loops=%2d"
                  % (r["station"], u["n_edges"], u["n_self"]))
            edge_sets.append(set(u["edges"]))
        pair = [jaccard(edge_sets[i], edge_sets[j])
                for i in range(len(edge_sets))
                for j in range(i + 1, len(edge_sets))]
        print("cross-site Jaccard mean=%.3f min=%.3f"
              % (np.mean(pair), np.min(pair)))
        print("domain checks (forward / reverse, aggregated over 6 stations):")
        agg = {}
        for r in results:
            for k, (fwd, rev) in r[method]["domain"].items():
                agg.setdefault(k, [0, 0])
                agg[k][0] += fwd
                agg[k][1] += rev
        for k, v in sorted(agg.items()):
            print("  %-16s %d / %d" % (k, v[0], v[1]))

    print("\nsaved full11var_fast_edges.json")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
