"""Full-variable causal graphs across 12 sites, including the wind direction.

The 16-point compass variable ``wd`` is circular, so it is encoded by sine and
cosine of its bearing. This preserves directional continuity (N and NNW are
close) instead of treating the labels as unrelated categories. The full set
then contains 11 numeric variables and two encoded wind components.

There is no ground-truth DAG, so we report edge counts, self-loop fractions,
and cross-site Jaccard agreement under PCMCI+ with ParCorr, together with a
small set of domain direction checks. These are robustness and plausibility
evidence, not graph-accuracy claims.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from multiprocessing import Pool

from real_data import site_files, NUMERIC
from real_seasonal_12sites import multi_resid
from methods import discover

# Clockwise from north, 22.5 degree steps.
DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
DIR_ANGLE = {d: 2.0 * np.pi * k / 16.0 for k, d in enumerate(DIRS)}

WIND_COLS = ["wd_sin", "wd_cos"]
FULL_COLS = NUMERIC + WIND_COLS

# Domain direction checks: a source that should be able to drive a target.
DOMAIN_CHECKS = [
    ("TEMP", "O3"),      # temperature drives ozone formation
    ("WSPM", "PM2.5"),   # wind speed governs pollutant dispersion
    ("PRES", "PM2.5"),   # pressure relates to stagnation and accumulation
    ("wd_sin", "PM2.5"),  # wind direction affects advection
    ("wd_cos", "PM2.5"),
]


def encode_wd(wd):
    wd = wd.ffill().bfill()
    angle = wd.map(DIR_ANGLE)
    return np.sin(angle).values, np.cos(angle).values


def load_full(path):
    raw = pd.read_csv(path)
    df = raw[NUMERIC].copy()
    df = df.interpolate(method="linear", limit_direction="both")
    df = df.bfill().ffill()
    df["wd_sin"], df["wd_cos"] = encode_wd(raw["wd"])
    return df[FULL_COLS], raw["station"].iloc[0]


def decompose(df, method):
    if method == "raw":
        return df - df.mean()
    if method == "multi":
        out = {}
        for col in df.columns:
            out[col] = multi_resid(df[col].values.astype(float), [24, 8766])
        return pd.DataFrame(out, columns=df.columns)
    raise ValueError(method)


def worker(args):
    path, method = args
    df, station = load_full(path)
    data = decompose(df, method)
    cols = list(data.columns)
    edges = discover(data.values, cols, "parcorr",
                     tau_max=2, pc_alpha=0.05, workers=1)
    self_loops = sum(1 for a, b in edges
                     if a.split("_lag")[0] == b.split("_lag")[0])
    return {"station": station, "method": method,
            "edges": sorted(edges), "n_edges": len(edges),
            "n_self": self_loops}


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def domain_hits(edges):
    edge_set = set(edges)
    hits = {}
    for src, tgt in DOMAIN_CHECKS:
        present = any(a == f"{src}_lag{lag}" and b == f"{tgt}_lag0"
                      for a, b in edge_set for lag in (1, 2))
        reverse = any(a == f"{tgt}_lag{lag}" and b == f"{src}_lag0"
                      for a, b in edge_set for lag in (1, 2))
        hits[f"{src}->{tgt}"] = (int(present), int(reverse))
    return hits


def main(root):
    jobs = [(p, m) for p in site_files(root) for m in ("raw", "multi")]
    with Pool(12) as pool:
        results = pool.map(worker, jobs)

    with open("full11var_edges.json", "w") as fh:
        json.dump(results, fh, indent=1)

    rows = []
    for method in ("raw", "multi"):
        units = [r for r in results if r["method"] == method]
        print("\n=== method %s ===" % method)
        for r in units:
            print("%-14s edges=%2d self-loops=%2d"
                  % (r["station"], r["n_edges"], r["n_self"]))
        edge_sets = [set(r["edges"]) for r in units]
        pair = [jaccard(edge_sets[i], edge_sets[j])
                for i in range(len(edge_sets))
                for j in range(i + 1, len(edge_sets))]
        print("edges mean=%.1f range=%d-%d"
              % (np.mean([r["n_edges"] for r in units]),
                 min(r["n_edges"] for r in units),
                 max(r["n_edges"] for r in units)))
        print("cross-site Jaccard mean=%.3f p10=%.3f min=%.3f"
              % (np.mean(pair), np.quantile(pair, 0.1), np.min(pair)))

        # Aggregate domain checks across sites.
        agg = {}
        for r in units:
            for k, (fwd, rev) in domain_hits(r["edges"]).items():
                agg.setdefault(k, [0, 0])
                agg[k][0] += fwd
                agg[k][1] += rev
        print("domain checks (sites with forward / reverse edge, out of 12):")
        for k, v in sorted(agg.items()):
            print("  %-16s %d / %d" % (k, v[0], v[1]))
        rows.append((method, np.mean(pair), np.min(pair)))

    pd.DataFrame(rows, columns=["method", "jaccard_mean",
                                "jaccard_min"]).to_csv(
        "full11var_summary.csv", index=False)
    print("\nsaved full11var_edges.json and full11var_summary.csv")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
