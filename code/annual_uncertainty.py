"""Finite-sample uncertainty of the annual component under only four cycles.

Each site spans four years, so the annual harmonic is identified from just
four repetitions. We quantify this directly by estimating the annual amplitude
with a design that also removes the linear trend and the daily cycle, and then
reconstructing its sampling distribution with a stationary block bootstrap
that preserves the autocorrelation. Confidence intervals are reported rather
than a single point estimate, and wide intervals are expected at four cycles.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from real_data import load_site, site_files, NUMERIC

YEAR = 8766
DAY = 24
B = 300
MEAN_BLOCK = 30 * 24  # one month, in hours


def design(n):
    t = np.arange(n)
    cols = [np.ones(n), t,
            np.sin(2 * np.pi * t / DAY), np.cos(2 * np.pi * t / DAY),
            np.sin(2 * np.pi * t / YEAR), np.cos(2 * np.pi * t / YEAR)]
    return np.column_stack(cols)


def annual_amplitude(y, X):
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return np.hypot(beta[4], beta[5])


def sbb_index(n, rng):
    idx = []
    while len(idx) < n:
        start = rng.randint(n)
        length = rng.geometric(1.0 / MEAN_BLOCK)
        idx.extend((start + k) % n for k in range(length))
    return idx[:n]


def worker(path):
    df, station = load_site(path)
    n = len(df)
    X = design(n)
    rng = np.random.RandomState(20261127)
    boot_index = [sbb_index(n, rng) for _ in range(B)]

    out = {"station": station}
    for col in NUMERIC:
        y = df[col].values.astype(float)
        point = annual_amplitude(y, X)
        boots = np.array([annual_amplitude(y[ix], X[ix]) for ix in boot_index])
        out[col] = (point,
                    np.quantile(boots, 0.025),
                    np.quantile(boots, 0.975),
                    np.quantile(boots, 0.975) - np.quantile(boots, 0.025))
    return out


def main(root):
    rows = [worker(p) for p in site_files(root)]
    table = []
    for r in rows:
        for col in NUMERIC:
            point, lo, hi, width = r[col]
            table.append({"station": r["station"], "variable": col,
                          "annual_amp": point, "ci_low": lo,
                          "ci_high": hi, "ci_width": width})
    df = pd.DataFrame(table)
    df.to_csv("annual_uncertainty.csv", index=False)

    # Aggregate across sites for a compact reading.
    print("annual amplitude, median across 12 sites, with median 95% CI width")
    summary = df.groupby("variable").agg(
        amp_median=("annual_amp", "median"),
        width_median=("ci_width", "median"),
        rel_width=("ci_width", lambda w: np.median(w)),
    )
    for col, r in summary.sort_values("amp_median", ascending=False).iterrows():
        print("%-8s amp=%8.2f median CI width=%8.2f (width/amp=%.2f)"
              % (col, r["amp_median"], r["width_median"],
                 r["width_median"] / r["amp_median"] if r["amp_median"] else np.nan))
    print("\nsaved annual_uncertainty.csv")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
