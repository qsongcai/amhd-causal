"""Direct domain-direction checks without full graph discovery.

Running PCMCI+ on 13 variables is expensive because the PC skeleton explores a
combinatorial number of conditioning sets. This script instead evaluates the
specific lagged links suggested by domain knowledge, using ParCorr directly on
the named variable pairs. It returns the partial correlation, its p-value, and
the reverse-direction value, on both raw and multi-period residuals. This is a
fast plausibility check, not a graph estimate.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr

from real_data import site_files
from real_full_11var import load_full, decompose, DOMAIN_CHECKS
from real_full_11var_fast import FAST_STATIONS


def one_direction(data, cols, src, tgt, ci):
    frame = pp.DataFrame(data, var_names=cols)
    ci.set_dataframe(frame)
    # Control the target's own lag to distinguish a lagged link from inertia.
    z = [(cols.index(tgt), -1)] if tgt != src else []
    val, pval = ci.run_test(
        X=[(cols.index(src), -1)], Y=[(cols.index(tgt), 0)], Z=z)
    # Reverse link for comparison.
    valr, pvalr = ci.run_test(
        X=[(cols.index(tgt), -1)], Y=[(cols.index(src), 0)],
        Z=[(cols.index(src), -1)])
    return val, pval, valr, pvalr


def main(root):
    paths = [p for p in site_files(root)
             if any(s in p for s in FAST_STATIONS)]
    rows = []
    for path in paths:
        df, station = load_full(path)
        for method in ("raw", "multi"):
            data = decompose(df, method)
            cols = list(data.columns)
            ci = ParCorr()
            for src, tgt in DOMAIN_CHECKS:
                val, pval, valr, pvalr = one_direction(
                    data.values, cols, src, tgt, ci)
                rows.append({"station": station, "method": method,
                             "link": "%s->%s" % (src, tgt),
                             "parcorr": val, "pval": pval,
                             "reverse_pval": pvalr})
    out = pd.DataFrame(rows)
    out.to_csv("domain_direct_check.csv", index=False)

    sig = out[out.pval < 0.05]
    print("forward links significant at 0.05, count out of 6 stations")
    for method in ("raw", "multi"):
        print("\n=== %s ===" % method)
        sub = out[out.method == method]
        for link in sorted(sub.link.unique()):
            u = sub[sub.link == link]
            n_sig = int((u.pval < 0.05).sum())
            n_rev = int((u.reverse_pval < 0.05).sum())
            print("%-16s median r=%6.3f forward sig %d/6 reverse sig %d/6"
                  % (link, u.parcorr.median(), n_sig, n_rev))
    print("\nsaved domain_direct_check.csv")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
