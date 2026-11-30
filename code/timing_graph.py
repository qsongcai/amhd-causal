"""Time a single PCMCI+ job on one site to size the graph-stability run."""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from real_data import load_site, NUMERIC
from methods import discover

CORE = ["PM2.5", "NO2", "O3", "TEMP", "PRES", "WSPM"]


def main(root, site_csv):
    df, station = load_site(site_csv)
    for label, cols in [("core6", CORE), ("all11", NUMERIC)]:
        idx = [NUMERIC.index(c) for c in cols]
        data = np.column_stack(
            [df[c].values.astype(float) - df[c].mean() for c in cols]
        )
        t0 = time.time()
        edges = discover(data, cols, "parcorr", tau_max=2,
                         pc_alpha=0.05, workers=1)
        dt = time.time() - t0
        print("%s n=%d vars=%d edges=%d time=%.1fs"
              % (label, data.shape[0], len(cols), len(edges), dt),
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
