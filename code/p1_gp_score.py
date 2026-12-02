"""P1 GP scoring for E7: read the persisted GP-chirp residual matrices and
evaluate them with PCMCI+ in the dcd environment.

Outputs one row per GP unit with the standard TPR/FDR/SHD metrics and the
state-space success count, so the GP baseline can be compared on the same
graph metric as the decomposition methods.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import glob
import numpy as np
import pandas as pd
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
_DCD_SRC = os.path.abspath(os.path.join(_HERE, "..", "DCD", "src"))
if _DCD_SRC not in sys.path:
    sys.path.insert(0, _DCD_SRC)

from methods import discover, metrics
from stress_dgp import GT6

OUT_CSV = "p1_gp_e7.csv"


def worker(path):
    z = np.load(path, allow_pickle=True)
    cols = list(map(str, z["cols"]))
    resid = z["resid"]
    success = int(z["success"])
    base = os.path.basename(path)
    design = base.rsplit("_s", 1)[0]
    edges = discover(resid, cols, "parcorr", tau_max=2, pc_alpha=.05,
                     max_conds=4)
    tpr, fdr, shd = metrics(edges, GT6)
    return {"design": design, "method": "gp_chirp", "success": success,
            "TPR": tpr, "FDR": fdr, "SHD": shd}


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "24"))
    paths = sorted(glob.glob(os.path.join(_HERE, "gp_resid", "*.npz")))
    print("scoring %d GP units" % len(paths), flush=True)
    rows = []
    with Pool(n_workers) as pool:
        for row in pool.imap_unordered(worker, paths):
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(df.groupby("design").agg(
        TPR=("TPR", "mean"), FDR=("FDR", "mean"),
        FDR_p95=("FDR", lambda x: np.quantile(x, .95)),
        success=("success", "mean")).round(3).to_string())
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
