"""P1 grid refinement for E2: does the decomposition error fall with the grid
spacing and the sample size (review point 8, stop-loss R1).

The off-grid truth is fixed at p0*=29.7, r*=0.37, q*=1.7. Three grid densities
(coarse, fine, ultra) are fit over a local window around the truth, and the
period, drift, and phase errors are recorded across sample sizes. The empirical
question is whether these errors track the grid spacing and shrink as n grows,
which is the computable counterpart of the approximation term a_n.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
_DCD_SRC = os.path.abspath(os.path.join(_HERE, "..", "DCD", "src"))
if _DCD_SRC not in sys.path:
    sys.path.insert(0, _DCD_SRC)

from nonlinear_chirp_fit import chirp_phase
import semi_synthetic as S

P_TRUE, R_TRUE, Q_TRUE = 29.7, 0.37, 1.7
NOISE_SD = 1.0
OUT_CSV = "p1_grid_e2.csv"

GRIDS = {
    "coarse": (np.arange(27, 32.01, 1.0),
               np.arange(.2, .551, .05),
               np.arange(1.5, 1.91, .1)),
    "fine": (np.arange(27, 32.01, .5),
             np.arange(.2, .551, .025),
             np.arange(1.5, 1.91, .05)),
    "ultra": (np.arange(27, 32.01, .25),
              np.arange(.2, .551, .01),
              np.arange(1.5, 1.91, .02)),
}


def _fit_grid(y, n, p_grid, r_grid, q_grid):
    best = (np.inf, None)
    for p0 in p_grid:
        for r in r_grid:
            for q in q_grid:
                rss = S._fast_rss(y, n, float(p0), float(r), float(q), 1)
                if rss < best[0]:
                    best = (rss, (float(p0), float(r), float(q)))
    return best[1]


def worker(task):
    n, grid_name, seed = task
    rng = np.random.RandomState(seed)
    true_phase = np.asarray(chirp_phase(P_TRUE, R_TRUE, Q_TRUE, n))
    y = np.sin(true_phase) + rng.normal(0, NOISE_SD, n)

    p_grid, r_grid, q_grid = GRIDS[grid_name]
    t0 = time.time()
    p0, r, q = _fit_grid(y, n, p_grid, r_grid, q_grid)
    wall = time.time() - t0

    est_phase = np.asarray(chirp_phase(p0, r, q, n))
    phase_rmse = np.sqrt(np.mean((np.angle(
        np.exp(1j * (est_phase - true_phase)))) ** 2))
    resid_season = np.sqrt(np.mean(np.sin(true_phase) ** 2))
    return {"n": n, "grid": grid_name, "seed": seed,
            "p_err": abs(p0 - P_TRUE), "r_err": abs(r - R_TRUE),
            "q_err": abs(q - Q_TRUE), "phase_rmse": phase_rmse,
            "season_ref": round(resid_season, 4), "wall_s": round(wall, 3)}


def build_tasks():
    rep = int(os.environ.get("GRID_REP", "30"))
    tasks = []
    for n in (200, 500, 1000, 2000, 4000):
        for grid_name in GRIDS:
            tasks += [(n, grid_name, seed) for seed in range(rep)]
    return tasks


def main():
    n_workers = int(os.environ.get("P1_WORKERS", "28"))
    tasks = build_tasks()
    print("total units=%d workers=%d" % (len(tasks), n_workers), flush=True)
    if os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
    header, done = True, 0
    with Pool(n_workers) as pool:
        for row in pool.imap_unordered(worker, tasks):
            pd.DataFrame([row]).to_csv(OUT_CSV, mode="a", header=header,
                                       index=False)
            header = False
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print("unit %d/%d written" % (done, len(tasks)), flush=True)

    out = pd.read_csv(OUT_CSV)
    summ = out.groupby(["n", "grid"]).agg(
        p_err=("p_err", "mean"), r_err=("r_err", "mean"),
        phase_rmse=("phase_rmse", "mean"),
        wall_s=("wall_s", "mean")).round(4)
    print("\n" + summ.to_string())
    print("\nsaved", OUT_CSV)


if __name__ == "__main__":
    main()
