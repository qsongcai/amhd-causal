"""End-to-end S2 verification: fully automatic adaptive chirp vs oracle."""

from __future__ import annotations

import numpy as np
import multiprocessing as mp

from stress_dgp import STRESS_FUNCS, COLS, _innovations
from methods import discover, metrics
from s2_chirp_diagnose import chirp_oracle_resid
from chirp import _detrend
from adaptive_chirp import adaptive_chirp_matrix

N = 1000
SEEDS = range(45, 75)
TRUE_RATE = 0.5


def decomp_worker(seed):
    funcs = STRESS_FUNCS["S2_drifting"]
    df, _, _ = funcs(N, seed)
    res = adaptive_chirp_matrix(df, COLS, seed=seed * 13)
    return seed, res


def main():
    with mp.Pool(24) as pool:
        adaptive_mats = dict(pool.map(decomp_worker, list(SEEDS)))

    rows = {k: [] for k in
            ["structural_oracle", "chirp_oracle", "adaptive_chirp"]}
    for seed in SEEDS:
        funcs = STRESS_FUNCS["S2_drifting"]
        df, gt, _ = funcs(N, seed)
        rng = np.random.RandomState(seed)
        E = np.column_stack(_innovations(rng, N))
        rows["structural_oracle"].append(
            metrics(discover(E, COLS, "parcorr"), gt))

        oracle_res = []
        from stress_dgp import BASE_PERIODS
        for col in COLS:
            y = np.asarray(df[col], dtype=float)
            p0t = BASE_PERIODS[col]
            oracle_res.append(_detrend(y) if p0t is None
                              else chirp_oracle_resid(y, p0t, TRUE_RATE))
        rows["chirp_oracle"].append(
            metrics(discover(np.column_stack(oracle_res), COLS, "parcorr"), gt))
        rows["adaptive_chirp"].append(
            metrics(discover(adaptive_mats[seed], COLS, "parcorr"), gt))

    print("==== S2 end-to-end, 30 seeds, fully automatic ====")
    for k, v in rows.items():
        a = np.array(v)
        print("%-16s TPR=%.3f FDR=%.3f FDRp90=%.3f SHD=%.2f"
              % (k, a[:, 0].mean(), a[:, 1].mean(),
                 np.quantile(a[:, 1], .9), a[:, 2].mean()))


if __name__ == "__main__":
    main()
