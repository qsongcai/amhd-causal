"""End-to-end multi-seed verification of the chirp decomposition on S2."""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, _innovations
from methods import harmonic_matrix, discover, metrics
from chirp import chirp_matrix

N = 1000
SEEDS = range(45, 75)


def main():
    funcs = STRESS_FUNCS["S2_drifting"]
    res = {k: [] for k in
           ["structural_oracle", "harm_auto", "chirp_auto"]}
    for seed in SEEDS:
        df, gt, true_periods = funcs(N, seed)
        rng = np.random.RandomState(seed)
        E = np.column_stack(_innovations(rng, N))
        res["structural_oracle"].append(
            metrics(discover(E, COLS, "parcorr"), gt))
        ha = harmonic_matrix(df, COLS, "harmonic_auto", true_periods)
        res["harm_auto"].append(metrics(discover(ha, COLS, "parcorr"), gt))
        ch = chirp_matrix(df, COLS, true_periods)
        res["chirp_auto"].append(metrics(discover(ch, COLS, "parcorr"), gt))
    print("==== S2_drifting, 30 seeds ====")
    for k, v in res.items():
        a = np.array(v)
        print("%-18s TPR=%.3f FDR=%.3f FDRp90=%.3f SHD=%.2f"
              % (k, a[:, 0].mean(), a[:, 1].mean(),
                 np.quantile(a[:, 1], 0.9), a[:, 2].mean()))


if __name__ == "__main__":
    main()
