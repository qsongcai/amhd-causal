"""Discriminant experiment: is the S2/S3 gap closeable by a better algorithm?

For each drifting (S2) and multi-period (S3) scenario we compare four
decompositions and run PCMCI+ (ParCorr):

  structural_oracle : the true innovations themselves (perfect nuisance removal)
  harm_auto         : DCD variance selector + single-period harmonic
  spectral          : spectral fundamental selector + single-period harmonic
  adaptive          : piecewise (S2) / multi-period (S3) linear projection

The decision rule:
  - If structural_oracle is good but auto/spectral are poor, the bottleneck is
    seasonality identification and an upper bound exists.
  - If adaptive moves materially toward the oracle, Path A is viable.
  - If adaptive stays at the auto level, Path A is not supported.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import STRESS_FUNCS, COLS, _innovations
from methods import harmonic_matrix, spectral_matrix, discover, metrics
from adaptive import piecewise_residual, multiperiod_residual

N = 1000
SEEDS = range(45, 75)


def adaptive_matrix(df, scenario, true_periods):
    out = []
    for col in COLS:
        y = np.asarray(df[col], dtype=float)
        if scenario.startswith("S2"):
            out.append(piecewise_residual(y, n_blocks=5))
        else:
            out.append(multiperiod_residual(y, true_periods[col]))
    return np.column_stack(out)


def main():
    for scenario in ("S2_drifting", "S3_multiperiod"):
        funcs = STRESS_FUNCS[scenario]
        res = {k: [] for k in
               ["structural_oracle", "harm_auto", "spectral", "adaptive"]}
        for seed in SEEDS:
            df, gt, true_periods = funcs(N, seed)
            rng = np.random.RandomState(seed)
            E = np.column_stack(_innovations(rng, N))
            res["structural_oracle"].append(
                metrics(discover(E, COLS, "parcorr"), gt))
            ha = harmonic_matrix(df, COLS, "harmonic_auto", true_periods)
            res["harm_auto"].append(metrics(discover(ha, COLS, "parcorr"), gt))
            sp = spectral_matrix(df, COLS)
            res["spectral"].append(metrics(discover(sp, COLS, "parcorr"), gt))
            ad = adaptive_matrix(df, scenario, true_periods)
            res["adaptive"].append(metrics(discover(ad, COLS, "parcorr"), gt))
        print("==== %s ====" % scenario)
        for k, v in res.items():
            a = np.array(v)
            print("%-18s TPR=%.3f FDR=%.3f FDRp90=%.3f SHD=%.2f"
                  % (k, a[:, 0].mean(), a[:, 1].mean(),
                     np.quantile(a[:, 1], 0.9), a[:, 2].mean()))
        print()


if __name__ == "__main__":
    main()
