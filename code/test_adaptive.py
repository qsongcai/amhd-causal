"""Test adaptive decomposition on S2 (drift) and S3 (multi-period).

Compares the fixed single-period harmonic residual against the adaptive
variants on PCMCI+ (ParCorr), reporting mean and worst-case FDR over seeds.
"""

from __future__ import annotations

import numpy as np

from stress_dgp import s2_drifting, s3_multiperiod, COLS
from methods import harmonic_matrix, discover, metrics
from adaptive import multiperiod_residual, piecewise_residual


def evaluate(builder, residual_fn, seeds, strength, label):
    tprs, fdrs, shds = [], [], []
    for seed in seeds:
        df, gt, periods = builder(1000, seed=seed, strength=strength)
        data = np.column_stack([residual_fn(df[c], c) for c in COLS])
        edges = discover(data, COLS, "parcorr")
        tpr, fdr, shd = metrics(edges, gt)
        tprs.append(tpr)
        fdrs.append(fdr)
        shds.append(shd)
    print(
        f"{label:28s} TPR={np.mean(tprs):.3f} FDR={np.mean(fdrs):.3f} "
        f"FDR_worst={np.max(fdrs):.3f} SHD={np.mean(shds):.2f}"
    )


def fixed_auto(series, col):
    from methods import harmonic_residual
    from dcd.core import find_optimal_stl_period

    return harmonic_residual(np.asarray(series), find_optimal_stl_period(series))


def main():
    seeds = [45, 46, 47, 48, 49]
    for strength in [0.6, 0.9]:
        print(f"\n--- S3 multi-period, strength={strength} ---")
        evaluate(s3_multiperiod, fixed_auto, seeds, strength, "fixed single harmonic")
        evaluate(
            s3_multiperiod,
            lambda s, c: multiperiod_residual(s, _base_period(s)),
            seeds,
            strength,
            "multi-period harmonic",
        )
        print(f"\n--- S2 drifting, strength={strength} ---")
        evaluate(s2_drifting, fixed_auto, seeds, strength, "fixed single harmonic")
        evaluate(
            s2_drifting,
            lambda s, c: piecewise_residual(s, n_blocks=5),
            seeds,
            strength,
            "piecewise harmonic (5 blocks)",
        )


def _base_period(series):
    from dcd.core import find_optimal_stl_period

    return find_optimal_stl_period(series)


if __name__ == "__main__":
    main()
