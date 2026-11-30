"""Synthetic data generating processes for the DCD stress test.

The baseline DGP is a faithful reimplementation of the additive, linear,
seasonal DGP used in DCD's ``experiments/extensive_ablation.py``. Unlike the
original, which hard-codes ``np.random.seed(45)``, every generator here
accepts an explicit ``seed`` so the experiments can be repeated over many
independent realisations.

Each generator returns ``(df, ground_truth, true_periods)`` where
``true_periods`` maps a variable to its seasonal period (``None`` if the
variable has no seasonal component).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_6var(n_samples: int, seed: int = 45):
    """Faithful 6-variable DCD DGP with a configurable random seed."""
    rng = np.random.RandomState(seed)
    time = np.arange(0, n_samples)

    e1 = rng.normal(0, 1, n_samples)
    e2 = np.zeros(n_samples)
    e3 = np.zeros(n_samples)
    e4 = np.zeros(n_samples)
    e5 = np.zeros(n_samples)
    e6 = np.zeros(n_samples)

    for t in range(1, n_samples):
        e2[t] = 0.7 * e1[t - 1] + rng.normal(0, 0.1)
    for t in range(2, n_samples):
        e3[t] = 0.6 * e2[t - 2] + rng.normal(0, 0.1)
    for t in range(1, n_samples):
        e4[t] = 0.5 * e3[t - 1] + 0.8 * e4[t - 1] + rng.normal(0, 0.1)
    for t in range(1, n_samples):
        e5[t] = 0.65 * e4[t] + rng.normal(0, 0.1)
    for t in range(2, n_samples):
        e6[t] = 0.75 * e5[t - 1] + rng.normal(0, 0.1)

    x1 = 10 + 2 * np.sin(2 * np.pi * time / 30) + e1
    x2 = 5 + 0.05 * time + np.sin(2 * np.pi * time / 45) + e2
    x3 = 7 + np.sin(2 * np.pi * time / 15) + e3
    x4 = 12 + 0.15 * time + e4
    x5 = 10 + e5
    x6 = 8 + 0.1 * time + np.sin(2 * np.pi * time / 12) + e6

    df = pd.DataFrame(
        {"time": time, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "x6": x6}
    )
    ground_truth = [
        ("x1_lag1", "x2_lag0"),
        ("x2_lag2", "x3_lag0"),
        ("x3_lag1", "x4_lag0"),
        ("x4_lag1", "x4_lag0"),
        ("x4_lag0", "x5_lag0"),
        ("x5_lag1", "x6_lag0"),
    ]
    true_periods = {
        "x1": 30,
        "x2": 45,
        "x3": 15,
        "x4": None,
        "x5": None,
        "x6": 12,
    }
    return df, ground_truth, true_periods


def make_6var_configurable(
    n_samples: int,
    seed: int = 45,
    innov_sd: float = 0.1,
    ar4: float = 0.8,
):
    """6-variable DGP with tunable innovation noise and x4 autoregression.

    Defaults reproduce the original DCD DGP exactly. Increasing
    ``innov_sd`` or weakening ``ar4`` produces a better-conditioned, less
    inertial system, used to locate where DCD's finite-sample failure starts.
    """
    rng = np.random.RandomState(seed)
    time = np.arange(0, n_samples)

    e1 = rng.normal(0, 1, n_samples)
    e2 = np.zeros(n_samples)
    e3 = np.zeros(n_samples)
    e4 = np.zeros(n_samples)
    e5 = np.zeros(n_samples)
    e6 = np.zeros(n_samples)

    for t in range(1, n_samples):
        e2[t] = 0.7 * e1[t - 1] + rng.normal(0, innov_sd)
    for t in range(2, n_samples):
        e3[t] = 0.6 * e2[t - 2] + rng.normal(0, innov_sd)
    for t in range(1, n_samples):
        e4[t] = 0.5 * e3[t - 1] + ar4 * e4[t - 1] + rng.normal(0, innov_sd)
    for t in range(1, n_samples):
        e5[t] = 0.65 * e4[t] + rng.normal(0, innov_sd)
    for t in range(2, n_samples):
        e6[t] = 0.75 * e5[t - 1] + rng.normal(0, innov_sd)

    x1 = 10 + 2 * np.sin(2 * np.pi * time / 30) + e1
    x2 = 5 + 0.05 * time + np.sin(2 * np.pi * time / 45) + e2
    x3 = 7 + np.sin(2 * np.pi * time / 15) + e3
    x4 = 12 + 0.15 * time + e4
    x5 = 10 + e5
    x6 = 8 + 0.1 * time + np.sin(2 * np.pi * time / 12) + e6

    df = pd.DataFrame(
        {"time": time, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "x6": x6}
    )
    ground_truth = [
        ("x1_lag1", "x2_lag0"),
        ("x2_lag2", "x3_lag0"),
        ("x3_lag1", "x4_lag0"),
        ("x4_lag1", "x4_lag0"),
        ("x4_lag0", "x5_lag0"),
        ("x5_lag1", "x6_lag0"),
    ]
    true_periods = {"x1": 30, "x2": 45, "x3": 15, "x4": None, "x5": None, "x6": 12}
    return df, ground_truth, true_periods


GENERATORS = {6: make_6var}
