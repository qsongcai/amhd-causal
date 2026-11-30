"""Decomposition strategies, conditional-independence tests, and discovery.

Three period strategies are compared:

* ``oracle``  : the true seasonal period is supplied to STL (upper bound).
* ``auto``    : DCD's ``find_optimal_stl_period`` selector (max seasonal var).
* ``fixed``   : a single period is forced on every variable.

Two conditional-independence tests are supported:

* ``parcorr`` : fast linear partial correlation, no permutations.
* ``cmiknn``  : permutation-based conditional mutual information, faithful to
  DCD but much slower.
"""

from __future__ import annotations

import numpy as np

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.independence_tests.cmiknn import CMIknn

from dcd.core import find_optimal_stl_period, decompose_series


def residual_matrix(df, cols, strategy, true_periods, fixed_period=15):
    """Return an (n_samples, n_vars) residual matrix under a period strategy."""
    columns = {}
    for col in cols:
        if strategy == "oracle":
            period = true_periods[col]
        elif strategy == "auto":
            period = find_optimal_stl_period(df[col])
        elif strategy == "fixed":
            period = fixed_period
        else:
            raise ValueError(f"unknown strategy {strategy}")
        _, _, resid = decompose_series(df[col], period)
        columns[col] = resid
    return np.column_stack([columns[c] for c in cols])


def harmonic_residual(series, period):
    """Global linear removal of intercept, linear trend, and seasonal harmonics."""
    t = np.arange(len(series))
    design = [np.ones_like(t), t]
    if period is not None:
        design += [np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period)]
    design = np.column_stack(design)
    beta, _, _, _ = np.linalg.lstsq(design, series, rcond=None)
    return series - design @ beta


def harmonic_matrix(df, cols, strategy, true_periods):
    """Residual matrix from harmonic regression using oracle or estimated periods."""
    out = {}
    for col in cols:
        if strategy == "harmonic_oracle":
            period = true_periods[col]
        elif strategy == "harmonic_auto":
            period = find_optimal_stl_period(df[col])
        else:
            raise ValueError(f"unknown harmonic strategy {strategy}")
        out[col] = harmonic_residual(np.asarray(df[col]), period)
    return np.column_stack([out[c] for c in cols])


def spectral_matrix(df, cols):
    """Harmonic residuals using the spectral fundamental-period selector."""
    from spectral import spectral_period

    out = {}
    for col in cols:
        period = spectral_period(df[col])
        out[col] = harmonic_residual(np.asarray(df[col]), period)
    return np.column_stack([out[c] for c in cols])


def make_ci(test, workers=4, sig_samples=200):
    """Construct a tigramite conditional-independence test."""
    if test == "parcorr":
        return ParCorr()
    if test == "cmiknn":
        # Official DCD parameters from dcd.core.run_pcmci_analysis.
        return CMIknn(
            significance="shuffle_test",
            knn=0.2,
            shuffle_neighbors=5,
            transform="ranks",
            sig_samples=sig_samples,
            workers=workers,
        )
    raise ValueError(f"unknown CI test {test}")


def discover(data, cols, test, tau_max=2, pc_alpha=0.05, workers=4,
             sig_samples=200, max_conds=None):
    """Run PCMCI+ and return the set of directed/undirected edge tuples.

    When max_conds is given, it caps the skeleton condition cardinality via
    run_pcmciplus(max_conds_dim=...), bounding the worst-case runtime on graphs
    that cannot be sparsified because of unobserved confounding.
    """
    ci = make_ci(test, workers=workers, sig_samples=sig_samples)
    pcmci = PCMCI(
        dataframe=pp.DataFrame(data, var_names=cols),
        cond_ind_test=ci,
        verbosity=0,
    )
    results = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max,
                                  pc_alpha=pc_alpha,
                                  max_conds_dim=max_conds)
    graph = results["graph"]
    edges = set()
    for i in range(len(cols)):
        for j in range(len(cols)):
            for tau in range(tau_max + 1):
                if i == j and tau == 0:
                    continue
                if graph[i, j, tau] in ("-->", "o-o", "x-x"):
                    edges.add((f"{cols[i]}_lag{tau}", f"{cols[j]}_lag0"))
    return edges


def metrics(edges, ground_truth):
    """TPR, FDR, SHD against a ground-truth edge set."""
    edges, ground_truth = set(edges), set(ground_truth)
    tp = len(edges & ground_truth)
    fp = len(edges - ground_truth)
    fn = len(ground_truth - edges)
    tpr = tp / len(ground_truth) if ground_truth else 0.0
    fdr = fp / len(edges) if edges else 0.0
    shd = fp + fn
    return tpr, fdr, shd
