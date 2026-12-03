"""Scalable semi-synthetic DGP for package 6.

Generates a known temporal causal graph over d observed variables (d in 12-20),
with denser edges than the six-variable core and a set of unobserved latent
confounders. The graph is guaranteed acyclic: lagged edges follow the time
direction, and contemporaneous edges follow a random node ordering.

The mechanism is solved first (linear structural equations plus latent loads
and innovations), then a real electricity seasonal shape is additively imposed
on a subset of variables, matching the main semi-synthetic protocol so the
decomposition recovers the mechanism before PCMCI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nonlinear_chirp_fit import chirp_phase
import semi_synthetic as S

LAG_MAX = 2
PERIOD_POOL = (12, 15, 24, 30, 45)
SEASON_FRACTION = 0.65


def sample_graph(d, rng, p_lag=0.06, p_cont=0.10):
    """Return parents[j] as a list of (parent_index, lag), and the rank order."""
    order = rng.permutation(d)
    rank = np.empty(d, dtype=int)
    rank[order] = np.arange(d)
    parents = {j: [] for j in range(d)}
    for j in range(d):
        for i in range(d):
            for lag in (1, 2):
                if rng.rand() < p_lag:
                    parents[j].append((i, lag))
        for i in range(d):
            if rank[i] < rank[j] and rng.rand() < p_cont:
                parents[j].append((i, 0))
    return parents, rank


def _stable_graph_coef(d, rng, p_lag, p_cont, max_draws=1000):
    """Sample graph and coefficients, rejecting VAR realizations whose
    reduced-form companion matrix has spectral radius at least one.

    The structural recursion with contemporaneous edges is written as
    A0 M_t = A1 M_{t-1} + A2 M_{t-2} + innovation, where A0 is unit
    diagonal and lower triangular in the random node order. The reduced
    form is M_t = B1 M_{t-1} + B2 M_{t-2} + error with B_l = A0^{-1} A_l.
    A realization is stationary only when the companion spectral radius
    is below one.
    """
    for draws in range(1, max_draws + 1):
        parents, rank = sample_graph(d, rng, p_lag, p_cont)
        coef = {j: rng.uniform(0.35, 0.6, size=len(parents[j]))
                * rng.choice([-1, 1], size=len(parents[j]))
                for j in range(d)}
        a0 = np.eye(d)
        a1 = np.zeros((d, d))
        a2 = np.zeros((d, d))
        for j in range(d):
            for (i, lag), c in zip(parents[j], coef[j]):
                if lag == 0:
                    a0[j, i] = -c
                elif lag == 1:
                    a1[j, i] = c
                elif lag == 2:
                    a2[j, i] = c
        inv_a0 = np.linalg.inv(a0)
        companion = np.block([
            [inv_a0 @ a1, inv_a0 @ a2],
            [np.eye(d), np.zeros((d, d))],
        ])
        rho = np.max(np.abs(np.linalg.eigvals(companion)))
        if rho < 1.0:
            return parents, rank, coef, draws
    raise RuntimeError("no stable VAR realization within max_draws")


def make_scale_data(d, n, shape, pool, seed=45, r=.5, q=2.0, n_latent=2,
                    p_lag=0.06, p_cont=0.10, return_M=False):
    """Build the observed DataFrame, the ground-truth edge set, and metadata.

    When return_M is true, the latent structural process M (the causal process
    before the seasonal component is imposed) is appended as the fourth return
    value.
    """
    rng = np.random.RandomState(seed)
    parents, rank, coef, stability_draws = _stable_graph_coef(
        d, rng, p_lag, p_cont)
    innov = [S.bootstrap_innovations(pool, n, rng) for _ in range(d)]

    # Unobserved latent confounders with AR(1) dynamics.
    lat = np.zeros((n_latent, n))
    for h in range(n_latent):
        u = rng.normal(0, 1, n)
        for t in range(1, n):
            lat[h, t] = 0.7 * lat[h, t - 1] + u[t]
    latent_load = rng.uniform(0.3, 0.6, size=(d, n_latent))
    latent_group = rng.rand(d, n_latent) < 0.35
    latent_load = latent_load * latent_group

    M = np.zeros((d, n))
    for t in range(n):
        # Contemporaneous recursion in the random order respects lag0 edges.
        for j in np.argsort(rank):
            val = innov[j][t] + latent_load[j] @ lat[:, t]
            for (i, lag), c in zip(parents[j], coef[j]):
                src = M[i, t - lag] if t - lag >= 0 else 0.0
                val += c * src
            M[j, t] = val

    # Seasonal assignment and additive imposition.
    cols = [f"x{j+1}" for j in range(d)]
    is_season = rng.rand(d) < SEASON_FRACTION
    periods = {}
    data = {}
    t = np.arange(n)
    for j in range(d):
        if is_season[j]:
            p0 = int(PERIOD_POOL[rng.randint(len(PERIOD_POOL))])
            periods[j] = p0
            phase = chirp_phase(p0, r, q, n)
            u = phase / (2 * np.pi)
            season = S.real_shape_value(shape, u)
            data[cols[j]] = 10 + season + M[j]
        else:
            data[cols[j]] = 10 + M[j]
    df = pd.DataFrame(data)

    # Ground truth in the PCMCI tuple convention.
    gt = [(f"x{i+1}_lag{lag}", f"x{j+1}_lag0")
          for j in range(d) for (i, lag) in parents[j]]
    meta = {"parents": parents, "rank": rank, "periods": periods,
            "is_season": is_season, "n_edges": len(gt),
            "latent_group": latent_group,
            "stability_draws": stability_draws}
    if return_M:
        return df, gt, meta, M
    return df, gt, meta


def demo():
    rng = np.random.RandomState(0)
    fake_shape = rng.normal(0, 1, 24)
    fake_pool = rng.normal(0, 1, 5000)
    for d in (12, 16, 20):
        df, gt, meta = make_scale_data(d, 1000, fake_shape, fake_pool, seed=1)
        n_season = int(meta["is_season"].sum())
        print(f"d={d}: edges={meta['n_edges']} mean parents="
              f"{meta['n_edges']/d:.2f} seasonal={n_season} "
              f"latent-linked vars={int((meta['latent_group'].sum(1)>0).sum())}")
        assert len(gt) == len(set(gt))


if __name__ == "__main__":
    demo()
