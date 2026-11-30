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


def make_scale_data(d, n, shape, pool, seed=45, r=.5, q=2.0, n_latent=2,
                    p_lag=0.06, p_cont=0.10):
    """Build the observed DataFrame, the ground-truth edge set, and metadata."""
    rng = np.random.RandomState(seed)
    parents, rank = sample_graph(d, rng, p_lag, p_cont)

    # Edge coefficients and structural recursion.
    coef = {j: rng.uniform(0.35, 0.6, size=len(parents[j]))
            * rng.choice([-1, 1], size=len(parents[j]))
            for j in range(d)}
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
            "latent_group": latent_group}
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
