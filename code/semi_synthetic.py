"""Semi-synthetic DGP: real seasonal shape + real heavy-tailed innovations,
combined with a known causal chain and controlled period drift.

Real components are extracted from CausalRivers (6h river flow):
  * the annual STL seasonal cycle gives a non-sinusoidal shape template;
  * AR(1)-prewhitened residuals give a standardized innovation pool that keeps
    the real skew and heavy tails without carrying the river's strong inertia.
The known GT6 causal chain and the drift p(t)=p0[1+r(t/n)^q] are then imposed.
The multi-harmonic design fits the non-sinusoidal real season.

This module is local and self-contained (no tigramite). PCMCI validation runs
on the GPU harness.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from stress_dgp import GT6, BASE_PERIODS, COLS
from nonlinear_chirp_fit import chirp_phase, Q_GRID, GATE_Q, GATE_R
from nonlinear_drift_check import lag1_ac, season_band_fraction
from adaptive_chirp import _detrend, _phase_surrogates

# Fine curvature grid, matching the single-harmonic nonlinear adaptive.
FINE_Q = tuple(np.round(np.arange(0.5, 3.01, 0.1), 2))

# Harmonic orders considered by the inner cross-validation; Nyquist is enforced
# against each variable's selected period.
H_CANDIDATES = (1, 2, 3, 4, 5)

# External CausalRivers data are not bundled. Set CAUSAL_RIVERS_DATA, or place
# them under <repo>/data/causalrivers_data. See data/README.md.
HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.environ.get(
    "CAUSAL_RIVERS_DATA",
    os.path.join(HERE, os.pardir, "data", "causalrivers_data"),
)
ANNUAL = 1461


# ---------------------------------------------------------------- real loading
def load_real(node):
    """Return (shape_template over u in [0,1), standardized innovation pool)."""
    G = pickle.load(open(f"{CR}/product/rivers_east_germany.p", "rb"))
    nodes = [str(n) for n in G.nodes]
    if str(node) not in nodes:
        raise ValueError(f"node {node} not in graph")
    ts = pd.read_csv(
        f"{CR}/product/rivers_ts_east_germany.csv",
        index_col="datetime",
        usecols=["datetime", str(node)],
    )
    ts.index = pd.to_datetime(ts.index)
    ts["dt"] = ts.index.round("6h")
    y = ts.groupby("dt").mean().interpolate()[str(node)].to_numpy(float)

    fit = STL(y, period=ANNUAL, robust=True).fit()
    one = fit.seasonal[2000:2000 + ANNUAL]
    shape = (one - one.mean()) / one.std()

    resid = fit.resid
    a = (resid[1:] @ resid[:-1]) / (resid[:-1] @ resid[:-1])
    innov = resid[1:] - a * resid[:-1]
    innov = (innov - innov.mean()) / innov.std()
    return shape, innov


def real_shape_value(shape, u):
    """Interpolate the periodic shape at phase fraction u in [0,1)."""
    m = len(shape)
    x = np.mod(u, 1.0) * m
    idx = np.arange(m)
    return np.interp(x, idx, shape)


def bootstrap_innovations(pool, n, rng):
    return pool[rng.randint(0, len(pool), size=n)]


# ---------------------------------------------------------------- semi DGP
def causal_chain(w, n):
    """GT6 chain driven by six independent real innovation draws."""
    e1 = w[0].copy()
    e2 = np.zeros(n)
    e3 = np.zeros(n)
    e4 = np.zeros(n)
    e5 = np.zeros(n)
    e6 = np.zeros(n)
    for t in range(1, n):
        e2[t] = 0.7 * e1[t - 1] + 0.1 * w[1][t]
    for t in range(2, n):
        e3[t] = 0.6 * e2[t - 2] + 0.1 * w[2][t]
    for t in range(1, n):
        e4[t] = 0.5 * e3[t - 1] + 0.8 * e4[t - 1] + 0.1 * w[3][t]
    for t in range(1, n):
        e5[t] = 0.65 * e4[t] + 0.1 * w[4][t]
    for t in range(2, n):
        e6[t] = 0.75 * e5[t - 1] + 0.1 * w[5][t]
    return [e1, e2, e3, e4, e5, e6]


def make_semi(n, shape, pool, seed=45, r=0.5, q=2.0):
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    w = [bootstrap_innovations(pool, n, rng) for _ in range(6)]
    E = causal_chain(w, n)

    out = {}
    for k, col in enumerate(COLS):
        p0 = BASE_PERIODS[col]
        e = E[k]
        if p0 is None:
            trend = 0.15 if col == "x4" else 0.0
            out[col] = 10 + trend * t + e
        else:
            phase = chirp_phase(p0, r, q, n)
            u = phase / (2 * np.pi)
            season = real_shape_value(shape, u)
            out[col] = 10 + season + e
    return pd.DataFrame(out)


# ---------------------------------------------------------------- multi-harmonic fit
def multi_design(phase, n_harm):
    n = len(phase)
    t = np.arange(n)
    cols = [np.ones(n), t]
    for h in range(1, n_harm + 1):
        cols += [np.sin(h * phase), np.cos(h * phase)]
    return np.column_stack(cols)


def multi_harmonic_fit(y, n_harm=3, q_grid=Q_GRID):
    n = len(y)
    best_rss, best_p0, best_r, best_q = np.inf, None, None, None

    def consider(p0, r, q):
        nonlocal best_rss, best_p0, best_r, best_q
        rss = _fast_rss(y, n, p0, r, q, n_harm)
        if rss < best_rss:
            best_rss, best_p0, best_r, best_q = rss, p0, r, q

    for p0 in range(4, 61):
        consider(p0, 0.0, 1.0)
    for p0 in range(4, 61):
        for rv in np.arange(0.05, 1.51, 0.05):
            for qq in q_grid:
                consider(p0, float(rv), qq)

    # Rebuild the winning fit on the original (unrounded) drift value so the
    # returned residual matches the original OLS path, while the parameter
    # tuple keeps the same rounding convention.
    phase = chirp_phase(best_p0, best_r, best_q, n)
    design = multi_design(phase, n_harm)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    params = (best_p0, round(best_r, 2), best_q)
    return best_rss, params, y - design @ beta


def oracle_resid(y, p0, r, q, n_harm):
    n = len(y)
    phase = chirp_phase(p0, r, q, n)
    D = multi_design(phase, n_harm)
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ b


# Cache of truncated orthogonal bases. The phase and design at a grid point do
# not depend on the data, so they are built once with an SVD and reused across
# the observed series and every surrogate. The truncation reproduces the
# effective rank that np.linalg.lstsq applies to rank-deficient designs.
_BASIS_CACHE: dict = {}


def _cached_basis(n, p0, r, q, n_harm):
    key = (n, n_harm, p0, r, q)
    u = _BASIS_CACHE.get(key)
    if u is None:
        phase = chirp_phase(p0, r, q, n)
        design = multi_design(phase, n_harm)
        u_all, sing, _ = np.linalg.svd(design, full_matrices=False)
        cutoff = sing[0] * max(design.shape) * np.finfo(float).eps
        rank = int(np.sum(sing > cutoff))
        u = u_all[:, :rank]
        _BASIS_CACHE[key] = u
    return u


def _fast_rss(y, n, p0, r, q, n_harm):
    u = _cached_basis(n, p0, r, q, n_harm)
    u_y = u.T @ y
    return y @ y - u_y @ u_y


def multi_harmonic_explained(y, n_harm=3, q_grid=GATE_Q, r_values=GATE_R):
    """Best explained ratio on the coarse grid, multi-harmonic design."""
    n = len(y)
    rss0 = _detrend(y)[0]
    best = np.inf

    for p0 in range(4, 61):
        best = min(best, _fast_rss(y, n, p0, 0.0, 1.0, n_harm))
    for p0 in range(4, 61):
        for rv in r_values:
            for qq in q_grid:
                best = min(best, _fast_rss(y, n, p0, float(rv), qq, n_harm))
    return 1.0 - best / rss0


def blocked_cv_h(y, phase_params, n_fold=5, h_candidates=H_CANDIDATES):
    """Blocked time-series CV for the harmonic order, phase held fixed.

    Returns the order minimizing total held-out RSS and the per-order scores
    (total held-out RSS, worst-fold RSS).
    """
    n = len(y)
    p0, r, q = phase_params
    hmax = min(max(h_candidates), p0 // 2)
    hs = [h for h in h_candidates if h <= hmax]
    fold_id = np.floor(np.arange(n) * n_fold / n).astype(int)

    scores = {}
    for H in hs:
        phase = chirp_phase(p0, r, q, n)
        D = multi_design(phase, H)
        fold_rss = []
        for f in range(n_fold):
            tr = fold_id != f
            va = fold_id == f
            b, *_ = np.linalg.lstsq(D[tr], y[tr], rcond=None)
            fold_rss.append(np.sum((y[va] - D[va] @ b) ** 2))
        scores[H] = (float(np.sum(fold_rss)), float(np.max(fold_rss)))
    best_h = min(scores, key=lambda h: scores[h][0])
    return best_h, scores


def cv_h_given_phase(y, phase, p0, n_fold=5, h_candidates=H_CANDIDATES):
    """Blocked CV selecting the order with a fixed supplied phase."""
    n = len(y)
    hmax = min(max(h_candidates), p0 // 2)
    hs = [h for h in h_candidates if h <= hmax]
    fold_id = np.floor(np.arange(n) * n_fold / n).astype(int)
    scores = {}
    for H in hs:
        D = multi_design(phase, H)
        fold_rss = []
        for f in range(n_fold):
            tr = fold_id != f
            va = fold_id == f
            b, *_ = np.linalg.lstsq(D[tr], y[tr], rcond=None)
            fold_rss.append(np.sum((y[va] - D[va] @ b) ** 2))
        scores[H] = (float(np.sum(fold_rss)), float(np.max(fold_rss)))
    best_h = min(scores, key=lambda h: scores[h][0])
    return best_h, scores


def shape_oracle_resid(y, shape, p0, r, q):
    """Strictest oracle: project off the true shape evaluated at the true phase."""
    n = len(y)
    phase = chirp_phase(p0, r, q, n)
    u = phase / (2 * np.pi)
    true_season = real_shape_value(shape, u)
    return _detrend(y - true_season)[1]


def phase_oracle_cvH_resid(y, p0, r, q, n_fold=5):
    """True phase supplied; only the harmonic order is data-driven via CV."""
    n = len(y)
    phase = chirp_phase(p0, r, q, n)
    H, scores = cv_h_given_phase(y, phase, p0, n_fold)
    D = multi_design(phase, H)
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    return y - D @ b


def semi_adaptive_residual(series, gate_harm=3, alpha=0.01, K=100, seed=0,
                           q_grid=FINE_Q, n_fold=5, return_params=False):
    """Coarse multi-harmonic surrogate gate, then fine phase fit and an inner
    blocked CV that selects the harmonic order. If the gate fails, the series is
    only linearly detrended."""
    y = np.asarray(series, dtype=float)
    n = len(y)
    _, z = _detrend(y)
    rng = np.random.RandomState(seed)

    real_expl = multi_harmonic_explained(y, gate_harm)
    null = np.array([multi_harmonic_explained(s, gate_harm)
                     for s in _phase_surrogates(z, K, rng)])
    pval = (1 + np.sum(null >= real_expl)) / (K + 1)

    if pval >= alpha:
        if return_params:
            return _detrend(y)[1], None
        return _detrend(y)[1]

    # Fine phase fit at a fixed moderate harmonic order, then CV the order.
    _, phase_params, _ = multi_harmonic_fit(y, gate_harm, q_grid)
    H, cv_scores = blocked_cv_h(y, phase_params, n_fold)

    p0, r, q = phase_params
    phase = chirp_phase(p0, r, q, n)
    D = multi_design(phase, H)
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ b
    if return_params:
        return resid, {"phase": phase_params, "H": H, "cv": cv_scores}
    return resid


def semi_adaptive_matrix(df, cols, gate_harm=3, seed=0, K=100,
                         q_grid=FINE_Q, n_fold=5, return_params=False):
    out, params = [], {}
    for j, col in enumerate(cols):
        if return_params:
            resid, par = semi_adaptive_residual(
                df[col], gate_harm, seed=seed + j, K=K, q_grid=q_grid,
                n_fold=n_fold, return_params=True)
            params[col] = par
        else:
            resid = semi_adaptive_residual(
                df[col], gate_harm, seed=seed + j, K=K, q_grid=q_grid,
                n_fold=n_fold)
        out.append(resid)
    if return_params:
        return np.column_stack(out), params
    return np.column_stack(out)


def main():
    n, r, seed = 1000, 0.5, 45
    shape, pool = load_real(14)
    print(f"real innovation pool: skew={np.mean(pool**3):.3f} "
          f"excess_kurt={np.mean(pool**4)-3:.3f} n={len(pool)}")
    seasonal = [c for c in COLS if BASE_PERIODS[c] is not None]

    for q_true in (1.0, 2.0, 3.0):
        df = make_semi(n, shape, pool, seed, r, q_true)
        print(f"\n=== semi-synthetic q={q_true} r={r} ===")
        for col in seasonal:
            y = df[col].to_numpy(float)
            p0 = BASE_PERIODS[col]
            rss1, par1, res1 = multi_harmonic_fit(y, n_harm=1)
            rss3, par3, res3 = multi_harmonic_fit(y, n_harm=3)
            or3 = oracle_resid(y, p0, r, q_true, 3)
            or5 = oracle_resid(y, p0, r, q_true, 5)
            print(f"{col} (p0={p0}): H1 pick={par1}  H3 pick={par3}")
            print(f"   H1 fit : sd={res1.std():.3f} ac={lag1_ac(res1):.3f} "
                  f"band={season_band_fraction(res1,p0):.4f}")
            print(f"   H3 fit : sd={res3.std():.3f} ac={lag1_ac(res3):.3f} "
                  f"band={season_band_fraction(res3,p0):.4f}")
            print(f"   oracle3: sd={or3.std():.3f} ac={lag1_ac(or3):.3f} "
                  f"band={season_band_fraction(or3,p0):.4f}")
            print(f"   oracle5: sd={or5.std():.3f} ac={lag1_ac(or5):.3f} "
                  f"band={season_band_fraction(or5,p0):.4f}")


if __name__ == "__main__":
    main()
