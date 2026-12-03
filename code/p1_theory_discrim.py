"""Theory-discrimination diagnostic over the existing 25 d=12 units.

No new data are generated. For every reference test on the true process M we
record three quantities:
  m_q    : the sample margin ||R_q| - c_q|,
  actual : the observed perturbation |Rhat_q - R_q|,
  eta_q  : the a priori Lemma 2 upper bound using the global worst-case constants.
The output separates two questions: how stable the decisions are in fact, and
how much practical discriminating power the theoretical bound has. All data are
rebuilt deterministically from the same seeds, so the run is reproducible.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
D, N = 12, 1000
TAU_MAX, PC_ALPHA, MAX_CONDS = 2, 0.05, 4
SEEDS = tuple(range(45, 70))
OUT_TESTS = os.path.join(HERE, "p1_theory_discrim_tests.csv")


def _load_elec():
    raw = np.load(os.path.join(HERE, "..", "data", "elec_components.npz"))
    elec = {k: np.asarray(raw[k]) for k in raw.files}
    raw.close()
    return elec


def process_seed(seed, elec):
    shape, pool = elec["shape100"], elec["innov100"]
    df, gt, meta, M = make_scale_data(D, N, shape, pool, seed=seed, r=.5,
                                     q=2.0, n_latent=0, return_M=True)
    cols = list(df.columns)
    m_true = M.T
    adaptive = S.semi_adaptive_matrix(df, cols, gate_harm=3, seed=seed * 13,
                                      K=100)

    # Global worst-case constants for the Lemma 2 bound.
    delta = adaptive - m_true
    a_n = (np.linalg.norm(delta, axis=0) / np.sqrt(N)).max()
    s = (np.linalg.norm(m_true, axis=0) / np.sqrt(N)).max()

    pcm = PCMCI(dataframe=pp.DataFrame(m_true, var_names=cols),
                cond_ind_test=ParCorr(), verbosity=0)
    pca = PCMCI(dataframe=pp.DataFrame(adaptive, var_names=cols),
                cond_ind_test=ParCorr(), verbosity=0)
    pcm.run_pcmciplus(tau_min=0, tau_max=TAU_MAX, pc_alpha=PC_ALPHA,
                      max_conds_dim=MAX_CONDS)
    pca.run_pcmciplus(tau_min=0, tau_max=TAU_MAX, pc_alpha=PC_ALPHA,
                      max_conds_dim=MAX_CONDS)
    tm, ta = pcm.cond_ind_test, pca.cond_ind_test

    sig0, lam = [], []
    for key in tm.ci_results:
        X, Y, Z = key
        arr, _, _ = tm.dataframe.construct_array(
            X=list(X), Y=list(Y), Z=list(Z), tau_max=TAU_MAX, verbosity=0)
        dim, T = arr.shape
        dz = dim - 2
        if dz > 0:
            Zd = np.column_stack([np.ones(T), arr[2:].T])
            Zt = Zd.T
            Mz = np.eye(T) - Zd @ np.linalg.solve(Zt @ Zd, Zt)
            sig0.append(min(np.linalg.norm(Mz @ arr[0]),
                            np.linalg.norm(Mz @ arr[1])) / np.sqrt(T))
            lam.append(np.linalg.eigvalsh(Zt @ Zd / T)[0])
        else:
            sig0.append(min(np.linalg.norm(arr[0] - arr[0].mean()),
                            np.linalg.norm(arr[1] - arr[1].mean()))
                       / np.sqrt(T))
            lam.append(1.0)
    sig0 = np.min(sig0)
    lam_z = np.min(lam)
    c_l = 4.0 / sig0

    rows = []
    for key in tm.ci_results:
        X, Y, Z = key
        dz = len(Z)
        arr, _, _ = tm.dataframe.construct_array(
            X=list(X), Y=list(Y), Z=list(Z), tau_max=TAU_MAX, verbosity=0)
        deg_f = arr.shape[1] - arr.shape[0]
        tcr = stats.t.ppf(1 - PC_ALPHA / 2, deg_f)
        c_q = tcr / np.sqrt(deg_f + tcr ** 2)
        vm, pvm, dm = tm.run_test(X=list(X), Y=list(Y), Z=list(Z),
                                  tau_max=TAU_MAX, alpha_or_thres=PC_ALPHA)
        va, pva, da = ta.run_test(X=list(X), Y=list(Y), Z=list(Z),
                                  tau_max=TAU_MAX, alpha_or_thres=PC_ALPHA)
        b_z = np.sqrt(dz) * a_n
        d_n = 8 * s * b_z / (sig0 * lam_z)
        eta_q = c_l * a_n + d_n
        m_q = abs(abs(vm) - c_q)
        actual = abs(va - vm)
        rows.append({
            "seed": seed,
            "triple": "%s|%s|%s" % (X, Y, Z),
            "d_Z": dz,
            "band": S_none(pvm),
            "R_q": vm,
            "Rhat_q": va,
            "m_q": m_q,
            "actual": actual,
            "eta_q": eta_q,
            "flipped": int(bool(dm) != bool(da)),
        })
    return pd.DataFrame(rows), a_n, s, sig0, lam_z


def S_none(pval):
    if pval < 0.01:
        return "strong_dependent"
    if pval < 0.05:
        return "border_dependent"
    if pval < 0.10:
        return "border_independent"
    return "strong_independent"


def main():
    elec = _load_elec()
    frames = []
    for seed in SEEDS:
        df_seed, a_n, s, sig0, lam_z = process_seed(seed, elec)
        frames.append(df_seed)
        print("seed %d done: n=%d flips=%d a_n=%.3f"
              % (seed, len(df_seed), df_seed.flipped.sum(), a_n), flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT_TESTS, index=False)

    order = ["strong_dependent", "border_dependent",
             "border_independent", "strong_independent"]
    summary = out.groupby("band").apply(
        lambda g: pd.Series({
            "n_tests": len(g),
            "flips": g.flipped.sum(),
            "flip_rate": g.flipped.mean(),
            "actual_lt_m": (g.actual < g.m_q).mean(),
            "eta_lt_m": (g.eta_q < g.m_q).mean(),
        })).reindex(order)
    print("\n=== band summary ===")
    print(summary.round(4).to_string())

    per_seed = out.groupby("seed").flipped.agg(["size", "sum", "mean"])
    print("\n=== per-seed flip rate range ===")
    print("min=%.4f median=%.4f max=%.4f"
          % (per_seed["mean"].min(), per_seed["mean"].median(),
             per_seed["mean"].max()))
    print("\noverall: n=%d flips=%d rate=%.4f"
          % (len(out), out.flipped.sum(), out.flipped.mean()))
    print("overall actual<m fraction =", round((out.actual < out.m_q).mean(), 4))
    print("overall eta<m fraction =", round((out.eta_q < out.m_q).mean(), 4))
    print("flips inside actual<m =", out[out.actual < out.m_q].flipped.sum())
    print("saved", OUT_TESTS)


if __name__ == "__main__":
    main()
