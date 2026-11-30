"""Final handling of the single non-converging unit d=20, l=2, s=49, c=200.

Builds the three residual matrices and runs each PCMCI+ discovery in the main
thread under a hard 240 s wall-clock budget via signal.alarm. A call that does
not finish is terminated and marked nonconverged, with no metrics imputed. The
other 59 units all finished within 171 s, so this 240 s budget is uniform and
only this unit crosses it.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import signal
import time
import numpy as np

from methods import discover, metrics
from adaptive_chirp import _detrend
from nonlinear_chirp_fit import chirp_phase
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(raw[k]) for k in raw.files}
raw.close()
N, R, Q = 1000, 0.5, 2.0
BUDGET = 240


class Timeout(Exception):
    pass


def handler(signum, frame):
    raise Timeout()


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
    return 0.0


def shape_oracle_mat(df, cols, meta, shape):
    out = []
    for j, col in enumerate(cols):
        y = df[col].to_numpy(float)
        if j in meta["periods"]:
            p0 = meta["periods"][j]
            phase = chirp_phase(p0, R, Q, N)
            u = phase / (2 * np.pi)
            out.append(_detrend(y - S.real_shape_value(shape, u))[1])
        else:
            out.append(_detrend(y)[1])
    return np.column_stack(out)


def main():
    d, n_latent, seed, client = 20, 2, 49, "200"
    shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
    t0 = time.time()
    df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R, q=Q,
                                   n_latent=n_latent)
    cols = list(df.columns)
    print("make_data %.1fs gt=%d rss=%.0fMB" %
          (time.time() - t0, len(gt), rss_mb()), flush=True)

    builders = [
        ("detrend_only",
         lambda: np.column_stack([_detrend(df[c].to_numpy(float))[1]
                                  for c in cols])),
        ("multiharm_adaptive",
         lambda: S.semi_adaptive_matrix(df, cols, gate_harm=3,
                                        seed=seed * 13, K=100)),
        ("shape_oracle", lambda: shape_oracle_mat(df, cols, meta, shape)),
    ]

    rows = []
    for mname, build in builders:
        tb = time.time()
        mat = build()
        build_s = time.time() - tb
        signal.signal(signal.SIGALRM, handler)
        signal.alarm(BUDGET)
        td = time.time()
        try:
            edges = discover(mat, cols, "parcorr", max_conds=4)
            tpr, fdr, shd = metrics(edges, gt)
            status = "ok"
        except Timeout:
            tpr = fdr = shd = ""
            status = "nonconverged"
        finally:
            signal.alarm(0)
        disc_s = time.time() - td
        rows.append({"d": d, "n_latent": n_latent, "seed": seed,
                     "client": client, "method": mname, "status": status,
                     "TPR": tpr, "FDR": fdr, "SHD": shd, "n_gt": len(gt),
                     "decomp_s": round(build_s, 1),
                     "pcmci_s": round(disc_s, 1)})
        print("%s status=%s build=%.1fs disc=%.1fs rss=%.0fMB" %
              (mname, status, build_s, disc_s, rss_mb()), flush=True)

    import pandas as pd
    out = pd.DataFrame(rows)
    out_csv = os.path.join(HERE, "pkg6_blowup_final.csv")
    out.to_csv(out_csv, index=False)
    print("saved", out_csv, flush=True)


if __name__ == "__main__":
    main()
