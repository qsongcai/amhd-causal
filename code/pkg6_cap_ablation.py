"""Ablation: for representative normal units, compare PCMCI+ results under
max_conds_dim=4 versus the unrestricted default. The goal is to test whether
the condition cap leaves normal-unit estimates unchanged, as intended, and to
quantify any difference. Each unrestricted call is guarded by signal.alarm so
an unexpectedly hard call cannot hang the run.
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
from scale_dgp import make_scale_data
import semi_synthetic as S

HERE = os.path.dirname(os.path.abspath(__file__))
raw = np.load(os.path.join(HERE, "elec_components.npz"))
ELEC = {k: np.asarray(raw[k]) for k in raw.files}
raw.close()
N, R, Q = 1000, 0.5, 2.0

UNITS = [
    (12, 0, 46, "100"),
    (16, 2, 47, "200"),
    (20, 0, 48, "100"),
    (20, 2, 46, "100"),
]


class Timeout(Exception):
    pass


def handler(signum, frame):
    raise Timeout()


def timed_discover(mat, cols, cap):
    signal.signal(signal.SIGALRM, handler)
    signal.alarm(240)
    t0 = time.time()
    try:
        edges = discover(mat, cols, "parcorr", max_conds=cap)
        dt = time.time() - t0
        signal.alarm(0)
        return edges, dt, None
    except Timeout:
        return None, time.time() - t0, "TIMEOUT"
    finally:
        signal.alarm(0)


def main():
    for d, n_latent, seed, client in UNITS:
        shape, pool = ELEC[f"shape{client}"], ELEC[f"innov{client}"]
        df, gt, meta = make_scale_data(d, N, shape, pool, seed=seed, r=R,
                                       q=Q, n_latent=n_latent)
        cols = list(df.columns)
        mat = np.column_stack([_detrend(df[c].to_numpy(float))[1]
                               for c in cols])
        print("\nunit d=%d l=%d s=%d c=%s gt=%d" %
              (d, n_latent, seed, client, len(gt)), flush=True)
        for cap in (4, None):
            edges, dt, err = timed_discover(mat, cols, cap)
            if err:
                print("  cap=%s %s %.1fs" % (cap, err, dt), flush=True)
            else:
                tpr, fdr, shd = metrics(edges, gt)
                print("  cap=%-4s TPR=%.3f FDR=%.3f SHD=%d edges=%d "
                      "t=%.1fs" % (str(cap), tpr, fdr, shd, len(edges), dt),
                      flush=True)


if __name__ == "__main__":
    main()
