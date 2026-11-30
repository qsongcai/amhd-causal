"""Verify the fix: materialize the npz before fork (no shared file handle)."""

import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "elec_components.npz")

# Materialize into plain in-memory ndarrays and close the file BEFORE fork.
_raw = np.load(NPZ)
ELEC = {k: np.asarray(_raw[k]) for k in _raw.files}
_raw.close()


def w_materialized(i):
    s = ELEC["shape100"]
    v = ELEC["innov100"]
    time.sleep(2)
    return len(s) + len(v)


def w_perworker(i):
    d = np.load(NPZ)  # independent handle per process
    s = np.asarray(d["shape100"])
    v = np.asarray(d["innov100"])
    d.close()
    time.sleep(2)
    return len(s) + len(v)


tasks = list(range(24))

t = time.time()
with Pool(8) as p:
    p.map(w_materialized, tasks, chunksize=2)
print("pre-fork materialized: %.1fs (ideal ~8s)" % (time.time() - t), flush=True)

t = time.time()
with Pool(8) as p:
    p.map(w_perworker, tasks, chunksize=2)
print("per-worker load: %.1fs (ideal ~8s)" % (time.time() - t), flush=True)
