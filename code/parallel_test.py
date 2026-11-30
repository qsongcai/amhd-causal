"""Parallel dispatch test using fixed-duration tasks: timing reveals true parallelism."""

import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from multiprocessing import Pool
from concurrent.futures import ProcessPoolExecutor


def work(i):
    time.sleep(3)
    return i


tasks = list(range(24))

t = time.time()
with Pool(8) as p:
    p.map(work, tasks, chunksize=2)
print("Pool.map 8 workers: %.1fs (ideal ~9s, serial ~72s)" % (time.time() - t), flush=True)

t = time.time()
with ProcessPoolExecutor(max_workers=8) as ex:
    list(ex.map(work, tasks))
print("ProcessPoolExecutor 8: %.1fs (ideal ~9s, serial ~72s)" % (time.time() - t), flush=True)
