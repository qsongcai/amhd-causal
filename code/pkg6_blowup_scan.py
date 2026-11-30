"""Scan all 60 package-6 units for the PCMCI+ combinatorial blow-up.

Each unit's detrend-only discovery runs in an independent subprocess with a
wall-clock timeout. Units that do not finish in time are terminated and marked
as blow-ups. At most ``PARALLEL`` processes run concurrently.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "REMOTE_STRESS_ROOT/envs/dcd/bin/python"
DIMS = (12, 16, 20)
LATENTS = (0, 2)
CLIENTS = ("100", "200")
SEEDS = tuple(range(45, 50))
PARALLEL = 24
TIMEOUT = 240
MAX_CONDS = sys.argv[1] if len(sys.argv) > 1 else "-1"


def build_tasks():
    return [(d, l, s, c) for d in DIMS for l in LATENTS
            for c in CLIENTS for s in SEEDS]


def launch(task):
    d, l, s, c = task
    env = dict(os.environ,
               PYTHONPATH="REMOTE_STRESS_ROOT/DCD/src",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    return subprocess.Popen(
        [PY, "pkg6_blowup_worker.py", str(d), str(l), str(s), str(c),
         MAX_CONDS], cwd=HERE, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)


def main():
    tasks = build_tasks()
    pending = list(tasks)
    running = []
    records = []
    wall0 = time.time()
    while pending or running:
        while pending and len(running) < PARALLEL:
            task = pending.pop(0)
            running.append((task, launch(task), time.time()))
        time.sleep(1.0)
        still = []
        for task, proc, start in running:
            rc = proc.poll()
            if rc is None:
                if time.time() - start > TIMEOUT:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    d, l, s, c = task
                    records.append({"d": d, "n_latent": l, "seed": s,
                                    "client": c, "max_conds": int(MAX_CONDS),
                                    "discover_s": TIMEOUT, "blowup": True})
                else:
                    still.append((task, proc, start))
            else:
                out = proc.stdout.read().strip()
                if rc == 0 and out:
                    rec = json.loads(out.splitlines()[-1])
                    rec["blowup"] = False
                    records.append(rec)
                else:
                    d, l, s, c = task
                    records.append({"d": d, "n_latent": l, "seed": s,
                                    "client": c, "max_conds": int(MAX_CONDS),
                                    "blowup": True, "error": proc.stderr.read()[:200]})
        running = still

    df = pd.DataFrame(records).sort_values(["d", "n_latent", "client", "seed"])
    tag = f"maxc{MAX_CONDS}" if MAX_CONDS != "-1" else "uncapped"
    out_path = os.path.join(HERE, f"pkg6_blowup_{tag}.csv")
    df.to_csv(out_path, index=False)
    n_blow = int(df["blowup"].sum())
    print(f"elapsed {time.time()-wall0:.0f}s units={len(df)} blowups={n_blow}")
    cols = ["d", "n_latent", "client", "seed", "blowup", "discover_s",
            "peak_mb", "edges", "TPR", "FDR", "SHD"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))
    print("saved", out_path)


if __name__ == "__main__":
    main()
