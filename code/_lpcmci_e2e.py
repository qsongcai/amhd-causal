"""End-to-end check: LPCMCI vs PCMCI+ on a P1 DGP, unified PAG scoring."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import numpy as np
import p1_dgp as P
from lpcmci_wrapper import (run_lpcmci, run_pcmciplus_graph, pag_metrics)

df, meta = P.e6_none(400, seed=0, gaussian=True)
gt = meta["gt"]
cols = list(df.columns)
data = df[cols].to_numpy()
print("cols:", cols, "n GT:", len(gt))

t0 = time.time()
g_pcmci = run_pcmciplus_graph(data, cols, tau_max=2, pc_alpha=.05, max_conds=4)
print("PCMCI+ %.1fs" % (time.time() - t0),
      {k: (round(v, 3) if isinstance(v, float) else v)
       for k, v in pag_metrics(g_pcmci, gt, cols, 2).items()})

t0 = time.time()
g_lpc = run_lpcmci(data, cols, tau_max=2, pc_alpha=.05)
print("LPCMCI %.1fs" % (time.time() - t0),
      {k: (round(v, 3) if isinstance(v, float) else v)
       for k, v in pag_metrics(g_lpc, gt, cols, 2).items()})
