"""P1 Figure: GP chirp versus adaptive and detrend (E7).

Two panels, FDR and TPR, over the three shared designs. The GP pipeline is the
strict Zhao et al. (2023) state-space estimator. GP uses 24 seeds, the other
two use 100 seeds, and all points are means.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
P1 = os.path.join(HERE, "..", "..", "..",
                  "adaptive-seasonal-causal-discovery", "results", "p1")
OUT = os.path.join(HERE, "..", "p1_gp_compare.png")

designs = ["E1_offgrid", "E3_piecewise", "E5_common"]
xlabels = ["off-grid", "piecewise", "common period"]

gp = pd.read_csv(os.path.join(P1, "p1_gp_e7.csv"))
core = pd.read_csv(os.path.join(P1, "p1_core.csv"))
core = core.groupby(["design", "method"], as_index=False).agg(
    FDR=("FDR", "mean"), TPR=("TPR", "mean"))

methods = [
    ("gp_chirp", "GP chirp", "#e08214"),
    ("detrend", "detrend", "#d6604d"),
    ("adaptive", "adaptive (ours)", "#2166ac"),
]

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharex=True)
width = 0.25
x = np.arange(len(designs))

for ax, metric in zip(axes, ["FDR", "TPR"]):
    for k, (mkey, mlabel, mcolor) in enumerate(methods):
        vals = []
        for dname in designs:
            if mkey == "gp_chirp":
                vals.append(gp[gp.design == dname][metric].mean())
            else:
                vals.append(core[(core.design == dname) &
                                 (core.method == mkey)][metric].iloc[0])
        ax.bar(x + (k - 1) * width, vals, width, color=mcolor,
               label=mlabel, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_xlabel("")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.0)

axes[0].legend(loc="upper right", frameon=True, framealpha=0.9)

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
