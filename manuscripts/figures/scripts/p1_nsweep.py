"""P1 Figure: sample-size sweep for the large-sample CI diagnostic.

Two panels, FDR and TPR, over n = 1000, 3000, 10000, 30000. The un-decomposed
FDR stays on a high plateau across sample size, while the adaptive pipeline
remains low. Bands mark the 5th to 95th percentile and individual seeds are
overlaid. Fewer seeds are used at the largest sizes.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style, COL_ADAPTIVE, COL_DCD

apply_style()

HERE = os.path.dirname(__file__)
P1 = os.path.join(HERE, "..", "..", "..",
                  "adaptive-seasonal-causal-discovery", "results", "p1")
OUT = os.path.join(HERE, "..", "p1_nsweep.png")

df = pd.read_csv(os.path.join(P1, "p1_nsweep.csv"))
df = df[df.timed_out == 0]
ns = sorted(df.n.unique())

methods = [("detrend", "detrend", COL_DCD),
           ("adaptive", "adaptive (ours)", COL_ADAPTIVE)]

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharex=True)

for ax, metric in zip(axes, ["FDR", "TPR"]):
    for mkey, mlabel, color in methods:
        med, lo, hi = [], [], []
        for n in ns:
            vals = df[(df.n == n) & (df.method == mkey)][metric].to_numpy()
            med.append(np.median(vals))
            lo.append(np.quantile(vals, .05))
            hi.append(np.quantile(vals, .95))
        ax.plot(ns, med, marker="o", color=color, label=mlabel)
        ax.fill_between(ns, lo, hi, color=color, alpha=0.15)
        for n in ns:
            vals = df[(df.n == n) & (df.method == mkey)][metric].to_numpy()
            ax.scatter([n] * len(vals), vals, s=12, color=color, alpha=0.45)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("sample size $n$")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.0)

axes[0].legend(loc="upper right", frameon=True, framealpha=0.9)
fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
