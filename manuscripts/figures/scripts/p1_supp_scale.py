"""P1 supplementary figure: d=12 scale results including LPCMCI (E8).

Two panels, adjacency FDR and TPR, over the two latent settings. The LPCMCI bar
appears only at n_latent=2 on the adaptive residuals. Means over 25 units.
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
OUT = os.path.join(HERE, "..", "p1_scale_lpcmci.png")

s = pd.read_csv(os.path.join(P1, "p1_scale_e8.csv"))

# one row per (n_latent, pipeline): merge decomp and discoverer into a label
def pipeline(row):
    if row.discoverer == "lpcmci":
        return "adaptive + LPCMCI"
    return "%s + PCMCI+" % row.decomp

s["pipeline"] = s.apply(pipeline, axis=1)
agg = s.groupby(["n_latent", "pipeline"], as_index=False).agg(
    fdr=("adj_fdr", "mean"), tpr=("adj_tpr", "mean"))

pipes = ["detrend + PCMCI+", "adaptive + PCMCI+", "adaptive + LPCMCI",
         "shape_oracle + PCMCI+"]
colors = ["#d6604d", "#2166ac", "#e08214", "#4dac26"]
latents = [0, 2]

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
width = 0.18
x = np.arange(len(latents))

for ax, metric, ylabel in zip(axes, ["fdr", "tpr"],
                              ["Adjacency FDR", "Adjacency TPR"]):
    for k, (p, c) in enumerate(zip(pipes, colors)):
        vals = []
        for nl in latents:
            sel = agg[(agg.n_latent == nl) & (agg.pipeline == p)]
            vals.append(sel[metric].iloc[0] if len(sel) else np.nan)
        ax.bar(x + (k - 1.5) * width, vals, width, color=c, label=p)
    ax.set_xticks(x)
    ax.set_xticklabels(["$n_{\\mathrm{latent}}=0$",
                        "$n_{\\mathrm{latent}}=2$"])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.0)

axes[0].legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8)

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
