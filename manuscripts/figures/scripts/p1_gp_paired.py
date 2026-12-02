"""P1 Figure: paired GP versus adaptive FDR difference on the common 24 seeds.

Each point is the within-seed FDR difference (GP chirp minus adaptive) for one
of the three designs, so the comparison uses identical generated data. Points
above the zero line are seeds where GP produces more false edges, and the short
horizontal bar marks the median paired difference.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style, COL_SINGLE

apply_style()

HERE = os.path.dirname(__file__)
P1 = os.path.join(HERE, "..", "..", "..",
                  "adaptive-seasonal-causal-discovery", "results", "p1")
OUT = os.path.join(HERE, "..", "p1_gp_paired.png")

df = pd.read_csv(os.path.join(P1, "p1_gp_paired.csv"))
wide = df.pivot_table(index=["design", "seed"], columns="method",
                      values="FDR").reset_index()
wide["diff"] = wide["gp_chirp"] - wide["adaptive"]

designs = ["E1_offgrid", "E3_piecewise", "E5_common"]
xlabels = ["off-grid", "piecewise", "common period"]

fig, ax = plt.subplots(figsize=(7.2, 4.4))
rng = np.random.RandomState(0)
for i, d in enumerate(designs):
    vals = wide[wide.design == d]["diff"].to_numpy()
    jitter = rng.uniform(-0.12, 0.12, size=len(vals))
    ax.scatter(np.full(len(vals), i) + jitter, vals, s=18,
               color=COL_SINGLE, alpha=0.7)
    ax.hlines(np.median(vals), i - 0.22, i + 0.22, color="#252525", lw=2)

ax.axhline(0, color="#252525", lw=1.0, ls="--")
ax.set_xticks(range(len(designs)))
ax.set_xticklabels(xlabels)
ax.set_ylabel("paired FDR difference (GP $-$ adaptive)")
ax.set_ylim(-0.2, 0.95)
fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
