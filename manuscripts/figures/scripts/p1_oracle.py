"""P1 Figure: population-CI tuning grid at n=10000 (E9).

FDR is plotted against pc_alpha for each condition-cardinality cap. Every line
stays on the same high plateau, so internal PCMCI+ tuning cannot sparsify the
skeleton. The dashed reference is the adaptive-residualized FDR at d=12,
showing that only pre-decomposition removes the seasonal false edges.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style

apply_style()

HERE = os.path.dirname(__file__)
P1 = os.path.join(HERE, "..", "..", "..",
                  "adaptive-seasonal-causal-discovery", "results", "p1")
OUT = os.path.join(HERE, "..", "p1_oracle_grid.png")

ora = pd.read_csv(os.path.join(P1, "p1_oracle_e9_v2.csv"))
scale = pd.read_csv(os.path.join(P1, "p1_scale_e8.csv"))

grid = ora[(ora.n_latent == 0) & (ora.p_cont == 0.10)]
adaptive_ref = scale[(scale.n_latent == 0) &
                     (scale.decomp == "adaptive")].adj_fdr.mean()

cap_order = ["3", "4", "5", "none"]
cap_colors = ["#9e9e9e", "#7f7f7f", "#525252", "#252525"]

fig, ax = plt.subplots(figsize=(8.2, 4.5))

for cap, color in zip(cap_order, cap_colors):
    sub = grid[grid.max_conds.astype(str) == cap].sort_values("pc_alpha")
    ax.plot(sub.pc_alpha, sub.FDR, marker="o", color=color,
            label="max conds = %s" % cap)

ax.axhline(adaptive_ref, color="#2166ac", ls="--", lw=1.6,
           label="adaptive residualized (d=12)")

ax.set_xlabel("PCMCI+ significance level $\\mathrm{pc\\_alpha}$")
ax.set_ylabel("False discovery rate")
ax.set_ylim(0, 0.85)
ax.set_xticks([0.01, 0.05, 0.10])
ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)

fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
