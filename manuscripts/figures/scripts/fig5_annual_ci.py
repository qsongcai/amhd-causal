"""Figure 5: normalized annual-amplitude bootstrap 95% confidence intervals."""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _style import apply_style, COL_MET, COL_POLL

apply_style()

CSV = os.path.join(os.path.dirname(__file__), "..", "..",
                   "dcd_stress_harness", "annual_uncertainty.csv")
raw = pd.read_csv(CSV)

MET = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]

# Median across the twelve stations for each variable.
g = raw.groupby("variable").agg(
    amp=("annual_amp", "median"),
    lo=("ci_low", "median"),
    hi=("ci_high", "median"),
    width=("ci_width", "median")).reset_index()
g["rel_width"] = g.width / g.amp
g = g.sort_values("rel_width").reset_index(drop=True)

# Normalize every interval to its point estimate so widths are comparable.
g["lo_n"] = g.lo / g.amp
g["hi_n"] = g.hi / g.amp
g["color"] = [COL_MET if v in MET else COL_POLL for v in g.variable]

fig, ax = plt.subplots(figsize=(8.4, 5.2))
y = np.arange(len(g))
for yi, row in g.iterrows():
    ax.plot([row.lo_n, row.hi_n], [yi, yi], color=row.color,
            lw=2.0, alpha=0.85, solid_capstyle="round")
    ax.plot([row.lo_n, row.hi_n], [yi, yi], "|", color=row.color,
            markersize=8, mew=1.6)
    ax.plot(1.0, yi, "o", color=row.color, markersize=7, zorder=3)
    ax.text(row.hi_n + 0.03, yi, f"{row.rel_width:.2f}", va="center",
            fontsize=8.5, color="#252525")

ax.axvline(1.0, color="#525252", ls=":", lw=1.0)
ax.axvspan(0.8, 1.2, color="#2166ac", alpha=0.06)
ax.set_yticks(y)
ax.set_yticklabels(g.variable)
ax.set_xlabel("annual amplitude normalized to its point estimate")
ax.set_title("Bootstrap 95% CI of the annual amplitude (median of 12 stations)")
ax.set_xlim(0, max(g.hi_n) + 0.18)
ax.grid(axis="y", visible=False)

from matplotlib.lines import Line2D
handles = [Line2D([0], [0], color=COL_MET, lw=3, label="meteorological"),
           Line2D([0], [0], color=COL_POLL, lw=3, label="pollutant")]
ax.legend(handles=handles, loc="lower right", framealpha=0.9)

out = os.path.join(os.path.dirname(__file__), "fig5_annual_ci.png")
fig.savefig(out)
print("saved", out)
print(g[["variable", "rel_width"]].to_string(index=False))
