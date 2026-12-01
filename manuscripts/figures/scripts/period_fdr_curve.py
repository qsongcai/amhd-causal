"""Regenerate FDR vs seasonal period.

The phase reference line uses phase_oracle_cvH (true phase, CV-selected order),
which is the oracle that the main text compares against. The adaptive estimator
equals this oracle run by run, so the two lines overlap.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import apply_style, COL_ADAPTIVE, COL_ORACLE, COL_DCD

ROOT = Path(__file__).resolve().parents[3]

frames = []
for name in ["period_boundary.csv", "period_boundary_short.csv"]:
    frames.append(pd.read_csv(ROOT / name))
raw = pd.concat(frames, ignore_index=True)

summary = (
    raw.groupby(["p", "method"])["FDR"]
    .agg(mean="mean", q95=lambda x: x.quantile(0.95))
    .reset_index()
)


def series(method):
    sub = summary[summary.method == method].sort_values("p")
    return sub["p"].values, sub["mean"].values, sub["q95"].values


apply_style()
fig, ax = plt.subplots(figsize=(11, 6))

p_a, mean_a, q95_a = series("multiharm_adaptive")
ax.plot(p_a, mean_a, color=COL_DCD, marker="o", ms=5,
        label="Adaptive (data-driven)")
ax.fill_between(p_a, mean_a, q95_a, color=COL_DCD, alpha=0.18,
                label="Adaptive 95th percentile")

p_p, mean_p, _ = series("phase_oracle_cvH")
ax.plot(p_p, mean_p, color=COL_ADAPTIVE, marker="o", ms=5,
        label="Phase oracle (CV order)")

p_s, mean_s, _ = series("shape_oracle")
ax.plot(p_s, mean_s, color=COL_ORACLE, marker="o", ms=5,
        label="Shape oracle (upper bound)")

# Nyquist boundaries: H <= floor(p/2). Vertical lines separate the bands.
for boundary, label in [(5.5, r"H$\leq$2"), (7.5, r"H$\leq$3"),
                        (9.5, r"H$\leq$4")]:
    ax.axvline(boundary, color="#7f7f7f", ls=":", lw=1.1)
ax.text(4.7, 0.95, r"H$\leq$2", color="#525252", ha="center")
ax.text(6.5, 0.95, r"H$\leq$3", color="#525252", ha="center")
ax.text(8.5, 0.95, r"H$\leq$4", color="#525252", ha="center")

ax.set_xlabel("Seasonal period p (samples per cycle)")
ax.set_ylabel("False discovery rate")
ax.set_ylim(0, 1.0)
ax.set_title("FDR vs seasonal period (n=1000, r=0.5, q=2, 30 runs per point)")
ax.legend(loc="upper right", framealpha=0.95)

out = ROOT / "paper" / "figures" / "period_fdr_curve.png"
fig.savefig(out)
print("saved", out)
