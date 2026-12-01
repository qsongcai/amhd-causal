"""Figure 7: real series decomposition into observed, seasonal, and residual."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HARNESS = os.path.join(os.path.dirname(__file__), "..", "..",
                       "dcd_stress_harness")
sys.path.insert(0, HARNESS)
from real_data import load_site  # noqa: E402
from _style import apply_style, COL_GRID, COL_ADAPTIVE, COL_DCD  # noqa: E402

apply_style()

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..",
                         "uci_data", "prsa2017",
                         "PRSA_Data_20130301-20170228")
files = sorted(os.path.join(DATA_ROOT, f) for f in os.listdir(DATA_ROOT)
               if f.endswith(".csv"))
aoti = [f for f in files if "Aotizhongxin" in f][0]
df, station = load_site(aoti)
x = df["TEMP"].values.astype(float)
n = len(x)
t = np.arange(n)

# Full design with intercept, trend, and daily plus annual harmonics.
design = [np.ones_like(t), t,
          np.sin(2 * np.pi * t / 24), np.cos(2 * np.pi * t / 24),
          np.sin(2 * np.pi * t / 8766), np.cos(2 * np.pi * t / 8766)]
design = np.column_stack(design)
beta, _, _, _ = np.linalg.lstsq(design, x, rcond=None)
fitted = design @ beta
seasonal = design[:, 2:] @ beta[2:]
resid = x - fitted

# A 60-day window so the daily cycle is visible.
s, e = 3000, 4440
days = (t - s) / 24.0

fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.4), sharex=True)
panels = [
    ("(a) observed series", x, COL_GRID),
    ("(b) extracted seasonal component (24 h + 1 year)", seasonal, COL_ADAPTIVE),
    ("(c) residual", resid, COL_DCD),
]
for ax, (title, vals, c) in zip(axes, panels):
    ax.plot(days[s:e], vals[s:e], color=c, lw=1.1)
    ax.set_ylabel("TEMP")
    ax.set_title(title, loc="left")

axes[-1].set_xlabel("days within the selected 60-day window")
fig.suptitle("Multi-period decomposition at Aotizhongxin", fontsize=10.5)
out = os.path.join(os.path.dirname(__file__), "fig7_decomposition.png")
fig.savefig(out)
print("saved", out)
print("raw sd=%.3f, residual sd=%.3f" % (np.std(x), np.std(resid)))
