"""Figure 4: PRSA residual spectra, annual and daily peaks in two panels."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HARNESS = os.path.join(os.path.dirname(__file__), "..", "..",
                       "dcd_stress_harness")
sys.path.insert(0, HARNESS)
from real_data import load_site  # noqa: E402
from _style import apply_style, COL_RAW, COL_SINGLE, COL_MULTI  # noqa: E402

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


def multi_resid(values, periods):
    design = [np.ones_like(t), t]
    for p in periods:
        design += [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
    design = np.column_stack(design)
    beta, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ beta


resids = [("raw", x - x.mean(), COL_RAW),
          ("single-period", multi_resid(x, [24]), COL_SINGLE),
          ("multi-period", multi_resid(x, [24, 8766]), COL_MULTI)]


def period_spectrum(r):
    spec = np.abs(np.fft.rfft(r * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)
    keep = freqs > 0
    return 1.0 / freqs[keep], spec[keep]


fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)

# Left: annual band.
for name, r, c in resids:
    pp_, spec = period_spectrum(r)
    m = (pp_ <= 20000) & (pp_ >= 800)
    axL.plot(pp_[m], spec[m], color=c, lw=1.2, label=name)
axL.axvline(8766, color="#252525", ls=":", lw=1.1)
axL.text(8766 * 1.05, 2e9, "1 year", rotation=90, va="top", fontsize=8.5)
axL.set_xlim(20000, 800)
axL.set_xlabel("period (hours)")
axL.set_ylabel("spectral power (log scale)")
axL.set_title("(a) annual band")
axL.set_yscale("log")

# Right: daily band.
for name, r, c in resids:
    pp_, spec = period_spectrum(r)
    m = (pp_ <= 60) & (pp_ >= 8)
    axR.plot(pp_[m], spec[m], color=c, lw=1.2, label=name)
axR.axvline(24, color="#252525", ls=":", lw=1.1)
axR.text(24.6, 2e9, "24 h", rotation=90, va="top", fontsize=8.5)
axR.set_xlim(60, 8)
axR.set_xlabel("period (hours)")
axR.set_title("(b) daily band")
axR.legend(loc="lower right", framealpha=0.9)

fig.suptitle("Residual spectra at Aotizhongxin, TEMP", fontsize=10.5)
out = os.path.join(os.path.dirname(__file__), "fig4_spectrum.png")
fig.savefig(out)
print("saved", out)
