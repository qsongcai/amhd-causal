# Adaptive Multi-Harmonic Decomposition for Causal Discovery on Nonstationary Seasonal Time Series

This repository accompanies the manuscript *Mechanism-Preserving Adaptive
Decomposition for Causal Discovery on Nonstationary Seasonal Time Series*.
It provides the full method implementation, the semi-synthetic and real-data
experiment scripts, the result tables, and the LaTeX sources.

## What the method does

Constraint-based causal discovery on seasonal time series is biased by the
seasonal component. A deterministic season, especially when its period drifts
and its shape is non-sinusoidal, induces spurious lagged and contemporaneous
dependencies that algorithms such as PCMCI+ read as causal edges.

The proposed pipeline removes the season while preserving the conditional
independence structure of the mechanism innovations.

1. A chirp model describes periodic drift. The instantaneous period is
   $p(t)=p_0(1+r(t/n)^q)$, with a curvature parameter $q$.
2. The chirp phase $(p_0,r,q)$ is estimated by global grid profiling. The
   amplitude and phase coefficients are then linear and fit in closed form.
3. Multiple harmonics share the same phase. The harmonic order $H$ is
   selected by five-fold blocked cross-validation under the Nyquist
   constraint $H\leq\lfloor p_0/2\rfloor$.
4. A red-noise phase-randomized surrogate gate decides whether a coherent
   season is present. If the gate fails, only a linear detrending is returned.
5. The residuals are passed to PCMCI+ (ParCorr or CMIknn).

The manuscript proves a mechanism-preservation equivalence tied to the
projection distance of the true season, and a Frisch-Waugh bound that
connects misspecification bias to the false-edge channel. It further
establishes an end-to-end consistency theorem (Theorem 1): under bounded
decomposition error, finite-sample concentration of the partial-correlation
tests, and a test margin condition, the recovered PCMCI+ graph agrees with
the true causal graph with high probability and converges to it as the sample
size grows. The full proof, built from six lemmas, is given in the appendix.

## Repository layout

```
.
├── manuscripts/        LaTeX sources, compiled PDF, and figure assets
│   ├── main.tex
│   ├── introduction.tex
│   ├── related_work.tex
│   ├── methodology.tex
│   ├── experiments.tex
│   ├── supplementary.tex
│   ├── references.bib
│   ├── main.pdf
│   └── figures/
├── code/               All runnable Python modules (flat layout for imports)
├── data/
│   ├── elec_components.npz   Processed seasonal skeleton (included)
│   └── README.md             How to obtain and rebuild the raw source
├── results/            Result tables (CSV) and summary plots
├── docs/               Analysis notes and per-package reports
├── requirements.txt
└── LICENSE
```

The `code/` directory uses a flat layout because the modules import each
other by name, for example `from methods import discover` and
`import semi_synthetic as S`. Keep the modules in one directory and add it
to `PYTHONPATH`.

## Core modules

- `semi_synthetic.py`: the main semi-synthetic generator, the multi-harmonic
  design, the blocked cross-validation, and the surrogate gate.
- `scale_dgp.py`: the scaled generator with latent confounders used in the
  scale experiment.
- `nonlinear_chirp_fit.py`: chirp phase, grid definitions, and the grid
  profiling fit.
- `adaptive_chirp.py`, `adaptive_nonlinear_chirp.py`: end-to-end adaptive
  residual matrices.
- `methods.py`: the PCMCI+ discovery wrapper, including the timeout and the
  TPR/FDR/SHD metrics.
- `nonlinear_chain.py`: nonlinear mechanisms for the CMIknn experiment.

## Experiment scripts

The scripts correspond to the experiment packages in the manuscript.

- Oracle ablation (Section on the fitted phase equaling the oracle phase):
  `oracle_ablation_harness.py`, with `oracle_grid_harness.py` for the wider
  phase grid.
- Period applicability boundary: `period_boundary_harness.py` and
  `period_short_harness.py`.
- Nonlinear CMIknn check: `pkg5_harness.py`, with `pkg5_edge_diagnose.py`.
- Scale experiment and the complexity boundary: `pkg6_harness_v2.py`,
  `pkg6_blowup_final.py`, and `pkg6_plot.py`.
- Real-data qualitative checks: `real_prsa_window.py` and
  `real_bike_window.py`.

## Reproduction

Create an environment and install the dependencies.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The PCMCI+ steps require `tigramite`. Set the module path and run a script
from the `code` directory, for example:

```
cd code
PYTHONPATH=. python oracle_ablation_harness.py
```

The processed `data/elec_components.npz` is sufficient for the
semi-synthetic runs. See `data/README.md` to rebuild it from the raw UCI
source. The discovery wrapper enforces a 240-second hard timeout per call so
that pathological units terminate instead of running without bound.

## Reported scope

The main quantitative claims are stated for systems with at most twelve
variables, where every unit is identifiable and the adaptive estimator beats
linear detrending on every unit. The 60-unit scale experiment also contains
units that PCMCI+ cannot thin out or that hit the timeout. Because the shape
oracle fails on the same units, these failures are attributed to the
causal-sufficiency and complexity boundary of PCMCI+, not to the
decomposition. They are reported in the manuscript rather than removed.

## License

Released under the MIT License. See `LICENSE`.
