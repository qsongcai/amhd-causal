"""P1 seasonal DGPs for the first-round review (review points 8 and 9).

The six-variable mechanistic core is built exactly once and shared by every
seasonal design, so results differ only through the seasonal component m_j(t).
Each generator returns a DataFrame and a metadata dict. The ground-truth edge
set is always GT6 from stress_dgp, and the metadata also exposes the true
seasonal component of every variable (an array or None) under the key
``season`` so that the shape oracle can be evaluated without rebuilding logic.

A real (non-sinusoidal) shape template or a plain sinusoid can be selected.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from stress_dgp import GT6, BASE_PERIODS, COLS, _innovations
from nonlinear_chirp_fit import chirp_phase
import semi_synthetic as S

# Off-grid continuous parameters used in E1.
OFFGRID_P = {30: 29.7, 45: 44.3, 15: 14.8, 12: 11.6}
OFFGRID_R = (0.37, 0.73)
OFFGRID_Q = (1.7, 2.3)


# ---------------------------------------------------------------- mechanism
def mechanism(n: int, seed: int, pool=None, gaussian: bool = False):
    """Return the six mechanistic innovation series without any seasonality."""
    if gaussian:
        return _innovations(np.random.RandomState(seed), n)
    rng = np.random.RandomState(seed)
    w = [S.bootstrap_innovations(pool, n, rng) for _ in range(6)]
    return S.causal_chain(w, n)


def _shape_value(shape: Optional[np.ndarray], phase: np.ndarray) -> np.ndarray:
    if shape is None:
        return np.sin(phase)
    return S.real_shape_value(shape, phase / (2 * math.pi))


def _assemble(n: int, E: Sequence[np.ndarray],
              season_funcs: Sequence[Optional[np.ndarray]],
              trend_k: Optional[dict] = None) -> pd.DataFrame:
    t = np.arange(n)
    trend_k = trend_k or {}
    out = {}
    for k, col in enumerate(COLS):
        sf = season_funcs[k]
        if sf is None:
            tr = trend_k.get(k, 0.0)
            out[col] = 10.0 + tr * t + E[k]
        else:
            out[col] = 10.0 + sf + E[k]
    return pd.DataFrame(out)


def _trends():
    # x4 carries the 0.15 linear trend, matching make_semi / stress baselines.
    return {3: 0.15}


def piecewise_phase(periods: Sequence[float], n: int) -> np.ndarray:
    """Phase from a piecewise-constant instantaneous period."""
    inst = np.empty(n)
    bounds = np.linspace(0, n, len(periods) + 1)
    for seg, p in enumerate(periods):
        lo, hi = int(bounds[seg]), int(bounds[seg + 1])
        inst[lo:hi] = p
    return 2 * math.pi * np.cumsum(1.0 / inst)


# ------------------------------------------------------------ season builder
def build_season(design: str, n: int, shape: Optional[np.ndarray] = None,
                 shape_b: Optional[np.ndarray] = None,
                 **params) -> List[Optional[np.ndarray]]:
    """Construct the deterministic seasonal component for every variable.

    Returns a list aligned with COLS. An entry is the true seasonal array
    m_j(t) or None when the variable has no seasonal component.
    """
    t = np.arange(n)
    funcs: List[Optional[np.ndarray]] = []

    if design == "E1_offgrid":
        r, q = OFFGRID_R[0], OFFGRID_Q[0]
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                funcs.append(_shape_value(
                    shape, chirp_phase(OFFGRID_P[p0], r, q, n)))

    elif design == "E3_piecewise":
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                ps = [p0, p0 * 0.8, p0 * 0.6]
                funcs.append(_shape_value(shape, piecewise_phase(ps, n)))

    elif design == "E3_phase_jump":
        jump = params.get("jump", math.pi / 2)
        r, q = 0.3, 1.0
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                phase = np.array(chirp_phase(p0, r, q, n))
                phase[n // 2:] += jump
                funcs.append(_shape_value(shape, phase))

    elif design == "E3_nonmonotone":
        strength = params.get("strength", 0.3)
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                inst = p0 * (1.0 + strength * np.abs(2.0 * t / n - 1.0))
                phase = 2 * math.pi * np.cumsum(1.0 / inst)
                funcs.append(_shape_value(shape, phase))

    elif design == "E4_amplitude":
        mod = params.get("mod", 0.5)
        amp = 1.0 + mod * np.sin(2 * math.pi * t / max(n / 2, 1))
        r, q = 0.3, 1.0
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                funcs.append(amp * _shape_value(
                    shape, chirp_phase(p0, r, q, n)))

    elif design == "E4_waveform":
        w = t / max(n - 1, 1)
        r, q = 0.3, 1.0
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                phase = chirp_phase(p0, r, q, n)
                sa = _shape_value(shape, phase)
                sb = _shape_value(shape_b, phase)
                funcs.append((1.0 - w) * sa + w * sb)

    elif design == "E5_common":
        common_p = params.get("common_p", 30.0)
        r, q = 0.3, 1.0
        base_phase = chirp_phase(common_p, r, q, n)
        offsets = np.linspace(0.0, 2.8, 6)
        j_season = 0
        for col in COLS:
            if BASE_PERIODS[col] is None:
                funcs.append(None)
            else:
                funcs.append(_shape_value(
                    shape, base_phase + offsets[j_season]))
                j_season += 1

    elif design == "E5_near":
        near_periods = (28.0, 30.0, 32.0, 33.0)
        r, q = 0.3, 1.0
        j_season = 0
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                pp0 = near_periods[j_season % len(near_periods)]
                j_season += 1
                funcs.append(_shape_value(shape, chirp_phase(pp0, r, q, n)))

    elif design == "E6_none":
        funcs = [None] * 6

    elif design == "E6_weak":
        amplitude = params.get("amplitude", 0.3)
        r, q = 0.3, 1.0
        for col in COLS:
            p0 = BASE_PERIODS[col]
            if p0 is None:
                funcs.append(None)
            else:
                funcs.append(amplitude * _shape_value(
                    shape, chirp_phase(p0, r, q, n)))
    else:
        raise ValueError(f"unknown design {design}")
    return funcs


# ------------------------------------------------------------ DGP generators
def _make(design, n, seed, pool, shape, shape_b, gaussian, extra_meta, **params):
    E = mechanism(n, seed, pool, gaussian)
    funcs = build_season(design, n, shape=shape, shape_b=shape_b, **params)
    df = _assemble(n, E, funcs, _trends())
    meta = {"design": design, "gt": list(GT6), "season": funcs, **extra_meta}
    return df, meta


def e1_offgrid(n, seed=45, pool=None, shape=None, gaussian=False, **_):
    return _make("E1_offgrid", n, seed, pool, shape, None, gaussian,
                 {"r": OFFGRID_R[0], "q": OFFGRID_Q[0]})


def e3_piecewise(n, seed=45, pool=None, shape=None, gaussian=False, **_):
    return _make("E3_piecewise", n, seed, pool, shape, None, gaussian, {})


def e3_phase_jump(n, seed=45, pool=None, shape=None, gaussian=False,
                  jump=math.pi / 2, **_):
    return _make("E3_phase_jump", n, seed, pool, shape, None, gaussian,
                 {"jump": jump}, jump=jump)


def e3_nonmonotone(n, seed=45, pool=None, shape=None, gaussian=False,
                   strength=0.3, **_):
    return _make("E3_nonmonotone", n, seed, pool, shape, None, gaussian,
                 {"strength": strength}, strength=strength)


def e4_amplitude(n, seed=45, pool=None, shape=None, gaussian=False,
                 mod=0.5, **_):
    return _make("E4_amplitude", n, seed, pool, shape, None, gaussian,
                 {"mod": mod}, mod=mod)


def e4_waveform(n, seed=45, pool=None, shape=None, shape_b=None,
                gaussian=False, **_):
    return _make("E4_waveform", n, seed, pool, shape, shape_b, gaussian, {})


def e5_common(n, seed=45, pool=None, shape=None, gaussian=False,
              common_p=30.0, **_):
    return _make("E5_common", n, seed, pool, shape, None, gaussian,
                 {"common_p": common_p}, common_p=common_p)


def e5_near(n, seed=45, pool=None, shape=None, gaussian=False, **_):
    return _make("E5_near", n, seed, pool, shape, None, gaussian, {})


def e6_none(n, seed=45, pool=None, gaussian=True, **_):
    return _make("E6_none", n, seed, pool, None, None, gaussian, {})


def e6_weak(n, seed=45, pool=None, shape=None, gaussian=False,
            amplitude=0.3, **_):
    return _make("E6_weak", n, seed, pool, shape, None, gaussian,
                 {"amplitude": amplitude}, amplitude=amplitude)


P1_FUNCS = {
    "E1_offgrid": e1_offgrid,
    "E3_piecewise": e3_piecewise,
    "E3_phase_jump": e3_phase_jump,
    "E3_nonmonotone": e3_nonmonotone,
    "E4_amplitude": e4_amplitude,
    "E4_waveform": e4_waveform,
    "E5_common": e5_common,
    "E5_near": e5_near,
    "E6_none": e6_none,
    "E6_weak": e6_weak,
}
