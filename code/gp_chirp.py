"""State-space GP chirp baseline, a faithful reproduction of Zhao et al. (2023).

Given a single univariate series, the module calibrates the GP-SDE by maximum
likelihood (L-BFGS-B on the filter negative log-likelihood) and then runs an
extended Kalman filter and smoother. It returns the smoothed chirp, the
instantaneous frequency and the residual. If MLE fails, the routine falls back
to a linear-detrend residual and reports the failure.

JAX uses double precision. Jitted functions are module level so the compile cost
is paid once per process.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import jax
import jax.numpy as jnp

from chirpgp.models import g, g_inv, build_chirp_model
from chirpgp.filters_smoothers import ekf, eks
from nonlinear_drift_check import auto_period

jax.config.update("jax_enable_x64", True)

_DT = 1.0


def _fft_dominant_freq(y: np.ndarray) -> float:
    """Frequency of the strongest FFT peak, excluding the near-zero band."""
    z = np.asarray(y, float)
    z = z - z.mean()
    freqs = np.fft.rfftfreq(len(z))
    power = np.abs(np.fft.rfft(z)) ** 2
    valid = freqs >= 1.0 / 60.0  # longest candidate period in our protocol
    if not valid.any():
        return 1.0 / 30.0
    idx = np.argmax(np.where(valid, power, -np.inf))
    return float(freqs[idx])


def _to_params(theta):
    return jnp.array([*g(theta[:5]), theta[5]])


@jax.jit
def _nll(theta, Xi, ys):
    params = _to_params(theta)
    _, _, m_and_cov, m0, P0, H = build_chirp_model(params)
    return jnp.asarray(ekf(m_and_cov, H, Xi, m0, P0, _DT, ys)[-1]).sum()


@jax.jit
def _filter_smooth(theta, Xi, ys):
    params = _to_params(theta)
    _, _, m_and_cov, m0, P0, H = build_chirp_model(params)
    mfs, Pfs, _ = ekf(m_and_cov, H, Xi, m0, P0, _DT, ys)
    mss, Pss = eks(m_and_cov, mfs, Pfs, _DT)
    return mss, Pss


def _bounds():
    lo_pos = jnp.array([1e-3, 1e-3, 1e-3, 5.0, 1e-3])
    hi_pos = jnp.array([1.0, 1.0, 1.0, 1000.0, 2.0])
    lo = jnp.array([*g_inv(lo_pos), -10.0])
    hi = jnp.array([*g_inv(hi_pos), 3.0])
    return list(zip(np.asarray(lo), np.asarray(hi)))


def gp_chirp_fit(y: np.ndarray, Xi: float = 0.02,
                 maxiter: int = 200) -> Tuple[np.ndarray, Dict]:
    """Fit the GP chirp and return (residual, info).

    info carries the smoothed chirp, the instantaneous frequency, the positive
    parameters and a success flag. On MLE failure the residual is the detrend
    residual and success is False.
    """
    import scipy.optimize
    from adaptive_chirp import _detrend

    ys = np.asarray(y, dtype=float)
    n = len(ys)

    # Candidate initial frequencies: FFT dominant peak and the harmonic-regression
    # period. Multi-start MLE avoids local modes caused by period ambiguity.
    f_fft = _fft_dominant_freq(ys)
    p_guess = int(auto_period(ys)) or 30
    f_auto = 1.0 / max(p_guess, 2)
    f_candidates = sorted({round(f_fft, 5), round(f_auto, 5)})
    pos_init = jnp.array([0.05, 0.05, 0.1, 80.0, 0.5])

    def obj_np(theta):
        v, gv = jax.value_and_grad(_nll)(jnp.asarray(theta), Xi, jnp.asarray(ys))
        return float(v), np.asarray(gv)

    best = None
    for f0 in f_candidates:
        theta0 = np.asarray([*g_inv(pos_init), float(g_inv(jnp.array(f0)))])
        res = scipy.optimize.minimize(obj_np, theta0, jac=True,
                                      method="L-BFGS-B", bounds=_bounds(),
                                      options={"maxiter": maxiter})
        if res.success and np.isfinite(res.x).all():
            if best is None or res.fun < best.fun:
                best = res

    info: Dict = {"success": best is not None}
    if best is None:
        info.update({"chirp": None, "freq": None, "params": None})
        return _detrend(ys)[1], info

    mss, _ = _filter_smooth(jnp.asarray(best.x), Xi, jnp.asarray(ys))
    mss = np.asarray(mss)
    smoothed = mss[:, 1]
    freq = np.asarray(g(jnp.asarray(mss[:, 2])))
    if not np.isfinite(smoothed).all() or not np.isfinite(freq).all():
        info.update({"chirp": None, "freq": None, "params": None})
        info["success"] = False
        return _detrend(ys)[1], info

    info.update({"chirp": smoothed, "freq": freq,
                 "params": np.asarray(_to_params(jnp.asarray(best.x)))})
    return ys - smoothed, info


def gp_chirp_matrix(df, cols) -> np.ndarray:
    """Residual matrix from the GP chirp fit applied to every column."""
    out = []
    for col in cols:
        resid, _ = gp_chirp_fit(np.asarray(df[col], float))
        out.append(resid)
    return np.column_stack(out)
