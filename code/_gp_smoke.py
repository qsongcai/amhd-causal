"""Minimal end-to-end check of the official chirpgp EKF/EKS on our time scale.

Unit time step (dt=1), low frequency (period around 30, so f ~ 0.033 per step).
No MLE here: parameters are hand-set to verify JAX jit, filtering and smoothing.
"""
import math
import jax
import jax.numpy as jnp
from chirpgp.models import build_chirp_model, g, g_inv
from chirpgp.filters_smoothers import ekf, eks

jax.config.update("jax_enable_x64", True)

n = 200
dt = 1.0
ts = jnp.arange(n)

# Constant-period chirp, period 30 (f = 1/30), plus mild measurement noise.
true_f = 1.0 / 30.0
key = jax.random.PRNGKey(0)
ys = jnp.sin(2 * math.pi * true_f * ts) + 0.1 * jax.random.normal(key, (n,))

# Hand-set model parameters: lam, b, delta, ell, sigma, m0_1.
v0 = float(g_inv(jnp.array(true_f)))
params = jnp.array([0.1, 0.05, 0.1, 50.0, 0.3, v0])
_, _, m_and_cov, m0, P0, H = build_chirp_model(params)

mfs, Pfs, nll = ekf(m_and_cov, H, 0.01, m0, P0, dt, ys)
mss, Pss = eks(m_and_cov, mfs, Pfs, dt)

est_f = g(mss[:, 2])
print("initial V for f=1/30: %.3f" % v0)
print("nll=%.2f" % float(jnp.asarray(nll).sum()))
print("estimated f: first=%.4f mid=%.4f last=%.4f (true %.4f)"
      % (float(est_f[1]), float(est_f[n // 2]), float(est_f[-1]), true_f))
print("estimated signal u1: sd=%.3f (observed sd=%.3f)"
      % (float(mss[:, 1].std()), float(ys.std())))
print("filter covariance positive:", bool((Pfs > -1e-12).all()))
