"""MLE of chirpgp EKF on a drifting chirp at our time scale, with bounded params.

A drifting chirp gives a finite optimal length scale, unlike the constant-freq
degenerate case. Bounds keep the optimizer away from inf / zero dispersion.
"""
import math
import numpy as np
import scipy.optimize
import jax
import jax.numpy as jnp
from chirpgp.models import g, g_inv, build_chirp_model
from chirpgp.filters_smoothers import ekf, eks

jax.config.update("jax_enable_x64", True)

n = 600
dt = 1.0
ts = jnp.arange(n)
r_true = 0.3
# Linear chirp: inst period grows from 30 by r_true over the window.
inst = 30.0 * (1.0 + r_true * ts / n)
phase = 2 * math.pi * jnp.cumsum(1.0 / inst)
true_f = 1.0 / inst
key = jax.random.PRNGKey(2)
Xi = 0.02
ys = jnp.sin(phase) + math.sqrt(Xi) * jax.random.normal(key, (n,))

pos_init = jnp.array([0.05, 0.05, 0.1, 80.0, 0.5])  # lam, b, delta, ell, sigma
m0_v = float(g_inv(jnp.array(1.0 / 30.0)))
theta0 = jnp.array([*g_inv(pos_init), m0_v])

# Bounds on unconstrained theta; first five are g_inv of positive bounds, last raw.
lo_pos, hi_pos = jnp.array([1e-3, 1e-3, 1e-3, 5.0, 1e-3]), jnp.array([2., 2., 2., 500., 3.])
bounds = [jnp.array([*g_inv(lo_pos), -8.0]), jnp.array([*g_inv(hi_pos), 2.0])]


def to_params(theta):
    return jnp.array([*g(theta[:5]), theta[5]])


def obj_func(theta):
    _, _, m_and_cov, m0, P0, H = build_chirp_model(to_params(theta))
    return jnp.asarray(ekf(m_and_cov, H, Xi, m0, P0, dt, ys)[-1]).sum()


@jax.jit
def val_and_grad(theta):
    return jax.value_and_grad(obj_func)(theta)


def obj_np(theta):
    v, gv = val_and_grad(jnp.asarray(theta))
    return float(v), np.asarray(gv)


scipy_bounds = list(zip(np.asarray(bounds[0]), np.asarray(bounds[1])))
res = scipy.optimize.minimize(obj_np, np.asarray(theta0), jac=True,
                              method="L-BFGS-B", bounds=scipy_bounds,
                              options={"maxiter": 200})
opt_theta = jnp.asarray(res.x)
state_success = bool(res.success)
opt_params = to_params(opt_theta)
print("converged:", state_success, res.message)
print("learnt [lam,b,delta,ell,sigma,m0_v]=", jnp.round(opt_params, 3))

_, _, m_and_cov, m0, P0, H = build_chirp_model(opt_params)
mfs, Pfs, _ = ekf(m_and_cov, H, Xi, m0, P0, dt, ys)
mss, Pss = eks(m_and_cov, mfs, Pfs, dt)
est_f = g(mss[:, 2])
rmse = float(jnp.sqrt(jnp.mean((est_f - true_f) ** 2)))
print("IF RMSE=%.5f; true f start=%.4f end=%.4f" % (rmse, float(true_f[0]), float(true_f[-1])))
print("est f start=%.4f mid=%.4f end=%.4f" % (float(est_f[0]), float(est_f[n // 2]), float(est_f[-1])))
eig = jnp.linalg.eigvalsh(Pfs)
print("filter cov min eig=%.2e" % float(eig.min()))
