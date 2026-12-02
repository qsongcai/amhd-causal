"""Compare nll at the correct frequency vs the near-zero mode on E5_common."""
import numpy as np
import scipy.optimize
import jax
import jax.numpy as jnp
import p1_dgp as P
from gp_chirp import _nll, _filter_smooth, _bounds
from chirpgp.models import g, g_inv

df, _ = P.e5_common(1000, seed=0, gaussian=True)
y = df["x1"].to_numpy(float)
pos = jnp.array([.05, .05, .1, 80., .5])
Xi = .02

for f0 in (.033, .005):
    th = np.asarray([*g_inv(pos), float(g_inv(jnp.array(f0)))])

    def obj(th):
        v, gv = jax.value_and_grad(_nll)(jnp.asarray(th), Xi, jnp.asarray(y))
        return float(v), np.asarray(gv)

    res = scipy.optimize.minimize(obj, th, jac=True, method="L-BFGS-B",
                                  bounds=_bounds(), options={"maxiter": 200})
    mss = np.asarray(_filter_smooth(jnp.asarray(res.x), Xi,
                                   jnp.asarray(y))[0])
    freq_end = float(np.asarray(g(jnp.asarray(mss[-1, 2]))))
    print("f0=%.3f nll=%.2f freq_end=%.4f" % (f0, res.fun, freq_end))
