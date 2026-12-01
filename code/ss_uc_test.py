"""Single-variable UnobservedComponents API and timing check."""
import time
import numpy as np
from statsmodels.tsa.statespace.structural import UnobservedComponents

rng = np.random.RandomState(0)
n = 1000
t = np.arange(n)
for p0 in (12, 24, 45):
    phase = 2 * np.pi * np.cumsum(1.0 / (p0 * (1 + 0.5 * (t / n) ** 2)))
    season = np.sin(phase) + 0.5 * np.sin(2 * phase)
    y = 10 + season + rng.normal(0, 1, n)

    t0 = time.time()
    mod = UnobservedComponents(y, level="local level", seasonal=p0)
    res = mod.fit(disp=False)
    dt = time.time() - t0
    resid = np.asarray(res.resid)
    print(f"p0={p0}: fit {dt:.2f}s resid mean={resid.mean():.3f} "
          f"sd={resid.std():.3f} converged={res.mle_retvals.get('converged')}")

# Non-seasonal variable: local level only
y = 10 + rng.normal(0, 1, n)
t0 = time.time()
res = UnobservedComponents(y, level="local level").fit(disp=False)
print(f"non-seasonal: fit {time.time()-t0:.2f}s "
      f"resid sd={np.asarray(res.resid).std():.3f}")
