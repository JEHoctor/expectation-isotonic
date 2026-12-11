import sys, time, numpy as np
from expectation_isotonic_dev.grid_forward_backward import posterior_mean
from expectation_isotonic_dev.forward_backward import posterior_mean as exact
rng = np.random.default_rng(0)
for n in (1000, 3000, 8400):
    p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float)
    t = time.time(); ex = exact(1 + y, 2 - y); te = time.time() - t
    for pm, q in ((3, 10), (4, 8), (2, 12)):
        t = time.time(); m = posterior_mean(y, 1 - y, panel_mass=pm, nodes=q); tg = time.time() - t
        print(n, pm, q, f"max={np.abs(m-ex).max():.1e} grid {tg:.1f}s exact {te:.1f}s", flush=True)
