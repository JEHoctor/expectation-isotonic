import sys, time, numpy as np
from fastgrid import posterior_mean, log_uniform
from expectation_isotonic_dev.forward_backward import posterior_mean as exact
rng = np.random.default_rng(0)
for n in (1000, 3000, 8400):
    p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float)
    t = time.time(); ex = exact(1 + y, 2 - y); te = time.time() - t
    for ck in (15, 10):
        t = time.time(); m, info = posterior_mean(y, 1 - y, log_uniform, threshold=ck+10, check=ck, return_info=True); tg = time.time() - t
        print(n, ck, f"max={np.abs(m-ex).max():.1e} {tg:.1f}s exact {te:.1f}s", {k: round(v,1) for k,v in info.items()}, flush=True)
