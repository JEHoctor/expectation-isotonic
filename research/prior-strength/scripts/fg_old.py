import time, numpy as np
from expectation_isotonic_dev.forward_backward import posterior_mean as exact
def grid(L, G):
    core = np.linspace(-15, 15, G + 1); tail = np.geomspace(15, L, 300)[1:]
    edges = np.concatenate((-tail[::-1], core, tail))
    return (edges[1:] + edges[:-1]) / 2, np.log(np.diff(edges))
def old(s, f, G):
    Z, LOGW = grid(30.0, G); LU, LV = -np.logaddexp(0, -Z), -np.logaddexp(0, Z)
    base = LOGW + LU + LV
    def cum(m):
        out = np.logaddexp.accumulate(m)
        return np.logaddexp(np.concatenate(([-np.inf], out[:-1])), m - np.log(2))
    n = len(s); fwd = np.empty((n, Z.size)); prev = np.zeros(Z.size)
    for i in range(n):
        fwd[i] = base + s[i] * LU + f[i] * LV + (prev if i == 0 else cum(prev)); fwd[i] -= fwd[i].max(); prev = fwd[i]
    mean = np.empty(n); back = np.zeros(Z.size); u = np.exp(LU)
    for i in range(n - 1, -1, -1):
        mm = fwd[i] + back; p = np.exp(mm - mm.max()); mean[i] = p @ u / p.sum()
        back = cum((base + s[i] * LU + f[i] * LV + back)[::-1])[::-1]; back -= back.max()
    return mean
rng = np.random.default_rng(0)
for n in (300, 1000, 3000):
    p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float)
    ex = exact(1 + y, 2 - y)
    for G in (4000, 20000):
        t = time.time(); m = old(y, 1 - y, G); print(n, G, f"max={np.abs(m-ex).max():.1e} {time.time()-t:.1f}s", flush=True)
