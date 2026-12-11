import time, numpy as np
from numpy.random import RandomState
from expectation_isotonic.sampling import GibbsSampler, InverseCDFSampler
from expectation_isotonic.initialization import LinearPreconditioningInitialization
from expectation_isotonic.isotonic import isotonic_regression

def exact(alpha, beta, ndraws, rng, G=20000):
    # forward-filter, backward-sample on a grid: the monotone posterior is a Markov chain
    e = (1 - np.cos(np.linspace(0, np.pi, G + 1))) / 2
    x, dx = (e[1:] + e[:-1]) / 2, np.diff(e)
    F = np.empty((len(alpha), G)); prev = np.ones(G)
    for i, (a, b) in enumerate(zip(alpha, beta)):
        c = np.cumsum(prev * x**(a - 1) * (1 - x)**(b - 1) * dx)
        F[i] = prev = c / c[-1]
    out = np.empty((ndraws, len(alpha))); top = np.full(ndraws, G - 1)
    for i in range(len(alpha) - 1, -1, -1):
        top = np.minimum(np.searchsorted(F[i], rng.random_sample(ndraws) * F[i][top]), top)
        out[:, i] = x[top]
    return out

def loss(p, y):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean(axis=-1)

for n in (100, 1000):
    rng = RandomState(0)
    s = np.sort(rng.uniform(size=n)); y = (rng.uniform(size=n) < s).astype(float)
    alpha, beta = 1 + y, 2 - y
    ex = exact(alpha, beta, 4000, RandomState(1)); mean = ex.mean(0)
    iso = isotonic_regression(y, np.ones(n), increasing=True)
    init = LinearPreconditioningInitialization().initialize(5, iso, rng)
    d = GibbsSampler().build(alpha, beta, RandomState(2), increasing=True).sample(init, 4000)
    q = np.percentile(loss(ex, y), [1, 50, 99])
    print(f"n={n} MLE loss {iso.log_loss:.4f}  exact posterior draws 1/50/99% {q.round(4)}  loss of exact mean {loss(mean,y):.4f}")
    print("   init loss", loss(init[0], y).round(4))
    for k in (1, 10, 100, 1000, 4000):
        print(f"   round {k}: draw loss {loss(d[:,k-1],y).mean():.4f}  rmse(running mean, exact mean) {np.sqrt(((d[:,:k].mean((0,1))-mean)**2).mean()):.4f}")

print("inverse CDF vs closed form, Beta(2,1), same uniforms: max error / width")
for w in (1e-3, 1e-6, 1e-9, 1e-12):
    a = RandomState(3).uniform(0.01, 0.99, 10000); b = a + w
    [st] = InverseCDFSampler().build((np.full(10000, 2.0), np.ones(10000)))
    got = st.sample(a, b, RandomState(4))
    u = RandomState(4).random_sample(10000)
    ref = a + u * (b - a) * (b + a) / (np.sqrt(a*a + u * (b - a) * (b + a)) + a)
    print(f"   width {w:g}: {np.max(np.abs(got - ref)) / w:.1e}")
