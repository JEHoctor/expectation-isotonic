"""Time per draw for candidate samplers, and the speedup of a whole Gibbs run on singleton shapes."""

import time

import numpy as np
from numpy.random import RandomState

from expectation_isotonic.sampling import (
    GibbsSampler,
    IndependentTruncatedBetaSamplerMethod,
    InverseCDFSampler,
    TruncatedBetaSamplerState,
)


class ClosedState(TruncatedBetaSamplerState):
    """Closed form, valid only when every position is Beta(2,1) or Beta(1,2)."""

    def __init__(self, alpha):
        self.up = alpha == 2

    def sample(self, low, high, rng):
        # Beta(1,2) is Beta(2,1) mirrored through x -> 1 - x.
        a = np.where(self.up, low, 1 - high)
        b = np.where(self.up, high, 1 - low)
        d = rng.random_sample(low.shape) * (b - a) * (b + a)
        t = np.sqrt(a * a + d)
        return np.clip(np.where(self.up, t, 1 - t), low, high)


class Closed(IndependentTruncatedBetaSamplerMethod):
    def _build_single(self, alpha, beta):
        return ClosedState(alpha)


def best(fn, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


print("ns per draw (arrays of 10,000)")
rng = RandomState(0)
low = np.sort(rng.uniform(size=10_000))
high = np.minimum(low + 0.01, 1)
for a, b in [(2, 1), (1, 2), (3, 2), (2.5, 3.5), (20, 30), (500, 500)]:
    alpha, beta = np.full(10_000, float(a)), np.full(10_000, float(b))
    [state] = InverseCDFSampler().build((alpha, beta))
    line = f"  ({a},{b}) inverse CDF {best(lambda: state.sample(low, high, rng)) * 1e5:.0f}"
    if {a, b} == {1, 2}:
        [closed] = Closed().build((alpha, beta))
        line += f", closed form {best(lambda: closed.sample(low, high, rng)) * 1e5:.0f}"
    print(line)

print("seconds for 200 rounds, 5 chains")
for n in (10, 100, 1_000, 10_000):
    y = (rng.uniform(size=n) < np.linspace(0, 1, n)).astype(float)
    init = np.tile(np.linspace(0.01, 0.99, n), (5, 1))
    out = []
    for method in (InverseCDFSampler(), Closed()):
        sampler = GibbsSampler(truncated_beta_sampler=method).build(1 + y, 2 - y, RandomState(0), increasing=True)
        out.append(best(lambda: sampler.sample(init, 200), repeats=3))
    print(f"  n={n}: inverse CDF {out[0]:.3f}, closed form {out[1]:.3f}, speedup {out[0] / out[1]:.1f}x")
