import sys, time, numpy as np
from numpy.random import RandomState
import expectation_isotonic
from expectation_isotonic.sampling import GibbsSampler, InverseCDFSampler, IndependentTruncatedBetaSamplerMethod, TruncatedBetaSamplerState

class Mid(TruncatedBetaSamplerState):
    def sample(self, low, high, rng): return (low + high) / 2
class Cheap(IndependentTruncatedBetaSamplerMethod):
    def _build_single(self, a, b): return Mid()

seeded = {}
for n in (10, 100, 1000, 10000):
    y = (RandomState(1).uniform(size=n) < np.linspace(0, 1, n)).astype(float)
    init = np.tile(np.linspace(0.01, 0.99, n), (5, 1))
    rounds = 200 if n < 10000 else 20
    line = f"n={n}:"
    for name, method in (("inverse", InverseCDFSampler()), ("cheap", Cheap())):
        times = []
        for _ in range(7):
            s = GibbsSampler(truncated_beta_sampler=method).build(1 + y, 2 - y, RandomState(0), increasing=True)
            t = time.perf_counter(); d = s.sample(init, rounds); times.append(time.perf_counter() - t)
        line += f"  {name} {min(times)/rounds*1e6:.1f} (median {np.median(times)/rounds*1e6:.1f}) us/round"
        seeded[f"{name}{n}"] = d
        seeded[f"{name}{n}one"] = GibbsSampler(truncated_beta_sampler=method).build(1 + y, 2 - y, RandomState(0), increasing=True).sample(init[:1], 5)
    print(line)
np.savez(sys.argv[1], **seeded)
