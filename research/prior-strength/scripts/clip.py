"""Where inverse CDF puts mass on the bounds: constructed intervals."""

import numpy as np
from numpy.random import RandomState

from expectation_isotonic.sampling import InverseCDFSampler

N = 100_000
cases = [
    (2, 1, 0.0, 1e-9), (2, 1, 0.5, 0.5 + 1e-9),
    (1, 2, 1 - 1e-6, 1.0), (1, 2, 1 - 1e-8, 1.0), (1, 2, 1 - 1e-9, 1.0),
    (1, 10, 0.97, 0.98), (1, 10, 0.98, 0.99), (1, 50, 0.6, 0.61), (1, 100, 0.4, 0.41),
    (50, 1, 0.4, 0.41), (100, 100, 0.9, 0.91), (100, 100, 0.1, 0.11),
]
print("alpha beta low high : frac at low, frac at high, distinct values")
for a, b, lo, hi in cases:
    [state] = InverseCDFSampler().build((np.full(N, float(a)), np.full(N, float(b))))
    d = state.sample(np.full(N, lo), np.full(N, hi), RandomState(0))
    print(f"{a:>4} {b:>4} {lo!r} {hi!r}: {np.mean(d == lo):.3f} {np.mean(d == hi):.3f} {len(np.unique(d))}")
