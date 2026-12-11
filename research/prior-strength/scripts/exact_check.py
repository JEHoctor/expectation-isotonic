"""Check the grid posterior mean against rejection sampling, then time it and test grid convergence."""

import time

import numpy as np
from exact import posterior_mean

rng = np.random.default_rng(0)
alpha, beta = np.array([2.0, 1.0, 3.0, 2.0]), np.array([1.0, 2.0, 2.0, 1.0])
draws = rng.beta(alpha, beta, size=(4_000_000, 4))
kept = draws[np.all(np.diff(draws, axis=1) >= 0, axis=1)]
print("rejection", kept.mean(0).round(4), len(kept))
print("grid     ", posterior_mean(alpha, beta).round(4))

for n in (1_000, 10_000):
    s = np.sort(rng.uniform(size=n))
    y = (rng.uniform(size=n) < s).astype(float)
    results = {}
    for cells in (1_000, 4_000, 16_000):
        if n * cells > 5e7:
            continue
        start = time.perf_counter()
        results[cells] = posterior_mean(1 + y, 2 - y, cells)
        print(f"n={n} cells={cells}: {time.perf_counter() - start:.1f}s, {n * cells * 8 / 1e9:.2f} GB")
    finest = results[max(results)]
    for cells, m in results.items():
        print(f"   cells={cells} max |diff from finest| {np.abs(m - finest).max():.2e}")
