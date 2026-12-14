"""Compare Bernstein sampler draws with the exact truncated Beta distribution by Kolmogorov-Smirnov tests.

This is a statistical check of the sampler, so it is a script rather than part of the test suite.

Usage:
    uv run python -m expectation_isotonic_dev.bernstein_ks --draws 20000 --seed 0
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl
from numpy.random import RandomState
from scipy import stats

from expectation_isotonic_dev.bernstein_sampler import BernsteinSampler

# (alpha, beta, low, high): whole and fractional shapes, full and narrow support, and the Beta(1, 2) and Beta(2, 1)
# cases whose decomposition has only two components.
CASES = [
    (3.0, 5.0, 0.1, 0.6),
    (7.0, 2.0, 0.0, 0.3),
    (4.0, 4.0, 0.5, 0.5001),
    (20.0, 3.0, 0.9, 0.95),
    (1.0, 2.0, 0.0, 1.0),
    (2.0, 1.0, 0.2, 0.9),
    (2.5, 3.7, 0.0, 1.0),
    (1.9, 1.9, 0.0, 1.0),
    (9.99, 1.99, 0.8, 0.95),
]


def ks_p_value(alpha: float, beta: float, low: float, high: float, *, draws: int, rng: RandomState) -> float:  # noqa: PLR0913 # ignore too-many-args
    """Draw from one truncated Beta distribution and return the KS test p-value against its exact CDF."""
    [state] = BernsteinSampler().build((np.array([alpha]), np.array([beta])))
    shape = (draws, 1)
    sample = state.sample(np.full(shape, low), np.full(shape, high), rng)[:, 0]
    distribution = stats.beta(alpha, beta)
    low_cdf, high_cdf = distribution.cdf(low), distribution.cdf(high)
    return float(stats.kstest(sample, lambda x: (distribution.cdf(x) - low_cdf) / (high_cdf - low_cdf)).pvalue)


def main() -> None:
    """Print a KS p-value for each case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = RandomState(args.seed)
    rows = [
        {"alpha": a, "beta": b, "low": lo, "high": hi, "p_value": ks_p_value(a, b, lo, hi, draws=args.draws, rng=rng)}
        for a, b, lo, hi in CASES
    ]
    with pl.Config(tbl_rows=-1):
        print(pl.DataFrame(rows))  # noqa: T201 # command-line output


if __name__ == "__main__":
    main()
