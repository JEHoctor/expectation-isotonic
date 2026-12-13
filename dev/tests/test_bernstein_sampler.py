import numpy as np
import pytest
from numpy.random import RandomState
from scipy import stats

from expectation_isotonic.sampling import InverseCDFSampler
from expectation_isotonic_dev.bernstein_sampler import BernsteinSampler, BernsteinSamplerState

# (alpha, beta, low, high): whole and fractional shapes, full and narrow support, and the Beta(1, 2) and Beta(2, 1)
# cases whose decomposition has only two components.
KS_CASES = [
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


@pytest.mark.parametrize(("alpha", "beta", "low", "high"), KS_CASES)
def test_draws_follow_the_truncated_beta_distribution(alpha: float, beta: float, low: float, high: float) -> None:
    """A Kolmogorov-Smirnov test on 20,000 draws does not reject the truncated Beta distribution.

    This is a software test, not a statistical one. The Bernstein decomposition, and the rejection step for fractional
    shapes, are exact, so a correct implementation draws from exactly the truncated Beta distribution. The test checks
    that the code implements that method: a wrong mixture weight, component index or acceptance ratio changes the
    distribution of the draws. How well a method approximates a statistical ideal is a question for an experiment, such
    as expectation_isotonic_dev.bernstein_study, not for this suite. The fixed seed makes the outcome reproducible.
    """
    [state] = BernsteinSampler().build((np.array([alpha]), np.array([beta])))
    assert isinstance(state, BernsteinSamplerState)
    assert state.mixture.all()
    shape = (20_000, 1)

    draws = state.sample(np.full(shape, low), np.full(shape, high), RandomState(0))[:, 0]

    distribution = stats.beta(alpha, beta)
    low_cdf, high_cdf = distribution.cdf(low), distribution.cdf(high)
    result = stats.kstest(draws, lambda x: (distribution.cdf(x) - low_cdf) / (high_cdf - low_cdf))
    assert result.pvalue > 1e-6


def test_large_shapes_use_the_inverse_cdf_sampler() -> None:
    """Positions with more components than max_components give exactly the inverse CDF sampler's draws."""
    alpha, beta = np.array([40.0, 5000.0]), np.array([60.0, 2.0])
    low, high = np.tile([0.5, 0.0], (5, 1)), np.tile([0.6, 1e-6], (5, 1))
    [state] = BernsteinSampler(max_components=64).build((alpha, beta))
    [reference] = InverseCDFSampler().build((alpha, beta))

    assert isinstance(state, BernsteinSamplerState)
    assert not state.mixture.any()
    np.testing.assert_array_equal(state.sample(low, high, RandomState(0)), reference.sample(low, high, RandomState(0)))


@pytest.mark.parametrize(
    "case",
    [
        [(1.0, 2.0, 0.0, 1.0), (2.0, 1.0, 0.0, 1.0)],
        [(2.0, 1.0, 0.1, 0.4), (8.0, 3.0, 0.3, 0.35), (40.0, 60.0, 0.5, 0.6)],
        [(2.5, 3.7, 0.05, 0.9), (1.0, 1.5, 0.2, 0.3)],
        [(5000.0, 2.0, 0.0, 1e-6), (2.0, 5000.0, 0.999999, 1.0), (20.0, 1000.0, 0.0, 0.1)],
        [(3.0, 3.0, 0.5, 0.5 + 1e-12), (2.0, 4.0, 0.9, 0.9000001)],
        [(3.0, 3.0, 0.0, 0.0), (2.0, 1.0, 0.25, 0.25), (1.0, 2.0, 1.0, 1.0)],
    ],
    ids=["full-support", "interior", "non-integer", "far-tails", "narrow", "low-equals-high"],
)
def test_draws_stay_within_the_closed_interval(case: list[tuple[float, float, float, float]]) -> None:
    """Every draw is in [low, high] whether the position uses the mixture or the inverse CDF."""
    alpha, beta, low_row, high_row = (np.array(column) for column in zip(*case, strict=True))
    low, high = np.tile(low_row, (1_000, 1)), np.tile(high_row, (1_000, 1))
    [state] = BernsteinSampler().build((alpha, beta))

    draws = state.sample(low, high, RandomState(0))

    assert draws.shape == low.shape
    assert np.all((draws >= low) & (draws <= high))


def test_empty_groups_are_valid() -> None:
    """A group may have no positions."""
    [state] = BernsteinSampler().build((np.empty(0), np.empty(0)))

    assert state.sample(np.empty((3, 0)), np.empty((3, 0)), RandomState(0)).shape == (3, 0)
