import numpy as np
import pytest
from numpy.random import RandomState

from expectation_isotonic.sampling import InverseCDFSampler
from expectation_isotonic_dev.bernstein_sampler import BernsteinSampler, BernsteinSamplerState


@pytest.mark.parametrize(("alpha", "beta"), [(3.0, 5.0), (1.0, 2.0), (2.0, 1.0), (2.5, 3.7), (9.99, 1.99)])
def test_small_shapes_use_the_mixture(alpha: float, beta: float) -> None:
    """Positions with at most max_components components are sampled by decomposition."""
    [state] = BernsteinSampler().build((np.array([alpha]), np.array([beta])))

    assert isinstance(state, BernsteinSamplerState)
    assert state.mixture.all()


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
