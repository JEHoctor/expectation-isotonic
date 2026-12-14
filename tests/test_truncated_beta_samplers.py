"""Contract tests for truncated beta sampling strategies. Add new strategies to STRATEGIES."""

import numpy as np
import pytest
from numpy.random import RandomState

from expectation_isotonic.sampling import InverseCDFSampler, TruncatedBetaSamplerMethod

STRATEGIES = [pytest.param(InverseCDFSampler(), id="inverse-cdf")]

# One (alpha, beta, low, high) row per position.
BOUNDS_CASES = {
    "full-support": [(1.0, 2.0, 0.0, 1.0), (2.0, 1.0, 0.0, 1.0)],
    "interior": [(2.0, 1.0, 0.1, 0.4), (8.0, 3.0, 0.3, 0.35), (40.0, 60.0, 0.5, 0.6)],
    "non-integer": [(2.5, 3.7, 0.05, 0.9), (1.0, 1.5, 0.2, 0.3)],
    "far-tails": [(5000.0, 2.0, 0.0, 1e-6), (2.0, 5000.0, 0.999999, 1.0), (20.0, 1000.0, 0.0, 0.1)],
    "narrow": [(3.0, 3.0, 0.5, 0.5 + 1e-12), (2.0, 5000.0, 0.9, 0.9000001)],
    "low-equals-high": [(3.0, 3.0, 0.0, 0.0), (2.0, 1.0, 0.25, 0.25), (1.0, 2.0, 1.0, 1.0)],
}


@pytest.mark.parametrize("method", STRATEGIES)
@pytest.mark.parametrize("case", BOUNDS_CASES.values(), ids=BOUNDS_CASES.keys())
def test_draws_stay_within_the_closed_interval(
    method: TruncatedBetaSamplerMethod, case: list[tuple[float, float, float, float]]
) -> None:
    """Every draw is in [low, high], with one row of draws per chain, and the bounds are left unmodified."""
    alpha, beta, low_row, high_row = (np.array(column) for column in zip(*case, strict=True))
    low, high = np.tile(low_row, (1_000, 1)), np.tile(high_row, (1_000, 1))
    [state] = method.build((alpha, beta))

    draws = state.sample(low, high, RandomState(0))

    assert draws.shape == low.shape
    assert np.all((draws >= low) & (draws <= high))
    np.testing.assert_array_equal(low, np.tile(low_row, (1_000, 1)))
    np.testing.assert_array_equal(high, np.tile(high_row, (1_000, 1)))


@pytest.mark.parametrize("method", STRATEGIES)
def test_each_position_uses_the_shapes_of_its_own_group(method: TruncatedBetaSamplerMethod) -> None:
    """With very concentrated shapes, every draw lands next to its own position's mean."""
    # This test does not break the rule against statistical tests in pytest, stated in CLAUDE.md under Commands. The
    # rule is about what kind of property a test checks. This test uses a seeded statistical trick to check a
    # property of the code: that each group's shapes reach that group's positions. It does not test a statistical
    # property of a sampler, such as how poorly its draws match the target distribution.
    # It relies on probability, but it checks the software rather than studying the sampler statistically. A strategy
    # that mixed up groups or positions would put draws at the wrong mean, at least 0.15 away. The standard deviation of
    # every position is at most 2.5e-4, so atol=0.005 is 20 standard deviations, and the chance of any of the 20 draws
    # missing is about 1e-87. Any correct strategy added to STRATEGIES passes with any seed. The fixed seed only makes
    # the run reproducible.
    groups = [
        (np.array([1e6, 3e6, 2e6]), np.array([3e6, 1e6, 2e6])),
        (np.array([1e6, 4e6]), np.array([9e6, 1e6])),
    ]
    expected_means = [[0.25, 0.75, 0.5], [0.1, 0.8]]

    states = method.build(*groups)

    for state, means in zip(states, expected_means, strict=True):
        shape = (4, len(means))
        draws = state.sample(np.zeros(shape), np.ones(shape), RandomState(0))
        np.testing.assert_allclose(draws, np.broadcast_to(means, shape), atol=0.005)


@pytest.mark.parametrize("method", STRATEGIES)
@pytest.mark.parametrize("shape", [(0,), (3, 0)], ids=["one-chain", "three-chains"])
def test_empty_groups_are_valid(method: TruncatedBetaSamplerMethod, shape: tuple[int, ...]) -> None:
    """A group may have no positions, as in the second block of a one-parameter fit."""
    [state] = method.build((np.empty(0), np.empty(0)))

    assert state.sample(np.empty(shape), np.empty(shape), RandomState(0)).shape == shape
