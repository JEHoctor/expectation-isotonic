"""Tests for how the Gibbs sampler uses its truncated beta strategy."""

from unittest import mock

import numpy as np
import pytest
from numpy.random import RandomState

from expectation_isotonic.sampling import GibbsSampler, TruncatedBetaSamplerMethod, TruncatedBetaSamplerState


class _RecordingState(TruncatedBetaSamplerState):
    def __init__(self, block: int, calls: list[tuple[int, np.ndarray, np.ndarray, RandomState]]) -> None:
        self.block = block
        self.calls = calls

    def sample(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        assert np.all(low <= high)
        self.calls.append((self.block, low.copy(), high.copy(), rng))
        return np.asarray((low + high) / 2)


class _RecordingMethod(TruncatedBetaSamplerMethod):
    def __init__(self) -> None:
        self.calls: list[tuple[int, np.ndarray, np.ndarray, RandomState]] = []

    def build(self, *groups: tuple[np.ndarray, np.ndarray]) -> list[TruncatedBetaSamplerState]:
        return [_RecordingState(block, self.calls) for block, _ in enumerate(groups, start=1)]


@pytest.mark.parametrize("increasing", [True, False])
def test_gibbs_delegates_blocks_with_updated_neighbor_bounds(*, increasing: bool) -> None:
    """A custom strategy receives both blocks in order and their current bounds."""
    alpha = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    beta = np.array([6.0, 7.0, 8.0, 9.0, 10.0])
    method = _RecordingMethod()
    rng = RandomState(0)
    initial = np.array([[0.1, 0.2, 0.4, 0.7, 0.9]])
    if not increasing:
        initial = 1 - initial

    sampler = GibbsSampler(truncated_beta_sampler=method).build(alpha, beta, rng, increasing=increasing)
    draws = sampler.sample(initial, 1)

    expected = [
        (1, [0.0, 0.2, 0.7], [0.2, 0.7, 1.0]),
        (2, [0.1, 0.45], [0.45, 0.85]),
    ]
    for (block, low, high, call_rng), (expected_block, expected_low, expected_high) in zip(
        method.calls, expected, strict=True
    ):
        assert block == expected_block
        assert call_rng is rng
        low_values = np.asarray(expected_low if increasing else 1 - np.array(expected_high))
        high_values = np.asarray(expected_high if increasing else 1 - np.array(expected_low))
        np.testing.assert_allclose(low, low_values)
        np.testing.assert_allclose(high, high_values)

    result = np.array([0.1, 0.275, 0.45, 0.65, 0.85])
    np.testing.assert_allclose(draws[0, 0], result if increasing else 1 - result)


def test_gibbs_splits_positions_into_even_and_odd_groups() -> None:
    """One build call requests the even and odd positions, in either order, and each state samples its own group."""
    alpha = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    beta = np.array([6.0, 7.0, 8.0, 9.0, 10.0])
    states: list[mock.Mock] = []

    def build(*groups: tuple[np.ndarray, np.ndarray]) -> list[mock.Mock]:
        for _ in groups:
            state = mock.create_autospec(TruncatedBetaSamplerState, instance=True)
            state.sample.side_effect = lambda low, high, _rng: (low + high) / 2
            states.append(state)
        return states

    method = mock.create_autospec(TruncatedBetaSamplerMethod, instance=True)
    method.build.side_effect = build

    sampler = GibbsSampler(truncated_beta_sampler=method).build(alpha, beta, RandomState(0), increasing=True)
    sampler.sample(np.array([[0.1, 0.2, 0.4, 0.7, 0.9]]), 1)

    method.build.assert_called_once()
    groups = method.build.call_args.args
    assert sorted((a.tolist(), b.tolist()) for a, b in groups) == [
        ([1.0, 3.0, 5.0], [6.0, 8.0, 10.0]),
        ([2.0, 4.0], [7.0, 9.0]),
    ]
    for state, (group_alpha, _) in zip(states, groups, strict=True):
        low, _high, _rng = state.sample.call_args.args
        assert low.shape == group_alpha.shape


@pytest.mark.parametrize("n_params", [1, 2, 4, 5])
@pytest.mark.parametrize("increasing", [True, False])
def test_gibbs_carries_state_across_rounds_and_chains(n_params: int, *, increasing: bool) -> None:
    """With a midpoint sampler, the draws match a position-by-position sweep: even positions, then odd."""
    n_chains, rounds = 2, 3
    initial = np.sort(RandomState(1).uniform(size=(n_chains, n_params)), axis=1)
    if not increasing:
        initial = initial[:, ::-1]
    original = initial.copy()

    expected = np.empty((n_chains, rounds, n_params))
    for chain in range(n_chains):
        left, right = (0.0, 1.0) if increasing else (1.0, 0.0)
        u = [left, *initial[chain], right]
        for round_ in range(rounds):
            for first in (1, 2):
                for i in range(first, n_params + 1, 2):
                    u[i] = (u[i - 1] + u[i + 1]) / 2
            expected[chain, round_] = u[1:-1]

    ones = np.ones(n_params)
    method = _RecordingMethod()
    sampler = GibbsSampler(truncated_beta_sampler=method).build(ones, ones, RandomState(0), increasing=increasing)

    np.testing.assert_allclose(sampler.sample(initial, rounds), expected)
    np.testing.assert_array_equal(initial, original)


@pytest.mark.parametrize("bad_shape", [0.5, 2e15, np.inf, np.nan])
@pytest.mark.parametrize("parameter", ["alpha", "beta"])
def test_gibbs_rejects_shapes_outside_the_supported_range(parameter: str, bad_shape: float) -> None:
    """By default, an unsupported shape never reaches the strategy."""
    shapes = {"alpha": np.ones(3), "beta": np.ones(3)}
    shapes[parameter][1] = bad_shape
    method = mock.create_autospec(TruncatedBetaSamplerMethod, instance=True)

    with pytest.raises(ValueError, match="shape parameters must lie in"):
        GibbsSampler(truncated_beta_sampler=method).build(**shapes, rng=RandomState(0), increasing=True)

    method.build.assert_not_called()


def test_gibbs_accepts_the_ends_of_the_supported_range() -> None:
    """Shapes of exactly 1 and 1e15 are supported."""
    shapes = np.array([1.0, 1e15])

    GibbsSampler().build(shapes, shapes, RandomState(0), increasing=True)


def test_gibbs_shape_validation_can_be_bypassed() -> None:
    """With validation off, unsupported shapes are handed to the strategy unchanged."""
    alpha, beta = np.array([0.5, 2e15]), np.array([np.inf, np.nan])
    method = mock.create_autospec(TruncatedBetaSamplerMethod, instance=True)
    method.build.return_value = [mock.Mock(), mock.Mock()]

    GibbsSampler(truncated_beta_sampler=method, validate_shapes=False).build(
        alpha, beta, RandomState(0), increasing=True
    )

    (first_alpha, first_beta), (second_alpha, second_beta) = method.build.call_args.args
    np.testing.assert_array_equal([*first_alpha, *second_alpha], alpha)
    np.testing.assert_array_equal([*first_beta, *second_beta], beta)
