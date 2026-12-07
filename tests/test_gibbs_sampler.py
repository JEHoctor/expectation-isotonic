"""Tests for the Gibbs sampler and its truncated beta strategies."""

import numpy as np
import pytest
from numpy.random import RandomState

from expectation_isotonic.sampling import GibbsSampler
from expectation_isotonic.sampling.gibbs.truncated_beta import (
    InverseCDFSampler,
    TruncatedBetaSamplerMethod,
    TruncatedBetaSamplerState,
)


class _RecordingState(TruncatedBetaSamplerState):
    def __init__(self) -> None:
        self.calls: list[tuple[int, np.ndarray, np.ndarray, RandomState]] = []

    def sample_block_one(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        self.calls.append((1, low.copy(), high.copy(), rng))
        return np.asarray((low + high) / 2)

    def sample_block_two(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        self.calls.append((2, low.copy(), high.copy(), rng))
        return np.asarray((low + high) / 2)


class _RecordingMethod(TruncatedBetaSamplerMethod):
    def __init__(self) -> None:
        self.parameters: tuple[np.ndarray, np.ndarray] | None = None
        self.state = _RecordingState()

    def build(self, alpha: np.ndarray, beta: np.ndarray) -> TruncatedBetaSamplerState:
        self.parameters = (alpha.copy(), beta.copy())
        return self.state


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
    assert method.parameters is not None
    np.testing.assert_array_equal(method.parameters[0], alpha)
    np.testing.assert_array_equal(method.parameters[1], beta)
    draws = sampler.sample(initial, 1)

    expected = [
        (1, [0.0, 0.2, 0.7], [0.2, 0.7, 1.0]),
        (2, [0.1, 0.45], [0.45, 0.85]),
    ]
    for (block, low, high, call_rng), (expected_block, expected_low, expected_high) in zip(
        method.state.calls, expected, strict=True
    ):
        assert block == expected_block
        assert call_rng is rng
        low_values = np.asarray(expected_low if increasing else 1 - np.array(expected_high))
        high_values = np.asarray(expected_high if increasing else 1 - np.array(expected_low))
        np.testing.assert_allclose(low, low_values)
        np.testing.assert_allclose(high, high_values)

    result = np.array([0.1, 0.275, 0.45, 0.65, 0.85])
    np.testing.assert_allclose(draws[0, 0], result if increasing else 1 - result)


@pytest.mark.parametrize("method", [InverseCDFSampler()], ids=["inverse-cdf"])
def test_truncated_beta_blocks_use_their_own_shape_parameters(method: TruncatedBetaSamplerMethod) -> None:
    """Each position has the expected beta mean when truncation spans the full support."""
    alpha = np.array([1.0, 8.0, 2.0, 6.0, 3.0])
    beta = np.array([9.0, 2.0, 8.0, 4.0, 7.0])
    repetitions = 10_000
    state = method.build(np.tile(alpha, repetitions), np.tile(beta, repetitions))
    rng = RandomState(42)
    for indices, sample in ((slice(0, None, 2), state.sample_block_one), (slice(1, None, 2), state.sample_block_two)):
        # Tiling an odd-length parameter vector alternates parity between repetitions.
        positions = np.tile(np.arange(len(alpha)), repetitions)[indices]
        draws = sample(np.zeros(len(positions)), np.ones(len(positions)), rng)
        for position in range(len(alpha)):
            assert (
                abs(draws[positions == position].mean() - alpha[position] / (alpha[position] + beta[position])) < 0.015
            )
