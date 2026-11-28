"""Integration checks for the estimator's strategy coordinator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from sklearn.base import clone

from expectation_isotonic import ExpectationIsotonicRegression
from expectation_isotonic.initialization import MCMCInitializationMethod
from expectation_isotonic.sampling import MCMCSamplerMethod, MCMCSamplerState
from expectation_isotonic.termination import FixedDrawCount, MCMCTerminationMethod

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.random import RandomState

    from expectation_isotonic.isotonic import IsotonicRegressionResult


class _ZeroInitialization(MCMCInitializationMethod):
    def initialize(self, n: int, isotonic_result: IsotonicRegressionResult, rng: RandomState) -> np.ndarray:
        del rng
        return np.zeros((n, len(isotonic_result.x)))


class _IncrementSampler(MCMCSamplerState):
    def sample(self, initial_points: np.ndarray, rounds: int) -> np.ndarray:
        increments = np.arange(1, rounds + 1) / 8
        return initial_points[:, None, :] + increments[None, :, None]


class _IncrementMethod(MCMCSamplerMethod):
    def build(
        self,
        alpha: np.ndarray,
        beta: np.ndarray,
        rng: RandomState,
        *,
        increasing: bool,
    ) -> MCMCSamplerState:
        del alpha, beta, rng, increasing
        return _IncrementSampler()


class _SecondBatch(MCMCTerminationMethod):
    def period(self, n_params: int) -> int:
        del n_params
        return 2

    def checker(self) -> Callable[[np.ndarray], bool]:
        return lambda draws: bool(draws[0, -1, 0] >= 4 / 8)


@pytest.mark.parametrize(("max_draws", "expected_rounds"), [(None, 4), (3, 3)])
def test_strategies_resume_from_previous_batch_and_respect_draw_cap(
    max_draws: int | None, expected_rounds: int
) -> None:
    """Fit uses all three cloned strategies and averages each retained draw equally."""
    model = ExpectationIsotonicRegression(
        initialization_method=_ZeroInitialization(),
        mcmc_sampler_method=_IncrementMethod(),
        termination_method=_SecondBatch(),
        max_draws=max_draws,
        n_chains=2,
        diagnostics=True,
    )
    fitted = clone(model).fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert fitted.diagnostics_ is not None
    expected = np.broadcast_to((np.arange(1, expected_rounds + 1) / 8)[None, :, None], (2, expected_rounds, 2))
    np.testing.assert_array_equal(fitted.diagnostics_.draws, expected)
    np.testing.assert_array_equal(fitted.y_thresholds_, expected.mean(axis=(0, 1)))


def test_fixed_draw_count_counts_rounds_per_chain_and_resets() -> None:
    """Each checker counts the round axis independently."""
    termination = FixedDrawCount(rounds=5, batch_size=2)
    first = termination.checker()
    second = termination.checker()
    batch = np.zeros((3, 2, 4))
    assert termination.period(4) == 2
    assert not first(batch)
    assert not first(batch)
    assert first(batch[:, :1, :])
    assert not second(batch)


def test_fixed_draw_count_shortens_final_batch() -> None:
    """A batch size that does not divide the total still produces exactly that total."""
    model = ExpectationIsotonicRegression(
        initialization_method=_ZeroInitialization(),
        mcmc_sampler_method=_IncrementMethod(),
        termination_method=FixedDrawCount(rounds=5, batch_size=2),
        n_chains=2,
        diagnostics=True,
    ).fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert model.diagnostics_ is not None
    assert model.diagnostics_.draws.shape == (2, 5, 2)
    np.testing.assert_array_equal(model.y_thresholds_, [3 / 8, 3 / 8])
