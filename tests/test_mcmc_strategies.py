"""Integration checks for the estimator's strategy coordinator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from sklearn.base import clone

from expectation_isotonic import ExpectationIsotonicRegression
from expectation_isotonic.initialization.base import MCMCInitializationMethod
from expectation_isotonic.sampling.base import MCMCSamplerMethod, MCMCSamplerState
from expectation_isotonic.termination.base import MCMCTerminationMethod

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.random import RandomState

    from expectation_isotonic.isotonic import IsotonicRegressionResult


class _ZeroInitialization(MCMCInitializationMethod):
    def initialize(self, n: int, isotonic_result: IsotonicRegressionResult, rng: RandomState) -> np.ndarray:  # noqa: ARG002
        return np.zeros((n, len(isotonic_result.x)))


class _IncrementSampler(MCMCSamplerState):
    def sample(self, initial_points: np.ndarray, rounds: int) -> np.ndarray:
        increments = np.arange(1, rounds + 1) / 8
        return initial_points[:, None, :] + increments[None, :, None]


class _IncrementMethod(MCMCSamplerMethod):
    def build(
        self,
        alpha: np.ndarray,  # noqa: ARG002
        beta: np.ndarray,  # noqa: ARG002
        rng: RandomState,  # noqa: ARG002
        *,
        increasing: bool,  # noqa: ARG002
    ) -> MCMCSamplerState:
        return _IncrementSampler()


class _SecondBatch(MCMCTerminationMethod):
    def period(self, n_params: int) -> int:  # noqa: ARG002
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
