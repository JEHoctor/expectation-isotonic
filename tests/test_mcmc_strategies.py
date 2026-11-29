"""Integration checks for the estimator's strategy coordinator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.random import RandomState
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV

from expectation_isotonic import ExpectationIsotonicRegression, MCMCConvergenceError
from expectation_isotonic.initialization import LinearPreconditioningInitialization, MCMCInitializationMethod
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic.sampling import GibbsSampler, MCMCSamplerMethod, MCMCSamplerState
from expectation_isotonic.termination import FixedDrawCount, MCMCTerminationMethod

if TYPE_CHECKING:
    from collections.abc import Callable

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


@pytest.mark.parametrize(("max_draws", "expected_rounds"), [(10, 4), (4, 4)])
def test_strategies_resume_from_previous_batch_and_accept_convergence_at_budget(
    max_draws: int, expected_rounds: int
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
    assert fitted.converged_
    assert fitted.n_draws_ == expected_rounds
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


@pytest.mark.parametrize(("max_draws", "expected"), [(10, 6), (5, 6)])
def test_fixed_draw_count_checks_full_batches_even_at_draw_budget(max_draws: int, expected: int) -> None:
    """The last full batch can exceed both the target and the draw budget."""
    model = ExpectationIsotonicRegression(
        initialization_method=_ZeroInitialization(),
        mcmc_sampler_method=_IncrementMethod(),
        termination_method=FixedDrawCount(rounds=5, batch_size=2),
        max_draws=max_draws,
        n_chains=2,
        diagnostics=True,
    ).fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert model.converged_
    assert model.n_draws_ == expected
    assert model.diagnostics_ is not None
    assert model.diagnostics_.draws.shape == (2, expected, 2)
    np.testing.assert_array_equal(model.y_thresholds_, [(expected + 1) / 16] * 2)


def test_nonconvergence_raises_after_fitting() -> None:
    """A caller can handle nonconvergence and still use the fitted estimator."""
    model = ExpectationIsotonicRegression(
        initialization_method=_ZeroInitialization(),
        mcmc_sampler_method=_IncrementMethod(),
        termination_method=FixedDrawCount(rounds=5, batch_size=2),
        max_draws=3,
        n_chains=2,
        diagnostics=True,
    )
    X = np.array([0.0, 1.0])
    with pytest.raises(MCMCConvergenceError, match="4 draws per chain"):
        model.fit(X, X)

    assert not model.converged_
    assert model.n_draws_ == 4
    assert model.diagnostics_ is not None
    assert model.diagnostics_.draws.shape == (2, 4, 2)
    np.testing.assert_array_equal(model.predict(X), [5 / 16, 5 / 16])

    model.set_params(max_draws=5).fit(X, X)
    assert model.converged_
    assert model.n_draws_ == 6


def _convergence_score(estimator: ExpectationIsotonicRegression, X: np.ndarray, y: np.ndarray) -> float:
    del X, y
    return float(estimator.converged_)


def test_grid_search_can_score_convergence_in_warning_mode() -> None:
    """Grid search records which candidate fits converged on each split."""
    model = ExpectationIsotonicRegression(
        initialization_method=_ZeroInitialization(),
        mcmc_sampler_method=_IncrementMethod(),
        termination_method=FixedDrawCount(rounds=5, batch_size=2),
        on_nonconvergence="warn",
        out_of_bounds="clip",
    )
    search = GridSearchCV(
        model,
        {"max_draws": [3, 5]},
        scoring={"converged": _convergence_score, "predictive": "neg_mean_squared_error"},
        refit="converged",
        cv=2,
        error_score="raise",
    )
    X = np.linspace(0, 1, 8)
    y = np.tile([0.0, 1.0], 4)
    with pytest.warns(ConvergenceWarning, match="4 draws per chain") as caught:
        search.fit(X, y)

    assert len(caught) == 2
    for column in ("split0_test_converged", "split1_test_converged", "mean_test_converged"):
        np.testing.assert_array_equal(search.cv_results_[column], [0.0, 1.0])
    assert np.all(np.isfinite(search.cv_results_["mean_test_predictive"]))


@pytest.mark.parametrize("n_params", [1, 4, 5])
def test_default_strategies_exchange_chain_first_arrays(n_params: int) -> None:
    """The built-in initializer and sampler satisfy their array shape contracts."""
    n_chains, rounds = 3, 2
    rng = RandomState(0)
    weights = np.ones(n_params)
    result = isotonic_regression(np.linspace(0, 1, n_params), weights, increasing=True)
    points = LinearPreconditioningInitialization().initialize(n_chains, result, rng)
    assert points.shape == (n_chains, n_params)

    sampler = GibbsSampler().build(weights, weights, rng, increasing=True)
    draws = sampler.sample(points, rounds)
    assert draws.shape == (n_chains, rounds, n_params)


@pytest.mark.parametrize(("rounds", "batch_size"), [(0, 2), (5, 0), (True, 2), (5, -1)])
def test_fixed_draw_count_requires_positive_strategy_parameters(rounds: int, batch_size: int) -> None:
    """Every valid FixedDrawCount has a positive check period and target."""
    with pytest.raises(ValueError, match="positive integer"):
        FixedDrawCount(rounds=rounds, batch_size=batch_size)
