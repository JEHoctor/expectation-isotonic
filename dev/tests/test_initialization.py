from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")  # headless backend; must be set before pyplot is imported (e.g. via expectation_isotonic_dev.dev_eir)

from typing import TYPE_CHECKING

import numpy as np
import pytest

from expectation_isotonic.initialization import LinearPreconditioningInitialization, MCMCInitializationMethod
from expectation_isotonic_dev.initialization import fit_with_initialization_methods

if TYPE_CHECKING:
    from numpy.random import RandomState

    from expectation_isotonic.isotonic import IsotonicRegressionResult
    from expectation_isotonic.termination import FixedDrawCount


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    """A synthetic post-hoc calibration dataset, X an unbounded decision function, y a Bernoulli sample."""
    rng = np.random.default_rng(0)
    n = 200
    X = np.sort(rng.uniform(-3, 3, size=n))
    true_p = 1 / (1 + np.exp(-X))
    y = rng.binomial(1, true_p).astype(float)
    return X, y


class _IdentityInitialization(MCMCInitializationMethod):
    def initialize(self, n: int, isotonic_result: IsotonicRegressionResult, rng: RandomState) -> np.ndarray:
        del rng
        return np.repeat(isotonic_result.x[None, :], n, axis=0)


def test_fit_with_initialization_methods_returns_one_model_per_method(
    data: tuple[np.ndarray, np.ndarray],
    short_termination: FixedDrawCount,
) -> None:
    """Every entry in methods should produce a fitted DevEIR under the same key."""
    X, y = data
    models = fit_with_initialization_methods(
        X,
        y,
        {"linear": LinearPreconditioningInitialization(), "identity": _IdentityInitialization()},
        termination_method=short_termination,
        random_state=0,
    )

    assert set(models) == {"linear", "identity"}
    for model in models.values():
        assert model.diagnostics_ is not None
        assert np.all(np.isfinite(model.y_thresholds_))


def test_fit_with_initialization_methods_uses_shared_random_state(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """Two methods that don't actually change initialization should produce identical chains given the same seed."""
    X, y = data
    models = fit_with_initialization_methods(
        X,
        y,
        {"linear_a": LinearPreconditioningInitialization(), "linear_b": LinearPreconditioningInitialization()},
        termination_method=short_termination,
        random_state=0,
    )

    np.testing.assert_array_equal(models["linear_a"].y_thresholds_, models["linear_b"].y_thresholds_)
