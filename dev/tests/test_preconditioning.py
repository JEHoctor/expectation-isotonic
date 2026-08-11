from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")  # headless backend; must be set before pyplot is imported (e.g. via expectation_isotonic_dev.dev_eir)

from typing import TYPE_CHECKING

import numpy as np
import pytest

from expectation_isotonic_dev.preconditioning import fit_with_preconditioning_methods

if TYPE_CHECKING:
    from expectation_isotonic import PreconditioningContext


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    """A synthetic post-hoc calibration dataset, X an unbounded decision function, y a Bernoulli sample."""
    rng = np.random.default_rng(0)
    n = 200
    X = np.sort(rng.uniform(-3, 3, size=n))
    true_p = 1 / (1 + np.exp(-X))
    y = rng.binomial(1, true_p).astype(float)
    return X, y


def _identity_preconditioning_method(context: PreconditioningContext) -> np.ndarray:
    """A trivial preconditioning method for testing: don't precondition at all."""
    # OptimizeResult exposes its fields as dynamic attributes, so the solution vector arrives untyped.
    isotonic_y: np.ndarray = context.isotonic_result.x
    return isotonic_y.copy()


def test_fit_with_preconditioning_methods_returns_one_model_per_method(
    data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Every entry in methods should produce a fitted DevEIR under the same key."""
    X, y = data
    models = fit_with_preconditioning_methods(
        X, y, {"linear": "linear", "identity": _identity_preconditioning_method}, gibbs_rounds=10, random_state=0
    )

    assert set(models) == {"linear", "identity"}
    for model in models.values():
        assert model.diagnostics_ is not None
        assert np.all(np.isfinite(model.y_thresholds_))


def test_fit_with_preconditioning_methods_uses_shared_random_state(data: tuple[np.ndarray, np.ndarray]) -> None:
    """Two methods that don't actually change preconditioning should produce identical chains given the same seed."""
    X, y = data
    models = fit_with_preconditioning_methods(
        X, y, {"linear_a": "linear", "linear_b": "linear"}, gibbs_rounds=10, random_state=0
    )

    np.testing.assert_array_equal(models["linear_a"].y_thresholds_, models["linear_b"].y_thresholds_)
