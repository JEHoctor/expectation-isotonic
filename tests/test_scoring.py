"""Tests for the estimator's Bernoulli log-likelihood score."""

import numpy as np
import pytest
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV

from expectation_isotonic import ExpectationIsotonicRegression
from expectation_isotonic.termination import FixedDrawCount


def test_score_is_weighted_negative_binary_log_loss() -> None:
    """Binary and fractional targets use the same weighted Bernoulli score."""
    X = np.linspace(0, 1, 4)
    y = np.array([0.0, 0.25, 0.75, 1.0])
    weights = np.array([1.0, 2.0, 0.0, 3.0])
    model = ExpectationIsotonicRegression(allow_fractional_y=True, random_state=0).fit(X, y)
    p = model.predict(X)
    expected = np.average(y * np.log(p) + (1 - y) * np.log1p(-p), weights=weights)
    assert model.score(X, y, sample_weight=weights) == pytest.approx(expected)


def test_score_clips_boundary_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    """An impossible outcome has a finite log penalty at probability zero or one."""
    X = np.arange(2, dtype=float)
    y = np.array([1.0, 0.0])
    model = ExpectationIsotonicRegression()
    model.fit(X, X)
    monkeypatch.setattr(model, "predict", lambda _: np.array([0.0, 1.0]))
    assert model.score(X, y) == pytest.approx(np.log(np.finfo(np.float64).eps))


@pytest.mark.parametrize("label", [0.0, 1.0])
def test_score_accepts_single_class_with_weights(label: float) -> None:
    """A scoring fold can contain only one class, including with sample weights."""
    X = np.linspace(0, 1, 4)
    y = np.full(4, label)
    weights = np.array([1.0, 2.0, 0.0, 3.0])
    model = ExpectationIsotonicRegression(random_state=0).fit(X, np.array([0.0, 0.0, 1.0, 1.0]))
    expected = -log_loss(y, model.predict(X), labels=[0, 1], sample_weight=weights)
    assert model.score(X, y, sample_weight=weights) == pytest.approx(expected)


def test_score_propagates_out_of_bounds_nan() -> None:
    """The nan prediction policy also applies to scores."""
    model = ExpectationIsotonicRegression(out_of_bounds="nan", random_state=0).fit(
        np.array([0.0, 1.0]), np.array([0.0, 1.0])
    )
    assert np.isnan(model.score(np.array([2.0]), np.array([1.0])))


def test_fit_and_score_reject_non_vector_targets() -> None:
    """Training and scoring use the same one-dimensional target validation."""
    X = np.array([0.0, 1.0])
    model = ExpectationIsotonicRegression(random_state=0).fit(X, X)
    y = X[:, None]
    with pytest.raises(ValueError, match="y must be a one-dimensional array"):
        model.score(X, y)
    with pytest.raises(ValueError, match="y must be a one-dimensional array"):
        model.fit(X, y)


@pytest.mark.parametrize("weights", [np.array([1.0, -1.0]), np.array([0.0, 0.0])])
def test_fit_and_score_reject_invalid_weight_values(weights: np.ndarray) -> None:
    """Both methods reject negative weights and require a positive weight."""
    X = np.array([0.0, 1.0])
    model = ExpectationIsotonicRegression(random_state=0).fit(X, X)
    for method in (model.fit, model.score):
        with pytest.raises(ValueError, match="sample_weight must be nonnegative and include at least one positive"):
            method(X, X, sample_weight=weights)


def test_fit_zero_weight_excludes_observation() -> None:
    """Zero weights remain valid and exclude observations from fitting."""
    X = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 0.0])
    weighted = ExpectationIsotonicRegression(random_state=0).fit(X, y, sample_weight=np.array([1.0, 0.0, 1.0]))
    omitted = ExpectationIsotonicRegression(random_state=0).fit(X[[0, 2]], y[[0, 2]])
    np.testing.assert_array_equal(weighted.predict(X), omitted.predict(X))


def test_grid_search_uses_log_loss_as_default_score() -> None:
    """GridSearchCV uses the estimator score when scoring is omitted."""
    X = np.linspace(0, 1, 8)
    y = np.tile([0.0, 1.0], 4)
    model = ExpectationIsotonicRegression(
        increasing=True,
        out_of_bounds="clip",
        random_state=0,
        termination_method=FixedDrawCount(rounds=6, batch_size=6),
    )
    search = GridSearchCV(model, {"n_chains": [1, 2]}, cv=2, error_score="raise").fit(X, y)

    fold_model = model.set_params(n_chains=1).fit(X[4:], y[4:])
    p = fold_model.predict(X[:4])
    expected = np.mean(y[:4] * np.log(p) + (1 - y[:4]) * np.log1p(-p))
    assert search.cv_results_["split0_test_score"][0] == pytest.approx(expected)
