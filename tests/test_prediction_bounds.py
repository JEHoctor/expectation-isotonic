"""Tests for prediction outside the fitted range."""

import numpy as np
import pytest

from expectation_isotonic import ExpectationIsotonicRegression


def test_prediction_clips_to_fitted_range_by_default() -> None:
    """Predict and transform use endpoint probabilities for out-of-range inputs."""
    X = np.linspace(0, 1, 4)
    y = np.array([0.0, 0.0, 1.0, 1.0])
    model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    endpoints = model.predict(np.array([0.0, 1.0]))
    outside = np.array([-1.0, 2.0])
    np.testing.assert_array_equal(model.predict(outside), endpoints)
    np.testing.assert_array_equal(model.transform(outside), endpoints)


def test_prediction_bounds_remains_configurable() -> None:
    """Callers can opt into NaN or an error for out-of-range predictions."""
    X = np.linspace(0, 1, 4)
    y = np.array([0.0, 0.0, 1.0, 1.0])
    outside = np.array([-1.0, 2.0])

    nan_model = ExpectationIsotonicRegression(out_of_bounds="nan", random_state=0).fit(X, y)
    assert np.isnan(nan_model.predict(outside)).all()

    strict_model = ExpectationIsotonicRegression(out_of_bounds="raise", random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="interpolation range"):
        strict_model.predict(outside)
