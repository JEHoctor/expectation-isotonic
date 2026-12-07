"""Tests for the forward-backward probmetrics calibrator."""

from typing import Literal

import numpy as np
import pytest

from expectation_isotonic_dev.forward_backward import posterior_mean
from expectation_isotonic_dev.forward_backward_calibrator import ForwardBackwardCalibrator

SCORES = np.array([0.1, 0.2, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9], dtype=np.float32)
LABELS = np.array([0, 0, 1, 0, 1, 0, 1, 1])


def test_without_pooling_each_unique_score_is_a_position() -> None:
    """Tied scores share one pair of shapes."""
    calibrator = ForwardBackwardCalibrator()
    calibrator.fit(SCORES, LABELS)

    expected = posterior_mean(np.array([1.0, 2, 1, 2, 1, 2, 2]), np.array([2.0, 2, 2, 1, 2, 1, 1]))
    np.testing.assert_allclose(calibrator.values_, expected)


def test_isotonic_pooling_sums_the_counts_within_each_pool() -> None:
    """The isotonic pools here are {0.1}, {0.2, 0.2, 0.3}, {0.6, 0.7} and {0.8, 0.9}."""
    calibrator = ForwardBackwardCalibrator("isotonic")
    calibrator.fit(SCORES, LABELS)

    np.testing.assert_allclose(calibrator.thresholds_, [0.1, 0.7 / 3, 0.65, 0.85], rtol=1e-6)
    expected = posterior_mean(np.array([1.0, 2, 2, 3]), np.array([2.0, 3, 2, 1]))
    np.testing.assert_allclose(calibrator.values_, expected)


@pytest.mark.parametrize("pooling", [None, "isotonic", 3])
def test_predictions_are_probabilities_that_follow_the_direction_of_the_data(
    pooling: Literal["isotonic"] | int | None,
) -> None:
    """Flipping the labels flips the fitted direction."""
    grid = np.linspace(0, 1, 11, dtype=np.float32)
    for labels, sign in ((LABELS, 1), (1 - LABELS, -1)):
        predictions = np.asarray(ForwardBackwardCalibrator(pooling).fit(SCORES, labels).predict_proba(grid))[:, 1]

        assert np.all((predictions > 0) & (predictions < 1))
        assert np.all(sign * np.diff(predictions) >= 0)
