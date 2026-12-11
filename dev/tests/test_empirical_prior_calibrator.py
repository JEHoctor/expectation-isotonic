"""Tests for the empirical-prior calibrator."""

from typing import Literal

import numpy as np
import pytest

from expectation_isotonic_dev.empirical_prior_calibrator import (
    EmpiricalPriorCalibrator,
    kernel_centres,
    laplace_values,
)

RNG = np.random.default_rng(0)
SCORES = np.sort(RNG.random(200)).astype(np.float32)
LABELS = (RNG.random(200) < SCORES).astype(np.int64)


def test_laplace_values_add_one_success_and_one_failure_to_each_isotonic_pool() -> None:
    """The isotonic pools of these counts are {0}, {1, 2} and {3}."""
    successes, failures = np.array([0.0, 2.0, 1.0, 3.0]), np.array([2.0, 1.0, 2.0, 0.0])

    np.testing.assert_allclose(laplace_values(successes, failures, increasing=True), [1 / 4, 4 / 8, 4 / 8, 4 / 5])


def test_anchored_centres_give_the_prior_the_target_spread() -> None:
    """Kernel variance plus the centres' variance equals the target variance."""
    values = np.array([0.05, 0.2, 0.4, 0.5, 0.7, 0.9, 0.97])

    centres, bandwidth = kernel_centres(values, None, 1.5)

    np.testing.assert_allclose(centres.var() + bandwidth**2, 1.5**2)
    np.testing.assert_allclose(centres.mean(), np.log(values / (1 - values)).mean())


def test_a_fixed_bandwidth_keeps_the_logits_as_centres() -> None:
    """Only the anchored mode moves the centres."""
    values = np.array([0.2, 0.6])

    centres, bandwidth = kernel_centres(values, 1.0, None)

    np.testing.assert_allclose(centres, np.log(values / (1 - values)))
    assert bandwidth == 1.0


@pytest.mark.parametrize("bandwidth", [1.0, "anchored"])
def test_every_step_is_kept_and_predictions_are_monotone_probabilities(bandwidth: float | Literal["anchored"]) -> None:
    """The history starts with the clipped starting curve and holds one curve per step.

    Laplace-smoothed pools need not be monotone, so only the smoothed curves are checked for order.
    """
    calibrator = EmpiricalPriorCalibrator(bandwidth=bandwidth, steps=2)
    calibrator.fit(SCORES, LABELS)
    grid = np.linspace(0, 1, 21, dtype=np.float32)

    assert len(calibrator.values_history_) == 3
    for step in range(3):
        predictions = np.asarray(calibrator.predict_proba_at_step(grid, step))[:, 1]
        assert np.all((predictions > 0) & (predictions < 1))
        if step > 0:
            assert np.all(np.diff(predictions) >= 0)
    np.testing.assert_array_equal(calibrator.predict_proba(grid), calibrator.predict_proba_at_step(grid, 2))


def test_a_probmetrics_calibrator_can_supply_the_start() -> None:
    """Temperature scaling's curve, evaluated at the unique scores, is step 0."""
    calibrator = EmpiricalPriorCalibrator(start="temp-scaling", steps=1)
    calibrator.fit(SCORES, LABELS)

    assert calibrator.values_history_[0].shape == calibrator.thresholds_.shape
    assert np.all(np.diff(calibrator.values_history_[1]) >= 0)
