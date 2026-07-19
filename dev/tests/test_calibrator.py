from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from probmetrics.calibrators import MulticlassOneVsOneCalibrator, MulticlassOneVsRestCalibrator
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from expectation_isotonic import ExpectationIsotonicRegression
from expectation_isotonic_dev.calibrator import ExpectationIsotonicRegressionCalibrator
from expectation_isotonic_dev.synthetic.cases import OVERCONFIDENT_PROBABILITY, UNDERCONFIDENT_PROBABILITY

if TYPE_CHECKING:
    from expectation_isotonic_dev.experiment import Experiment


@pytest.fixture
def binary_experiment() -> Experiment:
    """A synthetic binary calibration experiment with known ground truth, X already a probability in [0, 1]."""
    return UNDERCONFIDENT_PROBABILITY.generate(n_cal=200, n_test=100, random_state=0)


def _to_probs(scores: np.ndarray) -> np.ndarray:
    return np.stack([1.0 - scores, scores], axis=1)


def test_fit_predict_proba_returns_valid_probabilities(binary_experiment: Experiment) -> None:
    """predict_proba should return a valid probability distribution over both classes."""
    cal = ExpectationIsotonicRegressionCalibrator(ExpectationIsotonicRegression(gibbs_rounds=100, random_state=0))
    cal.fit(_to_probs(binary_experiment.X_cal), binary_experiment.y_cal)

    proba = cal.predict_proba(_to_probs(binary_experiment.X_test))

    assert proba.shape == (len(binary_experiment.X_test), 2)
    assert np.all(proba >= 0.0)
    assert np.all(proba <= 1.0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_calibration_improves_on_overconfident_scenario() -> None:
    """On a known overconfident calibration curve, calibrated probabilities should be closer to ground truth."""
    experiment = OVERCONFIDENT_PROBABILITY.generate(n_cal=2000, n_test=500, random_state=0)
    cal = ExpectationIsotonicRegressionCalibrator(ExpectationIsotonicRegression(gibbs_rounds=200, random_state=0))
    cal.fit(_to_probs(experiment.X_cal), experiment.y_cal)

    true_p = OVERCONFIDENT_PROBABILITY.calibration_function(experiment.X_test)
    calibrated_p = cal.predict_proba(_to_probs(experiment.X_test))[:, 1]
    raw_p = experiment.X_test

    calibrated_error = np.abs(calibrated_p - true_p).mean()
    raw_error = np.abs(raw_p - true_p).mean()
    assert calibrated_error < raw_error


def test_get_arviz_returns_posterior_group_with_expected_shape(binary_experiment: Experiment) -> None:
    """get_arviz() should expose the raw Gibbs draws as an ArviZ DataTree with (chain, draw, y_point) dims."""
    gibbs_rounds = 50
    cal = ExpectationIsotonicRegressionCalibrator(
        ExpectationIsotonicRegression(gibbs_rounds=gibbs_rounds, random_state=0)
    )
    cal.fit(_to_probs(binary_experiment.X_cal), binary_experiment.y_cal)

    datatree = cal.get_arviz()

    y_thresholds = datatree["posterior"]["y_thresholds"]
    assert set(y_thresholds.dims) == {"chain", "draw", "y_point"}
    assert y_thresholds.sizes["draw"] == gibbs_rounds
    np.testing.assert_array_equal(y_thresholds.coords["y_point"].values, cal.eir_.X_thresholds_)


def test_get_arviz_before_fit_raises() -> None:
    """get_arviz() should raise a clear error if called before fitting, not an AttributeError from a missing name."""
    cal = ExpectationIsotonicRegressionCalibrator(ExpectationIsotonicRegression())
    with pytest.raises(NotFittedError):
        cal.get_arviz()


def test_clone_round_trips_unfitted_eir_parameter() -> None:
    """sklearn.base.clone() must reproduce the original, unfitted eir parameter (required for OvR/OvO wrapping)."""
    eir = ExpectationIsotonicRegression(gibbs_rounds=42, random_state=1)
    cal = ExpectationIsotonicRegressionCalibrator(eir)
    cal.fit(_to_probs(np.array([0.1, 0.5, 0.9])), np.array([0, 1, 1]))

    cloned = clone(cal)

    assert cloned.get_params()["eir"].get_params() == eir.get_params()
    assert not hasattr(cloned, "eir_")


def test_multiclass_one_vs_rest_composition() -> None:
    """Wrapping in MulticlassOneVsRestCalibrator should produce a valid multiclass probability simplex."""
    rng = np.random.default_rng(0)
    n_classes = 3
    n_samples = 300
    x_probs = rng.dirichlet(np.ones(n_classes), size=n_samples)
    y = rng.integers(0, n_classes, size=n_samples)

    ovr = MulticlassOneVsRestCalibrator(
        ExpectationIsotonicRegressionCalibrator(ExpectationIsotonicRegression(gibbs_rounds=50, random_state=0))
    )
    ovr.fit(x_probs, y)
    proba = ovr.predict_proba(x_probs)

    assert proba.shape == (n_samples, n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_multiclass_one_vs_one_composition() -> None:
    """Wrapping in MulticlassOneVsOneCalibrator should also produce a valid multiclass probability simplex."""
    rng = np.random.default_rng(0)
    n_classes = 3
    n_samples = 300
    x_probs = rng.dirichlet(np.ones(n_classes), size=n_samples)
    y = rng.integers(0, n_classes, size=n_samples)

    ovo = MulticlassOneVsOneCalibrator(
        ExpectationIsotonicRegressionCalibrator(ExpectationIsotonicRegression(gibbs_rounds=50, random_state=0))
    )
    ovo.fit(x_probs, y)
    proba = ovo.predict_proba(x_probs)

    assert proba.shape == (n_samples, n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
