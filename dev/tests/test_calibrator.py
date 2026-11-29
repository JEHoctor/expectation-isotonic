from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from probmetrics.calibrators import MulticlassOneVsOneCalibrator, MulticlassOneVsRestCalibrator
from sklearn.base import clone

from expectation_isotonic.termination import FixedDrawCount
from expectation_isotonic_dev.calibrator import EIRCalibrator
from expectation_isotonic_dev.dev_eir import DevEIR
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
    cal = EIRCalibrator(DevEIR(termination_method=FixedDrawCount(rounds=100, batch_size=100), random_state=0))
    cal.fit(_to_probs(binary_experiment.X_cal), binary_experiment.y_cal)

    proba = cal.predict_proba(_to_probs(binary_experiment.X_test))

    assert proba.shape == (len(binary_experiment.X_test), 2)
    assert np.all(proba >= 0.0)
    assert np.all(proba <= 1.0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_calibration_improves_on_overconfident_scenario() -> None:
    """On a known overconfident calibration curve, calibrated probabilities should be closer to ground truth."""
    experiment = OVERCONFIDENT_PROBABILITY.generate(n_cal=2000, n_test=500, random_state=0)
    cal = EIRCalibrator(DevEIR(termination_method=FixedDrawCount(rounds=200, batch_size=200), random_state=0))
    cal.fit(_to_probs(experiment.X_cal), experiment.y_cal)

    true_p = OVERCONFIDENT_PROBABILITY.calibration_function(experiment.X_test)
    calibrated_p = cal.predict_proba(_to_probs(experiment.X_test))[:, 1]
    raw_p = experiment.X_test

    calibrated_error = np.abs(calibrated_p - true_p).mean()
    raw_error = np.abs(raw_p - true_p).mean()
    assert calibrated_error < raw_error


def test_fitted_eir_attribute_exposes_get_arviz(binary_experiment: Experiment) -> None:
    """Diagnostics aren't re-exposed on the wrapper; the fitted `eir_` attribute's own get_arviz() should work."""
    gibbs_rounds = 50
    cal = EIRCalibrator(
        DevEIR(termination_method=FixedDrawCount(rounds=gibbs_rounds, batch_size=gibbs_rounds), random_state=0)
    )
    cal.fit(_to_probs(binary_experiment.X_cal), binary_experiment.y_cal)

    datatree = cal.eir_.get_arviz()

    y_thresholds = datatree["posterior"]["y_thresholds"]
    assert set(y_thresholds.dims) == {"chain", "draw", "y_point"}
    assert y_thresholds.sizes["draw"] == gibbs_rounds
    np.testing.assert_array_equal(y_thresholds.coords["y_point"].values, cal.eir_.X_thresholds_)


def test_clone_round_trips_unfitted_eir_parameter() -> None:
    """sklearn.base.clone() must reproduce the original, unfitted eir parameter (required for OvR/OvO wrapping)."""
    eir = DevEIR(termination_method=FixedDrawCount(rounds=42, batch_size=42), random_state=1)
    cal = EIRCalibrator(eir)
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
        EIRCalibrator(DevEIR(termination_method=FixedDrawCount(rounds=50, batch_size=50), random_state=0))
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
        EIRCalibrator(DevEIR(termination_method=FixedDrawCount(rounds=50, batch_size=50), random_state=0))
    )
    ovo.fit(x_probs, y)
    proba = ovo.predict_proba(x_probs)

    assert proba.shape == (n_samples, n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
