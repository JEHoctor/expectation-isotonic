from __future__ import annotations

import numpy as np
from probmetrics.calibrators import SklearnCalibrator

from expectation_isotonic.termination import FixedDrawCount
from expectation_isotonic_dev.calibrator import EIRCalibrator
from expectation_isotonic_dev.decision_function_calibrator import DecisionFunctionCalibrator
from expectation_isotonic_dev.dev_eir import DevEIR
from expectation_isotonic_dev.synthetic.cases import OVERCONFIDENT_DECISION_FUNCTION


def test_fit_predict_proba_returns_valid_probabilities_for_eir() -> None:
    """Wrapping EIRCalibrator should let it fit/predict on raw decision-function scores."""
    experiment = OVERCONFIDENT_DECISION_FUNCTION.generate(n_cal=500, n_test=200, random_state=0)
    cal = DecisionFunctionCalibrator(
        EIRCalibrator(DevEIR(termination_method=FixedDrawCount(rounds=100, batch_size=100), random_state=0))
    )

    cal.fit(experiment.X_cal, experiment.y_cal)
    proba = cal.predict_proba(experiment.X_test)

    assert proba.shape == (len(experiment.X_test), 2)
    assert np.all(proba >= 0.0)
    assert np.all(proba <= 1.0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_fit_predict_proba_works_for_a_calibrator_with_no_native_decision_function_support() -> None:
    """The wrapper should work for any binary Calibrator, not just EIRCalibrator."""
    experiment = OVERCONFIDENT_DECISION_FUNCTION.generate(n_cal=500, n_test=200, random_state=0)
    cal = DecisionFunctionCalibrator(SklearnCalibrator(method="isotonic", cv="prefit"))

    cal.fit(experiment.X_cal, experiment.y_cal)
    proba = cal.predict_proba(experiment.X_test)

    assert proba.shape == (len(experiment.X_test), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_calibration_improves_on_overconfident_decision_function_scenario() -> None:
    """On a known overconfident decision function, calibrated probabilities should be closer to ground truth."""
    experiment = OVERCONFIDENT_DECISION_FUNCTION.generate(n_cal=2000, n_test=500, random_state=0)
    cal = DecisionFunctionCalibrator(
        EIRCalibrator(DevEIR(termination_method=FixedDrawCount(rounds=200, batch_size=200), random_state=0))
    )
    cal.fit(experiment.X_cal, experiment.y_cal)

    true_p = OVERCONFIDENT_DECISION_FUNCTION.calibration_function(experiment.X_test)
    calibrated_p = cal.predict_proba(experiment.X_test)[:, 1]
    raw_p = 1.0 / (1.0 + np.exp(-experiment.X_test))  # the naive sigmoid, uncalibrated

    calibrated_error = np.abs(calibrated_p - true_p).mean()
    raw_error = np.abs(raw_p - true_p).mean()
    assert calibrated_error < raw_error
