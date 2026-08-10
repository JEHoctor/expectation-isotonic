"""Synthetic calibration scenarios with a known ground-truth calibration function.

Useful for testing and visualizing calibrators (e.g. `ExpectationIsotonicRegression`) against a known answer, rather
than only against held-out real-world data as in `expectation_isotonic_dev.calarena`.
"""

from __future__ import annotations

from expectation_isotonic_dev.synthetic.base import (
    CalibrationTargetKind,
    SyntheticCalibrationScenario,
    x_value_collapse,
)
from expectation_isotonic_dev.synthetic.cases import (
    DUPLICATE_X_PROBABILITY,
    OVERCONFIDENT_DECISION_FUNCTION,
    OVERCONFIDENT_PROBABILITY,
    SHARP_DECISION_BOUNDARY,
    UNDERCONFIDENT_PROBABILITY,
    WELL_CALIBRATED_LOGISTIC,
)

__all__ = [
    "DUPLICATE_X_PROBABILITY",
    "OVERCONFIDENT_DECISION_FUNCTION",
    "OVERCONFIDENT_PROBABILITY",
    "SHARP_DECISION_BOUNDARY",
    "UNDERCONFIDENT_PROBABILITY",
    "WELL_CALIBRATED_LOGISTIC",
    "CalibrationTargetKind",
    "SyntheticCalibrationScenario",
    "x_value_collapse",
]
