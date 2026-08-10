"""A handful of ready-made `SyntheticCalibrationScenario`s covering distinct, realistic miscalibration patterns."""

from __future__ import annotations

import functools

import numpy as np
from scipy.special import expit

from expectation_isotonic_dev.synthetic.base import SyntheticCalibrationScenario, x_value_collapse


def _normal_decision_function(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, 3.0, size=n)


def _uniform_probability(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.0, 1.0, size=n)


def _u_shaped_probability(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.beta(0.5, 0.5, size=n)


def _power_law_calibration(p: np.ndarray, *, power: float) -> np.ndarray:
    """Beta-calibration-family power law, fixed at 0, 0.5, and 1; power < 1 pulls p toward 0.5, power > 1 away."""
    p_pow = p**power
    return p_pow / (p_pow + (1 - p) ** power)


# Mimics a modern neural net: an unconstrained decision function whose extremes are overconfident, so even a very
# large |score| tops out at a true probability of 0.95, not 1.
OVERCONFIDENT_DECISION_FUNCTION = SyntheticCalibrationScenario.from_thresholds(
    x_thresholds=np.array([-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0]),
    y_thresholds=np.array([0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95]),
    x_generator=_normal_decision_function,
    kind="decision_function",
)

# Mimics a bagged tree ensemble: predicted probabilities are pulled toward 0.5, so the true calibration function
# must push them back out toward the extremes, steepest right around 0.5.
UNDERCONFIDENT_PROBABILITY = SyntheticCalibrationScenario.from_thresholds(
    x_thresholds=np.array([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]),
    y_thresholds=np.array([0.0, 0.05, 0.3, 0.5, 0.7, 0.95, 1.0]),
    x_generator=_uniform_probability,
    kind="probability",
)

# Mimics a well-separated classifier: predicted probabilities cluster near 0 and 1, but true calibration has a sharp
# (not discontinuous) jump right at the decision boundary -- a stress test for recovering a near-step from noisy
# Bernoulli samples.
SHARP_DECISION_BOUNDARY = SyntheticCalibrationScenario.from_thresholds(
    x_thresholds=np.array([0.0, 0.48, 0.5, 0.52, 1.0]),
    y_thresholds=np.array([0.02, 0.1, 0.5, 0.9, 0.98]),
    x_generator=_u_shaped_probability,
    kind="probability",
)

# A genuinely well-calibrated logistic decision function: the true probability is exactly sigmoid(score), no
# distortion. A control case -- a good calibrator should recover something very close to expit itself.
WELL_CALIBRATED_LOGISTIC = SyntheticCalibrationScenario(
    calibration_function=expit,
    x_generator=_normal_decision_function,
    kind="decision_function",
)

# Mimics an overconfident raw classifier probability using the beta-calibration family: raw p is pulled toward 0.5
# by a smooth power law (power < 1) rather than a piecewise-linear threshold table, so predicted probabilities near
# 0 or 1 overstate the true probability.
OVERCONFIDENT_PROBABILITY = SyntheticCalibrationScenario(
    calibration_function=functools.partial(_power_law_calibration, power=0.4),
    x_generator=_uniform_probability,
    kind="probability",
)

# In this scenario, the base classifier is somewhat well calibrated, but has a tendency to predict certain exact
# probability values more than others, so the calibration method must handle this correctly.
DUPLICATE_X_PROBABILITY = SyntheticCalibrationScenario.from_thresholds(
    x_thresholds=np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
    y_thresholds=np.array([0.0, 0.23, 0.53, 0.71, 1.0]),
    x_generator=x_value_collapse(_u_shaped_probability, p_collapse=0.05, n_bins=100),
    kind="probability",
)
