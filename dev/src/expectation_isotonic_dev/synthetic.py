"""Synthetic calibration scenarios with a known ground-truth calibration function.

Useful for testing and visualizing calibrators (e.g. `ExpectationIsotonicRegression`) against a known answer, rather
than only against held-out real-world data as in `expectation_isotonic_dev.calarena`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
from scipy import interpolate

from expectation_isotonic_dev.experiment import Experiment

if TYPE_CHECKING:
    from collections.abc import Callable

# Whether the scores being calibrated are a decision function (unconstrained real-valued output of a model) or
# already a predicted probability (constrained to [0, 1]).
CalibrationTargetKind = Literal["decision_function", "probability"]


@dataclass(frozen=True)
class SyntheticCalibrationScenario:
    """A known ground-truth calibration function, paired with a generator for the scores it calibrates.

    Generates `Experiment`s by drawing scores from `x_generator` and Bernoulli-sampling labels from
    `calibration_function(scores)`.
    """

    calibration_function: Callable[[np.ndarray], np.ndarray]
    x_generator: Callable[[int, np.random.Generator], np.ndarray]
    kind: CalibrationTargetKind

    @classmethod
    def from_thresholds(
        cls,
        x_thresholds: np.ndarray,
        y_thresholds: np.ndarray,
        x_generator: Callable[[int, np.random.Generator], np.ndarray],
        *,
        kind: CalibrationTargetKind,
    ) -> Self:
        """Build a scenario whose calibration function linearly interpolates between (x, y) thresholds.

        Outside the range of `x_thresholds`, the calibration function is held flat at the nearest threshold's `y`
        value, so it always returns a valid probability.

        Args:
            x_thresholds (np.ndarray): X locations of the calibration function's thresholds, strictly increasing.
            y_thresholds (np.ndarray): True calibrated probability at each threshold. Must be within [0, 1].
            x_generator (Callable[[int, np.random.Generator], np.ndarray]): Generator for X values, see
                `SyntheticCalibrationScenario.x_generator`.
            kind (CalibrationTargetKind): See `SyntheticCalibrationScenario.kind`.

        Returns:
            Self: The constructed scenario.
        """
        calibration_function = interpolate.interp1d(
            x_thresholds,
            y_thresholds,
            kind="linear",
            bounds_error=False,
            fill_value=(y_thresholds[0], y_thresholds[-1]),
        )
        return cls(calibration_function=calibration_function, x_generator=x_generator, kind=kind)

    def generate(self, n_cal: int, n_test: int, random_state: int | np.random.Generator | None = None) -> Experiment:
        """Generate a synthetic `Experiment` by Bernoulli-sampling labels from the ground-truth calibration function.

        Args:
            n_cal (int): Number of calibration-set samples to generate.
            n_test (int): Number of test-set samples to generate.
            random_state (int | np.random.Generator | None, optional): Seed or generator controlling the random
                draws. Defaults to None.

        Returns:
            Experiment: The generated experiment.
        """
        rng = np.random.default_rng(random_state)

        X_cal = np.asarray(self.x_generator(n_cal, rng))
        y_cal = rng.binomial(1, self.calibration_function(X_cal))

        X_test = np.asarray(self.x_generator(n_test, rng))
        y_test = rng.binomial(1, self.calibration_function(X_test))

        return Experiment(X_cal=X_cal, y_cal=y_cal, X_test=X_test, y_test=y_test)
