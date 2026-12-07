"""Core `SyntheticCalibrationScenario` type for defining synthetic calibration scenarios.

Each synthetic scenario takes the form of a distribution of x values and a true calibration function mapping these to
conditional y probabilities. Sampling from a scenario is thus a simple sequential process.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from scipy import interpolate

from expectation_isotonic_dev.experiment import Experiment

# Whether the scores being calibrated are a decision function (unconstrained real-valued output of a model) or
# already a predicted probability (constrained to [0, 1]).
CalibrationTargetKind = Literal["decision_function", "probability"]

# Data type for x value generators.
XGenerator = Callable[[int, np.random.Generator], np.ndarray]


def x_value_collapse(
    x_generator: XGenerator, p_collapse: float, n_bins: int, training_factor: int = 100, bin_seed: int = 4342435
) -> XGenerator:
    """Modify an X generator to replace some values with the mean of the bin they fall into.

    When this function runs, the `bin_seed` is used to generate a sample of data to fit the bins. You probably shouldn't
    use the same `bin_seed` to then generate data with the result. The default is 4342435.

    Args:
        x_generator (XGenerator): Base X generator.
        p_collapse (float): Probability to replace each value with a bin mean.
        n_bins (int): Number of bins to use.
        training_factor (int, optional): Factor to apply when deciding how much data to generate to fit the bins.
            The amount of training data is `n_bins * training_factor`. Defaults to 100.
        bin_seed (int, optional): Random seed for generating bin-fitting data. Defaults to 4342435.

    Raises:
        ValueError: When `p_collapse`, `n_bins` or `training_factor` is given with an invalid value.

    Returns:
        XGenerator: Modified X generator.
    """
    if p_collapse > 1.0 or p_collapse < 0.0:
        raise ValueError(f"p_collapse must be within [0.0, 1.0], but was {p_collapse}")
    if n_bins < 1:
        raise ValueError(f"bins must be at least 1, but was {n_bins}")
    if training_factor < 1:
        raise ValueError(f"training_factor must be at least 1, but was {training_factor}")

    if p_collapse == 0.0:
        return x_generator

    X = x_generator(n_bins * training_factor, np.random.default_rng(bin_seed))
    X.sort()
    bins = X.reshape((n_bins, training_factor))
    bin_means = np.mean(bins, axis=1)
    bin_edges = (bins[1:, 0] + bins[:-1, -1]) / 2

    @functools.wraps(x_generator)
    def x_generator_clustered(n: int, rng: np.random.Generator) -> np.ndarray:
        X = x_generator(n, rng)
        collapse_indices = rng.random(n) < p_collapse
        X[collapse_indices] = bin_means[np.digitize(X[collapse_indices], bin_edges)]
        return X

    return x_generator_clustered


@dataclass(frozen=True, kw_only=True, slots=True)
class SyntheticCalibrationScenario:
    """A known ground-truth calibration function, paired with a generator for the scores it calibrates.

    Generates `Experiment`s by drawing scores from `x_generator` and Bernoulli-sampling labels from
    `calibration_function(scores)`.
    """

    calibration_function: Callable[[np.ndarray], np.ndarray]
    x_generator: XGenerator
    kind: CalibrationTargetKind

    @classmethod
    def from_thresholds(
        cls,
        x_thresholds: np.ndarray,
        y_thresholds: np.ndarray,
        x_generator: XGenerator,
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
