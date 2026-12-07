"""The `Experiment` type shared by every source of post-hoc calibration data in this workspace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, kw_only=True, slots=True)
class Experiment:
    """X, y data for a calibration/test split, constituting a post-hoc calibration experiment.

    An `Experiment` may come from a real benchmark (see `expectation_isotonic_dev.calarena`) or from a synthetic
    scenario with a known ground-truth calibration function (see `expectation_isotonic_dev.synthetic`).
    """

    X_cal: np.ndarray
    y_cal: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
