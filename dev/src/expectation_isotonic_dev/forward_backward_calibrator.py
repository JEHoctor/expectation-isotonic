"""A probmetrics calibrator built on the exact forward-backward posterior mean."""

from __future__ import annotations

from typing import Literal

import numpy as np
from probmetrics.calibrators import Calibrator
from probmetrics.utils import expand_binary_probs, flatten_binary_probs

from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic.main import _make_unique
from expectation_isotonic_dev.forward_backward import posterior_mean


class ForwardBackwardCalibrator(Calibrator):
    """Calibrate binary probabilities with the exact posterior mean of the monotone Beta posterior.

    The direction is the one whose isotonic fit has the lower log loss, and predictions interpolate linearly between
    the fitted positions, clipped to their range. Only unit sample weights and 0/1 labels are supported, so that shapes
    are integers.

    With `pooling=None` there is one position per unique score, the same model as `ExpectationIsotonicRegression`.
    That model's uniform prior over monotone curves pulls the fit toward rank / (number of positions + 1), so the other
    options reduce the number of positions by pooling neighboring scores, placing each pool at its mean score.
    """

    def __init__(self, pooling: Literal["isotonic"] | int | None = None) -> None:
        """Initialize an unfitted calibrator.

        Args:
            pooling (Literal["isotonic"] | int | None): None for one position per unique score, "isotonic" for one per
                pool of the isotonic fit, or the number of equal-count bins.
        """
        super().__init__()  # type: ignore[no-untyped-call] # probmetrics ships no annotations
        self.pooling = pooling

    def _fit_impl(self, X: np.ndarray, y: np.ndarray) -> None:
        scores = np.asarray(flatten_binary_probs(X))
        labels = np.asarray(y, dtype=np.float64)
        order = np.lexsort((labels, scores))
        thresholds, mean_y, weight, alpha, beta = _make_unique(scores[order], labels[order], np.ones(len(scores)))
        up = isotonic_regression(mean_y, weight, increasing=True)
        down = isotonic_regression(mean_y, weight, increasing=False)
        increasing = up.total_log_loss <= down.total_log_loss
        if self.pooling is not None:
            starts = self._pool_starts((up if increasing else down).blocks, weight)
            pool_weight = np.add.reduceat(weight, starts)
            thresholds = np.add.reduceat(weight * thresholds, starts) / pool_weight
            alpha = 1 + np.add.reduceat(alpha - 1, starts)
            beta = 1 + np.add.reduceat(beta - 1, starts)
        self.thresholds_ = thresholds
        self.values_ = posterior_mean(alpha, beta, increasing=increasing)

    def _pool_starts(self, isotonic_blocks: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Index of the first unique score in each pool."""
        if self.pooling == "isotonic":
            return isotonic_blocks[:-1]
        midpoints = (np.cumsum(weight) - weight / 2) / weight.sum()
        bins = (midpoints * self.pooling).astype(np.int64)
        return np.flatnonzero(np.diff(bins, prepend=-1))

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        scores = np.asarray(flatten_binary_probs(X))
        return np.asarray(expand_binary_probs(np.interp(scores, self.thresholds_, self.values_).astype(scores.dtype)))
