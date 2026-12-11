"""A calibrator that smooths a starting curve with the empirical prior on the monotone cone."""

from __future__ import annotations

from typing import Literal

import numpy as np
from probmetrics.calibrators import Calibrator, get_calibrator
from probmetrics.utils import expand_binary_probs, flatten_binary_probs

from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic.main import _make_unique
from expectation_isotonic_dev.grid_forward_backward import log_kde_prior, posterior_mean

__all__ = ["EmpiricalPriorCalibrator", "kernel_centres", "laplace_values"]


def laplace_values(successes: np.ndarray, failures: np.ndarray, *, increasing: bool) -> np.ndarray:
    """Laplace-smoothed isotonic values: (successes + 1) / (trials + 2) over each pool of the isotonic fit.

    These need not be monotone: a small pool is pulled toward one half more than a large neighbor.

    Args:
        successes (np.ndarray): Success counts per unique score, of shape (n,).
        failures (np.ndarray): Failure counts per unique score, of shape (n,).
        increasing (bool): Direction of the isotonic fit.

    Returns:
        np.ndarray: One value per unique score, of shape (n,).
    """
    trials = successes + failures
    fit = isotonic_regression(successes / trials, trials, increasing=increasing)
    values = np.empty(successes.size)
    for start, stop in zip(fit.blocks[:-1], fit.blocks[1:], strict=True):
        values[start:stop] = (successes[start:stop].sum() + 1) / (trials[start:stop].sum() + 2)
    return values


def kernel_centres(values: np.ndarray, bandwidth: float | None, spread: float | None) -> tuple[np.ndarray, float]:
    """Kernel centres and bandwidth for the prior built from a curve's values.

    Args:
        values (np.ndarray): The curve's values at the unique scores, in (0, 1).
        bandwidth (float | None): A fixed bandwidth in logit units, with the centres at the values' logits; or None
            for Silverman's bandwidth with the centres shrunk toward their mean so the prior's logit standard deviation
            equals `spread`.
        spread (float | None): Target logit standard deviation when `bandwidth` is None.

    Returns:
        tuple[np.ndarray, float]: The centres and the bandwidth.
    """
    logits = np.log(values / (1 - values))
    if bandwidth is not None:
        return logits, bandwidth
    if spread is None:
        msg = "spread is needed when bandwidth is None"
        raise ValueError(msg)
    mean, sd = logits.mean(), logits.std()
    h = 1.06 * spread * logits.size**-0.2
    shrink = np.sqrt(max(0.0, 1 - (h / spread) ** 2)) * spread / sd
    return mean + (logits - mean) * shrink, h


class EmpiricalPriorCalibrator(Calibrator):
    """Smooth a starting curve by the posterior mean under the empirical prior, optionally repeated.

    There is one position per unique calibration score. Each step builds a prior G for the logits from the current
    curve's values (a Gaussian kernel density estimate), restricts independent G-distributed positions to the monotone
    cone, and replaces the curve by the posterior mean given the labels. Predictions interpolate linearly between the
    unique scores, clipped to their range. The direction is the one whose isotonic fit has the lower log loss.

    `values_history_` keeps the curve after every step (index 0 is the start), so one fit evaluates every step.
    """

    def __init__(
        self,
        start: str = "laplace",
        bandwidth: float | Literal["anchored"] = 1.0,
        steps: int = 1,
        clip: float = 1e-4,
    ) -> None:
        """Initialize an unfitted calibrator.

        Args:
            start (str): "laplace" for Laplace-smoothed isotonic regression, otherwise a probmetrics calibrator name
                (e.g. "temp-scaling") whose fitted curve is the start.
            bandwidth (float | Literal["anchored"]): A fixed kernel bandwidth in logit units, or "anchored" for
                Silverman's bandwidth with the prior's logit spread held at the starting curve's on every step.
            steps (int): Number of smoothing steps.
            clip (float): Starting values are clipped to [clip, 1 - clip] so their logits are finite.
        """
        super().__init__()  # type: ignore[no-untyped-call] # probmetrics ships no annotations
        self.start = start
        self.bandwidth = bandwidth
        self.steps = steps
        self.clip = clip

    def _fit_impl(self, X: np.ndarray, y: np.ndarray) -> None:
        scores = np.asarray(flatten_binary_probs(X))
        labels = np.asarray(y, dtype=np.float64)
        order = np.lexsort((labels, scores))
        thresholds, mean_y, weight, alpha, beta = _make_unique(scores[order], labels[order], np.ones(len(scores)))
        successes, failures = alpha - 1, beta - 1
        up = isotonic_regression(mean_y, weight, increasing=True)
        down = isotonic_regression(mean_y, weight, increasing=False)
        increasing = bool(up.total_log_loss <= down.total_log_loss)
        if self.start == "laplace":
            values = laplace_values(successes, failures, increasing=increasing)
        else:
            # Some probmetrics calibrators need two-column probabilities.
            calibrator = get_calibrator(self.start)
            calibrator.fit(expand_binary_probs(X), y)
            query = expand_binary_probs(thresholds.astype(scores.dtype))
            values = np.asarray(flatten_binary_probs(calibrator.predict_proba(query)), dtype=np.float64)
        values = np.clip(values, self.clip, 1 - self.clip)
        spread = float(np.log(values / (1 - values)).std())
        fixed = None if self.bandwidth == "anchored" else float(self.bandwidth)
        history = [values]
        for _ in range(self.steps):
            centres, h = kernel_centres(values, fixed, spread)
            values = posterior_mean(successes, failures, log_kde_prior(centres, h), increasing=increasing)
            history.append(values)
        self.thresholds_ = thresholds
        self.values_ = values
        self.values_history_ = history

    def predict_proba_at_step(self, X: np.ndarray, step: int) -> np.ndarray:
        """Predict with the curve after `step` smoothing steps (0 is the starting curve).

        Args:
            X (np.ndarray): Scores, in the format `predict_proba` accepts.
            step (int): Index into `values_history_`.

        Returns:
            np.ndarray: Probabilities in the format `predict_proba` returns.
        """
        scores = np.asarray(flatten_binary_probs(X))
        curve = self.values_history_[step]
        return np.asarray(expand_binary_probs(np.interp(scores, self.thresholds_, curve).astype(scores.dtype)))

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba_at_step(X, len(self.values_history_) - 1)
