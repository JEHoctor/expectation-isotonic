"""Adapt a `probmetrics.calibrators.Calibrator` to fit/predict directly on decision-function scores."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

if TYPE_CHECKING:
    from probmetrics.calibrators import Calibrator

__all__ = ["DecisionFunctionCalibrator"]


class DecisionFunctionCalibrator(BaseEstimator):
    """Adapt a binary `Calibrator` to fit/predict on unconstrained decision-function scores.

    `probmetrics.calibrators.Calibrator.fit`/`predict_proba` require X to already be a valid probability array
    (`probmetrics.utils.validate_probabilities`), so a `Calibrator` can't be fit directly on the unconstrained,
    real-valued scores from a `decision_function`-kind `expectation_isotonic_dev.synthetic.SyntheticCalibrationScenario`
    (e.g. `expectation_isotonic_dev.synthetic.OVERCONFIDENT_DECISION_FUNCTION`).

    This wraps a `Calibrator`, converting a decision-function score to a probability via Platt scaling (a 1D
    `sklearn.linear_model.LogisticRegression` fit on the calibration data) before handing it to the wrapped
    `Calibrator`. Platt scaling keeps that conversion well-behaved regardless of the decision function's scale,
    unlike a fixed-scale sigmoid. This is the mirror image of probmetrics's own
    `probmetrics.calibrators.ApplyToLogitsCalibrator`, which instead converts a probability into a
    decision-function-like input for a plain estimator.

    Not a `Calibrator` subclass itself, since `Calibrator.fit` would reject the unconstrained scores this class
    exists to accept before ever reaching `_fit_impl`; plain `fit`/`predict_proba` methods sidestep that.

    Binary only, matching every `SyntheticCalibrationScenario` we currently generate (all one-dimensional); nothing
    here needs a multiclass decision function yet.
    """

    def __init__(self, calibrator: Calibrator) -> None:
        """Initialize DecisionFunctionCalibrator.

        Args:
            calibrator (Calibrator): The binary calibrator to fit on the Platt-scaled probability. Stored unchanged
                (not cloned or reconfigured here), since `sklearn.base.clone` requires `__init__` parameters to
                round-trip unchanged through `get_params`/`set_params`.
        """
        self.calibrator = calibrator

    @staticmethod
    def _validate_x(X: np.ndarray) -> np.ndarray:
        """Check that X is a 1D array of one decision-function score per sample, and return it as an ndarray.

        Args:
            X (np.ndarray): The input to validate.

        Returns:
            np.ndarray: `X` as an ndarray.

        Raises:
            ValueError: If `X` is not 1D.
        """
        X = np.asarray(X)
        if X.ndim != 1:
            msg = (
                "DecisionFunctionCalibrator is binary only: it expects a 1D array of one decision-function score "
                f"per sample, not a per-class decision function; got shape {X.shape}"
            )
            raise ValueError(msg)
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Fit Platt scaling and the wrapped calibrator on decision-function scores.

        Args:
            X (np.ndarray): Decision-function scores, one per sample.
            y (np.ndarray): Binary labels.

        Returns:
            Self: The fitted wrapper.
        """
        X = self._validate_x(X)
        self.platt_ = LogisticRegression().fit(X.reshape(-1, 1), y)
        self.calibrator_ = clone(self.calibrator)
        self.calibrator_.fit(self.platt_.predict_proba(X.reshape(-1, 1)), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated class probabilities for decision-function scores.

        Args:
            X (np.ndarray): Decision-function scores, one per sample.

        Returns:
            np.ndarray: Predicted probabilities, shape (n_samples, 2).
        """
        check_is_fitted(self, "calibrator_")
        X = self._validate_x(X)
        # probmetrics is untyped, so Calibrator.predict_proba comes back as Any.
        proba: np.ndarray = self.calibrator_.predict_proba(self.platt_.predict_proba(X.reshape(-1, 1)))
        return proba
