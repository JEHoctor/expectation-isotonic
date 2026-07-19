"""Dev-only wrapper for using `ExpectationIsotonicRegression` with probmetrics and ArviZ."""

from __future__ import annotations

from typing import TYPE_CHECKING

from arviz_base import from_dict
from probmetrics.calibrators import Calibrator
from probmetrics.utils import expand_binary_probs, flatten_binary_probs
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

if TYPE_CHECKING:
    import numpy as np
    from xarray import DataTree

    from expectation_isotonic import ExpectationIsotonicRegression


class ExpectationIsotonicRegressionCalibrator(Calibrator):
    """Wrap ExpectationIsotonicRegression for compatibility with probmetrics and ArviZ.

    The `expectation_isotonic.ExpectationIsotonicRegression` class imitates the API of
    `sklearn.isotonic.IsotonicRegression`, which is binary-only (it maps a single score to a single calibrated
    probability). This wrapper adapts it to the `probmetrics.calibrators.Calibrator` interface, which always passes
    `_fit_impl`/`_predict_proba_impl` a full per-class probability array, even in the binary case.

    For multiclass calibration, compose this class with `probmetrics.calibrators.MulticlassOneVsRestCalibrator` or
    `MulticlassOneVsOneCalibrator` at the call site (e.g.
    `MulticlassOneVsRestCalibrator(ExpectationIsotonicRegressionCalibrator(ExpectationIsotonicRegression()))`) --
    OvR matches how conventional isotonic regression is extended to multiclass in `probmetrics` (and in
    `sklearn.calibration.CalibratedClassifierCV`, which it wraps for that case).

    Integration with ArviZ requires converting `ExpectationIsotonicRegression.diagnostics_` (the raw Gibbs sampling
    draws) to an `xarray.DataTree` via `get_arviz`, using ArviZ's `from_dict`.
    """

    def __init__(self, eir: ExpectationIsotonicRegression) -> None:
        """Initialize ExpectationIsotonicRegressionCalibrator.

        Args:
            eir (ExpectationIsotonicRegression): The estimator to fit, one clone per binary sub-problem. Stored
                unchanged (not cloned or reconfigured here), since `sklearn.base.clone` -- used by probmetrics's
                multiclass wrappers to fit one instance per class/class-pair -- requires `__init__` parameters to
                round-trip unchanged through `get_params`/`set_params`.
        """
        super().__init__()
        self.eir = eir

    def _fit_impl(self, X: np.ndarray, y: np.ndarray) -> None:
        self.eir_ = clone(self.eir).set_params(diagnostics=True, out_of_bounds="clip")
        self.eir_.fit(flatten_binary_probs(X), y)

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        return expand_binary_probs(self.eir_.predict(flatten_binary_probs(X)))

    def get_arviz(self) -> DataTree:
        """Return fitted model diagnostics as an ArviZ DataTree.

        Returns:
            DataTree: A `posterior` group containing the Gibbs sampling draws (`y_thresholds`, dims
                `(chain, draw, y_point)`) at each unique fitted X location (`y_point` coordinate).
        """
        check_is_fitted(self, "eir_")
        if self.eir_.diagnostics_ is None:
            msg = "No diagnostics available; this should not happen since diagnostics=True is forced in _fit_impl."
            raise ValueError(msg)
        return from_dict(
            {"posterior": {"y_thresholds": self.eir_.diagnostics_}},
            dims={"y_thresholds": ["y_point"]},
            coords={"y_point": self.eir_.X_thresholds_},
        )
