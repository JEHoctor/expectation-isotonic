"""Dev-only wrapper for using `DevEIR` with probmetrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from probmetrics.calibrators import Calibrator
from probmetrics.utils import expand_binary_probs, flatten_binary_probs
from sklearn.base import clone

if TYPE_CHECKING:
    import numpy as np

    from expectation_isotonic_dev.dev_eir import DevEIR


class EIRCalibrator(Calibrator):
    """Wrap `DevEIR` for compatibility with probmetrics.

    The `expectation_isotonic.ExpectationIsotonicRegression` class imitates the API of
    `sklearn.isotonic.IsotonicRegression`, which is binary-only (it maps a single score to a single calibrated
    probability). This wrapper adapts it to the `probmetrics.calibrators.Calibrator` interface, which always passes
    `_fit_impl`/`_predict_proba_impl` a full per-class probability array, even in the binary case.

    Wraps `expectation_isotonic_dev.dev_eir.DevEIR` specifically, rather than `ExpectationIsotonicRegression`
    directly, since its `diagnostics=True`/`out_of_bounds="clip"` defaults are what this wrapper needs.

    For multiclass calibration, compose this class with `probmetrics.calibrators.MulticlassOneVsRestCalibrator` or
    `MulticlassOneVsOneCalibrator` at the call site (e.g.
    `MulticlassOneVsRestCalibrator(EIRCalibrator(DevEIR()))`).

    After fitting, diagnostics and visualizations (`get_arviz`, `plot_gibbs_chains_pca`, `plot_gibbs_chains_pacmap`)
    are available on the fitted `eir_` attribute.
    """

    def __init__(self, eir: DevEIR) -> None:
        """Initialize EIRCalibrator.

        Args:
            eir (DevEIR): The estimator to fit, one clone per binary sub-problem. Stored unchanged (not cloned or
                reconfigured here), since `sklearn.base.clone` -- used by probmetrics's multiclass wrappers to fit
                one instance per class/class-pair -- requires `__init__` parameters to round-trip unchanged through
                `get_params`/`set_params`.
        """
        super().__init__()  # type: ignore[no-untyped-call] # probmetrics ships no annotations
        self.eir = eir

    def _fit_impl(self, X: np.ndarray, y: np.ndarray) -> None:
        self.eir_ = clone(self.eir)
        self.eir_.fit(flatten_binary_probs(X), y)

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        return expand_binary_probs(self.eir_.predict(flatten_binary_probs(X)))
