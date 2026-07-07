from typing import Literal, Self

import numpy as np
from numpy.random import RandomState
from scipy import interpolate, stats
from scipy.special import beta, betainc, betaincinv
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, _fit_context
from sklearn.isotonic import _make_unique, check_increasing, isotonic_regression
from sklearn.utils import check_array, check_consistent_length
from sklearn.utils._param_validation import StrOptions
from sklearn.utils.validation import check_is_fitted

__all__ = ["ExpectationIsotonicRegression"]


def _make_unique_for_expectation(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prepare the X, y data for expectation isotonic regression be combining duplicate X values.

    Args:
        X (np.ndarray): Independent variable.
        y (np.ndarray): Dependent variable.

    Returns:
        tuple[np.ndarray, np.ndarray]: The success counts, p, and failure counts, q, at each X value.
    """
    raise NotImplementedError


class ExpectationIsotonicRegression(RegressorMixin, TransformerMixin, BaseEstimator):
    _parameter_constraints: dict = {
        "increasing": ["boolean", StrOptions({"auto"})],
        "out_of_bounds": [StrOptions({"nan", "clip", "raise"})],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        increasing: bool | Literal["auto"] = "auto",
        out_of_bounds: Literal["nan", "clip", "raise"] = "nan",
        random_state: int | RandomState | None = None,
    ) -> None:
        self.increasing = increasing
        self.out_of_bounds = out_of_bounds
        self.random_state = random_state

    def _check_input_data_shape(self, X) -> None:
        # This restriction is copied from sklearn.isotonic.IsotonicRegression.
        if not (X.ndim == 1 or (X.ndim == 2 and X.shape[1] == 1)):
            msg = "Expectation isotonic regression input X should be a 1d array or 2d array with 1 feature"
            raise ValueError(msg)

    def _build_f(self, X, y) -> None:
        bounds_error = self.out_of_bounds == "raise"
        if len(y) == 1:
            # single y, constant prediction
            self.f_ = lambda x: y.repeat(x.shape)
        else:
            self.f_ = interpolate.interp1d(X, y, kind="linear", bounds_error=bounds_error)

    def _build_y(self, X, y) -> tuple[np.ndarray, np.ndarray]:
        self._check_input_data_shape(X)
        X = X.reshape(-1)  # use 1d view

        if self.increasing == "auto":
            self.increasing_ = check_increasing(X, y)
        else:
            self.increasing_ = self.increasing

        order = np.lexsort((y, X))
        X, y = X[order], y[order]

        sample_weight = np.ones_like(y)
        unique_X, unique_y, sample_weight = _make_unique(X, y, sample_weight)

        X = unique_X
        y = isotonic_regression(
            unique_y,
            sample_weight=None,
            y_min=0.0,
            y_max=1.0,
            increasing=self.increasing_,
        )

        self.X_min_, self.X_max_ = np.min(X), np.max(X)

        keep_data = np.ones((len(y),), dtype=bool)
        keep_data[1:-1] = np.logical_or(np.not_equal(y[1:-1], y[:-2]), np.not_equal(y[1:-1], y[2:]))
        return X[keep_data], y[keep_data]

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: None = None) -> Self:
        """Fit the model using X, y as training data.

        Args:
            X (np.ndarray): Training data.
            y (np.ndarray): Training target.
            sample_weight (None, optional): Not supported yet, so must be None. Defaults to None.

        Returns:
            Self: Fitted model.
        """
        if sample_weight is not None:
            raise NotImplementedError("sample_weight is not supported yet")
        del sample_weight

        check_params = dict(accept_sparse=False, ensure_2d=False)
        X = check_array(X, input_name="X", dtype=[np.float64, np.float32], **check_params)
        y = check_array(y, input_name="y", dtype=X.dtype, **check_params)
        check_consistent_length(X, y)

        X, y = self._build_y(X, y)

        self.X_thresholds_, self.y_thresholds_ = X, y

        self._build_f(X, y)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self, "X_thresholds_"):
            dtype = self.X_thresholds_.dtype
        else:
            dtype = np.float64

        X = check_array(X, dtype=dtype, ensure_2d=False)

        self._check_input_data_shape(X)
        X = X.reshape(-1)  # use 1d view

        if self.out_of_bounds == "clip":
            X = np.clip(X, self.X_min_, self.X_max_)

        res = self.f_(X)

        # on scipy 0.17, interp1d up-casts to float64, so we cast back
        res = res.astype(X.dtype)

        return res

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._transform(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._transform(X)

    # We implement get_feature_names_out here instead of using
    # `ClassNamePrefixFeaturesOutMixin`` because `input_features` are ignored.
    # `input_features` are ignored because `ExpectationIsotonicRegression` accepts 1d
    # arrays and the semantics of `feature_names_in_` are not clear for 1d arrays.
    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Ignored.

        Returns
        -------
        feature_names_out : ndarray of str objects
            An ndarray with one string i.e. ["expectationisotonicregression0"].
        """
        check_is_fitted(self, "f_")
        class_name = self.__class__.__name__.lower()
        return np.asarray([f"{class_name}0"], dtype=object)

    def __getstate__(self):
        """Pickle-protocol - return state of the estimator."""
        state = super().__getstate__()
        # remove interpolation method
        state.pop("f_", None)
        return state

    def __setstate__(self, state):
        """Pickle-protocol - set state of the estimator.

        We need to rebuild the interpolation function.
        """
        super().__setstate__(state)
        if hasattr(self, "X_thresholds_") and hasattr(self, "y_thresholds_"):
            self._build_f(self.X_thresholds_, self.y_thresholds_)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.one_d_array = True
        tags.input_tags.two_d_array = False
        return tags
