from numbers import Integral
from typing import Literal, Self, cast, overload

import numpy as np
from numpy.random import RandomState
from scipy import interpolate
from scipy.special import betainc, betaincinv
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, _fit_context
from sklearn.isotonic import _make_unique, check_increasing, isotonic_regression
from sklearn.utils import check_array, check_consistent_length, check_random_state
from sklearn.utils._param_validation import Interval, RealNotInt, StrOptions
from sklearn.utils.validation import _check_sample_weight, check_is_fitted

__all__ = ["ExpectationIsotonicRegression"]


def _make_unique_shape_parameters(
    X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare the X, y data for expectation isotonic regression by combining duplicate X values.

    This is similar to sklearn._isotonic._make_unique, which preprocesses X and y for regular isotonic regression. The
    present function, however, does not simply return the average of y at each X value (as is done in _make_unique).
    Instead, we return the shape parameters, alpha and beta, of a beta distribution at each location. These shape
    parameters describe the truncated beta distribution that gives the posterior of y at each location, conditioned on
    the adjacent y values. The adjacent y values are the truncation parameters of this distribution. This is the
    conditional distribution that is needed for Gibbs sampling the posterior.

    Each (y, sample_weight) pair contributes to the shape parameters at the corresponding X value. The shape parameters
    are each initialized to one, and incremented by y*sample_weight, (1-y)*sample_weight. Therefore, for each X, you can
    specify any positive increment to the shape parameters by calculating a suitable y and sample_weight.

    Like _make_unique, this function assumes that X is ordered, so that duplicates are contiguous.

    Args:
        X (np.ndarray): Independent variable.
        y (np.ndarray): Dependent variable.
        sample_weight (np.ndarray): Sample weights.

    Returns:
        tuple[np.ndarray, np.ndarray]: The alpha parameters and the beta parameters.
    """
    unique_values = len(np.unique(X))
    n_samples = len(X)
    dtype = X.dtype

    alpha_out = np.empty(unique_values, dtype=dtype)
    beta_out = np.empty_like(alpha_out)

    current_x = X[0]
    current_alpha = 1.0
    current_beta = 1.0
    i = 0
    eps = np.finfo(dtype).resolution
    for j in range(n_samples):
        x = X[j]
        if x - current_x >= eps:
            alpha_out[i] = current_alpha
            beta_out[i] = current_beta
            i += 1
            current_x = x
            current_alpha = 1.0 + y[j] * sample_weight[j]
            current_beta = 1.0 + (1 - y[j]) * sample_weight[j]
        else:
            current_alpha += y[j] * sample_weight[j]
            current_beta += (1.0 - y[j]) * sample_weight[j]

    alpha_out[i] = current_alpha
    beta_out[i] = current_beta
    return alpha_out, beta_out


def _precondition(y: np.ndarray, increasing: bool, strength: float) -> np.ndarray:
    """Convert flat runs to increasing runs to separate the parameters off the constraints.

    The strength of the preconditioning is the fraction of each jump in the input that is removed. A value of 2/3
    means that 1/3 of each jump is goes into the slope of the pool on the left, 1/3 into the pool on the right, and
    1/3 remains.

    Args:
        y (np.ndarray): Dependent variable.
        increasing (bool): Whether the relationship is increasing or decreasing.
        strength (float): The strength of the preconditioning. Must be between 0 and 1.

    Returns:
        np.ndarray: The preconditioned y.
    """
    half_strength = 0.5 * strength
    n_samples = len(y)
    y_out = y.copy()
    old_y = y[0]
    current_y = y[0]
    block_start_i = 0
    eps = np.finfo(y.dtype).resolution
    orientation = 1.0 if increasing else -1.0
    for j in range(n_samples):
        if orientation * (y[j] - current_y) >= eps:
            new_y = y[j]
            y_out[block_start_i:j] += np.linspace(
                (old_y - current_y) * half_strength, (new_y - current_y) * half_strength, j - block_start_i
            )
            old_y = current_y
            current_y = new_y
            block_start_i = j
    new_y = y[-1]
    y_out[block_start_i:] += np.linspace((old_y - current_y) / 3, (new_y - current_y) / 3, n_samples - block_start_i)
    return y_out


def _sample_truncated_beta(
    alpha: np.ndarray, beta: np.ndarray, low: np.ndarray, high: np.ndarray, rng: RandomState
) -> np.ndarray:
    q_low = betainc(alpha, beta, low)
    q_high = betainc(alpha, beta, high)
    return betaincinv(alpha, beta, rng.uniform(q_low, q_high))


@overload
def _gibbs(
    y: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    increasing: bool,
    rounds: int,
    n_chains: int,
    rng: RandomState,
    *,
    keep_draws: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def _gibbs(
    y: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    increasing: bool,
    rounds: int,
    n_chains: int,
    rng: RandomState,
    *,
    keep_draws: Literal[False],
) -> tuple[np.ndarray, None]: ...


def _gibbs(
    y: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    increasing: bool,
    rounds: int,
    n_chains: int,
    rng: RandomState,
    *,
    keep_draws: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    draws = np.empty((n_chains, rounds, len(y)), dtype=y.dtype) if keep_draws else None

    total = np.zeros_like(y)
    for chain in range(n_chains):
        u = np.empty(len(y) + 2, dtype=y.dtype)
        u[0] = 0.0
        u[1:-1] = y
        u[-1] = 1.0

        for round_ in range(rounds):
            # block one
            low = u[0:-2:2]
            high = u[2::2]
            if not increasing:
                low, high = high, low
            u[1:-1:2] = _sample_truncated_beta(alpha[0::2], beta[0::2], low, high, rng)
            # block two
            low = u[1:-2:2]
            high = u[3::2]
            if not increasing:
                low, high = high, low
            u[2:-1:2] = _sample_truncated_beta(alpha[1::2], beta[1::2], low, high, rng)
            # accumulate
            total += u[1:-1]
            if draws is not None:
                draws[chain, round_] = u[1:-1]
    return total / (rounds * n_chains), draws


def _draws_to_datatree(draws: np.ndarray, X: np.ndarray):
    try:
        from arviz_base import from_dict
    except ImportError as e:
        msg = (
            "diagnostics='arviz' requires the optional arviz-base dependency. Install it with "
            "`pip install expectation-isotonic[diagnostics]`."
        )
        raise ImportError(msg) from e
    return from_dict(
        {"posterior": {"y_thresholds": draws}},
        dims={"y_thresholds": ["y_point"]},
        coords={"y_point": X},
    )


class ExpectationIsotonicRegression(RegressorMixin, TransformerMixin, BaseEstimator):
    _parameter_constraints: dict = {
        "preconditioning_strength": [Interval(RealNotInt, 0.0, 1.0, closed="both")],
        "gibbs_rounds": [Interval(Integral, 0, None, closed="left")],
        "n_chains": [Interval(Integral, 1, None, closed="left"), StrOptions({"auto"})],
        "diagnostics": [StrOptions({"none", "array", "arviz"})],
        "increasing": ["boolean", StrOptions({"auto"})],
        "out_of_bounds": [StrOptions({"nan", "clip", "raise"})],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        preconditioning_strength: float = 2 / 3,
        gibbs_rounds: int = 1_000,
        n_chains: int | Literal["auto"] = "auto",
        diagnostics: Literal["none", "array", "arviz"] = "none",
        increasing: bool | Literal["auto"] = "auto",
        out_of_bounds: Literal["nan", "clip", "raise"] = "nan",
        random_state: int | RandomState | None = None,
    ) -> None:
        self.preconditioning_strength = preconditioning_strength
        self.gibbs_rounds = gibbs_rounds
        self.n_chains = n_chains
        self.diagnostics = diagnostics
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

    def _build_y(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None, rng: RandomState
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_input_data_shape(X)
        X = X.reshape(-1)  # use 1d view

        if self.increasing == "auto":
            self.increasing_ = check_increasing(X, y)
        else:
            self.increasing_ = self.increasing

        # If sample_weights is passed, removed zero-weight values and clean
        # order
        sample_weight_ = _check_sample_weight(sample_weight, X, dtype=X.dtype)
        mask = sample_weight_ > 0
        X, y, sample_weight_ = X[mask], y[mask], sample_weight_[mask]

        order = np.lexsort((y, X))
        X, y, sample_weight_ = X[order], y[order], sample_weight_[order]
        unique_X, unique_y, unique_sample_weight = _make_unique(X, y, sample_weight_)
        unique_alpha, unique_beta = _make_unique_shape_parameters(X, y, sample_weight_)

        # Use conservative Laplace smoothing to set absolute minimum and maximum.
        y_min = 1 / (y.shape[0] + 1)
        y_max = 1 - y_min

        X = unique_X
        y = cast(
            "np.ndarray",  # isotonic_regression can return a few different types, but it will match its input.
            isotonic_regression(
                unique_y,
                sample_weight=unique_sample_weight,
                y_min=y_min,
                y_max=y_max,
                increasing=self.increasing_,
            ),
        )

        if self.n_chains == "auto":
            n_chains = 1 if self.diagnostics == "none" else 5
        else:
            n_chains = self.n_chains

        y = _precondition(y, self.increasing_, self.preconditioning_strength)
        gibbs_args = (y, unique_alpha, unique_beta, self.increasing_, self.gibbs_rounds, n_chains, rng)
        if self.diagnostics == "none":
            y, _ = _gibbs(*gibbs_args, keep_draws=False)
            self.diagnostics_ = None
        elif self.diagnostics == "array":
            y, draws = _gibbs(*gibbs_args, keep_draws=True)
            self.diagnostics_ = draws
        else:
            y, draws = _gibbs(*gibbs_args, keep_draws=True)
            self.diagnostics_ = _draws_to_datatree(draws, X)

        self.X_min_, self.X_max_ = np.min(X), np.max(X)

        return X, y

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        """Fit the model using X, y as training data.

        Args:
            X (np.ndarray): Training data.
            y (np.ndarray): Training target.
            sample_weight (np.ndarray | None, optional): Weights. If set to None, all weights are set to 1. Defaults
                to None.

        Returns:
            Self: Fitted model.
        """
        check_params = dict(accept_sparse=False, ensure_2d=False)
        X = check_array(X, input_name="X", dtype=[np.float64, np.float32], **check_params)
        y = check_array(y, input_name="y", dtype=X.dtype, **check_params)
        check_consistent_length(X, y, sample_weight)
        rng = check_random_state(self.random_state)

        X, y = self._build_y(X, y, sample_weight, rng)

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
