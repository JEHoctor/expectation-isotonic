import importlib.util
from numbers import Integral
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast, overload

import numpy as np

# RandomState is used as an annotation on ExpectationIsotonicRegression.__init__, so it must be resolvable at
# runtime, not just under TYPE_CHECKING: sklearn's BaseEstimator._get_param_names() calls inspect.signature(init)
# on every fit()/get_params() call, and Python 3.14's lazy-annotation machinery (PEP 649) evaluates every
# annotation the first time anything touches __annotations__.
from numpy.random import RandomState  # noqa: TC002
from scipy import interpolate
from scipy.special import betainc, betaincinv

# _fit_context is private API, but it is the idiom sklearn's own estimators (and its developer docs) use to wire
# parameter validation into `fit`. It is missing from the community type stubs we depend on.
from sklearn.base import (  # type: ignore[attr-defined]
    BaseEstimator,
    RegressorMixin,
    TransformerMixin,
    _fit_context,  # ty: ignore[unresolved-import]
)
from sklearn.isotonic import check_increasing, isotonic_regression
from sklearn.utils import check_array, check_consistent_length, check_random_state

# RealNotInt lives in the same private module as Interval/StrOptions and is used the same way throughout sklearn's
# own estimators, but the community type stubs we depend on only declare Interval and StrOptions.
from sklearn.utils._param_validation import (  # type: ignore[attr-defined]
    Interval,
    RealNotInt,  # ty: ignore[unresolved-import]
    StrOptions,
)
from sklearn.utils.validation import check_is_fitted

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    # Tags is a public part of the estimator API (since sklearn 1.6), but, like __sklearn_tags__ itself, is missing
    # from the community type stubs we depend on.
    from sklearn.utils._tags import Tags  # type: ignore[attr-defined]  # ty: ignore[unresolved-import]
    from xarray import DataTree

__all__ = ["ExpectationIsotonicRegression"]


def _check_sample_weight(sample_weight: np.ndarray | float | None, X: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Validate and normalize sample weights to a 1D array matching X.

    A minimal reimplementation of sklearn.utils.validation._check_sample_weight, which is private API not covered by
    the type stubs we depend on.

    Args:
        sample_weight (np.ndarray | float | None): Input sample weights, a scalar to broadcast, or None for uniform
            weights.
        X (np.ndarray): 1d independent variable, used only for its length.
        dtype (np.dtype): dtype of the validated sample weights.

    Returns:
        np.ndarray: Validated sample weights, shape (X.shape[0],).
    """
    n_samples = X.shape[0]
    if sample_weight is None:
        return np.ones(n_samples, dtype=dtype)
    if isinstance(sample_weight, float):
        return np.full(n_samples, sample_weight, dtype=dtype)

    validated_sample_weight: np.ndarray = check_array(
        sample_weight, accept_sparse=False, ensure_2d=False, dtype=dtype.type, order="C", input_name="sample_weight"
    )
    if validated_sample_weight.ndim != 1 or validated_sample_weight.shape != (n_samples,):
        msg = f"sample_weight.shape == {validated_sample_weight.shape}, expected ({n_samples},)"
        raise ValueError(msg)
    return validated_sample_weight


def _make_unique(
    X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare the X, y data for expectation isotonic regression by combining duplicate X values.

    This folds in the functionality of sklearn._isotonic._make_unique, which averages y (weighted by sample_weight)
    at each unique X value, so that we don't need to depend on that private, uncovered-by-stubs sklearn API. In
    addition to that averaged y, we return the shape parameters, alpha and beta, of a beta distribution at each
    location. These shape parameters describe the truncated beta distribution that gives the posterior of y at each
    location, conditioned on the adjacent y values. The adjacent y values are the truncation parameters of this
    distribution. This is the conditional distribution that is needed for Gibbs sampling the posterior.

    Each (y, sample_weight) pair contributes to the shape parameters at the corresponding X value. The shape parameters
    are each initialized to one, and incremented by y*sample_weight, (1-y)*sample_weight. Therefore, for each X, you can
    specify any positive increment to the shape parameters by calculating a suitable y and sample_weight.

    This function assumes that X is ordered, so that duplicates are contiguous.

    Args:
        X (np.ndarray): Independent variable.
        y (np.ndarray): Dependent variable.
        sample_weight (np.ndarray): Sample weights.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The unique X values, the weighted-average y
            at each unique X value, the summed sample weight at each unique X value, the alpha parameters, and the beta
            parameters.
    """
    unique_values = len(np.unique(X))
    n_samples = len(X)
    dtype = X.dtype

    x_out = np.empty(unique_values, dtype=dtype)
    y_out = np.empty_like(x_out)
    weight_out = np.empty_like(x_out)
    alpha_out = np.empty_like(x_out)
    beta_out = np.empty_like(x_out)

    current_x = X[0]
    current_weighted_y = 0.0
    current_weight = 0.0
    current_alpha = 1.0
    current_beta = 1.0
    i = 0
    eps = np.finfo(dtype).resolution
    for j in range(n_samples):
        x = X[j]
        if x - current_x >= eps:
            x_out[i] = current_x
            weight_out[i] = current_weight
            y_out[i] = current_weighted_y / current_weight
            alpha_out[i] = current_alpha
            beta_out[i] = current_beta
            i += 1
            current_x = x
            current_weighted_y = y[j] * sample_weight[j]
            current_weight = sample_weight[j]
            current_alpha = 1.0 + y[j] * sample_weight[j]
            current_beta = 1.0 + (1 - y[j]) * sample_weight[j]
        else:
            current_weighted_y += y[j] * sample_weight[j]
            current_weight += sample_weight[j]
            current_alpha += y[j] * sample_weight[j]
            current_beta += (1.0 - y[j]) * sample_weight[j]

    x_out[i] = current_x
    weight_out[i] = current_weight
    y_out[i] = current_weighted_y / current_weight
    alpha_out[i] = current_alpha
    beta_out[i] = current_beta
    return x_out[: i + 1], y_out[: i + 1], weight_out[: i + 1], alpha_out[: i + 1], beta_out[: i + 1]


def _precondition(y: np.ndarray, *, increasing: bool, strength: float) -> np.ndarray:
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
    *,
    increasing: bool,
    rounds: int,
    n_chains: int,
    rng: RandomState,
    keep_draws: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def _gibbs(
    y: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    increasing: bool,
    rounds: int,
    n_chains: int,
    rng: RandomState,
    keep_draws: Literal[False],
) -> tuple[np.ndarray, None]: ...


def _gibbs(  # noqa: PLR0913 # ignore too-many-args
    y: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    increasing: bool,
    rounds: int,
    n_chains: int,
    rng: RandomState,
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


def _draws_to_datatree(draws: np.ndarray, X: np.ndarray) -> DataTree:
    if importlib.util.find_spec("arviz_base") is None:
        msg = (
            "diagnostics='arviz' requires the optional arviz-base dependency. Install it with "
            "`pip install expectation-isotonic[diagnostics]`."
        )
        raise ImportError(msg)

    # Deferred because arviz-base is an optional dependency (the `diagnostics` extra); importing it eagerly at
    # module level would make it a hard dependency of every ExpectationIsotonicRegression use.
    from arviz_base import from_dict  # noqa: PLC0415

    return from_dict(
        {"posterior": {"y_thresholds": draws}},
        dims={"y_thresholds": ["y_point"]},
        coords={"y_point": X},
    )


class ExpectationIsotonicRegression(RegressorMixin, TransformerMixin, BaseEstimator):
    """Isotonic regression that models the full posterior of a monotonic Bernoulli calibration curve.

    Fits a monotonic curve relating X to the expectation of a Bernoulli-distributed y (e.g. post-hoc calibration of a
    classifier's scores to probabilities), using Gibbs sampling over the posterior of a truncated-beta model at each
    unique X value rather than returning a single point estimate.
    """

    # Interval and StrOptions are concrete at runtime (both implement __str__), but the type stubs we depend on
    # mistakenly leave __str__ abstract on their shared base class, so mypy thinks they can't be instantiated.
    _parameter_constraints: ClassVar[dict] = {
        "preconditioning_strength": [Interval(RealNotInt, 0.0, 1.0, closed="both")],  # type: ignore[abstract]
        "gibbs_rounds": [Interval(Integral, 0, None, closed="left")],  # type: ignore[abstract]
        "n_chains": [Interval(Integral, 1, None, closed="left"), StrOptions({"auto"})],  # type: ignore[abstract]
        "diagnostics": [StrOptions({"none", "array", "arviz"})],  # type: ignore[abstract]
        "increasing": ["boolean", StrOptions({"auto"})],  # type: ignore[abstract]
        "out_of_bounds": [StrOptions({"nan", "clip", "raise"})],  # type: ignore[abstract]
        "random_state": ["random_state"],
    }

    def __init__(  # noqa: PLR0913 # ignore too-many-args
        self,
        preconditioning_strength: float = 2 / 3,
        gibbs_rounds: int = 1_000,
        n_chains: int | Literal["auto"] = "auto",
        diagnostics: Literal["none", "array", "arviz"] = "none",
        *,
        increasing: bool | Literal["auto"] = "auto",
        out_of_bounds: Literal["nan", "clip", "raise"] = "nan",
        random_state: int | RandomState | None = None,
    ) -> None:
        """Initialize the estimator.

        Args:
            preconditioning_strength (float): Fraction of each jump in the input removed by preconditioning before
                Gibbs sampling. Must be between 0 and 1. Defaults to 2/3.
            gibbs_rounds (int): Number of Gibbs sampling rounds per chain. Defaults to 1_000.
            n_chains (int | Literal["auto"]): Number of Gibbs sampling chains. If "auto", uses 1 chain when
                diagnostics is "none", otherwise 5. Defaults to "auto".
            diagnostics (Literal["none", "array", "arviz"]): Diagnostics to collect during fitting. Defaults to
                "none".
            increasing (bool | Literal["auto"]): Whether the relationship between X and y is increasing or
                decreasing. If "auto", this is inferred from the data. Defaults to "auto".
            out_of_bounds (Literal["nan", "clip", "raise"]): Behavior for transform/predict inputs outside the range
                seen during fit. Defaults to "nan".
            random_state (int | RandomState | None): Controls the randomness of the Gibbs sampler. Defaults to None.
        """
        self.preconditioning_strength = preconditioning_strength
        self.gibbs_rounds = gibbs_rounds
        self.n_chains = n_chains
        self.diagnostics = diagnostics
        self.increasing = increasing
        self.out_of_bounds = out_of_bounds
        self.random_state = random_state

    def _check_input_data_shape(self, X: np.ndarray) -> None:
        # This restriction is copied from sklearn.isotonic.IsotonicRegression.
        if not (X.ndim == 1 or (X.ndim == 2 and X.shape[1] == 1)):  # noqa: PLR2004 # ignore magic-value-comparison on 2
            msg = "Expectation isotonic regression input X should be a 1d array or 2d array with 1 feature"
            raise ValueError(msg)

    def _build_f(self, X: np.ndarray, y: np.ndarray) -> None:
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
        unique_X, unique_y, unique_sample_weight, unique_alpha, unique_beta = _make_unique(X, y, sample_weight_)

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

        y = _precondition(y, increasing=self.increasing_, strength=self.preconditioning_strength)
        if self.diagnostics == "none":
            y, _ = _gibbs(
                y,
                unique_alpha,
                unique_beta,
                increasing=self.increasing_,
                rounds=self.gibbs_rounds,
                n_chains=n_chains,
                rng=rng,
                keep_draws=False,
            )
            self.diagnostics_: np.ndarray | DataTree | None = None
        elif self.diagnostics == "array":
            y, draws = _gibbs(
                y,
                unique_alpha,
                unique_beta,
                increasing=self.increasing_,
                rounds=self.gibbs_rounds,
                n_chains=n_chains,
                rng=rng,
                keep_draws=True,
            )
            self.diagnostics_ = draws
        else:
            y, draws = _gibbs(
                y,
                unique_alpha,
                unique_beta,
                increasing=self.increasing_,
                rounds=self.gibbs_rounds,
                n_chains=n_chains,
                rng=rng,
                keep_draws=True,
            )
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
        X = check_array(X, input_name="X", dtype=[np.float64, np.float32], accept_sparse=False, ensure_2d=False)
        y = check_array(y, input_name="y", dtype=X.dtype.type, accept_sparse=False, ensure_2d=False)
        check_consistent_length(X, y, sample_weight)
        rng = check_random_state(self.random_state)

        X, y = self._build_y(X, y, sample_weight, rng)

        self.X_thresholds_, self.y_thresholds_ = X, y

        self._build_f(X, y)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self, "X_thresholds_"):
            dtype = self.X_thresholds_.dtype.type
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
        """Apply the fitted calibration curve to X.

        Args:
            X (np.ndarray): Data to transform.

        Returns:
            np.ndarray: Transformed data.
        """
        return self._transform(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the calibrated expectation of y for each value in X.

        Args:
            X (np.ndarray): Data to predict on.

        Returns:
            np.ndarray: Predicted expectations.
        """
        return self._transform(X)

    # We implement get_feature_names_out here instead of using
    # `ClassNamePrefixFeaturesOutMixin`` because `input_features` are ignored.
    # `input_features` are ignored because `ExpectationIsotonicRegression` accepts 1d
    # arrays and the semantics of `feature_names_in_` are not clear for 1d arrays.
    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> np.ndarray:
        """Get output feature names for transformation.

        Args:
            input_features (array-like of str or None, optional): Ignored. Defaults to None.

        Returns:
            np.ndarray: An ndarray of str objects, with one string i.e. ["expectationisotonicregression0"].
        """
        check_is_fitted(self, "f_")
        class_name = self.__class__.__name__.lower()
        return np.asarray([f"{class_name}0"], dtype=object)

    def __getstate__(self) -> dict[str, Any]:
        """Pickle-protocol - return state of the estimator."""
        state = super().__getstate__()
        # remove interpolation method
        state.pop("f_", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Pickle-protocol - set state of the estimator.

        We need to rebuild the interpolation function.
        """
        super().__setstate__(state)
        if hasattr(self, "X_thresholds_") and hasattr(self, "y_thresholds_"):
            self._build_f(self.X_thresholds_, self.y_thresholds_)

    def __sklearn_tags__(self) -> Tags:
        """Return sklearn estimator tags, marking this estimator as accepting 1d X and rejecting 2d X."""
        # __sklearn_tags__ is a public part of the estimator API (since sklearn 1.6), but is missing from
        # BaseEstimator in the community type stubs we depend on.
        tags = super().__sklearn_tags__()  # type: ignore[misc]  # ty: ignore[unresolved-attribute]
        tags.input_tags.one_d_array = True
        tags.input_tags.two_d_array = False
        return tags
