from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np
from scipy import interpolate
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_array, check_consistent_length, check_random_state
from sklearn.utils.validation import check_is_fitted

from expectation_isotonic.initialization import LinearPreconditioningInitialization, MCMCInitializationMethod
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic.sampling import GibbsSampler, MCMCSamplerMethod
from expectation_isotonic.termination import FixedDrawCount, MCMCTerminationMethod

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.random import RandomState
    from numpy.typing import ArrayLike

    # Tags is a public part of the estimator API (since sklearn 1.6), but, like __sklearn_tags__ itself, is missing
    # from the community type stubs we depend on.
    from sklearn.utils._tags import Tags  # type: ignore[attr-defined]  # ty: ignore[unresolved-import]

    from expectation_isotonic.isotonic import IsotonicRegressionResult

__all__ = [
    "DEFAULT_INITIALIZATION_METHOD",
    "DEFAULT_MCMC_SAMPLER_METHOD",
    "DEFAULT_TERMINATION_METHOD",
    "EIRDiagnostics",
    "ExpectationIsotonicRegression",
    "InvalidParameterError",
    "MCMCConvergenceError",
]


DEFAULT_INITIALIZATION_METHOD = LinearPreconditioningInitialization()
DEFAULT_MCMC_SAMPLER_METHOD = GibbsSampler()
DEFAULT_TERMINATION_METHOD = FixedDrawCount(rounds=1_000, batch_size=1_000)


class MCMCConvergenceError(RuntimeError):
    """Sampling reached the draw budget without convergence. The fitted predictor is available."""


class InvalidParameterError(ValueError, TypeError):
    """Raised when a constructor parameter is outside its documented domain.

    Inherits from both ValueError and TypeError because a rejected parameter can be either the wrong type or the
    right type with an out-of-range value, and callers should not have to know which. sklearn's own (private)
    parameter validation defines its error the same way, for the same reason, so `except ValueError` around a `fit`
    keeps working exactly as it does for a sklearn estimator.
    """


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
        sample_weight = np.full(n_samples, sample_weight, dtype=dtype)

    validated_sample_weight: np.ndarray = check_array(
        sample_weight, accept_sparse=False, ensure_2d=False, dtype=dtype.type, order="C", input_name="sample_weight"
    )
    if validated_sample_weight.ndim != 1 or validated_sample_weight.shape != (n_samples,):
        msg = f"sample_weight.shape == {validated_sample_weight.shape}, expected ({n_samples},)"
        raise ValueError(msg)
    if np.any(validated_sample_weight < 0) or not np.any(validated_sample_weight > 0):
        msg = "sample_weight must be nonnegative and include at least one positive weight"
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

    The populated portion of y_out is clamped to [0, 1]: it is a weighted average of y values already validated (by the caller)
    to lie in [0, 1] with positive weights, so it is mathematically guaranteed to stay in range, but the incremental
    running sums used to compute it can drift a few ULPs outside [0, 1] under floating-point rounding. This is a
    guard against that rounding, not a substitute for range-validating y.

    Args:
        X (np.ndarray): Independent variable.
        y (np.ndarray): Dependent variable.
        sample_weight (np.ndarray): Sample weights.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The unique X values, the
            weighted-average y at each unique X value, the summed sample weight at each unique X value, the alpha
            parameters, and the beta parameters.
    """
    unique_values = len(np.unique(X))
    n_samples = len(X)
    x_dtype = X.dtype
    value_dtype = y.dtype

    x_out = np.empty(unique_values, dtype=x_dtype)
    y_out = np.empty(unique_values, dtype=value_dtype)
    weight_out = np.empty(unique_values, dtype=value_dtype)
    alpha_out = np.empty(unique_values, dtype=value_dtype)
    beta_out = np.empty(unique_values, dtype=value_dtype)

    current_x = X[0]
    current_weighted_y = 0.0
    current_weight = 0.0
    current_alpha = 1.0
    current_beta = 1.0
    i = 0
    eps = np.finfo(x_dtype).resolution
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
    y_out = y_out[: i + 1]
    np.clip(y_out, 0.0, 1.0, out=y_out)
    return x_out[: i + 1], y_out, weight_out[: i + 1], alpha_out[: i + 1], beta_out[: i + 1]


@dataclass(frozen=True, kw_only=True, slots=True)
class EIRDiagnostics:
    """Diagnostic information collected during a `diagnostics=True` fit.

    Attributes:
        draws (np.ndarray): Posterior draws of shape (n_chains, n_draws, n_thresholds).
        increasing_isotonic (IsotonicRegressionResult): Increasing trial fit at threshold resolution.
        decreasing_isotonic (IsotonicRegressionResult): Decreasing trial fit at threshold resolution.
        increasing (bool): Direction used by the sampler.
        initial_points (np.ndarray): Starting states of shape (n_chains, n_thresholds).
    """

    draws: np.ndarray
    increasing_isotonic: IsotonicRegressionResult
    decreasing_isotonic: IsotonicRegressionResult
    increasing: bool
    initial_points: np.ndarray

    @property
    def isotonic_result(self) -> IsotonicRegressionResult:
        """Return the isotonic fit used to initialize sampling."""
        return self.increasing_isotonic if self.increasing else self.decreasing_isotonic


class ExpectationIsotonicRegression(RegressorMixin, TransformerMixin, BaseEstimator):
    """Isotonic regression that models the full posterior of a monotonic Bernoulli calibration curve.

    Fits a monotonic curve relating X to the expectation of a Bernoulli-distributed y (e.g. post-hoc calibration of a
    classifier's scores to probabilities), using Gibbs sampling over the posterior of a truncated-beta model at each
    unique X value rather than returning a single point estimate.

    Attributes:
        X_min_ (float): Smallest fitted input after dropping zero-weight observations.
        X_max_ (float): Largest fitted input after dropping zero-weight observations.
        X_thresholds_ (np.ndarray): Fitted input thresholds in ascending order.
        y_thresholds_ (np.ndarray): Posterior mean at each fitted input threshold.
        increasing_ (bool): Monotonic direction used for the fit.
        diagnostics_ (EIRDiagnostics | None): Draws and initialization details when diagnostics is enabled.
        converged_ (bool): Whether the termination checker accepted the final draw batch.
        n_draws_ (int): Number of draws collected per chain.

    For GridSearchCV, set on_nonconvergence="warn" and add a scorer with signature (estimator, X, y)
    that returns float(estimator.converged_). Include it alongside a predictive scorer to record
    convergence for every candidate and split.
    """

    def __init__(  # noqa: PLR0913 # ignore too-many-args
        self,
        *,
        initialization_method: MCMCInitializationMethod = DEFAULT_INITIALIZATION_METHOD,
        mcmc_sampler_method: MCMCSamplerMethod = DEFAULT_MCMC_SAMPLER_METHOD,
        termination_method: MCMCTerminationMethod = DEFAULT_TERMINATION_METHOD,
        n_chains: int | Literal["auto"] = "auto",
        max_draws: int = 1_000_000,
        on_nonconvergence: Literal["raise", "warn"] = "raise",
        diagnostics: bool = False,
        increasing: bool | Literal["auto"] = "auto",
        allow_fractional_y: bool = False,
        out_of_bounds: Literal["nan", "clip", "raise"] = "clip",
        random_state: int | RandomState | None = None,
    ) -> None:
        """Initialize the estimator.

        Args:
            initialization_method (MCMCInitializationMethod): Select starting points for all chains.
                Defaults to linear preconditioning.
            mcmc_sampler_method (MCMCSamplerMethod): Generate posterior draws. Defaults to even/odd Gibbs sampling.
            termination_method (MCMCTerminationMethod): Decide when to stop. Defaults to 1,000 draws per chain.
            n_chains (int | Literal["auto"]): Number of chains. "auto" uses five with diagnostics and one otherwise.
            max_draws (int): Positive draw budget per chain, checked after each full batch. Defaults to 1,000,000.
            on_nonconvergence (Literal["raise", "warn"]): Raise MCMCConvergenceError or emit ConvergenceWarning
                after fitting if the termination checker rejects the last allowed batch. Defaults to "raise".
            diagnostics (bool): Collect Gibbs sampling diagnostics during fit, exposed as `diagnostics_`
                (`EIRDiagnostics | None`). Defaults to False.
            increasing (bool | Literal["auto"]): Whether the relationship between X and y is increasing or
                decreasing. If "auto", this is inferred from the data. Defaults to "auto".
            allow_fractional_y (bool): Whether fit() accepts y values strictly between 0 and 1 (probabilistic
                evidence or a sample-weight-averaged mean of 0/1 samples), in addition to exact 0/1 Bernoulli
                samples. Values outside [0, 1] are always rejected regardless of this setting. Set to False to
                require strict binary labels, e.g. to catch upstream bugs that pass probabilities where labels were
                intended. Defaults to False.
            out_of_bounds (Literal["nan", "clip", "raise"]): Behavior for transform/predict inputs outside the range
                seen during fit. Defaults to "clip", which uses the corresponding fitted endpoint.
            random_state (int | RandomState | None): Controls the randomness of the Gibbs sampler. Defaults to None.
        """
        self.n_chains = n_chains
        self.initialization_method = initialization_method
        self.mcmc_sampler_method = mcmc_sampler_method
        self.termination_method = termination_method
        self.max_draws = max_draws
        self.on_nonconvergence = on_nonconvergence
        self.diagnostics = diagnostics
        self.increasing = increasing
        self.allow_fractional_y = allow_fractional_y
        self.out_of_bounds = out_of_bounds
        self.random_state = random_state

    def _validate_params(self) -> None:
        """Check that the constructor parameters are within their documented domains.

        Called from `fit` rather than from `__init__`, since sklearn requires `__init__` to store its arguments
        unchanged so that `get_params`/`set_params`/`clone` round-trip, and because `set_params` can replace any of
        them after construction.

        This deliberately does not use sklearn's `_parameter_constraints`/`_fit_context` machinery. That machinery
        is private -- it appears nowhere in sklearn's developer guide, and `validate_parameter_constraints` skips
        unconstrained parameters specifically so that third-party estimators can inherit from `BaseEstimator`
        without adopting it -- and depending on it costs a pile of type-checker suppressions for the private
        imports it needs. Overriding the method of the same name also keeps `BaseEstimator._validate_params` --
        which would look for the `_parameter_constraints` we no longer define -- from ever running against us.

        `random_state` is not checked here: `fit` hands it straight to `check_random_state`, which rejects anything
        that is not None, an int, or a `RandomState`.

        Raises:
            InvalidParameterError: If any parameter is outside its documented domain.
        """
        for name, strategy_type in (
            ("initialization_method", MCMCInitializationMethod),
            ("mcmc_sampler_method", MCMCSamplerMethod),
            ("termination_method", MCMCTerminationMethod),
        ):
            strategy = getattr(self, name)
            if not isinstance(strategy, strategy_type):
                msg = f"{name} must be a {strategy_type.__name__}; got {strategy!r}"
                raise InvalidParameterError(msg)

        n_chains = self.n_chains
        if n_chains != "auto" and (isinstance(n_chains, bool) or not isinstance(n_chains, Integral) or n_chains < 1):
            msg = f'n_chains must be a positive integer or "auto"; got {n_chains!r}'
            raise InvalidParameterError(msg)

        max_draws = self.max_draws
        if isinstance(max_draws, bool) or not isinstance(max_draws, Integral) or max_draws < 1:
            msg = f"max_draws must be a positive integer; got {max_draws!r}"
            raise InvalidParameterError(msg)

        if self.on_nonconvergence not in ("raise", "warn"):
            msg = f'on_nonconvergence must be "raise" or "warn"; got {self.on_nonconvergence!r}'
            raise InvalidParameterError(msg)

        if not isinstance(self.diagnostics, bool | np.bool_):
            msg = f"diagnostics must be a bool; got {self.diagnostics!r}"
            raise InvalidParameterError(msg)

        if self.increasing != "auto" and not isinstance(self.increasing, bool | np.bool_):
            msg = f'increasing must be a bool or "auto"; got {self.increasing!r}'
            raise InvalidParameterError(msg)

        if not isinstance(self.allow_fractional_y, bool | np.bool_):
            msg = f"allow_fractional_y must be a bool; got {self.allow_fractional_y!r}"
            raise InvalidParameterError(msg)

        if self.out_of_bounds not in {"nan", "clip", "raise"}:
            msg = f'out_of_bounds must be one of "nan", "clip" or "raise"; got {self.out_of_bounds!r}'
            raise InvalidParameterError(msg)

    def _check_input_data_shape(self, X: np.ndarray) -> None:
        # This restriction is copied from sklearn.isotonic.IsotonicRegression.
        if not (X.ndim == 1 or (X.ndim == 2 and X.shape[1] == 1)):  # noqa: PLR2004 # ignore magic-value-comparison on 2
            msg = "Expectation isotonic regression input X should be a 1d array or 2d array with 1 feature"
            raise ValueError(msg)

    # Declared here because _build_f assigns two different callables to it (see below), and only their shared
    # calling convention matters to the rest of the class.
    f_: Callable[[np.ndarray], np.ndarray]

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

        # If sample_weights is passed, removed zero-weight values and clean
        # order
        sample_weight_ = _check_sample_weight(sample_weight, X, dtype=np.dtype(np.float64))
        mask = sample_weight_ > 0
        X, y, sample_weight_ = X[mask], y[mask], sample_weight_[mask]

        order = np.lexsort((y, X))
        X, y, sample_weight_ = X[order], y[order], sample_weight_[order]
        unique_X, unique_y, unique_sample_weight, unique_alpha, unique_beta = _make_unique(X, y, sample_weight_)

        increasing_result = decreasing_result = None
        if self.increasing == "auto" or self.diagnostics:
            increasing_result = isotonic_regression(unique_y, unique_sample_weight, increasing=True)
            decreasing_result = isotonic_regression(unique_y, unique_sample_weight, increasing=False)
            self.increasing_ = (
                increasing_result.total_log_loss <= decreasing_result.total_log_loss
                if self.increasing == "auto"
                else self.increasing
            )
            isotonic_result = increasing_result if self.increasing_ else decreasing_result
        else:
            self.increasing_ = self.increasing
            isotonic_result = isotonic_regression(unique_y, unique_sample_weight, increasing=self.increasing_)

        n_chains = self.n_chains if self.n_chains != "auto" else (5 if self.diagnostics else 1)

        initial_points = self.initialization_method.initialize(n_chains, isotonic_result, rng)
        sampler = self.mcmc_sampler_method.build(unique_alpha, unique_beta, rng, increasing=self.increasing_)
        period = self.termination_method.period(len(unique_X))
        checker = self.termination_method.checker()

        points = initial_points
        batch_means = []
        kept_draws = []
        rounds = 0
        converged = False
        while not converged and rounds < self.max_draws:
            draws = sampler.sample(points, period)
            batch_means.append(draws.mean(axis=(0, 1), dtype=np.float64))
            rounds += period
            converged = checker(draws)
            if self.diagnostics:
                kept_draws.append(draws)
            points = draws[:, -1, :].copy()
            del draws

        self.n_draws_ = rounds
        self.converged_ = converged
        self.diagnostics_ = None
        if self.diagnostics:
            recorded = kept_draws[0] if len(kept_draws) == 1 else np.concatenate(kept_draws, axis=1)
            # Both isotonic trials are computed whenever diagnostics are enabled.
            self.diagnostics_ = EIRDiagnostics(
                draws=recorded,
                increasing_isotonic=increasing_result,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                decreasing_isotonic=decreasing_result,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                increasing=self.increasing_,
                initial_points=initial_points,
            )
        self.X_min_, self.X_max_ = np.min(unique_X), np.max(unique_X)
        return unique_X, np.mean(batch_means, axis=0).astype(X.dtype)

    def _validate_y(self, y: np.ndarray) -> np.ndarray:
        y = check_array(y, input_name="y", dtype=np.float64, accept_sparse=False, ensure_2d=False)
        if y.ndim != 1:
            msg = "y must be a one-dimensional array"
            raise ValueError(msg)
        y_min, y_max = float(np.min(y)), float(np.max(y))
        if y_min < 0.0 or y_max > 1.0:
            msg = (
                f"y must be within [0, 1] (it represents a Bernoulli sample, a probabilistic estimate of one, or "
                f"a sample-weight-averaged mean of 0/1 samples); got values in [{y_min}, {y_max}]"
            )
            raise ValueError(msg)
        if not self.allow_fractional_y and np.any((y > 0.0) & (y < 1.0)):
            msg = (
                "y contains values strictly between 0 and 1, but allow_fractional_y=False requires exact Bernoulli "
                "labels (0 or 1); pass allow_fractional_y=True to fit on probabilistic or sample-weight-averaged y"
            )
            raise ValueError(msg)
        return y

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        """Fit the model using X, y as training data.

        Args:
            X (np.ndarray): Training data.
            y (np.ndarray): Training target. Must lie in [0, 1]: an exact Bernoulli sample (0 or 1), a probabilistic
                estimate of one, or a sample-weight-averaged mean of 0/1 samples (see _make_unique). Target values
                between 0 and 1 are allowed only if allow_fractional_y is True.
            sample_weight (np.ndarray | None, optional): Nonnegative weights with at least one positive value.
                If None, all weights are set to 1. Defaults to None.

        Returns:
            Self: Fitted model.

        Raises:
            InvalidParameterError: If a constructor parameter is outside its documented domain.
            ValueError: If y falls outside the set of values allowed by `allow_fractional_y`.
            MCMCConvergenceError: If the draw budget is reached without convergence and on_nonconvergence is "raise".
                The estimator remains fitted using the draws collected.
        """
        self._validate_params()
        X = check_array(X, input_name="X", dtype=[np.float64, np.float32], accept_sparse=False, ensure_2d=False)
        # y is validated/computed in float64 independent of X's dtype: the truncated-beta Gibbs sampling this
        # feeds into (_sample_truncated_beta) loses meaningful resolution near 0/1 in float32. X's dtype is left
        # alone, since X only participates via ordering and eps-tolerant deduplication in _make_unique.
        y = self._validate_y(y)
        check_consistent_length(X, y, sample_weight)
        rng = check_random_state(self.random_state)

        X_thresholds, y_thresholds = self._build_y(X, y, sample_weight, rng)

        self.X_thresholds_, self.y_thresholds_ = X_thresholds, y_thresholds

        self._build_f(X_thresholds, y_thresholds)
        if not self.converged_:
            msg = f"MCMC did not converge after {self.n_draws_} draws per chain (max_draws={self.max_draws})."
            if self.on_nonconvergence == "raise":
                raise MCMCConvergenceError(msg)
            warnings.warn(msg, ConvergenceWarning, stacklevel=2)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        dtype = self.X_thresholds_.dtype.type if hasattr(self, "X_thresholds_") else np.float64

        X = check_array(X, dtype=dtype, ensure_2d=False)

        self._check_input_data_shape(X)
        X = X.reshape(-1)  # use 1d view

        if self.out_of_bounds == "clip":
            X = np.clip(X, self.X_min_, self.X_max_)

        res = self.f_(X)

        # on scipy 0.17, interp1d up-casts to float64, so we cast back
        return res.astype(X.dtype)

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

    # The base estimator's input types also include sparse matrices, which this estimator rejects.
    def score(  # type: ignore[override]  # ty: ignore[invalid-method-override]
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> float:
        """Return the negative mean binary log loss.

        Fractional targets, when enabled, contribute the expected Bernoulli log loss under the supplied target
        probability. Predictions are clipped to [eps, 1 - eps], with eps the float64 machine epsilon, before
        taking logarithms. Higher scores are better. With out_of_bounds="nan", an out-of-bounds input gives a NaN score.

        Args:
            X (np.ndarray): Inputs to score.
            y (np.ndarray): One target per input, following the same target domain as fit().
            sample_weight (np.ndarray | None): Nonnegative per-sample weights with positive total weight.
                Defaults to uniform weights.

        Returns:
            float: Negative weighted mean binary log loss.

        Raises:
            ValueError: If targets or weights are invalid.
        """
        check_is_fitted(self, "f_")
        y = self._validate_y(y)
        predictions = self.predict(X).astype(np.float64, copy=False)
        check_consistent_length(predictions, y, sample_weight)

        weights = None
        if sample_weight is not None:
            weights = _check_sample_weight(sample_weight, predictions, dtype=np.dtype(np.float64))
            weights = weights / np.max(weights)

        # sklearn's log_loss accepts class labels, not fractional Bernoulli targets.
        eps = np.finfo(np.float64).eps
        p = np.clip(predictions, eps, 1 - eps)
        log_likelihood = y * np.log(p) + (1 - y) * np.log1p(-p)
        return float(np.average(log_likelihood, weights=weights))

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
        del input_features
        check_is_fitted(self, "f_")
        class_name = self.__class__.__name__.lower()
        return np.asarray([f"{class_name}0"], dtype=object)

    def __getstate__(self) -> dict[str, Any]:
        """Pickle-protocol - return state of the estimator."""
        # BaseEstimator.__getstate__ is missing from the type stubs we depend on, so mypy sees an untyped call
        # returning Any rather than the state dict it actually returns.
        state = cast("dict[str, Any]", super().__getstate__())  # type: ignore[no-untyped-call]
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
