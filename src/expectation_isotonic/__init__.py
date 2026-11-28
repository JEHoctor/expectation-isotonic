from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np

# RandomState is used as an annotation on ExpectationIsotonicRegression.__init__, so it must be resolvable at
# runtime, not just under TYPE_CHECKING: sklearn's BaseEstimator._get_param_names() calls inspect.signature(init)
# on every fit()/get_params() call, and Python 3.14's lazy-annotation machinery (PEP 649) evaluates every
# annotation the first time anything touches __annotations__.
from numpy.random import RandomState  # noqa: TC002
from scipy import interpolate
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.utils import check_array, check_consistent_length, check_random_state
from sklearn.utils.validation import check_is_fitted

from expectation_isotonic.initialization import LinearInitialization, MCMCInitializationMethod
from expectation_isotonic.initialization.preconditioning import (
    PreconditioningContext,
    PreconditioningMethod,
)
from expectation_isotonic.isotonic import IsotonicRegressionResult, _isotonic_regression
from expectation_isotonic.isotonic import _pool_log_loss as _pool_log_loss
from expectation_isotonic.sampling import GibbsSampler, MCMCSamplerMethod, MCMCSamplerState
from expectation_isotonic.sampling.gibbs import _sample_truncated_beta as _sample_truncated_beta
from expectation_isotonic.termination import FixedDrawCount, MCMCTerminationMethod

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

    # Tags is a public part of the estimator API (since sklearn 1.6), but, like __sklearn_tags__ itself, is missing
    # from the community type stubs we depend on.
    from sklearn.utils._tags import Tags  # type: ignore[attr-defined]  # ty: ignore[unresolved-import]

__all__ = [
    "ExpectationIsotonicRegression",
    "GibbsDiagnostics",
    "InvalidParameterError",
    "IsotonicRegressionResult",
    "PreconditioningContext",
    "PreconditioningMethod",
]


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

    y_out is clamped to [0, 1] at each write: it is a weighted average of y values already validated (by the caller)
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
            y_out[i] = min(max(current_weighted_y / current_weight, 0.0), 1.0)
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
    y_out[i] = min(max(current_weighted_y / current_weight, 0.0), 1.0)
    alpha_out[i] = current_alpha
    beta_out[i] = current_beta
    return x_out[: i + 1], y_out[: i + 1], weight_out[: i + 1], alpha_out[: i + 1], beta_out[: i + 1]


@dataclass(slots=True)
class GibbsDiagnostics:
    """Diagnostic information collected during a `diagnostics=True` fit.

    Attributes:
        draws (np.ndarray): Raw Gibbs draws, shape (n_chains, gibbs_rounds, n_thresholds).
        isotonic_result (IsotonicRegressionResult): The pooled isotonic regression solution (at `X_thresholds_`
            resolution) that preconditioning and Gibbs sampling were derived from; see `PreconditioningContext`.
        preconditioned_y (np.ndarray): `isotonic_result`'s solution after preconditioning, i.e. the starting state of
            the first chain. The default initializer uses the same state for every chain.
    """

    draws: np.ndarray
    isotonic_result: IsotonicRegressionResult
    preconditioned_y: np.ndarray


class ExpectationIsotonicRegression(RegressorMixin, TransformerMixin, BaseEstimator):
    """Isotonic regression that models the full posterior of a monotonic Bernoulli calibration curve.

    Fits a monotonic curve relating X to the expectation of a Bernoulli-distributed y (e.g. post-hoc calibration of a
    classifier's scores to probabilities), using Gibbs sampling over the posterior of a truncated-beta model at each
    unique X value rather than returning a single point estimate.
    """

    def __init__(  # noqa: PLR0913 # ignore too-many-args
        self,
        preconditioning_strength: float = 2 / 3,
        gibbs_rounds: int = 1_000,
        n_chains: int | Literal["auto"] = "auto",
        *,
        preconditioning_method: Literal["linear"] | PreconditioningMethod = "linear",
        initialization_method: MCMCInitializationMethod | None = None,
        mcmc_sampler_method: MCMCSamplerMethod | None = None,
        termination_method: MCMCTerminationMethod | None = None,
        max_draws: int | None = None,
        diagnostics: bool = False,
        increasing: bool | Literal["auto"] = "auto",
        allow_fractional_y: bool = False,
        out_of_bounds: Literal["nan", "clip", "raise"] = "nan",
        random_state: int | RandomState | None = None,
    ) -> None:
        """Initialize the estimator.

        Args:
            preconditioning_strength (float): Fraction of each jump in the input removed by preconditioning before
                Gibbs sampling. Must be between 0 and 1. Only consulted when `preconditioning_method="linear"`.
                Defaults to 2/3.
            gibbs_rounds (int): Number of Gibbs sampling rounds per chain. Defaults to 1_000.
            n_chains (int | Literal["auto"]): Number of Gibbs sampling chains. If "auto", uses 1 chain when
                diagnostics is "none", otherwise 5. Defaults to "auto".
            preconditioning_method (Literal["linear"] | PreconditioningMethod): How to turn the pooled isotonic
                solution into the state Gibbs sampling starts from. "linear" is the built-in fixed-strength ramp
                (see `_precondition`, sized by `preconditioning_strength`). Alternatively, pass a callable
                following the `PreconditioningMethod` protocol -- `Callable[[PreconditioningContext], np.ndarray]`
                -- to define and test a different strategy without subclassing; see `docs/preconditioning.md`.
                Defaults to "linear".
            initialization_method (MCMCInitializationMethod | None): Select starting points for all chains.
                None uses the configured preconditioning method.
            mcmc_sampler_method (MCMCSamplerMethod | None): Generate posterior draws. None uses even/odd Gibbs sampling.
            termination_method (MCMCTerminationMethod | None): Decide when to stop sampling. None uses gibbs_rounds.
            max_draws (int | None): Optional hard limit on draws per chain, including any partial final batch.
            diagnostics (bool): Collect Gibbs sampling diagnostics during fit, exposed as `diagnostics_`
                (`GibbsDiagnostics | None`). Defaults to False.
            increasing (bool | Literal["auto"]): Whether the relationship between X and y is increasing or
                decreasing. If "auto", this is inferred from the data. Defaults to "auto".
            allow_fractional_y (bool): Whether fit() accepts y values strictly between 0 and 1 (probabilistic
                evidence or a sample-weight-averaged mean of 0/1 samples), in addition to exact 0/1 Bernoulli
                samples. Values outside [0, 1] are always rejected regardless of this setting. Set to False to
                require strict binary labels, e.g. to catch upstream bugs that pass probabilities where labels were
                intended. Defaults to False.
            out_of_bounds (Literal["nan", "clip", "raise"]): Behavior for transform/predict inputs outside the range
                seen during fit. Defaults to "nan".
            random_state (int | RandomState | None): Controls the randomness of the Gibbs sampler. Defaults to None.
        """
        self.preconditioning_strength = preconditioning_strength
        self.gibbs_rounds = gibbs_rounds
        self.n_chains = n_chains
        self.preconditioning_method = preconditioning_method
        self.initialization_method = initialization_method
        self.mcmc_sampler_method = mcmc_sampler_method
        self.termination_method = termination_method
        self.max_draws = max_draws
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
        strength = self.preconditioning_strength
        if isinstance(strength, bool) or not isinstance(strength, Real) or not 0.0 <= strength <= 1.0:
            msg = f"preconditioning_strength must be a real number in [0, 1]; got {strength!r}"
            raise InvalidParameterError(msg)

        if self.preconditioning_method != "linear" and not callable(self.preconditioning_method):
            msg = f'preconditioning_method must be "linear" or a callable; got {self.preconditioning_method!r}'
            raise InvalidParameterError(msg)

        rounds = self.gibbs_rounds
        if isinstance(rounds, bool) or not isinstance(rounds, Integral) or rounds < 0:
            msg = f"gibbs_rounds must be a non-negative integer; got {rounds!r}"
            raise InvalidParameterError(msg)

        self._validate_strategy_params()

        n_chains = self.n_chains
        if n_chains != "auto" and (isinstance(n_chains, bool) or not isinstance(n_chains, Integral) or n_chains < 1):
            msg = f'n_chains must be a positive integer or "auto"; got {n_chains!r}'
            raise InvalidParameterError(msg)

        for name in ("diagnostics", "allow_fractional_y"):
            value = getattr(self, name)
            if not isinstance(value, bool | np.bool_):
                msg = f"{name} must be a bool; got {value!r}"
                raise InvalidParameterError(msg)

        if self.increasing != "auto" and not isinstance(self.increasing, bool | np.bool_):
            msg = f'increasing must be a bool or "auto"; got {self.increasing!r}'
            raise InvalidParameterError(msg)

        if self.out_of_bounds not in {"nan", "clip", "raise"}:
            msg = f'out_of_bounds must be one of "nan", "clip" or "raise"; got {self.out_of_bounds!r}'
            raise InvalidParameterError(msg)

    def _validate_strategy_params(self) -> None:
        for name, strategy_type in (
            ("initialization_method", MCMCInitializationMethod),
            ("mcmc_sampler_method", MCMCSamplerMethod),
            ("termination_method", MCMCTerminationMethod),
        ):
            strategy = getattr(self, name)
            if strategy is not None and not isinstance(strategy, strategy_type):
                msg = f"{name} must be a {strategy_type.__name__} or None; got {strategy!r}"
                raise InvalidParameterError(msg)

        max_draws = self.max_draws
        if max_draws is not None and (
            isinstance(max_draws, bool) or not isinstance(max_draws, Integral) or max_draws < 1
        ):
            msg = f"max_draws must be a positive integer or None; got {max_draws!r}"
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

        if self.increasing == "auto":
            increasing_result = _isotonic_regression(unique_y, unique_sample_weight, increasing=True)
            decreasing_result = _isotonic_regression(unique_y, unique_sample_weight, increasing=False)
            self.increasing_ = increasing_result.total_log_loss <= decreasing_result.total_log_loss
            isotonic_result = increasing_result if self.increasing_ else decreasing_result
        else:
            self.increasing_ = self.increasing
            isotonic_result = _isotonic_regression(unique_y, unique_sample_weight, increasing=self.increasing_)

        n_chains = self.n_chains if self.n_chains != "auto" else (5 if self.diagnostics else 1)

        initialization = self.initialization_method
        if initialization is not None or self.preconditioning_method == "linear":
            if initialization is None:
                initialization = LinearInitialization(strength=self.preconditioning_strength)
            initial_points = initialization.initialize(n_chains, isotonic_result, rng)
        else:
            context = PreconditioningContext(isotonic_result, unique_y, unique_sample_weight, self.increasing_)
            initial_points = np.repeat(self.preconditioning_method(context)[None, :], n_chains, axis=0)

        if initial_points.shape != (n_chains, len(unique_X)):
            msg = (
                f"Initialization must return an array of shape {(n_chains, len(unique_X))}; got {initial_points.shape}"
            )
            raise ValueError(msg)

        sampler_method = self.mcmc_sampler_method if self.mcmc_sampler_method is not None else GibbsSampler()
        sampler = sampler_method.build(unique_alpha, unique_beta, rng, increasing=self.increasing_)
        termination = self.termination_method
        if termination is None:
            termination = FixedDrawCount(rounds=self.gibbs_rounds, batch_size=self.gibbs_rounds)
        y_result, draws = self._collect_draws(initial_points, sampler, termination)
        self.diagnostics_ = (
            GibbsDiagnostics(draws=draws, isotonic_result=isotonic_result, preconditioned_y=initial_points[0])
            if draws is not None
            else None
        )

        self.X_min_, self.X_max_ = np.min(unique_X), np.max(unique_X)

        return unique_X, y_result.astype(X.dtype)

    def _collect_draws(
        self, initial_points: np.ndarray, sampler: MCMCSamplerState, termination: MCMCTerminationMethod
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n_chains, n_params = initial_points.shape
        period = termination.period(n_params)
        if isinstance(period, bool) or not isinstance(period, Integral) or period < 0:
            msg = f"Termination period must be a non-negative integer; got {period!r}"
            raise InvalidParameterError(msg)

        draw_limit = self.max_draws
        if isinstance(termination, FixedDrawCount):
            draw_limit = termination.rounds if draw_limit is None else min(draw_limit, termination.rounds)

        total = np.zeros(n_params, dtype=np.result_type(initial_points, np.float64))
        kept_draws = []
        checker = termination.checker()
        rounds = 0
        points = initial_points
        while period and rounds != draw_limit:
            batch_size = period if draw_limit is None else min(period, draw_limit - rounds)
            draws = sampler.sample(points, batch_size)
            if draws.shape != (n_chains, batch_size, n_params):
                msg = f"Sampler must return an array of shape {(n_chains, batch_size, n_params)}; got {draws.shape}"
                raise ValueError(msg)
            for draw in chain.from_iterable(draws):
                total += draw
            if self.diagnostics:
                kept_draws.append(draws)
            rounds += batch_size
            if (rounds != self.max_draws or isinstance(termination, FixedDrawCount)) and checker(draws):
                break
            points = draws[:, -1, :].copy()
            del draw, draws

        recorded = None
        if self.diagnostics:
            if not kept_draws:
                recorded = np.empty((n_chains, 0, n_params), dtype=initial_points.dtype)
            else:
                recorded = kept_draws[0] if len(kept_draws) == 1 else np.concatenate(kept_draws, axis=1)
        return total / (rounds * n_chains), recorded

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        """Fit the model using X, y as training data.

        Args:
            X (np.ndarray): Training data.
            y (np.ndarray): Training target. Must lie in [0, 1]: an exact Bernoulli sample (0 or 1), a probabilistic
                estimate of one, or a sample-weight-averaged mean of 0/1 samples (see _make_unique). Target values
                between 0 and 1 are allowed only if allow_fractional_y is True.
            sample_weight (np.ndarray | None, optional): Weights. If set to None, all weights are set to 1. Defaults
                to None.

        Returns:
            Self: Fitted model.

        Raises:
            InvalidParameterError: If a constructor parameter is outside its documented domain.
            ValueError: If y falls outside the set of values allowed by `allow_fractional_y`.
        """
        self._validate_params()
        X = check_array(X, input_name="X", dtype=[np.float64, np.float32], accept_sparse=False, ensure_2d=False)
        # y is validated/computed in float64 independent of X's dtype: the truncated-beta Gibbs sampling this
        # feeds into (_sample_truncated_beta) loses meaningful resolution near 0/1 in float32. X's dtype is left
        # alone, since X only participates via ordering and eps-tolerant deduplication in _make_unique.
        y = check_array(y, input_name="y", dtype=np.float64, accept_sparse=False, ensure_2d=False)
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
        check_consistent_length(X, y, sample_weight)
        rng = check_random_state(self.random_state)

        X, y = self._build_y(X, y, sample_weight, rng)

        self.X_thresholds_, self.y_thresholds_ = X, y

        self._build_f(X, y)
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
