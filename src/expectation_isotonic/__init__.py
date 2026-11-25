from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np

# RandomState is used as an annotation on ExpectationIsotonicRegression.__init__, so it must be resolvable at
# runtime, not just under TYPE_CHECKING: sklearn's BaseEstimator._get_param_names() calls inspect.signature(init)
# on every fit()/get_params() call, and Python 3.14's lazy-annotation machinery (PEP 649) evaluates every
# annotation the first time anything touches __annotations__.
from numpy.random import RandomState  # noqa: TC002
from scipy import interpolate, optimize
from scipy.special import betainc, betaincinv, entr
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.utils import check_array, check_consistent_length, check_random_state
from sklearn.utils.validation import check_is_fitted

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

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


@dataclass(frozen=True, kw_only=True, slots=True)
class IsotonicRegressionResult:
    """The result of a conventional isotonic regression with data in [0, 1] and log loss considered canonical."""

    x: NDArray[np.float64]
    weights: NDArray[np.float64]
    blocks: NDArray[np.int64]
    log_loss: float
    total_log_loss: float


def _pool_log_loss(result: optimize.OptimizeResult) -> tuple[float, float]:
    """Total and weight-normalized log loss computed from an isotonic fit's pools.

    Equivalent to binary cross-entropy -(y_true * log(p) + (1 - y_true) * log(1 - p)), summed over the original
    per-sample data with p read from the isotonic fit at each sample's pool, but computed directly from the fit's own
    pools, without expanding back to per-sample resolution.

    A pool scored against its own data is scored against its own mean, so its contribution is just the pool's weight
    times the binary entropy of its probability -- which is what this computes. Both boundary cases (a pool that is
    entirely 0, or entirely 1) therefore land as an *exact* entr(0) = 0: a pool can only be "surprised" by its own
    data when 0 < p < 1, where log() is well-defined, so unlike a naive elementwise log loss this needs no
    [eps, 1 - eps] clipping. Each term is also non-negative by construction, so rounding cannot sum to a
    (meaningless) negative total.

    The pool probabilities and weights are read straight off the OptimizeResult -- PAVA already computed both while
    solving, so there is nothing to recompute here.

    Args:
        result (optimize.OptimizeResult): A SciPy isotonic fit with fitted values clamped to [0, 1].
            An unclamped pool probability above 1 would give a NaN entropy term.

    Returns:
        unnormalized (float): Total (unnormalized) log loss.
        normalized (float): Log loss normalized by the total weight.
    """
    # result.blocks holds n_blocks + 1 fence posts, so x[blocks[:-1]] takes each pool's probability once; the
    # per-pool weights in result.weights already line up with it.
    p = result.x[result.blocks[:-1]]
    unnormalized = float(np.sum(result.weights * (entr(p) + entr(1.0 - p))))
    normalized = unnormalized / float(np.sum(result.weights))
    return unnormalized, normalized


def _isotonic_regression(y: np.ndarray, weights: np.ndarray, *, increasing: bool) -> IsotonicRegressionResult:
    """Wraps scipy.optimize.isotonic_regression with a defensive clamp of the fitted values to [0, 1].

    scipy's isotonic solution is mathematically guaranteed to lie within [min(y), max(y)] -- and thus, since y here
    is already validated/clamped to [0, 1] (see fit(), _make_unique) -- within [0, 1]. But PAVA's own running-sum
    pooling can drift a few ULPs outside that range under floating-point rounding, the same class of issue
    _make_unique's y_out clamp guards against; scipy itself performs no such clamping. This guards against that
    rounding.
    """
    result = optimize.isotonic_regression(y, weights=weights, increasing=increasing)
    np.clip(result.x, 0.0, 1.0, out=result.x)
    return _make_isotonic_result(result)


def _make_isotonic_result(result: optimize.OptimizeResult) -> IsotonicRegressionResult:
    total_log_loss, log_loss = _pool_log_loss(result)
    return IsotonicRegressionResult(
        x=result.x, weights=result.weights, blocks=result.blocks, log_loss=log_loss, total_log_loss=total_log_loss
    )


def _precondition(y: np.ndarray, blocks: np.ndarray, *, strength: float) -> np.ndarray:
    """Convert flat runs to increasing runs to separate the parameters off the constraints.

    The strength of the preconditioning is the fraction of each jump in the input that is removed. A value of 2/3
    means that 1/3 of each jump goes into the slope of the pool on the left, 1/3 into the pool on the right, and 1/3
    remains.

    blocks gives the pool boundaries directly (as returned by scipy.optimize.isotonic_regression's OptimizeResult),
    so this no longer needs to rediscover flat runs itself by scanning y for jumps.

    Args:
        y (np.ndarray): Dependent variable.
        blocks (np.ndarray): Pool boundary indices, length n_blocks + 1; block k spans y[blocks[k]:blocks[k + 1]].
        strength (float): The strength of the preconditioning. Must be between 0 and 1.

    Returns:
        np.ndarray: The preconditioned y.
    """
    half_strength = 0.5 * strength
    y_out = y.copy()
    # blocks holds n_blocks + 1 fence posts (block k spans blocks[k]:blocks[k + 1]), not one entry per block.
    n_blocks = len(blocks) - 1
    values = y[blocks[:-1]]
    for k in range(n_blocks):
        start, end = blocks[k], blocks[k + 1]
        current = values[k]
        old = values[k - 1] if k > 0 else current
        new = values[k + 1] if k < n_blocks - 1 else current
        left = (old - current) * half_strength
        right = (new - current) * half_strength
        y_out[start:end] += np.linspace(left, right, end - start)
    return y_out


@dataclass(frozen=True)
class PreconditioningContext:
    """Everything a preconditioning method needs to turn a pooled isotonic solution into a Gibbs sampling seed.

    See docs/preconditioning.md for why preconditioning exists and the design space around it.

    Attributes:
        isotonic_result (IsotonicRegressionResult): The pooled isotonic regression solution, at unique-X
            resolution (`x` and `blocks`; see `_isotonic_regression`).
        unique_y (np.ndarray): Weighted-average y at each unique X value (see `_make_unique`).
        unique_sample_weight (np.ndarray): Summed sample weight at each unique X value (see `_make_unique`).
        increasing (bool): The monotonic direction the isotonic solution -- and any preconditioned output --
            must respect.
    """

    isotonic_result: IsotonicRegressionResult
    unique_y: np.ndarray
    unique_sample_weight: np.ndarray
    increasing: bool


PreconditioningMethod = Callable[[PreconditioningContext], np.ndarray]


def _linear_preconditioning_method(*, strength: float) -> PreconditioningMethod:
    """Build the default "linear" preconditioning method (see `_precondition`), bound to a fixed strength.

    Args:
        strength (float): See `_precondition`.

    Returns:
        PreconditioningMethod: A callable following the `PreconditioningMethod` protocol.
    """

    def method(context: PreconditioningContext) -> np.ndarray:
        return _precondition(context.isotonic_result.x, context.isotonic_result.blocks, strength=strength)

    return method


def _sample_truncated_beta(
    alpha: np.ndarray, beta: np.ndarray, low: np.ndarray, high: np.ndarray, rng: RandomState
) -> np.ndarray:
    q_low = betainc(alpha, beta, low)
    q_high = betainc(alpha, beta, high)
    sample = betaincinv(alpha, beta, rng.uniform(q_low, q_high))
    # When alpha/beta are large relative to (high - low), betainc(alpha, beta, high) can saturate to exactly 1.0
    # (or betainc(..., low) to exactly 0.0) in floating point, even though the true tail probability is merely
    # very small, not zero. betaincinv at a saturated quantile then answers "where does the *unbounded*
    # distribution reach this quantile", which can fall far outside [low, high] -- this is confirmed to happen at
    # realistic alpha/beta magnitudes, not just adversarial ones (see dev/tests/test_truncated_beta_numerics.py).
    # Clamping here is what keeps _gibbs's monotonicity guarantee intact.
    return np.clip(sample, low, high)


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


@dataclass
class GibbsDiagnostics:
    """Diagnostic information collected during a `diagnostics=True` fit.

    Attributes:
        draws (np.ndarray): Raw Gibbs draws, shape (n_chains, gibbs_rounds, n_thresholds).
        isotonic_result (IsotonicRegressionResult): The pooled isotonic regression solution (at `X_thresholds_`
            resolution) that preconditioning and Gibbs sampling were derived from; see `PreconditioningContext`.
        preconditioned_y (np.ndarray): `isotonic_result`'s solution after preconditioning, i.e. the state each
            Gibbs chain was seeded from.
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

        preconditioning_method = (
            _linear_preconditioning_method(strength=self.preconditioning_strength)
            if self.preconditioning_method == "linear"
            else self.preconditioning_method
        )
        preconditioning_context = PreconditioningContext(
            isotonic_result=isotonic_result,
            unique_y=unique_y,
            unique_sample_weight=unique_sample_weight,
            increasing=self.increasing_,
        )
        y_preconditioned = preconditioning_method(preconditioning_context)
        y_result, draws = _gibbs(
            y_preconditioned,
            unique_alpha,
            unique_beta,
            increasing=self.increasing_,
            rounds=self.gibbs_rounds,
            n_chains=n_chains,
            rng=rng,
            keep_draws=self.diagnostics,
        )
        self.diagnostics_ = (
            GibbsDiagnostics(draws=draws, isotonic_result=isotonic_result, preconditioned_y=y_preconditioned)
            if draws is not None
            else None
        )

        self.X_min_, self.X_max_ = np.min(unique_X), np.max(unique_X)

        return unique_X, y_result.astype(X.dtype)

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
        diagnostics = getattr(self, "diagnostics_", None)
        if diagnostics is not None and isinstance(diagnostics.isotonic_result, optimize.OptimizeResult):
            self.diagnostics_ = replace(diagnostics, isotonic_result=_make_isotonic_result(diagnostics.isotonic_result))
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
