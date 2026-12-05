from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from expectation_isotonic import (
    EIRDiagnostics,
    ExpectationIsotonicRegression,
    InvalidParameterError,
    _make_unique,
)
from expectation_isotonic.initialization import LinearPreconditioningInitialization, MCMCInitializationMethod
from expectation_isotonic.termination import FixedDrawCount

if TYPE_CHECKING:
    from numpy.random import RandomState

    from expectation_isotonic.isotonic import IsotonicRegressionResult


class _IdentityInitialization(MCMCInitializationMethod):
    def initialize(self, n: int, isotonic_result: IsotonicRegressionResult, rng: RandomState) -> np.ndarray:
        del rng
        return np.repeat(isotonic_result.x[None, :], n, axis=0)


class _RecordingInitialization(LinearPreconditioningInitialization):
    def __init__(self) -> None:
        super().__init__()
        self.chain_counts: list[int] = []

    def initialize(self, n: int, isotonic_result: IsotonicRegressionResult, rng: RandomState) -> np.ndarray:
        self.chain_counts.append(n)
        return super().initialize(n, isotonic_result, rng)


# initialization_method values to check against the shared contract in test_initialization_method_produces_a_valid_gibbs_seed.
# New methods (see docs/preconditioning.md) should be added here.
PRECONDITIONING_METHODS_UNDER_TEST = {
    "linear": LinearPreconditioningInitialization(),
    "identity": _IdentityInitialization(),
}


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    """A synthetic post-hoc calibration dataset.

    X mimics an unbounded classifier score (e.g. an SVM decision function), not a probability. y is a Bernoulli
    sample of a true, unknown, monotonic calibration curve relating that score to the probability of the positive
    class, mirroring how ExpectationIsotonicRegression is actually used.
    """
    rng = np.random.default_rng(0)
    n = 200
    X = np.sort(rng.uniform(-3, 3, size=n))
    true_p = 1 / (1 + np.exp(-X))
    y = rng.binomial(1, true_p).astype(float)
    return X, y


def test_default_diagnostics_is_none(data: tuple[np.ndarray, np.ndarray]) -> None:
    """diagnostics_ should be None when diagnostics defaults to False."""
    X, y = data
    model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    assert model.diagnostics_ is None


@pytest.mark.parametrize("n_chains", [None, 3])
def test_diagnostics_does_not_change_effective_chain_count(
    data: tuple[np.ndarray, np.ndarray],
    n_chains: int | None,
    short_termination: FixedDrawCount,
) -> None:
    """The initializer receives the same chain count with and without diagnostics."""
    X, y = data
    initializer = _RecordingInitialization()
    for diagnostics in (False, True):
        model = ExpectationIsotonicRegression(
            initialization_method=initializer,
            diagnostics=diagnostics,
            termination_method=short_termination,
            random_state=0,
        )
        if n_chains is not None:
            model.set_params(n_chains=n_chains)
        model.fit(X, y)
    assert len(initializer.chain_counts) == 2
    assert initializer.chain_counts[0] == initializer.chain_counts[1]
    if n_chains is not None:
        assert initializer.chain_counts[0] == n_chains


def test_diagnostics_does_not_change_fitted_thresholds(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """Recording diagnostics leaves the fitted predictor unchanged for the same seed."""
    X, y = data
    termination = short_termination
    default_model = ExpectationIsotonicRegression(termination_method=termination, random_state=0).fit(X, y)
    explicit_model = ExpectationIsotonicRegression(
        diagnostics=True, termination_method=termination, random_state=0
    ).fit(X, y)
    np.testing.assert_array_equal(default_model.y_thresholds_, explicit_model.y_thresholds_)


def test_diagnostics_draw_shape_uses_explicit_chain_count(data: tuple[np.ndarray, np.ndarray]) -> None:
    """diagnostics=True should return draws shaped (n_chains, rounds, n_thresholds)."""
    X, y = data
    n_chains, rounds = 3, 50
    assert n_chains != ExpectationIsotonicRegression().n_chains
    model = ExpectationIsotonicRegression(
        diagnostics=True,
        n_chains=n_chains,
        termination_method=FixedDrawCount(rounds=rounds, batch_size=rounds),
        random_state=0,
    ).fit(X, y)
    assert model.diagnostics_ is not None
    assert model.diagnostics_.draws.shape == (n_chains, rounds, len(model.X_thresholds_))


def test_diagnostics_includes_isotonic_result_and_initial_points(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """diagnostics=True should also record the isotonic solution and its preconditioned form."""
    X, y = data
    model = ExpectationIsotonicRegression(diagnostics=True, termination_method=short_termination, random_state=0).fit(
        X, y
    )
    n_thresholds = len(model.X_thresholds_)
    assert model.diagnostics_ is not None
    result = model.diagnostics_.isotonic_result
    assert result.x.shape == (n_thresholds,)
    assert result.log_loss * float(np.sum(result.weights)) == pytest.approx(result.total_log_loss)
    assert model.diagnostics_.initial_points.shape == (model.n_chains, n_thresholds)


@pytest.mark.parametrize("increasing", ["auto", True, False])
def test_diagnostics_records_both_isotonic_directions(increasing: bool | Literal["auto"]) -> None:
    """Both trial fits are available even when the sampling direction is explicit."""
    X = np.arange(4.0)
    y = np.array([0.0, 0.0, 1.0, 1.0])
    model = ExpectationIsotonicRegression(
        increasing=increasing,
        diagnostics=True,
        termination_method=FixedDrawCount(rounds=2, batch_size=2),
        random_state=0,
    ).fit(X, y)
    diagnostics = model.diagnostics_
    assert isinstance(diagnostics, EIRDiagnostics)
    assert diagnostics.increasing is model.increasing_
    np.testing.assert_array_equal(diagnostics.increasing_isotonic.x, y)
    np.testing.assert_array_equal(diagnostics.decreasing_isotonic.x, np.full(4, 0.5))
    chosen = diagnostics.increasing_isotonic if model.increasing_ else diagnostics.decreasing_isotonic
    assert diagnostics.isotonic_result is chosen


@pytest.mark.parametrize(
    "initialization_method", PRECONDITIONING_METHODS_UNDER_TEST.values(), ids=PRECONDITIONING_METHODS_UNDER_TEST.keys()
)
def test_initialization_method_produces_a_valid_gibbs_seed(
    data: tuple[np.ndarray, np.ndarray], initialization_method: MCMCInitializationMethod
) -> None:
    """Any preconditioning method must return values in [0, 1], shaped and ordered like the isotonic solution.

    This is the contract _gibbs()/_sample_truncated_beta() rely on: violating it can give adjacent truncated-beta
    draws a low > high interval, which is undefined. New preconditioning methods (see docs/preconditioning.md)
    should be added to PRECONDITIONING_METHODS_UNDER_TEST to run through this check.
    """
    X, y = data
    model = ExpectationIsotonicRegression(
        initialization_method=initialization_method,
        diagnostics=True,
        termination_method=FixedDrawCount(rounds=5, batch_size=5),
        random_state=0,
    ).fit(X, y)
    assert model.diagnostics_ is not None
    initial_points = model.diagnostics_.initial_points

    assert initial_points.shape == (model.n_chains, len(model.diagnostics_.isotonic_result.x))
    assert np.all((initial_points >= 0.0) & (initial_points <= 1.0))
    diffs = np.diff(initial_points)
    assert np.all(diffs >= 0) if model.increasing_ else np.all(diffs <= 0)


def test_custom_initialization_method_is_invoked(data: tuple[np.ndarray, np.ndarray]) -> None:
    """A callable initialization_method should be used in place of the built-in "linear" method."""
    X, y = data
    model = ExpectationIsotonicRegression(
        initialization_method=_IdentityInitialization(),
        diagnostics=True,
        termination_method=FixedDrawCount(rounds=5, batch_size=5),
        random_state=0,
    ).fit(X, y)
    assert model.diagnostics_ is not None
    np.testing.assert_array_equal(
        model.diagnostics_.initial_points, np.repeat(model.diagnostics_.isotonic_result.x[None, :], 5, axis=0)
    )


def test_fit_is_deterministic_given_random_state(data: tuple[np.ndarray, np.ndarray]) -> None:
    """Two fits with the same random_state should produce identical y_thresholds_."""
    X, y = data
    model_a = ExpectationIsotonicRegression(random_state=42).fit(X, y)
    model_b = ExpectationIsotonicRegression(random_state=42).fit(X, y)
    np.testing.assert_array_equal(model_a.y_thresholds_, model_b.y_thresholds_)


def test_increasing_auto_detects_increasing_relationship(data: tuple[np.ndarray, np.ndarray]) -> None:
    """increasing="auto" should pick increasing_=True for an increasing calibration curve."""
    X, y = data
    model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    assert model.increasing_ is True


def test_increasing_auto_detects_decreasing_relationship(data: tuple[np.ndarray, np.ndarray]) -> None:
    """increasing="auto" should pick increasing_=False for a decreasing calibration curve."""
    X, y = data
    model = ExpectationIsotonicRegression(random_state=0).fit(X[::-1], y)
    assert model.increasing_ is False


@pytest.mark.parametrize("n_thresholds", [4, 5])
def test_decreasing_fit_has_monotone_draws_and_predictions(n_thresholds: int) -> None:
    """Both parity groups must honor decreasing endpoint bounds across sampling batches."""
    X = np.arange(n_thresholds, dtype=float)
    y = (X < 2).astype(float)
    model = ExpectationIsotonicRegression(
        increasing=False,
        diagnostics=True,
        n_chains=2,
        termination_method=FixedDrawCount(rounds=10, batch_size=5),
        random_state=0,
    ).fit(X, y)

    assert model.diagnostics_ is not None
    assert np.all(np.diff(model.diagnostics_.draws, axis=-1) <= 0)
    assert np.all(np.diff(model.predict(X)) <= 0)


def test_increasing_auto_matches_explicit_direction(data: tuple[np.ndarray, np.ndarray]) -> None:
    """increasing="auto" should agree with the explicit direction on unambiguous data."""
    X, y = data

    auto_model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    explicit_model = ExpectationIsotonicRegression(increasing=True, random_state=0).fit(X, y)

    assert auto_model.increasing_ == explicit_model.increasing_ is True
    np.testing.assert_array_equal(auto_model.y_thresholds_, explicit_model.y_thresholds_)


@pytest.mark.parametrize("y", [np.array([-0.5, 0.3, 0.5, 0.7, 0.9]), np.array([0.1, 0.3, 0.5, 0.7, 1.5])])
@pytest.mark.parametrize("allow_fractional_y", [True, False, None])
def test_fit_rejects_y_outside_unit_interval(
    y: np.ndarray, allow_fractional_y: bool | None, short_termination: FixedDrawCount
) -> None:
    """Out-of-[0, 1] y should raise a clear ValueError from up-front validation in fit().

    Without up-front validation, this fails deep inside Gibbs sampling (or silently produces a bogus fit) once
    truncated-beta shape parameters go invalid. That's why we test that up-front validation exists with a useful
    error message.

    This test checks across values of allow_fractional_y: True, False, and default. (Default is signaled by None, and
    implemented by not setting the parameter.) The behavior should be identical in all cases. Since allow_fractional_y
    also affects y validation, it is prudent to ensure it does not interfere with out-of-[0, 1] validation.
    """
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    if allow_fractional_y is None:
        model = ExpectationIsotonicRegression(termination_method=short_termination, n_chains=1, random_state=0)
    else:
        model = ExpectationIsotonicRegression(
            termination_method=short_termination,
            n_chains=1,
            random_state=0,
            allow_fractional_y=allow_fractional_y,
        )

    with pytest.raises(ValueError, match=r"y must be within \[0, 1\]"):
        model.fit(X, y)


def test_allow_fractional_y_defaults_to_false() -> None:
    """Default initialization of allow_fractional_y should be False."""
    model = ExpectationIsotonicRegression()
    assert model.allow_fractional_y is False


def test_allow_fractional_y_false_accepts_exact_binary_labels(short_termination: FixedDrawCount) -> None:
    """allow_fractional_y=False should still accept exact 0/1 labels, just not values strictly between them."""
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([0.0, 0.0, 1.0, 1.0, 1.0])

    model = ExpectationIsotonicRegression(
        termination_method=short_termination,
        n_chains=1,
        random_state=0,
        allow_fractional_y=False,
    ).fit(X, y)

    assert np.all(np.isfinite(model.y_thresholds_))


def test_allow_fractional_y_false_rejects_fractional_labels(short_termination: FixedDrawCount) -> None:
    """allow_fractional_y=False should raise a clear ValueError for y strictly between 0 and 1.

    The default False value for allow_fractional_y helps catch unintentional target values in the most common use case
    for ExpectationIsotonicRegression: the target values are Bernoulli observations, having only the values 0 and 1.
    This test checks the common-case validation of the target values.
    """
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([0.0, 0.3, 0.5, 0.7, 1.0])

    model = ExpectationIsotonicRegression(
        termination_method=short_termination,
        n_chains=1,
        random_state=0,
        allow_fractional_y=False,
    )

    with pytest.raises(ValueError, match="allow_fractional_y=False"):
        model.fit(X, y)


def test_allow_fractional_y_true_accepts_fractional_labels(short_termination: FixedDrawCount) -> None:
    """Fit should accept probabilistic/averaged y in (0, 1) when allow_fractional_y=True.

    This test also covers the case where increasing="auto", triggering trial isotonic regressions and log loss
    comparison to set the direction of regression. It checks that model.increasing_ is set correctly. This tests that
    the log loss implementation works with fractional target values, which was a problem when sklearn.metrics.log_loss
    was used. We now use a custom log loss, and test here for a regression in this functionality.
    """
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

    model = ExpectationIsotonicRegression(
        termination_method=short_termination,
        n_chains=1,
        random_state=0,
        allow_fractional_y=True,
        increasing="auto",
    )
    model.fit(X, y)

    assert model.increasing_ is True
    assert np.all(np.isfinite(model.y_thresholds_))


def test_make_unique_truncates_to_actual_bucket_count() -> None:
    """Regression test for the _make_unique truncation bug.

    np.unique's exact-equality count can exceed the eps-tolerant merge count that _make_unique's loop actually
    produces (e.g. float32 values that are distinct but closer together than np.finfo(dtype).resolution). The
    outputs must be truncated to the real bucket count, or the unfilled tail is left as uninitialized memory.
    """
    dtype = np.float32
    eps = np.finfo(dtype).resolution

    def cluster(base: float, n: int) -> np.ndarray:
        return np.linspace(base, base + 0.9 * eps, n, dtype=dtype)

    X = np.concatenate([cluster(0.2, 5), cluster(0.5, 5), cluster(0.8, 3)])
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=len(X)).astype(dtype)
    sample_weight = np.ones_like(X)

    # np.unique sees each cluster's values as distinct floats, but the eps-tolerant loop merges each cluster into
    # a single bucket.
    assert len(np.unique(X)) == 13
    assert len(np.unique(X)) > 3

    x_out, y_out, weight_out, alpha_out, beta_out = _make_unique(X, y, sample_weight)

    assert len(x_out) == len(y_out) == len(weight_out) == len(alpha_out) == len(beta_out) == 3
    assert np.all(np.isfinite(alpha_out))
    assert np.all(np.isfinite(beta_out))
    assert np.all(alpha_out >= 1.0)
    assert np.all(beta_out >= 1.0)


def test_fit_handles_float32_near_duplicate_x_without_corruption() -> None:
    """Regression test for the _make_unique truncation bug.

    Many float32 X values clustered within eps of each other (routine for calibration probabilities from tree
    ensembles) must not corrupt fit() with uninitialized weights/shape-parameters.
    """
    dtype = np.float32
    eps = np.finfo(dtype).resolution
    rng = np.random.default_rng(0)

    centers = np.linspace(0.05, 0.95, 5, dtype=dtype)
    samples_per_cluster = 40
    X = np.concatenate([np.linspace(c, c + 0.9 * eps, samples_per_cluster, dtype=dtype) for c in centers])
    true_p = np.repeat(centers.astype(np.float64), samples_per_cluster)
    y = rng.binomial(1, true_p).astype(dtype)

    order = np.argsort(X)
    X, y = X[order], y[order]

    model = ExpectationIsotonicRegression(random_state=0).fit(X, y)

    assert np.all(np.isfinite(model.y_thresholds_))
    assert np.all((model.y_thresholds_ >= 0) & (model.y_thresholds_ <= 1))


# One invalid value per constructor parameter, paired with the substring its error message must contain. These
# exercise _validate_params, which replaced sklearn's private _parameter_constraints/_fit_context machinery.
INVALID_PARAMS: list[tuple[dict[str, Any], str]] = [
    ({"initialization_method": "quadratic"}, "initialization_method"),
    ({"mcmc_sampler_method": None}, "mcmc_sampler_method"),
    ({"termination_method": None}, "termination_method"),
    ({"max_draws": 0}, "max_draws"),
    ({"max_draws": 10.5}, "max_draws"),
    ({"on_nonconvergence": "ignore"}, "on_nonconvergence"),
    ({"n_chains": 0}, "n_chains"),
    ({"n_chains": "many"}, "n_chains"),
    ({"n_chains": "auto"}, "n_chains"),
    ({"diagnostics": "yes"}, "diagnostics"),
    ({"increasing": "maybe"}, "increasing"),
    ({"allow_fractional_y": 1}, "allow_fractional_y"),
    ({"out_of_bounds": "extrapolate"}, "out_of_bounds"),
    # random_state is left to check_random_state rather than checked in _validate_params, so it is matched against
    # that function's message instead of the parameter name.
    ({"random_state": "not a seed"}, "cannot be used to seed"),
]


@pytest.mark.parametrize(
    ("params", "match"), INVALID_PARAMS, ids=[next(iter(p)) + f"={p[next(iter(p))]!r}" for p, _ in INVALID_PARAMS]
)
def test_fit_rejects_invalid_parameters(
    data: tuple[np.ndarray, np.ndarray], params: dict[str, Any], match: str
) -> None:
    """Every constructor parameter should be range-checked at fit time, naming itself in the error."""
    X, y = data
    model = ExpectationIsotonicRegression(**params)

    with pytest.raises(ValueError, match=match):
        model.fit(X, y)


@pytest.mark.parametrize("strength", [0, 1])
def test_linear_initialization_accepts_integer_strength(strength: int) -> None:
    """Integer endpoints are valid strengths."""
    assert LinearPreconditioningInitialization(strength=strength).strength == strength


def test_set_params_is_validated_at_fit_time(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """Validation must run in fit, not __init__, so that a bad value introduced by set_params is still caught."""
    X, y = data
    model = ExpectationIsotonicRegression(termination_method=short_termination, random_state=0)
    model.set_params(n_chains=0)

    with pytest.raises(ValueError, match="n_chains"):
        model.fit(X, y)


@pytest.mark.parametrize("caught_as", [ValueError, TypeError, InvalidParameterError])
def test_invalid_parameter_error_is_catchable_as_value_and_type_error(
    data: tuple[np.ndarray, np.ndarray], caught_as: type[Exception]
) -> None:
    """A rejected parameter should be catchable without the caller knowing whether it was a type or a range problem."""
    X, y = data
    model = ExpectationIsotonicRegression(n_chains=0)

    with pytest.raises(caught_as):
        model.fit(X, y)
