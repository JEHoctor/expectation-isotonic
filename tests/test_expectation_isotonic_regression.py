import importlib.machinery
import importlib.util

import numpy as np
import pytest

from expectation_isotonic.expectation_isotonic_regression import ExpectationIsotonicRegression, _make_unique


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
    """diagnostics_ should be None when diagnostics defaults to "none"."""
    X, y = data
    model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    assert model.diagnostics_ is None


def test_default_n_chains_auto_matches_explicit_single_chain(data: tuple[np.ndarray, np.ndarray]) -> None:
    """n_chains="auto" with the default diagnostics="none" should behave like the explicit n_chains=1."""
    X, y = data
    default_model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    explicit_model = ExpectationIsotonicRegression(n_chains=1, random_state=0).fit(X, y)
    np.testing.assert_array_equal(default_model.y_thresholds_, explicit_model.y_thresholds_)


def test_array_diagnostics_shape(data: tuple[np.ndarray, np.ndarray]) -> None:
    """diagnostics="array" should return draws shaped (n_chains, rounds, n_thresholds)."""
    X, y = data
    n_chains, rounds = 3, 50
    model = ExpectationIsotonicRegression(
        diagnostics="array", n_chains=n_chains, gibbs_rounds=rounds, random_state=0
    ).fit(X, y)
    assert model.diagnostics_.shape == (n_chains, rounds, len(model.X_thresholds_))


def test_diagnostics_auto_n_chains_defaults_to_five(data: tuple[np.ndarray, np.ndarray]) -> None:
    """n_chains="auto" should resolve to 5 chains once diagnostics are requested."""
    X, y = data
    model = ExpectationIsotonicRegression(diagnostics="array", gibbs_rounds=10, random_state=0).fit(X, y)
    assert model.diagnostics_.shape[0] == 5


def test_arviz_diagnostics_returns_datatree(data: tuple[np.ndarray, np.ndarray]) -> None:
    """diagnostics="arviz" should return an arviz DataTree with the expected chain/draw/point sizes."""
    X, y = data
    pytest.importorskip("arviz_base")
    model = ExpectationIsotonicRegression(diagnostics="arviz", gibbs_rounds=10, random_state=0).fit(X, y)
    draws = model.diagnostics_["posterior"]["y_thresholds"]
    assert draws.sizes["chain"] == 5
    assert draws.sizes["draw"] == 10
    assert draws.sizes["y_point"] == len(model.X_thresholds_)


def test_arviz_diagnostics_without_arviz_base_raises_informative_error(
    data: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """diagnostics="arviz" should raise an informative ImportError when arviz-base isn't installed."""
    X, y = data
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None) -> importlib.machinery.ModuleSpec | None:
        if name == "arviz_base":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    with pytest.raises(ImportError, match=r"expectation-isotonic\[diagnostics\]"):
        ExpectationIsotonicRegression(diagnostics="arviz", gibbs_rounds=10, random_state=0).fit(X, y)


def test_fit_is_deterministic_given_random_state(data: tuple[np.ndarray, np.ndarray]) -> None:
    """Two fits with the same random_state should produce identical y_thresholds_."""
    X, y = data
    model_a = ExpectationIsotonicRegression(random_state=42).fit(X, y)
    model_b = ExpectationIsotonicRegression(random_state=42).fit(X, y)
    np.testing.assert_array_equal(model_a.y_thresholds_, model_b.y_thresholds_)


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
