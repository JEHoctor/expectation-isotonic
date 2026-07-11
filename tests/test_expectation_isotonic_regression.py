import numpy as np
import pytest

from expectation_isotonic.expectation_isotonic_regression import ExpectationIsotonicRegression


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
    X, y = data
    model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    assert model.diagnostics_ is None


def test_default_n_chains_auto_matches_explicit_single_chain(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    default_model = ExpectationIsotonicRegression(random_state=0).fit(X, y)
    explicit_model = ExpectationIsotonicRegression(n_chains=1, random_state=0).fit(X, y)
    np.testing.assert_array_equal(default_model.y_thresholds_, explicit_model.y_thresholds_)


def test_array_diagnostics_shape(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    n_chains, rounds = 3, 50
    model = ExpectationIsotonicRegression(
        diagnostics="array", n_chains=n_chains, gibbs_rounds=rounds, random_state=0
    ).fit(X, y)
    assert model.diagnostics_.shape == (n_chains, rounds, len(model.X_thresholds_))


def test_diagnostics_auto_n_chains_defaults_to_five(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    model = ExpectationIsotonicRegression(diagnostics="array", gibbs_rounds=10, random_state=0).fit(X, y)
    assert model.diagnostics_.shape[0] == 5


def test_arviz_diagnostics_returns_datatree(data: tuple[np.ndarray, np.ndarray]) -> None:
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
    import builtins

    X, y = data
    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name == "arviz_base":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match=r"expectation-isotonic\[diagnostics\]"):
        ExpectationIsotonicRegression(diagnostics="arviz", gibbs_rounds=10, random_state=0).fit(X, y)


def test_fit_is_deterministic_given_random_state(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    model_a = ExpectationIsotonicRegression(random_state=42).fit(X, y)
    model_b = ExpectationIsotonicRegression(random_state=42).fit(X, y)
    np.testing.assert_array_equal(model_a.y_thresholds_, model_b.y_thresholds_)
