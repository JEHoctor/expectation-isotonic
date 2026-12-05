from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")  # headless backend; must be set before pyplot is imported (e.g. via expectation_isotonic_dev.dev_eir)

import numpy as np
import plotly.graph_objects as go
import pytest
from matplotlib.axes import Axes
from sklearn.exceptions import NotFittedError

from expectation_isotonic.termination import FixedDrawCount
from expectation_isotonic_dev.dev_eir import DevEIR


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    """A synthetic post-hoc calibration dataset, X an unbounded decision function, y a Bernoulli sample."""
    rng = np.random.default_rng(0)
    n = 200
    X = np.sort(rng.uniform(-3, 3, size=n))
    true_p = 1 / (1 + np.exp(-X))
    y = rng.binomial(1, true_p).astype(float)
    return X, y


def test_diagnostics_defaults_to_true(data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount) -> None:
    """Unlike ExpectationIsotonicRegression, DevEIR should collect diagnostics by default."""
    X, y = data
    model = DevEIR(termination_method=short_termination, random_state=0).fit(X, y)
    assert model.diagnostics_ is not None
    assert model.diagnostics_.draws.shape == (model.n_chains, 10, len(model.X_thresholds_))


def test_out_of_bounds_defaults_to_clip(data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount) -> None:
    """Unlike ExpectationIsotonicRegression, DevEIR should clip out-of-range predict() inputs rather than NaN them."""
    X, y = data
    model = DevEIR(termination_method=short_termination, random_state=0).fit(X, y)
    far_outside = np.array([X.min() - 100.0, X.max() + 100.0])
    predictions = model.predict(far_outside)
    assert np.all(np.isfinite(predictions))


def test_allow_fractional_y_defaults_to_false(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """Like ExpectationIsotonicRegression, DevEIR should reject fractional y by default."""
    X, y = data
    fractional_y = y.copy()
    fractional_y[0] = 0.5
    with pytest.raises(ValueError, match="allow_fractional_y"):
        DevEIR(termination_method=short_termination, random_state=0).fit(X, fractional_y)


def test_defaults_are_overridable(data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount) -> None:
    """All three dev defaults should remain overridable, e.g. to compare against the library's own defaults."""
    X, y = data
    fractional_y = y.copy()
    fractional_y[0] = 0.5
    model = DevEIR(
        termination_method=short_termination,
        diagnostics=False,
        allow_fractional_y=True,
        out_of_bounds="nan",
        random_state=0,
    ).fit(X, fractional_y)
    assert model.diagnostics_ is None
    far_outside = np.array([X.min() - 100.0])
    assert np.isnan(model.predict(far_outside)).all()


def test_get_arviz_returns_posterior_group_with_expected_shape(data: tuple[np.ndarray, np.ndarray]) -> None:
    """get_arviz() should expose the raw Gibbs draws as an ArviZ DataTree with (chain, draw, y_point) dims."""
    X, y = data
    gibbs_rounds = 15
    model = DevEIR(termination_method=FixedDrawCount(rounds=gibbs_rounds, batch_size=gibbs_rounds), random_state=0).fit(
        X, y
    )

    datatree = model.get_arviz()

    y_thresholds = datatree["posterior"]["y_thresholds"]
    assert set(y_thresholds.dims) == {"chain", "draw", "y_point"}
    assert y_thresholds.sizes["draw"] == gibbs_rounds
    np.testing.assert_array_equal(y_thresholds.coords["y_point"].values, model.X_thresholds_)


def test_get_arviz_before_fit_raises() -> None:
    """get_arviz() should raise a clear error if called before fitting, not an AttributeError from a missing name."""
    model = DevEIR()
    with pytest.raises(NotFittedError):
        model.get_arviz()


def test_get_arviz_without_diagnostics_raises(data: tuple[np.ndarray, np.ndarray]) -> None:
    """get_arviz() should raise a clear error if diagnostics=False was used at fit time."""
    X, y = data
    model = DevEIR(diagnostics=False, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="diagnostics"):
        model.get_arviz()


def test_plot_gibbs_chains_pca_returns_axes(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """plot_gibbs_chains_pca() should work directly on an already-fitted model, with no separate fitting step."""
    X, y = data
    model = DevEIR(termination_method=short_termination, random_state=0).fit(X, y)

    ax = model.plot_gibbs_chains_pca(random_state=0)

    assert isinstance(ax, Axes)


def test_plot_gibbs_chains_pacmap_returns_axes(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """plot_gibbs_chains_pacmap() should work directly on an already-fitted model, with no separate fitting step."""
    X, y = data
    model = DevEIR(termination_method=short_termination, random_state=0).fit(X, y)

    ax = model.plot_gibbs_chains_pacmap(random_state=0)

    assert isinstance(ax, Axes)


def test_plot_gibbs_chains_pca_without_diagnostics_raises(data: tuple[np.ndarray, np.ndarray]) -> None:
    """plot_gibbs_chains_pca() should raise a clear error if diagnostics=False was used at fit time."""
    X, y = data
    model = DevEIR(diagnostics=False, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="diagnostics"):
        model.plot_gibbs_chains_pca()


def test_plot_gibbs_chains_pacmap_without_diagnostics_raises(data: tuple[np.ndarray, np.ndarray]) -> None:
    """plot_gibbs_chains_pacmap() should raise a clear error if diagnostics=False was used at fit time."""
    X, y = data
    model = DevEIR(diagnostics=False, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="diagnostics"):
        model.plot_gibbs_chains_pacmap()


def test_plot_gibbs_chains_pca_3d_returns_figure(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """plot_gibbs_chains_pca_3d() should work directly on an already-fitted model, with no separate fitting step."""
    X, y = data
    model = DevEIR(termination_method=short_termination, random_state=0).fit(X, y)

    fig = model.plot_gibbs_chains_pca_3d(random_state=0)

    assert isinstance(fig, go.Figure)


def test_plot_gibbs_chains_pca_3d_without_diagnostics_raises(data: tuple[np.ndarray, np.ndarray]) -> None:
    """plot_gibbs_chains_pca_3d() should raise a clear error if diagnostics=False was used at fit time."""
    X, y = data
    model = DevEIR(diagnostics=False, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="diagnostics"):
        model.plot_gibbs_chains_pca_3d()


def test_plot_gibbs_chains_pca_density_returns_axes(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """plot_gibbs_chains_pca_density() should work directly on an already-fitted model."""
    X, y = data
    model = DevEIR(termination_method=short_termination, random_state=0).fit(X, y)

    ax = model.plot_gibbs_chains_pca_density(random_state=0)

    assert isinstance(ax, Axes)


def test_plot_gibbs_chains_pca_density_without_diagnostics_raises(data: tuple[np.ndarray, np.ndarray]) -> None:
    """plot_gibbs_chains_pca_density() should raise a clear error if diagnostics=False was used at fit time."""
    X, y = data
    model = DevEIR(diagnostics=False, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="diagnostics"):
        model.plot_gibbs_chains_pca_density()


def test_plot_gibbs_chains_pca_depth_returns_axes(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """plot_gibbs_chains_pca_depth() should work directly on an already-fitted model."""
    X, y = data
    model = DevEIR(termination_method=short_termination, random_state=0).fit(X, y)

    ax = model.plot_gibbs_chains_pca_depth(random_state=0)

    assert isinstance(ax, Axes)


def test_plot_gibbs_chains_pca_depth_without_diagnostics_raises(data: tuple[np.ndarray, np.ndarray]) -> None:
    """plot_gibbs_chains_pca_depth() should raise a clear error if diagnostics=False was used at fit time."""
    X, y = data
    model = DevEIR(diagnostics=False, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="diagnostics"):
        model.plot_gibbs_chains_pca_depth()


def test_plot_gibbs_chains_pca_marks_chain_and_overall_means(
    data: tuple[np.ndarray, np.ndarray], short_termination: FixedDrawCount
) -> None:
    """plot_gibbs_chains_pca() should overlay an "overall mean" marker, distinguishing it from the chain lines."""
    X, y = data
    model = DevEIR(termination_method=short_termination, n_chains=3, random_state=0).fit(X, y)

    ax = model.plot_gibbs_chains_pca(random_state=0)

    legend = ax.get_legend()
    assert legend is not None
    labels = [text.get_text() for text in legend.get_texts()]
    assert "overall mean" in labels
    # 3 chain lines + 3 chain-mean markers + 1 overall-mean marker.
    assert len(ax.collections) + len(ax.lines) >= 3 + 3 + 1
