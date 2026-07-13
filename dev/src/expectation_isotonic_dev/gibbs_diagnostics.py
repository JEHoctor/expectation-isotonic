"""Visualize the Gibbs sampling process of `ExpectationIsotonicRegression` by projecting its chains to 2D.

Projecting the sampled state (the y_thresholds_ vector) at every round of every chain into a shared 2D embedding,
then color-coding by chain, is a quick way to see whether the chains are exploring the same region of state space
(mixing well) or are stuck in separate regions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import matplotlib.pyplot as plt
import pacmap  # type: ignore[import-untyped]
from sklearn.base import clone
from sklearn.decomposition import PCA

if TYPE_CHECKING:
    import numpy as np
    from matplotlib.axes import Axes

    from expectation_isotonic import ExpectationIsotonicRegression
    from expectation_isotonic_dev.experiment import Experiment

DEFAULT_N_CHAINS = 5

ReductionMethod = Literal["pca", "pacmap"]


def fit_with_gibbs_diagnostics(
    estimator: ExpectationIsotonicRegression,
    experiment: Experiment,
    *,
    n_chains: int = DEFAULT_N_CHAINS,
) -> ExpectationIsotonicRegression:
    """Clone `estimator`, force array diagnostics, and fit it on `experiment`'s calibration data.

    `estimator` is left untouched; a clone is fit and returned instead. `diagnostics` is always overridden to
    "array" so that every Gibbs round of every chain is recorded. If `estimator.n_chains` is "auto", it is resolved
    to `n_chains`, since letting it resolve implicitly would always pick the same fixed count regardless of what's
    useful for visualizing chain mixing. If `estimator.n_chains` is already a concrete number, it is left alone.

    Args:
        estimator (ExpectationIsotonicRegression): An unfitted estimator whose Gibbs sampling behavior to diagnose.
        experiment (Experiment): Experiment whose calibration data (`X_cal`, `y_cal`) is fit against.
        n_chains (int, optional): Number of Gibbs chains to use when `estimator.n_chains` is "auto". Defaults to
            `DEFAULT_N_CHAINS`.

    Returns:
        ExpectationIsotonicRegression: A fitted clone of `estimator`, with `diagnostics_` populated as an array of
            shape (n_chains, gibbs_rounds, n_thresholds).
    """
    params: dict[str, str | int] = {"diagnostics": "array"}
    if estimator.n_chains == "auto":
        params["n_chains"] = n_chains

    fitted = clone(estimator).set_params(**params)
    fitted.fit(experiment.X_cal, experiment.y_cal)
    return fitted


def _reduce_to_2d(states: np.ndarray, *, method: ReductionMethod, random_state: int | None) -> np.ndarray:
    """Project a (n_draws, n_thresholds) array of Gibbs states down to (n_draws, 2)."""
    if method == "pca":
        return PCA(n_components=2, random_state=random_state).fit_transform(states)
    if method == "pacmap":
        return pacmap.PaCMAP(n_components=2, random_state=random_state).fit_transform(states)
    msg = f"Unknown reduction method: {method!r}"
    raise ValueError(msg)


# All six parameters are independent, meaningful plot configuration for this single call site; bundling them into a
# config object would not improve readability, so we accept pylint's too-many-arguments warning here.
def plot_gibbs_chains(  # noqa: PLR0913
    estimator: ExpectationIsotonicRegression,
    experiment: Experiment,
    *,
    n_chains: int = DEFAULT_N_CHAINS,
    method: ReductionMethod = "pca",
    random_state: int | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Fit `estimator` on `experiment` with Gibbs diagnostics enabled, and plot the chains in a shared 2D embedding.

    Args:
        estimator (ExpectationIsotonicRegression): An unfitted estimator whose Gibbs sampling behavior to visualize.
        experiment (Experiment): Experiment whose calibration data (`X_cal`, `y_cal`) is fit against.
        n_chains (int, optional): Number of Gibbs chains to use when `estimator.n_chains` is "auto". Defaults to
            `DEFAULT_N_CHAINS`.
        method (ReductionMethod, optional): Dimensionality reduction method used to project Gibbs states to 2D.
            Defaults to "pca".
        random_state (int | None, optional): Random state for the dimensionality reduction. Defaults to None.
        ax (Axes | None, optional): Axes to plot on. If None, a new figure and axes are created. Defaults to None.

    Returns:
        Axes: The axes the chains were plotted on.
    """
    fitted = fit_with_gibbs_diagnostics(estimator, experiment, n_chains=n_chains)
    # diagnostics="array" (forced above) always populates diagnostics_ with an ndarray, never a DataTree or None.
    draws = cast("np.ndarray", fitted.diagnostics_)
    actual_n_chains, rounds, n_thresholds = draws.shape

    coords = _reduce_to_2d(
        draws.reshape(actual_n_chains * rounds, n_thresholds), method=method, random_state=random_state
    )
    coords = coords.reshape(actual_n_chains, rounds, 2)

    if ax is None:
        _, ax = plt.subplots()

    cmap = plt.get_cmap("tab10")
    for chain in range(actual_n_chains):
        ax.plot(
            coords[chain, :, 0],
            coords[chain, :, 1],
            marker=".",
            linestyle="-",
            alpha=0.5,
            color=cmap(chain % cmap.N),
            label=f"chain {chain}",
        )

    ax.set_xlabel(f"{method} 1")
    ax.set_ylabel(f"{method} 2")
    ax.set_title("Gibbs sampling chains")
    ax.legend()
    return ax
