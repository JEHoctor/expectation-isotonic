"""Dev-workspace subclass of `ExpectationIsotonicRegression` with dev-appropriate defaults and diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import pacmap
from arviz_base import from_dict

# RandomState is used as an annotation on DevEIR.__init__, so it must be resolvable at runtime, not just under
# TYPE_CHECKING -- see the identical comment on ExpectationIsotonicRegression.__init__ for why.
from numpy.random import RandomState  # noqa: TC002
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_is_fitted

from expectation_isotonic import ExpectationIsotonicRegression, GibbsDiagnostics, PreconditioningMethod

if TYPE_CHECKING:
    import numpy as np
    from matplotlib.axes import Axes
    from xarray import DataTree

__all__ = ["DevEIR"]


def _plot_chains(coords: np.ndarray, *, ax: Axes | None) -> Axes:
    """Plot each Gibbs chain's 2D-embedded trajectory, color-coded by chain.

    Args:
        coords (np.ndarray): 2D-embedded Gibbs states, shape (n_chains, rounds, 2).
        ax (Axes | None): Axes to plot on. If None, a new figure and axes are created.

    Returns:
        Axes: The axes the chains were plotted on.
    """
    if ax is None:
        _, ax = plt.subplots()

    cmap = plt.get_cmap("tab10")
    n_chains = coords.shape[0]
    for chain in range(n_chains):
        ax.plot(
            coords[chain, :, 0],
            coords[chain, :, 1],
            linestyle="-",
            alpha=0.5,
            color=cmap(chain % cmap.N),
            label=f"chain {chain}",
        )
    ax.set_title("Gibbs sampling chains")
    ax.legend()
    return ax


class DevEIR(ExpectationIsotonicRegression):
    """`ExpectationIsotonicRegression` with defaults suited to this dev workspace, plus Gibbs diagnostics.

    Defaults `diagnostics=True`, `out_of_bounds="clip"` (dev evaluation code scores test splits -- from CalArena or
    synthetic scenarios -- whose X can fall slightly outside the calibration range), and `allow_fractional_y=False`
    (this dev workspace does not currently fit on fractional y). All three remain overridable through the
    constructor.

    Also adds `get_arviz` (the fitted Gibbs draws as an ArviZ `DataTree`) and the
    `plot_gibbs_chains_pca`/`plot_gibbs_chains_pacmap` 2D chain-mixing visualizations, operating on an
    already-fitted model. ArviZ's own diagnostic functions (`arviz_plots.plot_trace`, `arviz_stats.rhat`, etc.,
    https://arviz-devs.github.io/EABM/Chapters/MCMC_diagnostics.html) work directly on `get_arviz()`'s output.
    """

    def __init__(  # noqa: PLR0913 # ignore too-many-args
        self,
        preconditioning_strength: float = 2 / 3,
        gibbs_rounds: int = 1_000,
        n_chains: int | Literal["auto"] = "auto",
        *,
        preconditioning_method: Literal["linear"] | PreconditioningMethod = "linear",
        diagnostics: bool = True,
        increasing: bool | Literal["auto"] = "auto",
        allow_fractional_y: bool = False,
        out_of_bounds: Literal["nan", "clip", "raise"] = "clip",
        random_state: int | RandomState | None = None,
    ) -> None:
        """Initialize the estimator.

        See `ExpectationIsotonicRegression.__init__` for the meaning of each parameter; only the defaults for
        `diagnostics`, `allow_fractional_y`, and `out_of_bounds` differ.

        Args:
            preconditioning_strength (float): See `ExpectationIsotonicRegression.__init__`. Defaults to 2/3.
            gibbs_rounds (int): See `ExpectationIsotonicRegression.__init__`. Defaults to 1_000.
            n_chains (int | Literal["auto"]): See `ExpectationIsotonicRegression.__init__`. Defaults to "auto".
            preconditioning_method (Literal["linear"] | PreconditioningMethod): See
                `ExpectationIsotonicRegression.__init__`. Defaults to "linear".
            diagnostics (bool): See `ExpectationIsotonicRegression.__init__`. Defaults to True.
            increasing (bool | Literal["auto"]): See `ExpectationIsotonicRegression.__init__`. Defaults to "auto".
            allow_fractional_y (bool): See `ExpectationIsotonicRegression.__init__`. Defaults to False.
            out_of_bounds (Literal["nan", "clip", "raise"]): See `ExpectationIsotonicRegression.__init__`. Defaults
                to "clip".
            random_state (int | RandomState | None): See `ExpectationIsotonicRegression.__init__`. Defaults to
                None.
        """
        super().__init__(
            preconditioning_strength=preconditioning_strength,
            gibbs_rounds=gibbs_rounds,
            n_chains=n_chains,
            preconditioning_method=preconditioning_method,
            diagnostics=diagnostics,
            increasing=increasing,
            allow_fractional_y=allow_fractional_y,
            out_of_bounds=out_of_bounds,
            random_state=random_state,
        )

    def _require_diagnostics(self) -> GibbsDiagnostics:
        """Check that Gibbs diagnostics were recorded at fit time, and return them.

        Returns:
            GibbsDiagnostics: The recorded Gibbs sampling diagnostics.

        Raises:
            ValueError: If `diagnostics=False` was used at fit time, so no diagnostics were recorded.
        """
        check_is_fitted(self, "diagnostics_")
        if self.diagnostics_ is None:
            msg = "No diagnostics available; pass diagnostics=True (DevEIR's default) before fitting."
            raise ValueError(msg)
        return self.diagnostics_

    def get_arviz(self) -> DataTree:
        """Return fitted Gibbs diagnostics as an ArviZ DataTree.

        Returns:
            DataTree: A `posterior` group containing the Gibbs sampling draws (`y_thresholds`, dims
                `(chain, draw, y_point)`) at each unique fitted X location (`y_point` coordinate).

        Raises:
            ValueError: If `diagnostics=False` was used at fit time, so no draws were recorded.
        """
        diagnostics = self._require_diagnostics()
        return from_dict(
            {"posterior": {"y_thresholds": diagnostics.draws}},
            dims={"y_thresholds": ["y_point"]},
            coords={"y_point": self.X_thresholds_},
        )

    def plot_gibbs_chains_pca(self, *, random_state: int | None = None, ax: Axes | None = None) -> Axes:
        """Plot this model's fitted Gibbs chains in a shared PCA embedding, to check whether chains mix.

        Projecting the sampled state (the y_thresholds_ vector) at every round of every chain into a shared PCA
        embedding, then color-coding by chain, is a quick way to see whether the chains are exploring the same
        region of state space (mixing well) or are stuck in separate regions. Axis labels report each component's
        explained variance ratio, which has no PaCMAP equivalent (see `plot_gibbs_chains_pacmap`).

        Args:
            random_state (int | None, optional): Random state for the PCA. Defaults to None.
            ax (Axes | None, optional): Axes to plot on. If None, a new figure and axes are created. Defaults to
                None.

        Returns:
            Axes: The axes the chains were plotted on.

        Raises:
            ValueError: If `diagnostics=False` was used at fit time, so no draws were recorded.
        """
        draws = self._require_diagnostics().draws
        actual_n_chains, rounds, n_thresholds = draws.shape
        states = draws.reshape(actual_n_chains * rounds, n_thresholds)

        pca = PCA(n_components=2, random_state=random_state).fit(states)
        coords = pca.transform(states).reshape(actual_n_chains, rounds, 2)
        pct_explained1, pct_explained2 = pca.explained_variance_ratio_[:2] * 100

        ax = _plot_chains(coords, ax=ax)
        ax.set_xlabel(f"pca 1 ({pct_explained1:.1f}%)")
        ax.set_ylabel(f"pca 2 ({pct_explained2:.1f}%)")
        return ax

    def plot_gibbs_chains_pacmap(self, *, random_state: int | None = None, ax: Axes | None = None) -> Axes:
        """Plot this model's fitted Gibbs chains in a shared PaCMAP embedding, to check whether chains mix.

        Unlike `plot_gibbs_chains_pca`, PaCMAP is a nonlinear, neighbor-preserving embedding with no
        explained-variance decomposition to report on the axes.

        Args:
            random_state (int | None, optional): Random state for the PaCMAP embedding. Defaults to None.
            ax (Axes | None, optional): Axes to plot on. If None, a new figure and axes are created. Defaults to
                None.

        Returns:
            Axes: The axes the chains were plotted on.

        Raises:
            ValueError: If `diagnostics=False` was used at fit time, so no draws were recorded.
        """
        draws = self._require_diagnostics().draws
        actual_n_chains, rounds, n_thresholds = draws.shape
        states = draws.reshape(actual_n_chains * rounds, n_thresholds)

        coords = pacmap.PaCMAP(n_components=2, random_state=random_state).fit_transform(states)
        coords = coords.reshape(actual_n_chains, rounds, 2)

        ax = _plot_chains(coords, ax=ax)
        ax.set_xlabel("pacmap 1")
        ax.set_ylabel("pacmap 2")
        return ax
