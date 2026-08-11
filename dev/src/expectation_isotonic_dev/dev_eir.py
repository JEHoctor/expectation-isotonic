"""Dev-workspace subclass of `ExpectationIsotonicRegression` with dev-appropriate defaults and diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np
import pacmap
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from arviz_base import from_dict

# RandomState is used as an annotation on DevEIR.__init__, so it must be resolvable at runtime, not just under
# TYPE_CHECKING -- see the identical comment on ExpectationIsotonicRegression.__init__ for why.
from numpy.random import RandomState  # noqa: TC002
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_is_fitted

from expectation_isotonic import ExpectationIsotonicRegression, GibbsDiagnostics, PreconditioningMethod

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from xarray import DataTree

__all__ = ["DevEIR"]


def _pca_embed(draws: np.ndarray, *, n_components: int, random_state: int | None) -> tuple[np.ndarray, PCA]:
    """Project Gibbs draws into a shared PCA embedding.

    Args:
        draws (np.ndarray): Raw Gibbs draws, shape (n_chains, rounds, n_thresholds).
        n_components (int): Number of PCA components.
        random_state (int | None): Random state for the PCA.

    Returns:
        tuple[np.ndarray, PCA]: The embedded coordinates, shape (n_chains, rounds, n_components), and the fitted
            PCA (so callers can read `explained_variance_ratio_` for axis labels).
    """
    actual_n_chains, rounds, n_thresholds = draws.shape
    states = draws.reshape(actual_n_chains * rounds, n_thresholds)
    pca = PCA(n_components=n_components, random_state=random_state).fit(states)
    coords = pca.transform(states).reshape(actual_n_chains, rounds, n_components)
    return coords, pca


def _add_mean_markers_2d(ax: Axes, coords: np.ndarray, *, cmap: Colormap) -> None:
    """Overlay each chain's mean position and the overall mean on a 2D embedding plot.

    Since PCA is linear, a chain's mean *embedded* position is exactly the embedding of its mean *raw* state --
    that equivalence doesn't hold for the nonlinear PaCMAP embedding, which is why these means are only surfaced
    on the PCA-based plots.

    Args:
        ax (Axes): Axes to plot on.
        coords (np.ndarray): Embedded Gibbs states, shape (n_chains, rounds, 2).
        cmap (Colormap): Colormap used to color-match chain means to that chain's own color elsewhere in the plot.
    """
    for chain in range(coords.shape[0]):
        mean_x, mean_y = coords[chain].mean(axis=0)
        ax.scatter(
            mean_x,
            mean_y,
            marker="o",
            s=120,
            color=cmap(chain % cmap.N),
            edgecolors="black",
            linewidths=1.5,
            zorder=5,
        )
    overall_mean_x, overall_mean_y = coords.reshape(-1, coords.shape[-1]).mean(axis=0)
    ax.scatter(overall_mean_x, overall_mean_y, marker="*", s=250, color="black", label="overall mean", zorder=6)


def _plot_chains(coords: np.ndarray, *, ax: Axes | None, show_means: bool = False) -> Axes:
    """Plot each Gibbs chain's 2D-embedded trajectory, color-coded by chain.

    Args:
        coords (np.ndarray): 2D-embedded Gibbs states, shape (n_chains, rounds, 2).
        ax (Axes | None): Axes to plot on. If None, a new figure and axes are created.
        show_means (bool): Whether to overlay each chain's mean and the overall mean. Defaults to False.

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
    if show_means:
        _add_mean_markers_2d(ax, coords, cmap=cmap)
    ax.set_title("Gibbs sampling chains")
    ax.legend()
    return ax


class DevEIR(ExpectationIsotonicRegression):
    """`ExpectationIsotonicRegression` with defaults suited to this dev workspace, plus Gibbs diagnostics.

    Defaults `diagnostics=True`, `out_of_bounds="clip"` (dev evaluation code scores test splits -- from CalArena or
    synthetic scenarios -- whose X can fall slightly outside the calibration range). Both remain overridable through the
    constructor.

    Also adds method `get_arviz` (the fitted Gibbs draws as an ArviZ `DataTree`) and chain-mixing visualizations
    operating on an already-fitted model: `plot_gibbs_chains_pca`/`plot_gibbs_chains_pacmap` (2D, color-coded by
    chain), `plot_gibbs_chains_pca_3d` (interactive 3D PCA), `plot_gibbs_chains_pca_density` (2D PCA with a
    kernel density overlay), and `plot_gibbs_chains_pca_depth` (2D PCA colored by round instead of chain). The
    PCA-based plots also mark each chain's mean and the overall mean. ArviZ's own diagnostic functions
    (`arviz_plots.plot_trace`, `arviz_stats.rhat`, etc.,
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
        `diagnostics` and `out_of_bounds` differ.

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
        explained variance ratio, which has no PaCMAP equivalent (see `plot_gibbs_chains_pacmap`). Each chain's
        mean and the overall mean are overlaid; see `plot_gibbs_chains_pca_3d`, `plot_gibbs_chains_pca_density`,
        and `plot_gibbs_chains_pca_depth` for other views of the same embedding.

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
        coords, pca = _pca_embed(draws, n_components=2, random_state=random_state)
        pct_explained1, pct_explained2 = pca.explained_variance_ratio_[:2] * 100

        ax = _plot_chains(coords, ax=ax, show_means=True)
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

        # pacmap ships no annotations, so both the constructor and fit_transform read as untyped calls.
        coords = pacmap.PaCMAP(n_components=2, random_state=random_state).fit_transform(states)  # type: ignore[no-untyped-call]
        coords = coords.reshape(actual_n_chains, rounds, 2)

        ax = _plot_chains(coords, ax=ax)
        ax.set_xlabel("pacmap 1")
        ax.set_ylabel("pacmap 2")
        return ax

    def plot_gibbs_chains_pca_3d(self, *, random_state: int | None = None) -> go.Figure:
        """Plot this model's fitted Gibbs chains in an interactive, rotatable 3D PCA embedding.

        Like `plot_gibbs_chains_pca`, but with a third component and full 3D interactivity (rotate/zoom/hover),
        which is often enough to tell a real mixing problem apart from an artifact of a 2D projection hiding a
        third axis chains actually disagree on.

        Args:
            random_state (int | None, optional): Random state for the PCA. Defaults to None.

        Returns:
            go.Figure: The interactive figure. Renders automatically as the last expression in a notebook cell;
                elsewhere call `.show()` or `.write_html(...)`.

        Raises:
            ValueError: If `diagnostics=False` was used at fit time, so no draws were recorded.
        """
        draws = self._require_diagnostics().draws
        coords, pca = _pca_embed(draws, n_components=3, random_state=random_state)
        pct_explained = pca.explained_variance_ratio_[:3] * 100
        n_chains = coords.shape[0]

        # plotly lazy-loads its submodules via a module-level __getattr__, which mypy's untyped-import following
        # can't see through, even though px.colors.qualitative resolves fine at runtime (and under ty).
        palette = px.colors.qualitative.Plotly  # type: ignore[attr-defined]
        fig = go.Figure()  # type: ignore[no-untyped-call] # plotly ships no annotations
        for chain in range(n_chains):
            color = palette[chain % len(palette)]
            fig.add_scatter3d(
                x=coords[chain, :, 0],
                y=coords[chain, :, 1],
                z=coords[chain, :, 2],
                mode="lines",
                line={"color": color, "width": 2},
                opacity=0.5,
                name=f"chain {chain}",
            )
            chain_mean = coords[chain].mean(axis=0)
            fig.add_scatter3d(
                x=[chain_mean[0]],
                y=[chain_mean[1]],
                z=[chain_mean[2]],
                mode="markers",
                marker={"color": color, "size": 8, "line": {"color": "black", "width": 1}},
                name=f"chain {chain} mean",
                showlegend=False,
            )
        overall_mean = coords.reshape(-1, 3).mean(axis=0)
        fig.add_scatter3d(
            x=[overall_mean[0]],
            y=[overall_mean[1]],
            z=[overall_mean[2]],
            mode="markers",
            marker={"color": "black", "size": 10, "symbol": "diamond"},
            name="overall mean",
        )
        fig.update_layout(
            title="Gibbs sampling chains",
            scene={
                "xaxis_title": f"pca 1 ({pct_explained[0]:.1f}%)",
                "yaxis_title": f"pca 2 ({pct_explained[1]:.1f}%)",
                "zaxis_title": f"pca 3 ({pct_explained[2]:.1f}%)",
            },
        )
        return fig

    def plot_gibbs_chains_pca_density(self, *, random_state: int | None = None, ax: Axes | None = None) -> Axes:
        """Plot this model's fitted Gibbs chains in a 2D PCA embedding, with a kernel density estimate overlay.

        Like `plot_gibbs_chains_pca`, but with a 2D KDE contour of all sampled states (pooled across chains and
        rounds) underneath the chain trajectories -- showing which regions of the embedding the sampler actually
        spent time in, rather than just which regions each chain's trajectory passes through.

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
        coords, pca = _pca_embed(draws, n_components=2, random_state=random_state)
        pct_explained1, pct_explained2 = pca.explained_variance_ratio_[:2] * 100

        if ax is None:
            _, ax = plt.subplots()

        flat = coords.reshape(-1, 2)
        sns.kdeplot(x=flat[:, 0], y=flat[:, 1], ax=ax, fill=True, cmap="Greys", alpha=0.6, zorder=0)

        ax = _plot_chains(coords, ax=ax, show_means=True)
        ax.set_xlabel(f"pca 1 ({pct_explained1:.1f}%)")
        ax.set_ylabel(f"pca 2 ({pct_explained2:.1f}%)")
        return ax

    def plot_gibbs_chains_pca_depth(self, *, random_state: int | None = None, ax: Axes | None = None) -> Axes:
        """Plot this model's fitted Gibbs chains in a 2D PCA embedding, colored by round instead of by chain.

        Unlike `plot_gibbs_chains_pca`, points are colored by their depth in the chain (elapsed Gibbs rounds),
        pooled across chains under one shared colorbar -- useful for seeing whether chains settle into a
        particular region as sampling progresses, rather than checking whether chains agree with each other.
        Chain identity is still visible via each chain's mean marker.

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
        coords, pca = _pca_embed(draws, n_components=2, random_state=random_state)
        pct_explained1, pct_explained2 = pca.explained_variance_ratio_[:2] * 100
        n_chains, rounds, _ = coords.shape

        if ax is None:
            _, ax = plt.subplots()

        depth = np.tile(np.arange(rounds), n_chains)
        flat = coords.reshape(-1, 2)
        scatter = ax.scatter(flat[:, 0], flat[:, 1], c=depth, cmap="viridis", alpha=0.6, s=15)
        ax.figure.colorbar(scatter, ax=ax, label="round")

        _add_mean_markers_2d(ax, coords, cmap=plt.get_cmap("tab10"))

        ax.set_title("Gibbs sampling chains, colored by round")
        ax.set_xlabel(f"pca 1 ({pct_explained1:.1f}%)")
        ax.set_ylabel(f"pca 2 ({pct_explained2:.1f}%)")
        ax.legend()
        return ax
