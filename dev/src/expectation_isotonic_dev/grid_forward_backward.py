"""Posterior means on the monotone cone for any prior density, by forward-backward on a spectral grid.

The model has positions u_1 <= ... <= u_n in (0, 1), a prior that makes the logits z_i = logit(u_i) independent with
density g before the ordering is imposed, and likelihood factors u_i^s_i (1 - u_i)^f_i with any nonnegative s_i, f_i.
With g the logistic density (the uniform prior on u) this is the model of `expectation_isotonic_dev.forward_backward`,
which is exact but needs integer counts and that prior.

Each position's message is a function of z, stored by its logarithm at Gauss-Legendre nodes on panels. A cumulative
integral exponentiates each panel relative to its own maximum, integrates the panel's interpolating polynomial exactly
(a spectral integration matrix) and joins panels with a log-domain running sum. Nothing underflows, ties between
positions need no rule, and the error falls like (panel width)^nodes rather than (panel width)^2.

Panels are bounded by quantiles of g, each holding about `panel_mass / n` of its mass, together with a uniform logit
grid of spacing `MAX_WIDTH`. The one-sided messages vary on the scale of the gaps between neighboring positions, about
1 / n in prior mass, so the work is O(n^2): roughly 3 n nodes for each of n positions.

Restricting each position to a window around its posterior mass would cut this further, but it is not safe here: the
ordering couples neighbors so tightly that truncating many windows shifts them all together, and the truncated
posterior then looks consistent at the window edges.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial import legendre

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["Grid", "log_kde_prior", "log_uniform_prior", "posterior_mean"]

# The grid covers logits in [-LIMIT, LIMIT], with panels at most MAX_WIDTH wide.
LIMIT = 40.0
MAX_WIDTH = 0.25
# Panel boundaries closer than this are merged.
_SLIVER = 1e-9


def log_uniform_prior(z: np.ndarray) -> np.ndarray:
    """Log density of the logit of a uniform variable (the standard logistic density).

    Args:
        z (np.ndarray): Logits.

    Returns:
        np.ndarray: log g(z), of the same shape.
    """
    return np.asarray(-np.logaddexp(0.0, -z) - np.logaddexp(0.0, z))


def log_kde_prior(centres: np.ndarray, bandwidth: float) -> Callable[[np.ndarray], np.ndarray]:
    """Unnormalized log density of a Gaussian kernel density estimate in logit space.

    Args:
        centres (np.ndarray): Kernel centres (logits). They are rounded to a hundredth of the bandwidth and counted,
            to save time.
        bandwidth (float): Kernel standard deviation, in logit units.

    Returns:
        Callable[[np.ndarray], np.ndarray]: A function mapping logits to log density, up to a constant.
    """
    step = bandwidth / 100
    values, counts = np.unique(np.round(np.asarray(centres, dtype=np.float64) / step) * step, return_counts=True)
    log_counts = np.log(counts)
    chunk = max(1, 2**22 // values.size)  # about 32 MB of temporaries

    def log_density(z: np.ndarray) -> np.ndarray:
        flat = np.asarray(z, dtype=np.float64).reshape(-1)
        out = np.empty_like(flat)
        for start in range(0, flat.size, chunk):
            terms = -0.5 * ((flat[start : start + chunk, None] - values[None, :]) / bandwidth) ** 2 + log_counts
            peak = terms.max(axis=1)
            out[start : start + chunk] = peak + np.log(np.exp(terms - peak[:, None]).sum(axis=1))
        return out.reshape(np.shape(z))

    return log_density


class Grid:
    """Panels in logit space, each carrying Gauss-Legendre nodes, with exact cumulative integration."""

    def __init__(self, edges: np.ndarray, nodes: int) -> None:
        """Build the nodes and integration matrices.

        Args:
            edges (np.ndarray): Increasing panel boundaries, of shape (panels + 1,).
            nodes (int): Gauss-Legendre nodes per panel.
        """
        x, w = legendre.leggauss(nodes)
        # Column k holds the Legendre coefficients of the k-th Lagrange basis polynomial on the nodes.
        basis = np.linalg.inv(legendre.legvander(x, nodes - 1))
        below = np.column_stack([legendre.legval(x, legendre.legint(basis[:, k], lbnd=-1)) for k in range(nodes)])
        half = np.diff(edges) / 2
        self.edges = edges
        self.z = (edges[1:] + edges[:-1])[:, None] / 2 + half[:, None] * x
        self.log_half = np.log(half)
        self.log_weights = self.log_half[:, None] + np.log(w)
        self.weights = w
        # values @ matrix * half: integral from the panel's left end (or to its right end) to each node.
        self.from_left = below.T.copy()
        self.to_right = (w - below).T.copy()
        self.log_u = -np.logaddexp(0.0, -self.z)
        self.log_v = -np.logaddexp(0.0, self.z)
        self.u = np.exp(self.log_u)

    @classmethod
    def for_prior(
        cls,
        log_prior: Callable[[np.ndarray], np.ndarray],
        positions: int,
        *,
        panel_mass: float = 3.0,
        nodes: int = 10,
    ) -> Grid:
        """Panels of equal prior mass `panel_mass / positions`, refined to at most `MAX_WIDTH` logit wide.

        Args:
            log_prior (Callable[[np.ndarray], np.ndarray]): Log prior density of each logit, up to a constant.
            positions (int): Number of positions n.
            panel_mass (float): Prior mass per panel, in units of 1 / n.
            nodes (int): Gauss-Legendre nodes per panel.

        Returns:
            Grid: The grid.
        """
        z = np.linspace(-LIMIT, LIMIT, 40_001)
        log_g = log_prior(z)
        density = np.exp(log_g - log_g.max())
        cdf = np.concatenate(([0.0], np.cumsum(density[1:] + density[:-1])))
        cdf /= cdf[-1]
        count = max(1, int(np.ceil(positions / panel_mass)))
        quantiles = np.interp(np.linspace(0.0, 1.0, count + 1)[1:-1], cdf, z)
        floor = np.linspace(-LIMIT, LIMIT, int(np.ceil(2 * LIMIT / MAX_WIDTH)) + 1)
        edges = np.unique(np.concatenate((quantiles, floor)))
        return cls(edges[np.concatenate(([True], np.diff(edges) > _SLIVER))], nodes)

    def log_cumulative(self, log_values: np.ndarray, *, from_left: bool) -> np.ndarray:
        """Log of the integral of exp(log_values) from the left end (or to the right end) of the grid to each node.

        Args:
            log_values (np.ndarray): Log of a nonnegative function at the nodes, of shape (panels, nodes).
            from_left (bool): Integrate from the left end if True, otherwise to the right end.

        Returns:
            np.ndarray: The log cumulative integral at the nodes, shifted so that its maximum is 0.
        """
        peak = log_values.max(axis=1)
        peak = np.where(np.isfinite(peak), peak, 0.0)
        scaled = np.exp(log_values - peak[:, None])
        partial = scaled @ (self.from_left if from_left else self.to_right)
        log_totals = np.log(scaled @ self.weights) + self.log_half + peak
        if from_left:
            running = np.logaddexp.accumulate(log_totals)
            before = np.concatenate(([-np.inf], running[:-1]))
        else:
            running = np.logaddexp.accumulate(log_totals[::-1])[::-1]
            before = np.concatenate((running[1:], [-np.inf]))
        # Work relative to the larger of the panel's own scale and the running integral: one log per node.
        scale = self.log_half + peak
        reference = np.maximum(scale, before)
        own = np.exp(scale - reference)[:, None]
        carried = np.exp(before - reference)[:, None]
        with np.errstate(divide="ignore"):
            out = np.log(np.maximum(partial, 0.0) * own + carried) + reference[:, None]
        return np.asarray(out - out.max())


def posterior_mean(  # noqa: PLR0913 # ignore too-many-args
    successes: np.ndarray,
    failures: np.ndarray,
    log_prior: Callable[[np.ndarray], np.ndarray] = log_uniform_prior,
    *,
    increasing: bool = True,
    panel_mass: float = 3.0,
    nodes: int = 10,
) -> np.ndarray:
    """Compute the posterior mean of every position.

    Memory is O(sqrt(n)) messages: the forward pass keeps one message in every sqrt(n) and the backward pass recomputes
    each block from it.

    Args:
        successes (np.ndarray): Nonnegative success counts s_i, of shape (n,).
        failures (np.ndarray): Nonnegative failure counts f_i, of shape (n,).
        log_prior (Callable[[np.ndarray], np.ndarray]): Log prior density of each logit, up to a constant.
        increasing (bool): Whether the positions are constrained to increase or to decrease.
        panel_mass (float): Prior mass per panel, in units of 1 / n. Smaller is more accurate and slower.
        nodes (int): Gauss-Legendre nodes per panel. More is more accurate and slower.

    Returns:
        np.ndarray: The posterior means, of shape (n,).
    """
    s = np.asarray(successes, dtype=np.float64)
    f = np.asarray(failures, dtype=np.float64)
    if not increasing:
        return posterior_mean(s[::-1], f[::-1], log_prior, panel_mass=panel_mass, nodes=nodes)[::-1]
    n = s.size
    grid = Grid.for_prior(log_prior, n, panel_mass=panel_mass, nodes=nodes)
    log_base = log_prior(grid.z)

    def log_factor(i: int) -> np.ndarray:
        return np.asarray(log_base + s[i] * grid.log_u + f[i] * grid.log_v)

    block = max(1, int(np.sqrt(n)))
    checkpoints = {}
    incoming = np.zeros_like(grid.z)
    for i in range(n):
        if i % block == 0:
            checkpoints[i] = incoming
        incoming = grid.log_cumulative(log_factor(i) + incoming, from_left=True)

    mean = np.empty(n)
    outgoing = np.zeros_like(grid.z)  # integral over the positions after i, as a function of u_i
    for start in range(((n - 1) // block) * block, -1, -block):
        stop = min(start + block, n)
        forward = np.empty((stop - start, *grid.z.shape))
        incoming = checkpoints.pop(start)
        for i in range(start, stop):
            forward[i - start] = log_factor(i) + incoming
            incoming = grid.log_cumulative(forward[i - start], from_left=True)
        for i in range(stop - 1, start - 1, -1):
            log_mass = forward[i - start] + outgoing + grid.log_weights
            mass = np.exp(log_mass - log_mass.max())
            mean[i] = (mass * grid.u).sum() / mass.sum()
            outgoing = grid.log_cumulative(log_factor(i) + outgoing, from_left=False)
    return mean
