"""Abstract interfaces for truncated Beta sampling strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import RandomState

# The largest shape parameter, alpha or beta, that a strategy is required to handle.
MAX_SHAPE = 1e15


class TruncatedBetaSamplerState(ABC):
    """Sampler for a fixed set of shape parameters. Usually built by a TruncatedBetaSamplerMethod."""

    __slots__ = ()

    @abstractmethod
    def sample(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Draw once from each truncated Beta distribution.

        Position i, along the last axis, is distributed as Beta(alpha[i], beta[i]) truncated to [low, high], using the
        shape parameters given at build time. Leading axes, such as one over chains, hold further independent draws.

        Every returned value lies in the closed interval [low, high]. Draws follow the truncated distribution as closely
        as the implementation's floating-point arithmetic allows; an implementation documents where it falls short,
        but the bounds hold regardless. Implementations leave low and high unmodified.

        Args:
            low (np.ndarray): Lower truncation bounds, of shape (..., n_positions) with 0 <= low <= high.
            high (np.ndarray): Upper truncation bounds, of the same shape as low, with high <= 1.
            rng (RandomState): The random number generator.

        Returns:
            np.ndarray: The draws, of the same shape as low. Where low equals high, the draw is that value.
                n_positions may be zero.
        """


class TruncatedBetaSamplerMethod(ABC):
    """A strategy for sampling truncated Beta distributions.

    The strategy suits sampling where the alpha and beta shape parameters stay fixed while the truncation bounds
    change with every draw. Subclass IndependentTruncatedBetaSamplerMethod if groups have no precomputation to share.
    """

    __slots__ = ()

    @abstractmethod
    def build(self, *groups: tuple[np.ndarray, np.ndarray]) -> list[TruncatedBetaSamplerState]:
        """Build one sampler state for each group of shape parameters.

        Passing several groups in one call lets them share precomputation.

        Args:
            *groups (tuple[np.ndarray, np.ndarray]): (alpha, beta) pairs. Within a pair, both arrays have shape
                (n_positions,) with every element in [1, MAX_SHAPE]. n_positions may be zero and may differ between pairs.
                States may keep references to these arrays, so callers must not modify them after building.

        Returns:
            list[TruncatedBetaSamplerState]: One state per group, in the order given.
        """


class IndependentTruncatedBetaSamplerMethod(TruncatedBetaSamplerMethod):
    """A strategy that builds each group's sampler state on its own."""

    __slots__ = ()

    def build(self, *groups: tuple[np.ndarray, np.ndarray]) -> list[TruncatedBetaSamplerState]:
        """Build one sampler state for each (alpha, beta) group, in the order given."""
        return [self._build_single(alpha, beta) for alpha, beta in groups]

    @abstractmethod
    def _build_single(self, alpha: np.ndarray, beta: np.ndarray) -> TruncatedBetaSamplerState:
        """Build the sampler state for one group of shape parameters.

        Args:
            alpha (np.ndarray): The alpha parameters, of shape (n_positions,).
            beta (np.ndarray): The beta parameters, of shape (n_positions,).

        Returns:
            TruncatedBetaSamplerState: The sampler state.
        """
