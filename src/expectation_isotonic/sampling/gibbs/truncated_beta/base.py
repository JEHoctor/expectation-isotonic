"""Abstract interfaces for truncated Beta sampling strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import RandomState


class TruncatedBetaSamplerState(ABC):
    """ABC for sampler state for a truncated beta sampler after shape parameters have been accepted."""

    __slots__ = ()

    @abstractmethod
    def sample_block_one(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Sample the even indices (ie [0::2] in slice notation) with the given truncation parameters.

        Args:
            low (np.ndarray): The low truncation parameters.
            high (np.ndarray): The high truncation parameters.
            rng (RandomState): The random state.

        Returns:
            np.ndarray: Samples, one per even location.
        """

    @abstractmethod
    def sample_block_two(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Sample the odd indices (ie [1::2] in slice notation) with the given truncation parameters.

        See documentation for `sample_block_one` for argument and return value details.
        """


class TruncatedBetaSamplerMethod(ABC):
    """ABC for sampling truncated Beta distributions.

    The shape of this strategy is adapted to sampling when the alpha and beta shape parameters rarely
    change, while the truncation parameters can be set for each sample.

    Furthermore, this strategy assumes that sampling will proceed according to even/odd blocks as is
    the case with the Gibbs sampler.
    """

    __slots__ = ()

    @abstractmethod
    def build(self, alpha: np.ndarray, beta: np.ndarray) -> TruncatedBetaSamplerState:
        """Builds a truncated Beta sampler from alpha and beta parameters.

        Args:
            alpha (np.ndarray): The alpha parameters.
            beta (np.ndarray): The beta parameters.

        Returns:
            TruncatedBetaSamplerState: The truncated beta sampler.
        """
