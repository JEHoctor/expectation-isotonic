"""Abstract interfaces for MCMC initialization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import RandomState

    from expectation_isotonic.isotonic import IsotonicRegressionResult


class MCMCInitializationMethod(ABC):
    """Strategy for selecting initial points for the MCMC sampler."""

    __slots__ = ()

    @abstractmethod
    def initialize(self, n: int, isotonic_result: IsotonicRegressionResult, rng: RandomState) -> np.ndarray:
        """Returns initial points for the MCMC sampler."""
