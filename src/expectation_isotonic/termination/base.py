"""Abstract interfaces for MCMC termination."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np


class MCMCTerminationMethod(ABC):
    """Strategy for detecting termination/convergence of the MCMC sampler."""

    __slots__ = ()

    @abstractmethod
    def period(self, n_params: int) -> int:
        """Number of draws to compute between each check, and before the first check."""

    @abstractmethod
    def checker(self) -> Callable[[np.ndarray], bool]:
        """Create a fit-local checker that receives each batch of draws and returns True to stop."""
