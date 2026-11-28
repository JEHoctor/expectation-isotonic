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
        """Positive number of draws per chain requested between checks."""

    @abstractmethod
    def checker(self) -> Callable[[np.ndarray], bool]:
        """Create a fit-local checker for batches of shape (chain, draw, parameter).

        The last batch may be shorter when the estimator exhausts its draw budget.
        """
