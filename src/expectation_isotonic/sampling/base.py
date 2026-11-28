"""Abstract interfaces for MCMC sampling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import RandomState


class MCMCSamplerState(ABC):
    """MCMC sampler for a specific set of alpha and beta parameters. Usually built by an MCMCSamplerMethod."""

    __slots__ = ()

    @abstractmethod
    def sample(self, initial_points: np.ndarray, rounds: int) -> np.ndarray:
        """Computes MCMC draws from the posterior distribution.

        Leave initial_points and arrays returned by earlier calls intact.

        Args:
            initial_points (np.ndarray): (n_chains, n_params) array of initial parameter values.
            rounds (int): Number of MCMC rounds to run.

        Returns:
            np.ndarray: The (n_chains, rounds, n_params) array of draws from the sampler.
        """


class MCMCSamplerMethod(ABC):
    """An MCMC sampler, i.e. a strategy for sampling from the posterior distribution."""

    __slots__ = ()

    @abstractmethod
    def build(self, alpha: np.ndarray, beta: np.ndarray, rng: RandomState, *, increasing: bool) -> MCMCSamplerState:
        """Builds an MCMC sampler from alpha and beta parameters.

        Args:
            alpha (np.ndarray): The alpha parameters.
            beta (np.ndarray): The beta parameters.
            rng (RandomState): The random number generator.
            increasing (bool): True if the parameter constraint is increasing, False if it is decreasing.

        Returns:
            MCMCSamplerState: The MCMC sampler.
        """
