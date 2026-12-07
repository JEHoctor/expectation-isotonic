"""Even/odd Gibbs sampling for the monotonic beta posterior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from expectation_isotonic.sampling.base import MCMCSamplerMethod, MCMCSamplerState
from expectation_isotonic.sampling.gibbs.truncated_beta import InverseCDFSampler

if TYPE_CHECKING:
    from numpy.random import RandomState

    from expectation_isotonic.sampling.gibbs.truncated_beta import TruncatedBetaSamplerMethod, TruncatedBetaSamplerState


@dataclass(frozen=True, kw_only=True, slots=True)
class GibbsSamplerState(MCMCSamplerState):
    """Run Gibbs sweeps for a particular posterior and random state."""

    sampler: TruncatedBetaSamplerState
    rng: RandomState
    increasing: bool

    def sample(self, initial_points: np.ndarray, rounds: int) -> np.ndarray:
        """Generate the requested rounds for each chain."""
        n_chains, n_params = initial_points.shape
        draws = np.empty((n_chains, rounds, n_params), dtype=initial_points.dtype)
        left_endpoint, right_endpoint = (0.0, 1.0) if self.increasing else (1.0, 0.0)
        for chain in range(n_chains):
            u = np.empty(n_params + 2, dtype=initial_points.dtype)
            u[0] = left_endpoint
            u[1:-1] = initial_points[chain]
            u[-1] = right_endpoint

            for round_ in range(rounds):
                # block one
                low = u[0:-2:2]
                high = u[2::2]
                if not self.increasing:
                    low, high = high, low
                u[1:-1:2] = self.sampler.sample_block_one(low, high, self.rng)
                # block two
                low = u[1:-2:2]
                high = u[3::2]
                if not self.increasing:
                    low, high = high, low
                u[2:-1:2] = self.sampler.sample_block_two(low, high, self.rng)
                draws[chain, round_] = u[1:-1]
        return draws


DEFAULT_TRUNCATED_BETA_SAMPLER = InverseCDFSampler()


@dataclass(frozen=True, slots=True)
class GibbsSampler(MCMCSamplerMethod):
    """Build the even/odd Gibbs sampler."""

    truncated_beta_sampler: TruncatedBetaSamplerMethod = DEFAULT_TRUNCATED_BETA_SAMPLER

    def build(self, alpha: np.ndarray, beta: np.ndarray, rng: RandomState, *, increasing: bool) -> GibbsSamplerState:
        """Bind the posterior parameters and RNG for a single fit."""
        sampler = self.truncated_beta_sampler.build(alpha, beta)
        return GibbsSamplerState(sampler=sampler, rng=rng, increasing=increasing)
