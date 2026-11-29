"""Even/odd Gibbs sampling for the monotonic beta posterior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import betainc, betaincinv

from expectation_isotonic.sampling.base import MCMCSamplerMethod, MCMCSamplerState

if TYPE_CHECKING:
    from numpy.random import RandomState


def _sample_truncated_beta(
    alpha: np.ndarray, beta: np.ndarray, low: np.ndarray, high: np.ndarray, rng: RandomState
) -> np.ndarray:
    q_low = betainc(alpha, beta, low)
    q_high = betainc(alpha, beta, high)
    sample = betaincinv(alpha, beta, rng.uniform(q_low, q_high))
    # When alpha/beta are large relative to (high - low), betainc(alpha, beta, high) can saturate to exactly 1.0
    # (or betainc(..., low) to exactly 0.0) in floating point, even though the true tail probability is merely
    # very small, not zero. betaincinv at a saturated quantile then answers "where does the *unbounded*
    # distribution reach this quantile", which can fall far outside [low, high] -- this is confirmed to happen at
    # realistic alpha/beta magnitudes, not just adversarial ones (see dev/tests/test_truncated_beta_numerics.py).
    # Clamping here is what keeps the sampler's monotonicity guarantee intact.
    return np.clip(sample, low, high)


@dataclass(frozen=True, kw_only=True, slots=True)
class GibbsSamplerState(MCMCSamplerState):
    """Run Gibbs sweeps for a particular posterior and random state."""

    alpha: np.ndarray
    beta: np.ndarray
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
                u[1:-1:2] = _sample_truncated_beta(self.alpha[0::2], self.beta[0::2], low, high, self.rng)
                # block two
                low = u[1:-2:2]
                high = u[3::2]
                if not self.increasing:
                    low, high = high, low
                u[2:-1:2] = _sample_truncated_beta(self.alpha[1::2], self.beta[1::2], low, high, self.rng)
                draws[chain, round_] = u[1:-1]
        return draws


@dataclass(frozen=True, slots=True)
class GibbsSampler(MCMCSamplerMethod):
    """Build the even/odd Gibbs sampler."""

    def build(self, alpha: np.ndarray, beta: np.ndarray, rng: RandomState, *, increasing: bool) -> GibbsSamplerState:
        """Bind the posterior parameters and RNG for a single fit."""
        return GibbsSamplerState(alpha=alpha, beta=beta, rng=rng, increasing=increasing)
