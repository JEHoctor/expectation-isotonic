"""Even/odd Gibbs sampling for the monotonic beta posterior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from expectation_isotonic.sampling.base import MCMCSamplerMethod, MCMCSamplerState
from expectation_isotonic.sampling.gibbs.truncated_beta import MAX_SHAPE, InverseCDFSampler

if TYPE_CHECKING:
    from numpy.random import RandomState

    from expectation_isotonic.sampling.gibbs.truncated_beta import TruncatedBetaSamplerMethod, TruncatedBetaSamplerState


@dataclass(frozen=True, kw_only=True, slots=True)
class GibbsSamplerState(MCMCSamplerState):
    """Run Gibbs sweeps for a particular posterior and random state."""

    block_one: TruncatedBetaSamplerState  # positions 0, 2, 4, ...
    block_two: TruncatedBetaSamplerState  # positions 1, 3, 5, ...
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
                u[1:-1:2] = self.block_one.sample(low, high, self.rng)
                # block two
                low = u[1:-2:2]
                high = u[3::2]
                if not self.increasing:
                    low, high = high, low
                u[2:-1:2] = self.block_two.sample(low, high, self.rng)
                draws[chain, round_] = u[1:-1]
        return draws


DEFAULT_TRUNCATED_BETA_SAMPLER = InverseCDFSampler()


def _check_shapes(alpha: np.ndarray, beta: np.ndarray) -> None:
    shapes = np.concatenate((alpha, beta))
    # Written so that NaN fails the check.
    if not np.all((shapes >= 1) & (shapes <= MAX_SHAPE)):
        msg = (
            f"Beta shape parameters must lie in [1, {MAX_SHAPE:g}]; got values in [{shapes.min():g}, {shapes.max():g}]. "
            "When fitting, each is 1 plus the total sample weight of one label at one X value, so check the scale of "
            "sample_weight."
        )
        raise ValueError(msg)


@dataclass(frozen=True, kw_only=True, slots=True)
class GibbsSampler(MCMCSamplerMethod):
    """Build the even/odd Gibbs sampler.

    Attributes:
        truncated_beta_sampler (TruncatedBetaSamplerMethod): The strategy for the conditional draws.
        validate_shapes (bool): Whether build() rejects shape parameters outside [1, MAX_SHAPE], the range the
            strategy is required to handle. Disable only for testing or numerical evaluation: outside that range the
            strategy guarantees nothing, including that draws stay within their bounds.
    """

    truncated_beta_sampler: TruncatedBetaSamplerMethod = DEFAULT_TRUNCATED_BETA_SAMPLER
    validate_shapes: bool = True

    def build(self, alpha: np.ndarray, beta: np.ndarray, rng: RandomState, *, increasing: bool) -> GibbsSamplerState:
        """Bind the posterior parameters and RNG for a single fit.

        Raises:
            ValueError: If validate_shapes is True and a shape parameter is outside [1, MAX_SHAPE].
        """
        if self.validate_shapes:
            _check_shapes(alpha, beta)
        block_one, block_two = self.truncated_beta_sampler.build((alpha[0::2], beta[0::2]), (alpha[1::2], beta[1::2]))
        return GibbsSamplerState(block_one=block_one, block_two=block_two, rng=rng, increasing=increasing)
