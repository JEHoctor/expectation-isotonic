from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import betainc, betaincinv

from expectation_isotonic.sampling.gibbs.truncated_beta.base import (
    TruncatedBetaSamplerMethod,
    TruncatedBetaSamplerState,
)

if TYPE_CHECKING:
    from numpy.random import RandomState


def _inverse_cdf_truncated_beta(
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
class InverseCDFSamplerState(TruncatedBetaSamplerState):
    """Sampler state for an inverse CDF truncated Beta sampler."""

    alpha: np.ndarray
    beta: np.ndarray

    def sample_block_one(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Sample the even indices (ie [0::2] in slice notation) with the given truncation parameters.

        Args:
            low (np.ndarray): The low truncation parameters.
            high (np.ndarray): The high truncation parameters.
            rng (RandomState): The random state.

        Returns:
            np.ndarray: Samples, one per even location.
        """
        return _inverse_cdf_truncated_beta(self.alpha[0::2], self.beta[0::2], low, high, rng)

    def sample_block_two(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Sample the odd indices (ie [1::2] in slice notation) with the given truncation parameters.

        See documentation for `sample_block_one` for argument and return value details.
        """
        return _inverse_cdf_truncated_beta(self.alpha[1::2], self.beta[1::2], low, high, rng)


@dataclass(frozen=True, kw_only=True, slots=True)
class InverseCDFSampler(TruncatedBetaSamplerMethod):
    """Truncated Beta sampler using the inverse CDF method."""

    def build(self, alpha: np.ndarray, beta: np.ndarray) -> InverseCDFSamplerState:
        """Builds a truncated Beta sampler from alpha and beta parameters.

        Args:
            alpha (np.ndarray): The alpha parameters.
            beta (np.ndarray): The beta parameters.

        Returns:
            InverseCDFSamplerState: Sampler state.
        """
        return InverseCDFSamplerState(alpha=alpha, beta=beta)
