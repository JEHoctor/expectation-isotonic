"""Truncated Beta sampling by Bernstein mixture decomposition, for small shape parameters.

On [low, high], write x = low + (high - low) y. With m = alpha - 1 and n = beta - 1 whole numbers, the binomial theorem
expands the unnormalized density x^m (1 - x)^n into a mixture of Beta(d0 + 1, d2 + 1) densities in y, one for each pair
0 <= d0 <= m, 0 <= d2 <= n. Every mixture weight is positive,

    low^(m - d0) (1 - high)^(n - d2) (high - low)^(1 + d0 + d2) / ((m - d0)! (n - d2)! (1 + d0 + d2)!),

so the draw needs no CDF and no cancellation: pick a component, then draw an untruncated Beta. Truncated Beta(1, 2) is
a mixture of a uniform and a Beta(1, 2), for example.

Fractional shapes use the whole-number parts as a proposal and accept with probability
(x / high)^frac(alpha) ((1 - x) / (1 - low))^frac(beta), which is at most 1 on [low, high].

The work per draw grows with the number of components, (floor(alpha)) (floor(beta)), so positions with more than
max_components components, and fractional draws still rejected after max_rejection_rounds rounds, fall back to the
inverse CDF sampler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import gammaln, xlogy

from expectation_isotonic.sampling.gibbs.truncated_beta import (
    IndependentTruncatedBetaSamplerMethod,
    InverseCDFSampler,
    TruncatedBetaSamplerState,
)

if TYPE_CHECKING:
    from numpy.random import RandomState


@dataclass(frozen=True, kw_only=True, slots=True)
class BernsteinSamplerState(TruncatedBetaSamplerState):
    """Sampler state for one group of shape parameters.

    Attributes:
        alpha (np.ndarray): The alpha parameters, of shape (n_positions,).
        beta (np.ndarray): The beta parameters, of shape (n_positions,).
        mixture (np.ndarray): Which positions are sampled by decomposition; the rest use the inverse CDF.
        m (np.ndarray): floor(alpha) - 1 at the mixture positions.
        n (np.ndarray): floor(beta) - 1 at the mixture positions.
        d0 (np.ndarray): Component indices of the mixture positions, of shape (n_mixture, n_components).
        d2 (np.ndarray): Component indices, of the same shape as d0.
        log_constant (np.ndarray): Log factorial part of each component weight, with -inf in the padding.
        max_rejection_rounds (int): Rejection rounds before fractional draws fall back to the inverse CDF.
    """

    alpha: np.ndarray
    beta: np.ndarray
    mixture: np.ndarray
    m: np.ndarray
    n: np.ndarray
    d0: np.ndarray
    d2: np.ndarray
    log_constant: np.ndarray
    max_rejection_rounds: int

    def sample(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Draw once from each truncated Beta distribution."""
        draws = np.empty(low.shape)
        other = ~self.mixture
        draws[..., other] = _inverse_cdf(self.alpha[other], self.beta[other], low[..., other], high[..., other], rng)
        if not self.mixture.any():
            return draws
        low_m, high_m = low[..., self.mixture], high[..., self.mixture]
        alpha, beta = self.alpha[self.mixture], self.beta[self.mixture]
        fraction_alpha, fraction_beta = alpha - np.floor(alpha), beta - np.floor(beta)
        accepted = low_m == high_m
        mixture_draws = low_m.astype(float)
        for _ in range(self.max_rejection_rounds):
            if accepted.all():
                break
            proposal = self._sample_whole(low_m, high_m, rng)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_ratio = xlogy(fraction_alpha, proposal / high_m) + xlogy(
                    fraction_beta, (1 - proposal) / (1 - low_m)
                )
            keep = ~accepted & (np.log(rng.uniform(size=low_m.shape)) < log_ratio)
            mixture_draws[keep] = proposal[keep]
            accepted |= keep
        if not accepted.all():
            # Rare: rejected every round. Draw these from the inverse CDF.
            shape_index = np.broadcast_to(np.arange(alpha.size), low_m.shape)[~accepted]
            mixture_draws[~accepted] = _inverse_cdf(
                alpha[shape_index], beta[shape_index], low_m[~accepted], high_m[~accepted], rng
            )
        draws[..., self.mixture] = mixture_draws
        return draws

    def _sample_whole(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Draw from Beta(floor(alpha), floor(beta)) truncated to [low, high] at the mixture positions."""
        lo, hi = low[..., None], high[..., None]
        log_weight = (
            self.log_constant
            + xlogy(self.m[:, None] - self.d0, lo)
            + xlogy(self.n[:, None] - self.d2, 1 - hi)
            + xlogy(1 + self.d0 + self.d2, hi - lo)
        )
        # Where low equals high every weight is zero, and any component gives the right draw.
        log_weight = np.where(np.isneginf(log_weight).all(axis=-1, keepdims=True), self.log_constant, log_weight)
        weight = np.exp(log_weight - log_weight.max(axis=-1, keepdims=True))
        cumulative = np.cumsum(weight, axis=-1)
        target = rng.uniform(size=low.shape)[..., None] * cumulative[..., -1:]
        component = np.minimum((cumulative < target).sum(axis=-1, keepdims=True), weight.shape[-1] - 1)
        d0 = np.take_along_axis(np.broadcast_to(self.d0, weight.shape), component, axis=-1)[..., 0]
        d2 = np.take_along_axis(np.broadcast_to(self.d2, weight.shape), component, axis=-1)[..., 0]
        y = rng.beta(d0 + 1.0, d2 + 1.0)
        return np.asarray(np.clip(low + (high - low) * y, low, high))


def _inverse_cdf(
    alpha: np.ndarray, beta: np.ndarray, low: np.ndarray, high: np.ndarray, rng: RandomState
) -> np.ndarray:
    [state] = InverseCDFSampler().build((alpha, beta))
    return np.asarray(state.sample(low, high, rng))


@dataclass(frozen=True, kw_only=True, slots=True)
class BernsteinSampler(IndependentTruncatedBetaSamplerMethod):
    """Truncated Beta sampler by Bernstein mixture decomposition, with the inverse CDF for large shapes.

    Attributes:
        max_components (int): The most mixture components, floor(alpha) floor(beta), a position may have and still be
            sampled by decomposition. Defaults to 64.
        max_rejection_rounds (int): Rejection rounds for fractional shapes before falling back to the inverse CDF.
            Defaults to 50.
    """

    max_components: int = 64
    max_rejection_rounds: int = 50

    def _build_single(self, alpha: np.ndarray, beta: np.ndarray) -> BernsteinSamplerState:
        mixture = np.floor(alpha) * np.floor(beta) <= self.max_components
        m = np.floor(alpha[mixture]).astype(int) - 1
        n = np.floor(beta[mixture]).astype(int) - 1
        n_components = int(((m + 1) * (n + 1)).max()) if mixture.any() else 1
        d0 = np.zeros((m.size, n_components), dtype=int)
        d2 = np.zeros((m.size, n_components), dtype=int)
        log_constant = np.full((m.size, n_components), -np.inf)
        for row, (m_i, n_i) in enumerate(zip(m, n, strict=True)):
            component_d0, component_d2 = np.divmod(np.arange((m_i + 1) * (n_i + 1)), n_i + 1)
            size = component_d0.size
            d0[row, :size], d2[row, :size] = component_d0, component_d2
            log_constant[row, :size] = -(
                gammaln(m_i - component_d0 + 1)
                + gammaln(n_i - component_d2 + 1)
                + gammaln(component_d0 + component_d2 + 2)
            )
        return BernsteinSamplerState(
            alpha=alpha,
            beta=beta,
            mixture=mixture,
            m=m,
            n=n,
            d0=d0,
            d2=d2,
            log_constant=log_constant,
            max_rejection_rounds=self.max_rejection_rounds,
        )
