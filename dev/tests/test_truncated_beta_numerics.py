"""Numerical characterization of truncated-beta sampling precision.

These are not tests of expectation_isotonic's public behavior; they document, deterministically and reproducibly,
two numerical phenomena that motivated design decisions in the Gibbs sampler and its inverse CDF strategy:

1. float32 loses meaningful resolution near the 0/1 boundary far sooner than float64, which is why Gibbs sampling
   is always done in float64 internally, regardless of the dtype X/y were fit with (see fit()'s docstring/comment
   in expectation_isotonic/main.py).
2. scipy.special.betainc's CDF can saturate to exactly 0.0 or 1.0 at realistic alpha/beta/interval magnitudes (not
   just adversarial ones), even in float64. When that happens, betaincinv at the saturated quantile answers "where
   does the *unbounded* distribution reach this quantile", which can land far outside the intended truncation
   interval [low, high] -- meaning naive inverse-CDF truncated sampling can silently violate the monotonicity
   constraint the sampler exists to enforce. This is why _inverse_cdf_truncated_beta clamps its result to [low, high]; see
   Forgejo issue #3 for the follow-up on alternative truncated-beta sampling.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, betaincinv

from expectation_isotonic.sampling.gibbs.truncated_beta.inverse_cdf import _inverse_cdf_truncated_beta


def test_float32_loses_resolution_near_unit_boundary_relative_to_float64() -> None:
    """float32 saturates to exactly 1.0 far sooner than float64, degrading truncated-beta sampling near boundaries."""
    delta = 1e-8
    assert np.float32(1.0) - np.float32(delta) == np.float32(1.0)
    assert np.float64(1.0) - np.float64(delta) != np.float64(1.0)


def test_betainc_cdf_saturates_at_realistic_alpha_beta_magnitudes() -> None:
    """The betainc CDF saturates to exactly 1.0 well within realistic alpha/beta/interval magnitudes.

    alpha=20, beta=1000 corresponds to a pool of roughly a thousand total sample weight; an interval width of 0.1
    is not a narrow, adversarially-tight truncation bound. This is a routine case, not an edge case.
    """
    alpha, beta = 20.0, 1000.0
    low, high = 0.0, 0.1

    assert betainc(alpha, beta, low) == 0.0
    assert betainc(alpha, beta, high) == 1.0  # saturated: the true tail probability is merely tiny, not exactly 0


def test_betaincinv_at_saturated_quantile_escapes_truncation_bounds() -> None:
    """Demonstrates the raw scipy round-trip (without _inverse_cdf_truncated_beta's clamp) escaping [low, high]."""
    alpha, beta = 20.0, 1000.0
    high = 0.1

    q_high = betainc(alpha, beta, high)
    unclamped = betaincinv(alpha, beta, q_high)

    assert unclamped > high


def test_inverse_cdf_truncated_beta_clamps_saturated_draws_into_bounds() -> None:
    """_inverse_cdf_truncated_beta's defensive clamp keeps its actual output within [low, high] despite CDF saturation.

    Without this clamp, the Gibbs sampler could silently violate the monotonicity constraint it exists to enforce.
    """
    alpha, beta = 20.0, 1000.0
    low, high = 0.0, 0.1
    rng = np.random.RandomState(0)

    for _ in range(1_000):
        sample = _inverse_cdf_truncated_beta(
            np.array([alpha]), np.array([beta]), np.array([low]), np.array([high]), rng
        )
        assert low <= sample[0] <= high
