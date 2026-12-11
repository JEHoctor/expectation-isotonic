"""Tests for posterior means on the spectral grid."""

import numpy as np
import pytest
from scipy import integrate

from expectation_isotonic_dev.forward_backward import posterior_mean as exact_posterior_mean
from expectation_isotonic_dev.grid_forward_backward import log_kde_prior, log_uniform_prior, posterior_mean


@pytest.mark.parametrize(
    ("alpha", "beta"),
    [
        ([3], [5]),
        ([1, 2, 1, 2], [2, 1, 2, 1]),
        ([4, 1, 3, 2, 1], [1, 5, 2, 2, 3]),
        ([1] * 30 + [2] * 30, [2] * 30 + [1] * 30),
    ],
)
def test_matches_the_exact_method_under_the_uniform_prior(alpha: list[int], beta: list[int]) -> None:
    """With integer counts and the uniform prior, the exact rank recursion is a reference."""
    a, b = np.array(alpha, dtype=float), np.array(beta, dtype=float)

    np.testing.assert_allclose(posterior_mean(a - 1, b - 1), exact_posterior_mean(a, b), atol=1e-9)


def test_many_positions_match_the_exact_method() -> None:
    """Hundreds of positions, where one-sided messages are steep and span far beyond the floating-point range."""
    y = (np.arange(400) % 3 == 0).astype(float) * (np.arange(400) > 100)

    np.testing.assert_allclose(posterior_mean(y, 1 - y), exact_posterior_mean(1 + y, 2 - y), atol=1e-9)


def test_without_data_the_means_are_the_uniform_order_statistics() -> None:
    """u_i is then the i-th of n sorted uniforms, with mean i / (n + 1)."""
    n = 50

    np.testing.assert_allclose(posterior_mean(np.zeros(n), np.zeros(n)), np.arange(1, n + 1) / (n + 1), atol=1e-10)


def test_fractional_counts_match_direct_integration() -> None:
    """Two positions with non-integer counts, against two-dimensional quadrature in u."""
    s, f = np.array([0.5, 2.3]), np.array([1.7, 0.2])

    def density(u2: float, u1: float, power: int) -> float:
        return float(u1**power * u1 ** s[0] * (1 - u1) ** f[0] * u2 ** s[1] * (1 - u2) ** f[1])

    def moment(power: int) -> float:
        return integrate.dblquad(lambda u2, u1: density(u2, u1, power), 0, 1, lambda u1: u1, 1, epsabs=1e-13)[0]

    np.testing.assert_allclose(posterior_mean(s, f)[0], moment(1) / moment(0), rtol=1e-8)


def test_decreasing_is_the_mirror_of_increasing() -> None:
    """Reversing the positions swaps the direction of the constraint."""
    s, f = np.array([3.0, 0.0, 2.0, 1.0]), np.array([0.0, 4.0, 1.0, 1.0])

    np.testing.assert_allclose(posterior_mean(s, f, increasing=False), posterior_mean(s[::-1], f[::-1])[::-1])


def test_a_narrow_prior_pulls_every_position_toward_it() -> None:
    """A kernel density prior concentrated at logit 0 keeps the means near one half despite the data."""
    s, f = np.array([0.0, 0.0, 3.0]), np.array([3.0, 0.0, 0.0])
    prior = log_kde_prior(np.zeros(5), 0.05)

    result = posterior_mean(s, f, prior)

    assert np.all(np.abs(result - 0.5) < 0.05)
    assert np.all(np.diff(result) > 0)


def test_kde_prior_is_a_log_sum_of_gaussian_kernels() -> None:
    """Up to an additive constant. The centres lie on the lattice they are rounded to (a hundredth of the bandwidth)."""
    centres, bandwidth = np.array([-1.0, 0.5, 0.5, 2.0]), 0.5
    z = np.array([-30.0, -1.0, 0.0, 3.0, 25.0])
    direct = np.log(np.exp(-0.5 * ((z[:, None] - centres) / bandwidth) ** 2).sum(axis=1)[1:4])

    result = log_kde_prior(centres, bandwidth)(z)

    np.testing.assert_allclose(result[1:4] - result[2], direct - direct[1], atol=1e-12)
    np.testing.assert_allclose(result[0], -0.5 * ((-30.0 + 1.0) / bandwidth) ** 2, rtol=1e-9)


def test_uniform_prior_is_the_logistic_density() -> None:
    """The logit of a uniform variable has density e^z / (1 + e^z)^2."""
    z = np.array([-5.0, 0.0, 2.0])

    np.testing.assert_allclose(np.exp(log_uniform_prior(z)), np.exp(z) / (1 + np.exp(z)) ** 2)
