"""Tests for exact forward-backward posterior means."""

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from expectation_isotonic_dev.forward_backward import posterior_mean


def _normalizer(alpha: list[int], beta: list[int]) -> float:
    """Integrate the increasing posterior's density one position at a time, using exact polynomial arithmetic."""
    mass = Polynomial([1.0])
    for a, b in zip(alpha, beta, strict=True):
        density = Polynomial([0.0, 1.0]) ** (a - 1) * Polynomial([1.0, -1.0]) ** (b - 1)
        mass = (mass * density).integ(lbnd=0.0)
    return float(mass(1.0))


def _reference_mean(alpha: list[int], beta: list[int]) -> list[float]:
    """E[u_i] is the normalizer with alpha_i raised by one, divided by the normalizer."""
    raised = [[a + (i == j) for j, a in enumerate(alpha)] for i in range(len(alpha))]
    return [_normalizer(shapes, beta) / _normalizer(alpha, beta) for shapes in raised]


@pytest.mark.parametrize(
    ("alpha", "beta"),
    [
        ([3], [5]),
        ([1, 1], [1, 1]),
        ([2, 1], [1, 2]),
        ([1, 2, 1, 2], [2, 1, 2, 1]),
        ([4, 1, 3, 2, 1], [1, 5, 2, 2, 3]),
    ],
)
def test_matches_exact_polynomial_integration(alpha: list[int], beta: list[int]) -> None:
    """The rank recursion agrees with direct integration of the density."""
    result = posterior_mean(np.array(alpha, dtype=float), np.array(beta, dtype=float))

    np.testing.assert_allclose(result, _reference_mean(alpha, beta), rtol=1e-9)


def test_decreasing_is_the_mirror_of_increasing() -> None:
    """Reversing the positions swaps the direction of the constraint."""
    alpha, beta = np.array([4.0, 1.0, 3.0]), np.array([1.0, 5.0, 2.0])

    np.testing.assert_allclose(
        posterior_mean(alpha, beta, increasing=False), posterior_mean(alpha[::-1], beta[::-1])[::-1]
    )


def test_large_problems_stay_finite_ordered_and_inside_the_unit_interval() -> None:
    """Weights far outside the floating-point range are handled in log space."""
    y = (np.arange(1_500) >= 750).astype(float)

    result = posterior_mean(1 + y, 2 - y)

    assert np.all((result > 0) & (result < 1))
    assert np.all(np.diff(result) > 0)


@pytest.mark.parametrize("bad", [0.0, 1.5, np.nan])
def test_non_integer_shapes_are_rejected(bad: float) -> None:
    """Only integer shapes have this representation."""
    with pytest.raises(ValueError, match="integer shape parameters"):
        posterior_mean(np.array([bad]), np.array([1.0]))
