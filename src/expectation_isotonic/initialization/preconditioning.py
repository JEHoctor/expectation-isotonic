"""Initialization from a preconditioned isotonic fit."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from expectation_isotonic.initialization.base import MCMCInitializationMethod

if TYPE_CHECKING:
    from numpy.random import RandomState

    from expectation_isotonic.isotonic import IsotonicRegressionResult


def _precondition(y: np.ndarray, blocks: np.ndarray, *, strength: float) -> np.ndarray:
    """Convert flat runs to increasing runs to separate the parameters off the constraints.

    The strength of the preconditioning is the fraction of each jump in the input that is removed. A value of 2/3
    means that 1/3 of each jump goes into the slope of the pool on the left, 1/3 into the pool on the right, and 1/3
    remains.

    blocks gives the pool boundaries directly (as returned by scipy.optimize.isotonic_regression's OptimizeResult),
    so this no longer needs to rediscover flat runs itself by scanning y for jumps.

    Args:
        y (np.ndarray): Dependent variable.
        blocks (np.ndarray): Pool boundary indices, length n_blocks + 1; block k spans y[blocks[k]:blocks[k + 1]].
        strength (float): The strength of the preconditioning. Must be between 0 and 1.

    Returns:
        np.ndarray: The preconditioned y.
    """
    half_strength = 0.5 * strength
    y_out = y.copy()
    # blocks holds n_blocks + 1 fence posts (block k spans blocks[k]:blocks[k + 1]), not one entry per block.
    n_blocks = len(blocks) - 1
    values = y[blocks[:-1]]
    for k in range(n_blocks):
        start, end = blocks[k], blocks[k + 1]
        current = values[k]
        old = values[k - 1] if k > 0 else current
        new = values[k + 1] if k < n_blocks - 1 else current
        left = (old - current) * half_strength
        right = (new - current) * half_strength
        y_out[start:end] += np.linspace(left, right, end - start)
    return y_out


@dataclass(frozen=True, kw_only=True, slots=True)
class LinearPreconditioningInitialization(MCMCInitializationMethod):
    """Initialize each chain from the same linear ramp through the isotonic pools."""

    strength: float = 2 / 3

    def __post_init__(self) -> None:
        """Validate the ramp strength."""
        if isinstance(self.strength, bool) or not isinstance(self.strength, Real) or not 0 <= self.strength <= 1:
            msg = f"strength must be a real number in [0, 1]; got {self.strength!r}"
            raise ValueError(msg)

    def initialize(self, n: int, isotonic_result: IsotonicRegressionResult, rng: RandomState) -> np.ndarray:
        """Repeat the linearly preconditioned fit once per chain."""
        del rng
        seed = _precondition(isotonic_result.x, isotonic_result.blocks, strength=self.strength)
        return np.repeat(seed[None, :], n, axis=0)
