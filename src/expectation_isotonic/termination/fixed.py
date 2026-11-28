"""Termination after a fixed number of draws per chain."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

from expectation_isotonic.termination.base import MCMCTerminationMethod

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np


@dataclass(frozen=True, kw_only=True, slots=True)
class FixedDrawCount(MCMCTerminationMethod):
    """Stop after `rounds` draws per chain, checking every `batch_size` draws."""

    rounds: int
    batch_size: int

    def __post_init__(self) -> None:
        """Validate the total and the sampling period."""
        for name, value in (("rounds", self.rounds), ("batch_size", self.batch_size)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                msg = f"{name} must be a non-negative integer; got {value!r}"
                raise ValueError(msg)
        if self.rounds and not self.batch_size:
            msg = "batch_size must be positive when rounds is positive"
            raise ValueError(msg)

    def period(self, n_params: int) -> int:
        """Check after the requested number of rounds."""
        del n_params
        return self.batch_size

    def checker(self) -> Callable[[np.ndarray], bool]:
        """Create a fresh counter of draws per chain."""
        rounds_seen = 0

        def check(draws: np.ndarray) -> bool:
            nonlocal rounds_seen
            rounds_seen += int(draws.shape[1])
            return rounds_seen >= self.rounds

        return check
