"""Termination after a fixed number of draws per chain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from expectation_isotonic.termination.base import MCMCTerminationMethod

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np


@dataclass(frozen=True, slots=True)
class FixedDrawCount(MCMCTerminationMethod):
    """Request a single batch containing the configured number of draws per chain."""

    rounds: int = 1_000

    def period(self, n_params: int) -> int:
        """Check after the requested number of rounds."""
        del n_params
        return self.rounds

    def checker(self) -> Callable[[np.ndarray], bool]:
        """Stop after the first batch."""
        return lambda _draws: True
