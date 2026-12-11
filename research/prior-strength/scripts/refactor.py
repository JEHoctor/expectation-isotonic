from pathlib import Path

root = Path("src/expectation_isotonic/sampling/gibbs")


def swap(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


(root / "truncated_beta/base.py").write_text('''"""Abstract interfaces for truncated Beta sampling strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import RandomState


class TruncatedBetaSamplerState(ABC):
    """Sampler for a fixed set of shape parameters. Usually built by a TruncatedBetaSamplerMethod."""

    __slots__ = ()

    @abstractmethod
    def sample(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Draw once from each truncated Beta distribution.

        Position i, along the last axis, is distributed as Beta(alpha[i], beta[i]) truncated to [low, high], using the
        shape parameters given at build time. Leading axes, such as one over chains, hold further independent draws.

        Every returned value lies in the closed interval [low, high], whatever the floating-point difficulty.
        Implementations leave low and high unmodified.

        Args:
            low (np.ndarray): Lower truncation bounds, of shape (..., n_positions) with 0 <= low <= high.
            high (np.ndarray): Upper truncation bounds, of the same shape as low, with high <= 1.
            rng (RandomState): The random number generator.

        Returns:
            np.ndarray: The draws, of the same shape as low. Where low equals high, the draw is that value.
                n_positions may be zero.
        """


class TruncatedBetaSamplerMethod(ABC):
    """A strategy for sampling truncated Beta distributions.

    The strategy suits sampling where the alpha and beta shape parameters stay fixed while the truncation bounds
    change with every draw. Subclass IndependentTruncatedBetaSamplerMethod if groups have no precomputation to share.
    """

    __slots__ = ()

    @abstractmethod
    def build(self, *groups: tuple[np.ndarray, np.ndarray]) -> list[TruncatedBetaSamplerState]:
        """Build one sampler state for each group of shape parameters.

        Passing several groups in one call lets them share precomputation.

        Args:
            *groups (tuple[np.ndarray, np.ndarray]): (alpha, beta) pairs. Within a pair, both arrays have shape
                (n_positions,) with every element at least 1. n_positions may be zero and may differ between pairs.

        Returns:
            list[TruncatedBetaSamplerState]: One state per group, in the order given.
        """


class IndependentTruncatedBetaSamplerMethod(TruncatedBetaSamplerMethod):
    """A strategy that builds each group's sampler state on its own."""

    __slots__ = ()

    def build(self, *groups: tuple[np.ndarray, np.ndarray]) -> list[TruncatedBetaSamplerState]:
        """Build one sampler state for each (alpha, beta) group, in the order given."""
        return [self._build_single(alpha, beta) for alpha, beta in groups]

    @abstractmethod
    def _build_single(self, alpha: np.ndarray, beta: np.ndarray) -> TruncatedBetaSamplerState:
        """Build the sampler state for one group of shape parameters.

        Args:
            alpha (np.ndarray): The alpha parameters, of shape (n_positions,).
            beta (np.ndarray): The beta parameters, of shape (n_positions,).

        Returns:
            TruncatedBetaSamplerState: The sampler state.
        """
''')

inv = root / "truncated_beta/inverse_cdf.py"
head = inv.read_text().split("@dataclass")[0]
head = head.replace("    TruncatedBetaSamplerMethod,\n", "    IndependentTruncatedBetaSamplerMethod,\n")
inv.write_text(head + '''@dataclass(frozen=True, kw_only=True, slots=True)
class InverseCDFSamplerState(TruncatedBetaSamplerState):
    """Sampler state for an inverse CDF truncated Beta sampler."""

    alpha: np.ndarray
    beta: np.ndarray

    def sample(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        """Draw once from each truncated Beta distribution by inverting its CDF."""
        return _inverse_cdf_truncated_beta(self.alpha, self.beta, low, high, rng)


@dataclass(frozen=True, kw_only=True, slots=True)
class InverseCDFSampler(IndependentTruncatedBetaSamplerMethod):
    """Truncated Beta sampler using the inverse CDF method.

    Where floating point cannot resolve the probability mass of [low, high], draws stay within the bounds but may not
    follow the truncated distribution.
    """

    def _build_single(self, alpha: np.ndarray, beta: np.ndarray) -> InverseCDFSamplerState:
        return InverseCDFSamplerState(alpha=alpha, beta=beta)
''')

init = root / "truncated_beta/__init__.py"
swap(init, "base import (\n", "base import (\n    IndependentTruncatedBetaSamplerMethod,\n")
swap(init, '__all__ = ["InverseCDFSampler", "TruncatedBetaSamplerMethod", "TruncatedBetaSamplerState"]\n',
     '''__all__ = [
    "IndependentTruncatedBetaSamplerMethod",
    "InverseCDFSampler",
    "TruncatedBetaSamplerMethod",
    "TruncatedBetaSamplerState",
]
''')

main = root / "main.py"
swap(main, "    sampler: TruncatedBetaSamplerState\n",
     "    block_one: TruncatedBetaSamplerState  # positions 0, 2, 4, ...\n"
     "    block_two: TruncatedBetaSamplerState  # positions 1, 3, 5, ...\n")
swap(main, "self.sampler.sample_block_one(", "self.block_one.sample(")
swap(main, "self.sampler.sample_block_two(", "self.block_two.sample(")
swap(main, "        sampler = self.truncated_beta_sampler.build(alpha, beta)\n"
     "        return GibbsSamplerState(sampler=sampler, rng=rng, increasing=increasing)\n",
     "        block_one, block_two = self.truncated_beta_sampler.build(\n"
     "            (alpha[0::2], beta[0::2]), (alpha[1::2], beta[1::2])\n"
     "        )\n"
     "        return GibbsSamplerState(block_one=block_one, block_two=block_two, rng=rng, increasing=increasing)\n")

tests = Path("tests/test_gibbs_sampler.py")
text = tests.read_text()
start, end = text.index("class _RecordingState"), text.index('@pytest.mark.parametrize("increasing"')
text = text[:start] + '''class _RecordingState(TruncatedBetaSamplerState):
    def __init__(self, block: int, calls: list[tuple[int, np.ndarray, np.ndarray, RandomState]]) -> None:
        self.block = block
        self.calls = calls

    def sample(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray:
        self.calls.append((self.block, low.copy(), high.copy(), rng))
        return np.asarray((low + high) / 2)


class _RecordingMethod(TruncatedBetaSamplerMethod):
    def __init__(self) -> None:
        self.calls: list[tuple[int, np.ndarray, np.ndarray, RandomState]] = []

    def build(self, *groups: tuple[np.ndarray, np.ndarray]) -> list[TruncatedBetaSamplerState]:
        return [_RecordingState(block, self.calls) for block, _ in enumerate(groups, start=1)]


''' + text[end:]
a = text.index("    assert method.parameters is not None")
b = text.index("    draws = sampler.sample(initial, 1)")
text = text[:a] + text[b:]
text = text.replace("zip(\n        method.state.calls, expected, strict=True\n    )", "zip(method.calls, expected, strict=True)")
m = text.index('@pytest.mark.parametrize("method", [InverseCDFSampler()]')
text = text[:m] + '''@pytest.mark.parametrize("method", [InverseCDFSampler()], ids=["inverse-cdf"])
def test_truncated_beta_positions_use_their_own_shape_parameters(method: TruncatedBetaSamplerMethod) -> None:
    """Each position has the expected beta mean when truncation spans the full support."""
    alpha = np.array([1.0, 8.0, 2.0, 6.0, 3.0])
    beta = np.array([9.0, 2.0, 8.0, 4.0, 7.0])
    [state] = method.build((alpha, beta))
    draws = state.sample(np.zeros((10_000, 5)), np.ones((10_000, 5)), RandomState(42))
    np.testing.assert_allclose(draws.mean(axis=0), alpha / (alpha + beta), atol=0.015)
'''
tests.write_text(text)
