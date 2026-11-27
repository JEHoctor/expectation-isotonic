"""Conventional isotonic regression and its pooled log loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import optimize
from scipy.special import entr

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True, kw_only=True, slots=True)
class IsotonicRegressionResult:
    """The result of a conventional isotonic regression with data in [0, 1] and log loss considered canonical."""

    x: NDArray[np.float64]
    weights: NDArray[np.float64]
    blocks: NDArray[np.int64]
    log_loss: float
    total_log_loss: float


def _pool_log_loss(result: optimize.OptimizeResult) -> tuple[float, float]:
    """Total and weight-normalized log loss computed from an isotonic fit's pools.

    Equivalent to binary cross-entropy -(y_true * log(p) + (1 - y_true) * log(1 - p)), summed over the original
    per-sample data with p read from the isotonic fit at each sample's pool, but computed directly from the fit's own
    pools, without expanding back to per-sample resolution.

    A pool scored against its own data is scored against its own mean, so its contribution is just the pool's weight
    times the binary entropy of its probability -- which is what this computes. Both boundary cases (a pool that is
    entirely 0, or entirely 1) therefore land as an *exact* entr(0) = 0: a pool can only be "surprised" by its own
    data when 0 < p < 1, where log() is well-defined, so unlike a naive elementwise log loss this needs no
    [eps, 1 - eps] clipping. Each term is also non-negative by construction, so rounding cannot sum to a
    (meaningless) negative total.

    The pool probabilities and weights are read straight off the OptimizeResult -- PAVA already computed both while
    solving, so there is nothing to recompute here.

    Args:
        result (optimize.OptimizeResult): A SciPy isotonic fit with fitted values clamped to [0, 1].
            An unclamped pool probability above 1 would give a NaN entropy term.

    Returns:
        unnormalized (float): Total (unnormalized) log loss.
        normalized (float): Log loss normalized by the total weight.
    """
    # result.blocks holds n_blocks + 1 fence posts, so x[blocks[:-1]] takes each pool's probability once; the
    # per-pool weights in result.weights already line up with it.
    p = result.x[result.blocks[:-1]]
    unnormalized = float(np.sum(result.weights * (entr(p) + entr(1.0 - p))))
    normalized = unnormalized / float(np.sum(result.weights))
    return unnormalized, normalized


def _isotonic_regression(y: np.ndarray, weights: np.ndarray, *, increasing: bool) -> IsotonicRegressionResult:
    """Wraps scipy.optimize.isotonic_regression with a defensive clamp of the fitted values to [0, 1].

    scipy's isotonic solution is mathematically guaranteed to lie within [min(y), max(y)] -- and thus, since y here
    is already validated/clamped to [0, 1] (see fit(), _make_unique) -- within [0, 1]. But PAVA's own running-sum
    pooling can drift a few ULPs outside that range under floating-point rounding, the same class of issue
    _make_unique's y_out clamp guards against; scipy itself performs no such clamping. This guards against that
    rounding.
    """
    result = optimize.isotonic_regression(y, weights=weights, increasing=increasing)
    np.clip(result.x, 0.0, 1.0, out=result.x)
    total_log_loss, log_loss = _pool_log_loss(result)
    return IsotonicRegressionResult(
        x=result.x, weights=result.weights, blocks=result.blocks, log_loss=log_loss, total_log_loss=total_log_loss
    )
