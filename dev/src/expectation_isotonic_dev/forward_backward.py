"""Exact posterior means for integer Beta shapes, without MCMC.

The posterior has density proportional to the product of u_i^(alpha_i - 1) (1 - u_i)^(beta_i - 1) over
u_1 <= ... <= u_n. With integer shapes it describes D = sum(alpha_i + beta_i - 1) independent uniforms, conditioned
only on how they are ordered: each u_i is one of them, with alpha_i - 1 of the others required below it and
beta_i - 1 above it. Such a condition says nothing about the values of the order statistics, so
E[u_i] = E[rank of u_i] / (D + 1), and only the ranks need to be computed.

Working along the positions, the state is m_i: how many of the uniforms belonging to positions 1..i lie below u_i.
A forward pass weights each state by the ways of reaching it and a backward pass by the ways of completing it.
Inserting the uniforms of a later position k scales the expected value of (rank + 1) by (m_k + 1) / (j + 1), where
j = m_k - (alpha_k - 1), so a second backward recursion carrying that factor yields the expected final rank.

All weights are nonnegative and kept as logarithms, so nothing cancels. Time and memory are O(n D).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

__all__ = ["posterior_mean"]


def posterior_mean(alpha: np.ndarray, beta: np.ndarray, *, increasing: bool = True) -> np.ndarray:
    """Compute the posterior mean of every position of the monotone Beta posterior.

    Args:
        alpha (np.ndarray): Integer-valued shape parameters of at least 1, of shape (n,).
        beta (np.ndarray): Integer-valued shape parameters of at least 1, of shape (n,).
        increasing (bool): Whether the positions are constrained to increase or to decrease.

    Returns:
        np.ndarray: The posterior means, of shape (n,).

    Raises:
        ValueError: If a shape parameter is not an integer of at least 1.
    """
    for shapes in (alpha, beta):
        if not np.all((shapes >= 1) & (shapes == np.round(shapes))):
            msg = "forward-backward needs integer shape parameters of at least 1"
            raise ValueError(msg)
    if not increasing:
        # Reversing the positions turns a decreasing constraint into an increasing one.
        return posterior_mean(alpha[::-1], beta[::-1])[::-1]

    below = np.rint(alpha).astype(np.int64) - 1
    above = np.rint(beta).astype(np.int64) - 1
    n = below.size
    # sizes[i] counts the uniforms belonging to the first i positions.
    sizes = np.concatenate(([0], np.cumsum(below + above + 1)))
    total = int(sizes[-1])
    log_factorial = gammaln(np.arange(total + 2) + 1.0)
    log_count = np.log(np.arange(1, total + 2))

    def log_scale(i: int) -> np.ndarray:
        """Log of C(d, j) / C(d + p + q, j + p) for j = 0..d, converting between Bernstein bases."""
        d, p, q = int(sizes[i]), int(below[i]), int(above[i])
        j = np.arange(d + 1)
        small = log_factorial[d] - log_factorial[j] - log_factorial[d - j]
        large = log_factorial[d + p + q] - log_factorial[j + p] - log_factorial[d - j + q]
        return np.asarray(small - large)

    forward = []
    message = np.zeros(1)
    for i in range(n):
        p, q = int(below[i]), int(above[i])
        state = message + log_scale(i)  # states m = p + j
        forward.append(state)
        padded = np.concatenate((np.full(p + 1, -np.inf), state, np.full(q, -np.inf)))
        message = np.logaddexp.accumulate(padded)
        message -= message[-1]

    mean = np.empty(n)
    # Indexed by m = 0..sizes[i + 1] - 1.
    ways = np.zeros(total)
    ranks = np.zeros(total)
    for i in range(n - 1, -1, -1):
        p, d = int(below[i]), int(sizes[i])
        m_plus_1 = log_count[p : p + d + 1]
        state = forward[i]
        mean[i] = np.exp(
            logsumexp(state + ranks[p : p + d + 1] + m_plus_1) - logsumexp(state + ways[p : p + d + 1])
        ) / (total + 1)
        if i == 0:
            break
        scale = log_scale(i)
        step_ways = scale + ways[p : p + d + 1]
        step_ranks = scale + ranks[p : p + d + 1] + m_plus_1 - log_count[: d + 1]
        ways = np.logaddexp.accumulate(step_ways[:0:-1])[::-1]
        ranks = np.logaddexp.accumulate(step_ranks[:0:-1])[::-1]
        shift = ways.max()
        ways -= shift
        ranks -= shift
    return mean
