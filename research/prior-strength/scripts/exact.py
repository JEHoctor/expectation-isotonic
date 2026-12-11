"""Grid forward-backward posterior mean for the increasing monotone Beta posterior (log space)."""

import numpy as np


def grid(n_cells):
    edges = (1 - np.cos(np.linspace(0, np.pi, n_cells + 1))) / 2
    return (edges[1:] + edges[:-1]) / 2, np.diff(edges)


def posterior_mean(alpha, beta, n_cells=4000):
    x, dx = grid(n_cells)
    logx, log1mx, logdx = np.log(x), np.log1p(-x), np.log(dx)
    n = len(alpha)

    def logf(i):
        return (alpha[i] - 1) * logx + (beta[i] - 1) * log1mx + logdx

    # fwd[i](x): log mass of positions < i lying at or below position i = x
    fwd = np.empty((n, n_cells), dtype=np.float64)
    msg = np.zeros(n_cells)
    for i in range(n):
        fwd[i] = msg
        msg = np.logaddexp.accumulate(msg + logf(i))
        msg -= msg[-1]
    mean = np.empty(n)
    msg = np.zeros(n_cells)  # mass of positions > i lying at or above position i = x
    for i in range(n - 1, -1, -1):
        m = fwd[i] + msg + logf(i)
        w = np.exp(m - m.max())
        mean[i] = w @ x / w.sum()
        msg = np.logaddexp.accumulate((msg + logf(i))[::-1])[::-1]
        msg -= msg[0]
    return mean
