"""Posterior means on the monotone cone by forward-backward over a piecewise-polynomial grid in logit space.

Model: u_1 <= ... <= u_n, prior density prod g(z_i) on z_i = logit(u_i) restricted to the ordering, likelihood
prod u_i^s_i (1 - u_i)^f_i (s, f any nonnegative reals).

Messages are stored as logarithms at Q Gauss-Legendre nodes on each panel. A cumulative integral exponentiates
each panel relative to its own maximum, applies the exact integral of the degree Q-1 interpolant (a spectral
integration matrix), and combines panels with a log-domain cumulative sum, so nothing underflows and the error
falls like (panel width)^Q. Panels have equal prior mass, about 1/n each, because the one-sided messages vary on
that scale; a coarse floor on logit width covers regions the prior hardly reaches.

Each position is confined to a window of panels holding all but a negligible part of its posterior mass, found by
a cheaper pass on coarser panels. Confining u_i to a set of posterior mass 1 - eps changes the posterior by at
most eps in total variation, so the windows cost at most n * eps; the fine pass checks its own window edges.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre


def _matrices(q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, w = legendre.leggauss(q)
    coef = np.linalg.inv(legendre.legvander(x, q - 1))  # column k: Legendre coefficients of l_k
    a = np.empty((q, q))
    for k in range(q):
        a[:, k] = legendre.legval(x, legendre.legint(coef[:, k], lbnd=-1))
    return x, w, a  # a[q, k] = integral of l_k from -1 to x_q


def make_edges(log_prior, n: int, *, per_panel: float, coarse: float, zmax: float) -> np.ndarray:
    """Panel edges: equal prior mass of per_panel / n each, plus a uniform logit grid of spacing coarse."""
    z = np.linspace(-zmax, zmax, 400_001)
    lg = log_prior(z)
    d = np.exp(lg - lg.max())
    cdf = np.concatenate(([0.0], np.cumsum((d[1:] + d[:-1]) / 2)))
    cdf /= cdf[-1]
    m = max(1, int(np.ceil(n / per_panel)))
    inner = np.interp(np.linspace(0, 1, m + 1)[1:-1], cdf, z)
    edges = np.unique(np.concatenate((inner, np.arange(-zmax, zmax + coarse / 2, coarse))))
    keep = np.concatenate(([True], np.diff(edges) > 1e-9))
    return edges[keep]


class Grid:
    def __init__(self, edges: np.ndarray, q: int) -> None:
        x, w, a = _matrices(q)
        half = np.diff(edges) / 2
        mid = (edges[1:] + edges[:-1]) / 2
        self.edges = edges
        self.z = mid[:, None] + half[:, None] * x[None, :]  # (M, Q)
        self.log_half = np.log(half)
        self.log_weights = self.log_half[:, None] + np.log(w)[None, :]
        self.w = w
        self.below = a.T.copy()  # r @ below * half: integral from the panel's left end to each node
        self.above = (w[None, :] - a).T.copy()  # ... from each node to the panel's right end
        self.log_u = -np.logaddexp(0, -self.z)
        self.log_v = -np.logaddexp(0, self.z)
        self.u = np.exp(self.log_u)

    def cum(self, lv: np.ndarray, lo: int, *, reverse: bool) -> tuple[np.ndarray, float]:
        """Log cumulative integral of exp(lv) (panels lo..lo+len) from the left (or right); also the log total."""
        hs = self.log_half[lo : lo + lv.shape[0]]
        peak = lv.max(1)
        peak = np.where(np.isfinite(peak), peak, 0.0)
        r = np.exp(lv - peak[:, None])
        with np.errstate(divide="ignore"):
            part = np.log(np.maximum(r @ (self.above if reverse else self.below), 0.0)) + (hs + peak)[:, None]
            total = np.log(r @ self.w) + hs + peak
        if reverse:
            acc = np.logaddexp.accumulate(total[::-1])[::-1]
            offset = np.concatenate((acc[1:], [-np.inf]))
            whole = acc[0]
        else:
            acc = np.logaddexp.accumulate(total)
            offset = np.concatenate(([-np.inf], acc[:-1]))
            whole = acc[-1]
        return np.logaddexp(offset[:, None], part), whole


def _sweep(s, f, log_base, g: Grid, lo: np.ndarray, hi: np.ndarray):
    """Forward-backward with position i confined to panels lo[i]:hi[i] (lo, hi nondecreasing).

    Returns posterior means and, per position, the log posterior mass of each panel in its window (normalized to
    max 0).
    """
    n = s.size

    def log_factor(i: int) -> np.ndarray:
        a, b = lo[i], hi[i]
        return log_base[a:b] + s[i] * g.log_u[a:b] + f[i] * g.log_v[a:b]

    fwd = []
    incoming = np.zeros((hi[0] - lo[0], g.z.shape[1]))
    for i in range(n):
        a = log_factor(i) + incoming
        a -= a.max()
        fwd.append(a)
        if i + 1 == n:
            break
        c, whole = g.cum(a, lo[i], reverse=False)
        # Window i+1 starts at or after lo[i]; beyond hi[i] the integral is the whole.
        nxt = np.full((hi[i + 1] - lo[i + 1], g.z.shape[1]), whole)
        k = min(hi[i], hi[i + 1]) - lo[i + 1]
        if k > 0:
            nxt[:k] = c[lo[i + 1] - lo[i] : lo[i + 1] - lo[i] + k]
        incoming = nxt

    mean = np.empty(n)
    panel_mass = []
    back = np.zeros((hi[-1] - lo[-1], g.z.shape[1]))
    for i in range(n - 1, -1, -1):
        lp = fwd[i] + back + g.log_weights[lo[i] : hi[i]]
        m = lp.max()
        p = np.exp(lp - m)
        mean[i] = (p * g.u[lo[i] : hi[i]]).sum() / p.sum()
        pm = p.sum(1)
        panel_mass.append(np.log(pm / pm.max()))
        if i == 0:
            break
        c, whole = g.cum(log_factor(i) + back, lo[i], reverse=True)
        # Window i-1 ends at or before hi[i]; before lo[i] the integral is the whole.
        prv = np.full((hi[i - 1] - lo[i - 1], g.z.shape[1]), whole)
        k0 = lo[i] - lo[i - 1]
        if hi[i - 1] > lo[i]:
            prv[k0:] = c[: hi[i - 1] - lo[i]]
        back = prv - prv.max()
        fwd[i] = None
    return mean, panel_mass[::-1]


def _windows(g: Grid, panel_mass, lo, finer: Grid, threshold: float, pad_lo: np.ndarray, pad_hi: np.ndarray):
    """Fine-grid windows covering every coarse panel whose log mass exceeds -threshold, padded by pad_lo / pad_hi
    fine panels per position and made monotone."""
    n = len(panel_mass)
    zl = np.empty(n)
    zh = np.empty(n)
    for i, pm in enumerate(panel_mass):
        idx = np.flatnonzero(pm > -threshold)
        zl[i] = g.edges[lo[i] + idx[0]]
        zh[i] = g.edges[lo[i] + idx[-1] + 1]
    flo = np.maximum(np.searchsorted(finer.edges, zl, side="right") - 1 - pad_lo, 0)
    fhi = np.minimum(np.searchsorted(finer.edges, zh, side="left") + pad_hi, finer.z.shape[0])
    flo = np.minimum.accumulate(flo[::-1])[::-1]
    fhi = np.maximum.accumulate(fhi)
    return flo, fhi


def posterior_mean(s, f, log_prior, *, increasing: bool = True, q: int = 10, per_panel: float = 3.0,
                   coarse: float = 0.5, zmax: float = 40.0, threshold: float = 30.0, pad: int = 8, rough_per_panel: float = 12.0, check: float = 25.0,
                   windowed: bool = True,
                   return_info: bool = False):
    """Posterior means of u_i. log_prior: callable z -> log g(z), g need not be normalized."""
    s = np.asarray(s, dtype=float)
    f = np.asarray(f, dtype=float)
    if not increasing:
        out = posterior_mean(s[::-1], f[::-1], log_prior, q=q, per_panel=per_panel, coarse=coarse, zmax=zmax,
                             threshold=threshold, pad=pad, rough_per_panel=rough_per_panel, check=check, windowed=windowed, return_info=return_info)
        return (out[0][::-1], out[1]) if return_info else out[::-1]
    n = s.size
    fine = Grid(make_edges(log_prior, n, per_panel=per_panel, coarse=coarse, zmax=zmax), q)
    m_fine = fine.z.shape[0]
    log_base = log_prior(fine.z)
    windowed = windowed and n > 50
    if windowed:
        rough = Grid(make_edges(log_prior, n, per_panel=rough_per_panel, coarse=coarse, zmax=zmax), 8)
        rlo = np.zeros(n, dtype=np.int64)
        _, rough_mass = _sweep(s, f, log_prior(rough.z), rough, rlo, np.full(n, rough.z.shape[0], dtype=np.int64))
        pad_lo = np.full(n, pad, dtype=np.int64)
        pad_hi = np.full(n, pad, dtype=np.int64)
    attempts = 0
    while True:
        attempts += 1
        if attempts == 1:
            if windowed:
                lo, hi = _windows(rough, rough_mass, rlo, fine, threshold, pad_lo, pad_hi)
            else:
                lo, hi = np.zeros(n, dtype=np.int64), np.full(n, m_fine, dtype=np.int64)
        mean, pm = _sweep(s, f, log_base, fine, lo, hi)
        # Log mass of each window's end panels, where they are not the grid's ends: should be far below 0.
        low_edge = np.array([p[0] if a > 0 else -np.inf for p, a in zip(pm, lo)])
        high_edge = np.array([p[-1] if b < m_fine else -np.inf for p, b in zip(pm, hi)])
        edge = max(low_edge.max(), high_edge.max())
        if edge < -check or not windowed:
            break
        if attempts == 6:
            windowed = False
            lo, hi = np.zeros(n, dtype=np.int64), np.full(n, m_fine, dtype=np.int64)
        else:
            lo, hi = _adjust(pm, lo, hi, fine.edges, check)
    if return_info:
        return mean, {"edge_log_mass": float(edge), "mean_window": float(np.mean(hi - lo)), "panels": m_fine,
                      "attempts": attempts}
    return mean


def _adjust(pm, lo, hi, edges, check):
    """Move each window's ends so their end panels hold log mass about -(check + 15).

    An end above -(check + 5) is extended by extrapolating the log density (per unit logit, so that irregular
    panel widths do not matter) linearly over its last few panels. Windows only grow: the order constraint couples
    neighbours, so trimming one window moves its neighbours' tails and the adjustment would not settle.
    """
    target, extend = check + 15.0, check + 5.0
    m = edges.size - 1
    width = np.diff(edges)
    centre = (edges[1:] + edges[:-1]) / 2
    lo = lo.copy()
    hi = hi.copy()
    for i, p in enumerate(pm):
        k = min(4, p.size)
        if lo[i] > 0 and p[0] > -extend:
            idx = np.arange(lo[i], lo[i] + k)
            d = p[:k] - np.log(width[idx])
            slope = max((d[-1] - d[0]) / (centre[idx[-1]] - centre[idx[0]]), 0.2) if k > 1 else 0.2
            z = edges[lo[i]] - (target + p[0]) / slope
            lo[i] = max(0, min(lo[i] - 1, np.searchsorted(edges, z, side="right") - 1))
        if hi[i] < m and p[-1] > -extend:
            idx = np.arange(hi[i] - k, hi[i])
            d = p[-k:] - np.log(width[idx])
            slope = max((d[0] - d[-1]) / (centre[idx[-1]] - centre[idx[0]]), 0.2) if k > 1 else 0.2
            z = edges[hi[i]] + (target + p[-1]) / slope
            hi[i] = min(m, max(hi[i] + 1, np.searchsorted(edges, z, side="left")))
    return np.minimum.accumulate(lo[::-1])[::-1], np.maximum.accumulate(hi)


def log_uniform(z):
    """Uniform prior on u, as a density in logit space."""
    return -np.logaddexp(0, -z) - np.logaddexp(0, z)


def log_kde(centres, h):
    """Gaussian kernel density estimate in logit space (centres rounded to 1e-3 and counted)."""
    cs, cnt = np.unique(np.round(centres, 3), return_counts=True)
    lc = np.log(cnt)

    def lg(z):
        flat = z.reshape(-1)
        out = np.empty_like(flat)
        for a in range(0, flat.size, 4096):
            k = -0.5 * ((flat[a : a + 4096, None] - cs[None, :]) / h) ** 2 + lc[None, :]
            m = k.max(1)
            out[a : a + 4096] = m + np.log(np.exp(k - m[:, None]).sum(1))
        return out.reshape(z.shape)

    return lg
