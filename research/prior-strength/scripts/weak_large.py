"""Two monotone priors whose strength does not grow with n, on one position per unique score (no pooling).

dp:   increments u_i - u_{i-1} ~ Dirichlet(a, ..., a) with a = c / (n + 1)  (uniform prior is a = 1)
jump: u_i = u_{i-1} with probability 1 - c/n, else uniform on (u_{i-1}, 1)
"""
import functools, sys
import numpy as np, polars as pl
from scipy.special import gammaln
from probmetrics.metrics import Metrics
import expectation_isotonic_dev.forward_backward_calibrator as mod
from expectation_isotonic_dev.forward_backward import posterior_mean
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
from expectation_isotonic_dev.calarena.evaluation import _evaluate_one

def grid(G):
    inner = np.linspace(-14, 14, G - 1)
    edges = np.concatenate(([0.0], 1 / (1 + np.exp(-inner)), [1.0]))
    return edges, (edges[1:] + edges[:-1]) / 2

def smooth(s, f, G, kind, c):
    n = len(s)
    edges, x = grid(G)
    loglik = np.outer(s, np.log(x)) + np.outer(f, np.log1p(-x))
    if kind == "dp":
        a = c / (n + 1)
        upper = np.maximum(edges[1:][None, :] - x[:, None], 0.0)
        lower = np.maximum(edges[:-1][None, :] - x[:, None], 0.0)
        K = np.triu(upper**a - np.where(lower > 0, lower**a, 0.0)) / np.exp(gammaln(a + 1))
        start = (edges[1:]**a - edges[:-1]**a)
        end = (1 - x) ** (a - 1)
        ahead = lambda m: m @ K
        behind = lambda m: K @ m
    else:
        p = min(c / n, 0.5)
        w = np.diff(edges)
        above = 1 - edges[1:]  # base measure strictly above each cell
        jump = np.where(above > 0, p / np.where(above > 0, above, 1), 0.0)
        stay = np.where(above > 0, 1 - p, 1.0)
        start, end = w, np.ones(G)
        def ahead(m):
            return stay * m + w * np.concatenate(([0.0], np.cumsum(m * jump)[:-1]))
        def behind(m):
            t = w * m
            return stay * m + jump * np.concatenate((np.cumsum(t[::-1])[::-1][1:], [0.0]))
    def local(i, prior):
        with np.errstate(divide="ignore"):
            m = np.log(prior) + loglik[i]
        m = np.exp(m - m.max())
        return m
    fwd = np.empty((n, G))
    for i in range(n):
        fwd[i] = local(i, start if i == 0 else ahead(fwd[i - 1]))
    mean = np.empty(n)
    back = end / end.max()
    for i in range(n - 1, -1, -1):
        post = fwd[i] * back
        mean[i] = post @ x / post.sum()
        with np.errstate(divide="ignore"):
            m = np.log(back) + loglik[i]
        back = behind(np.exp(m - m.max()))
        back /= back.max()
    return mean

class Weak(mod.ForwardBackwardCalibrator):
    def __init__(self, kind, c, G=400):
        super().__init__(None)
        self.kind, self.c, self.G = kind, c, G
    def _fit_impl(self, X, y):
        def fit(a, b, *, increasing):
            s, f = a - 1, b - 1
            if not increasing:
                return smooth(s[::-1], f[::-1], self.G, self.kind, self.c)[::-1]
            return smooth(s, f, self.G, self.kind, self.c)
        mod.posterior_mean = fit
        try:
            super()._fit_impl(X, y)
        finally:
            mod.posterior_mean = posterior_mean

if sys.argv[1] == "check":
    rng = np.random.default_rng(0)
    n = 500
    p = np.sort(rng.random(n) ** 3); y = (rng.random(n) < p).astype(float)
    for kind in ("dp", "jump"):
        for c in (1, 10, 100):
            a, b, d = (smooth(y, 1 - y, G, kind, c) for G in (400, 800, 1600))
            print(f"{kind} c={c}: max|400-800|={np.abs(a-b).max():.4f} max|800-1600|={np.abs(b-d).max():.4f} rmse to truth={np.sqrt(np.mean((d-p)**2)):.4f}")
else:
    metrics = Metrics.from_names(["logloss", "brier"])
    cal = {f"{kind}-c{c}": functools.partial(Weak, kind, c) for kind in ("dp", "jump") for c in (100, 300, 1000)}
    rows = []
    for b in ("tabrepo-binary", "tabarena-binary"):
        for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
            e = load_experiment(b, r["dataset"], r["model"])
            row = dict(dataset=r["dataset"], model=r["model"])
            for name, factory in cal.items():
                row.update({f"{name}_{k}": v for k, v in _evaluate_one(factory(), metrics, e).items()})
            rows.append(row)
    res = pl.DataFrame(rows).join(pl.read_csv("laplace_results.csv"), on=["dataset", "model"])
    res.write_csv("weak_results_large_c.csv")
    ref = ["fb-isotonic-pools", "fb-10-bins", "laplace", "affine-scaling", "quadratic-scaling", "base-model", "fb-unpooled"]
    for name in list(cal) + ref:
        out = [name.ljust(20)]
        for m in ("logloss", "brier"):
            col = f"{name}_{m}"
            out.append(f"{res.group_by('dataset').agg(pl.col(col).mean())[col].mean():.5f}")
        if name in cal:
            out.append(f"beats fb-iso on brier {(res[name+'_brier'] < res['fb-isotonic-pools_brier']).sum()}/38, affine {(res[name+'_brier'] < res['affine-scaling_brier']).sum()}/38")
        print(*out)
