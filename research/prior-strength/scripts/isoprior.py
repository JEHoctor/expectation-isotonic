"""Prior: u_i iid with density g (KDE in logit space of Laplace-smoothed isotonic fitted values), restricted to the monotone cone."""
import sys
import numpy as np, polars as pl
from sklearn.isotonic import isotonic_regression
def grid(L, G):
    core = np.linspace(-15, 15, G + 1)
    tail = np.geomspace(15, L, 300)[1:] if L > 15 else np.empty(0)
    edges = np.concatenate((-tail[::-1], core, tail))
    return (edges[1:] + edges[:-1]) / 2, np.log(np.diff(edges))

from expectation_isotonic_dev.forward_backward_calibrator import ForwardBackwardCalibrator
import expectation_isotonic_dev.forward_backward_calibrator as mod

def iso_values(s, f):
    w = s + f
    fit = isotonic_regression(s / w, sample_weight=w, increasing=True)
    out = np.empty_like(fit)
    start = 0
    for end in range(1, len(fit) + 1):
        if end == len(fit) or fit[end] != fit[start]:
            S, N = s[start:end].sum(), w[start:end].sum()
            out[start:end] = (S + 1) / (N + 2)
            start = end
    return out

def mean_with_prior(s, f, h, increasing, G):
    if not increasing:
        return mean_with_prior(s[::-1], f[::-1], h, True, G)[::-1]
    z, logw = grid(30.0, G)
    lu, lv = -np.logaddexp(0, -z), -np.logaddexp(0, z)
    c = np.log(iso_values(s, f) / (1 - iso_values(s, f)))
    k = -0.5 * ((z[:, None] - c[None, :]) / h) ** 2
    m = k.max(1, keepdims=True)
    logg = (m[:, 0] + np.log(np.exp(k - m).sum(1)))  # unnormalised log density in z
    n = len(s)
    local = lambda i: logw + logg + s[i] * lu + f[i] * lv
    def cum(m):
        out = np.logaddexp.accumulate(m)
        return np.logaddexp(np.concatenate(([-np.inf], out[:-1])), m - np.log(2))
    fwd = np.empty((n, z.size)); prev = np.zeros(z.size)
    for i in range(n):
        fwd[i] = local(i) + (prev if i == 0 else cum(prev)); fwd[i] -= fwd[i].max(); prev = fwd[i]
    mean = np.empty(n); back = np.zeros(z.size); u = np.exp(lu)
    for i in range(n - 1, -1, -1):
        mm = fwd[i] + back; p = np.exp(mm - mm.max()); mean[i] = p @ u / p.sum()
        back = cum((local(i) + back)[::-1])[::-1]; back -= back.max()
    return mean

class IsoPrior(ForwardBackwardCalibrator):
    def __init__(self, h, pooling, G):
        super().__init__(pooling); self.h, self.G = h, G
    def _fit_impl(self, X, y):
        orig = mod.posterior_mean
        mod.posterior_mean = lambda al, be, *, increasing: mean_with_prior(al - 1, be - 1, self.h, increasing, self.G)
        try: super()._fit_impl(X, y)
        finally: mod.posterior_mean = orig

from probmetrics.metrics import Metrics
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
from expectation_isotonic_dev.calarena.evaluation import _evaluate_one
metrics = Metrics.from_names(["logloss", "brier"])
rows = []
for b in ("tabrepo-binary", "tabarena-binary"):
    for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
        e = load_experiment(b, r["dataset"], r["model"])
        k = len(np.unique(e.X_cal))
        if k > 1000: continue
        for h in (0.1, 0.3, 1.0):
            res = _evaluate_one(IsoPrior(h, None, 20000), metrics, e)
            rows.append(dict(dataset=r["dataset"], model=r["model"], h=h, logloss=res["logloss"], brier=res["brier"]))
        print(r["dataset"], r["model"], k, rows[-1], flush=True)
res = pl.DataFrame(rows); res.write_csv("isoprior_results.csv")
print(res.group_by("h", "dataset").agg(pl.col("logloss", "brier").mean()).group_by("h").agg(pl.col("logloss", "brier").mean(), pl.len()).sort("h"))
ref = pl.read_csv("laplace_results.csv").join(res.select("dataset", "model").unique(), on=["dataset", "model"])
for name in ("base-model", "affine-scaling", "isotonic", "laplace", "fb-unpooled", "fb-isotonic-pools", "eir-gibbs"):
    print(name, *[round(ref.group_by("dataset").agg(pl.col(f"{name}_{m}").mean())[f"{name}_{m}"].mean(), 4) for m in ("logloss", "brier")], len(ref))
