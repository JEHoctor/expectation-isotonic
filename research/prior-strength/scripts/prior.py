"""Posterior mean under a Beta(a, a) per-position prior, by forward-backward on a logit grid."""
import functools, sys
import numpy as np, polars as pl
from expectation_isotonic_dev.calarena.evaluation import run_calibrators_on_benchmark
from expectation_isotonic_dev.forward_backward import posterior_mean
from expectation_isotonic_dev.forward_backward_calibrator import ForwardBackwardCalibrator
import expectation_isotonic_dev.forward_backward_calibrator as mod

def grid(L, G):
    core = np.linspace(-15, 15, G + 1)
    tail = np.geomspace(15, L, 300)[1:] if L > 15 else np.empty(0)
    edges = np.concatenate((-tail[::-1], core, tail))
    return (edges[1:] + edges[:-1]) / 2, np.log(np.diff(edges))

def grid_mean(s, f, a, increasing, L=None, G=4000):
    if not increasing:
        return grid_mean(s[::-1], f[::-1], a, True, L, G)[::-1]
    z, logw = grid(L or (max(30.0, 25 / a) if a else 30.0), G)
    lu, lv = -np.logaddexp(0, -z), -np.logaddexp(0, z)
    n = len(s)
    def local(i):
        return logw + (a + s[i]) * lu + (a + f[i]) * lv
    def cum(m):  # log of sum strictly before, plus half of the own cell
        out = np.logaddexp.accumulate(m)
        return np.logaddexp(np.concatenate(([-np.inf], out[:-1])), m - np.log(2))
    fwd = np.empty((n, z.size))
    prev = np.zeros(z.size)
    for i in range(n):
        fwd[i] = local(i) + (prev if i == 0 else cum(prev))
        fwd[i] -= fwd[i].max()
        prev = fwd[i]
    mean = np.empty(n)
    back = np.zeros(z.size)
    u = np.exp(lu)
    for i in range(n - 1, -1, -1):
        m = fwd[i] + back
        p = np.exp(m - m.max())
        mean[i] = p @ u / p.sum()
        back = cum((local(i) + back)[::-1])[::-1]
        back -= back.max()
    return mean

class Prior(ForwardBackwardCalibrator):
    def __init__(self, a, pooling, L=None, G=4000):
        super().__init__(pooling)
        self.a, self.L, self.G = a, L, G
    def _fit_impl(self, X, y):
        original = mod.posterior_mean
        mod.posterior_mean = lambda al, be, *, increasing: grid_mean(al - 1, be - 1, self.a, increasing, self.L, self.G)
        try:
            super()._fit_impl(X, y)
        finally:
            mod.posterior_mean = original

if sys.argv[1] == "check":
    rng = np.random.default_rng(0)
    for n in (20, 300, 3000):
        p = np.sort(rng.random(n) ** 3)
        y = (rng.random(n) < p).astype(float)
        exact = posterior_mean(1 + y, 2 - y)
        for G in (4000, 8000):
            d = np.abs(grid_mean(y, 1 - y, 1.0, True, G=G) - exact)
            print(f"n={n} G={G} max|grid-exact|={d.max():.2e} mean={d.mean():.2e}")
else:
    from probmetrics.metrics import Metrics
    from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
    from expectation_isotonic_dev.calarena.evaluation import _evaluate_one
    metrics = Metrics.from_names(["logloss"])
    priors = (("a1", 1.0, None), ("a0.5", 0.5, None), ("a0.1", 0.1, None), ("a0-L30", 0.0, 30.0), ("a0-L300", 0.0, 300.0))
    rows = []
    for b in ("tabrepo-binary", "tabarena-binary"):
        for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
            e = load_experiment(b, r["dataset"], r["model"])
            k = len(np.unique(e.X_cal))
            configs = [("isopool", "isotonic", 4000), ("10bin", 10, 4000)]
            if k <= 1000:
                configs.append(("unpooled", None, 20000))
            for label, pooling, G in configs:
                for name, a, L in priors:
                    ll = _evaluate_one(Prior(a, pooling, L, G), metrics, e)["logloss"]
                    rows.append(dict(dataset=r["dataset"], model=r["model"], k=k, fit=label, prior=name, logloss=ll))
            print(r["dataset"], r["model"], k, flush=True)
    res = pl.DataFrame(rows)
    res.write_csv(sys.argv[2])
    pl.Config.set_tbl_rows(40)
    per = res.group_by("fit", "prior", "dataset").agg(pl.col("logloss").mean(), pl.len())
    print(per.group_by("fit", "prior").agg(pl.col("logloss").mean(), pl.col("len").sum().alias("experiments"), pl.len().alias("datasets")).sort("fit", "prior"))
    base = res.filter(pl.col("prior") == "a1").select("dataset", "model", "fit", base="logloss")
    j = res.join(base, on=["dataset", "model", "fit"]).filter(pl.col("prior") != "a1")
    print(j.group_by("fit", "prior").agg(better=(pl.col("logloss") < pl.col("base")).sum(), worse=(pl.col("logloss") > pl.col("base")).sum()).sort("fit", "prior"))
