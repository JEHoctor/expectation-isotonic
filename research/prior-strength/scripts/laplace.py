"""Laplace-smoothed centered isotonic regression, compared with the #66 results."""
import numpy as np, polars as pl
from probmetrics.metrics import Metrics
from probmetrics.utils import expand_binary_probs
import expectation_isotonic_dev.forward_backward_calibrator as mod
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
from expectation_isotonic_dev.calarena.evaluation import _evaluate_one

class Laplace(mod.ForwardBackwardCalibrator):
    """Same pools and interpolation as fb-isotonic-pools, but each pool's value is just alpha / (alpha + beta)."""
    def __init__(self, repair):
        super().__init__("isotonic")
        self.repair = repair
    def _fit_impl(self, X, y):
        original = mod.posterior_mean
        def smoothed(a, b, *, increasing):
            v = a / (a + b)
            if self.repair:  # smoothing unequal pools can break monotonicity
                fit = isotonic_regression(v, a + b, increasing=increasing)
                v = np.repeat(np.add.reduceat(v * (a + b), fit.blocks[:-1]) / np.add.reduceat(a + b, fit.blocks[:-1]), np.diff(fit.blocks))
            return v
        mod.posterior_mean = smoothed
        try:
            super()._fit_impl(X, y)
        finally:
            mod.posterior_mean = original

metrics = Metrics.from_names(["logloss", "brier"])
rows = []
for b in ("tabrepo-binary", "tabarena-binary"):
    for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
        e = load_experiment(b, r["dataset"], r["model"])
        row = dict(dataset=r["dataset"], model=r["model"])
        for name, repair in (("laplace", False), ("laplace-pav", True)):
            row.update({f"{name}_{k}": v for k, v in _evaluate_one(Laplace(repair), metrics, e).items()})
        rows.append(row)
res = pl.DataFrame(rows).join(pl.read_csv("fb_results.csv"), on=["dataset", "model"])
res.write_csv("laplace_results.csv")
for metric in ("brier", "logloss"):
    names = [c.removesuffix(f"_{metric}") for c in res.columns if c.endswith(f"_{metric}")]
    v = res.select([f"{n}_{metric}" for n in names]).to_numpy()
    win = [(v[:, [i]] < v).sum(1).mean() / (len(names) - 1) for i in range(len(names))]
    means = [res.group_by("dataset").agg(pl.col(f"{n}_{metric}").mean())[f"{n}_{metric}"].mean() for n in names]
    print(f"\n{metric}: mean, winrate ({res.height} experiments)")
    for n, m, w in sorted(zip(names, means, win), key=lambda t: -t[2]):
        print(f"  {n:20s} {m:.5f} {w:.3f}")
    fb = res[f"fb-isotonic-pools_{metric}"].to_numpy()
    for n in ("laplace", "laplace-pav"):
        x = res[f"{n}_{metric}"].to_numpy()
        print(f"  fb-isotonic-pools beats {n}: {(fb < x).sum()}, loses: {(fb > x).sum()}, mean |diff| {np.abs(fb - x).mean():.2e}")
