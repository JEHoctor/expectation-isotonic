"""Weight the data by w (shapes 1 + w * counts) and take the exact posterior mean."""
import sys
import numpy as np, polars as pl
from probmetrics.metrics import Metrics
import expectation_isotonic_dev.forward_backward_calibrator as mod
from expectation_isotonic_dev.forward_backward import posterior_mean
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
from expectation_isotonic_dev.calarena.evaluation import _evaluate_one

class Weighted(mod.ForwardBackwardCalibrator):
    def __init__(self, w, pooling):
        super().__init__(pooling)
        self.w = w
    def _fit_impl(self, X, y):
        mod.posterior_mean = lambda a, b, *, increasing: posterior_mean(1 + self.w * (a - 1), 1 + self.w * (b - 1), increasing=increasing)
        try:
            super()._fit_impl(X, y)
        finally:
            mod.posterior_mean = posterior_mean

metrics = Metrics.from_names(["logloss"])
rows = []
for b in ("tabrepo-binary", "tabarena-binary"):
    for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
        e = load_experiment(b, r["dataset"], r["model"])
        k = len(np.unique(e.X_cal))
        configs = [("isopool", "isotonic", (1, 2, 4, 8)), ("10bin", 10, (1, 2, 4, 8))]
        if k <= 1000:
            configs.append(("unpooled", None, (1, 2, 4, 8, 16, 32, 64)))
        for label, pooling, weights in configs:
            for w in weights:
                ll = _evaluate_one(Weighted(w, pooling), metrics, e)["logloss"]
                rows.append(dict(dataset=r["dataset"], model=r["model"], k=k, fit=label, w=w, logloss=ll))
        print(r["dataset"], r["model"], k, flush=True)
        pl.DataFrame(rows).write_csv("weight_results.csv")
res = pl.DataFrame(rows)
pl.Config.set_tbl_rows(40)
per = res.group_by("fit", "w", "dataset").agg(pl.col("logloss").mean(), pl.len())
print(per.group_by("fit", "w").agg(pl.col("logloss").mean(), pl.col("len").sum()).sort("fit", "w"))
base = res.filter(pl.col("w") == 1).select("dataset", "model", "fit", base="logloss")
j = res.join(base, on=["dataset", "model", "fit"]).filter(pl.col("w") != 1)
print(j.group_by("fit", "w").agg(better=(pl.col("logloss") < pl.col("base")).sum(), worse=(pl.col("logloss") > pl.col("base")).sum()).sort("fit", "w"))
