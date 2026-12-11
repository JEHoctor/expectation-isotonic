import time, numpy as np, polars as pl
from joblib import Parallel, delayed
def one(b, d, m):
    import numpy as np, time
    from probmetrics.utils import flatten_binary_probs
    from expectation_isotonic.main import _make_unique
    from expectation_isotonic.isotonic import isotonic_regression
    from expectation_isotonic_dev.calarena.data import load_experiment
    from expectation_isotonic_dev.grid_forward_backward import posterior_mean
    from expectation_isotonic_dev.forward_backward import posterior_mean as exact
    e = load_experiment(b, d, m)
    sc = np.asarray(flatten_binary_probs(e.X_cal)); y = np.asarray(e.y_cal, float); o = np.lexsort((y, sc))
    thr, my, w, al, be = _make_unique(sc[o], y[o], np.ones(len(sc)))
    inc = bool(isotonic_regression(my, w, increasing=True).total_log_loss <= isotonic_regression(my, w, increasing=False).total_log_loss)
    t = time.time(); ex = exact(al, be, increasing=inc); te = time.time() - t
    t = time.time(); g = posterior_mean(al - 1, be - 1, increasing=inc); tg = time.time() - t
    return dict(dataset=d, model=m, n=len(al), max_abs_err=float(np.abs(g - ex).max()), exact_s=te, grid_s=tg)
from expectation_isotonic_dev.calarena.data import load_experiments_table, select_experiments
jobs = [(b, r["dataset"], r["model"]) for b in ("tabrepo-binary", "tabarena-binary") for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True)]
t = time.time()
rows = Parallel(n_jobs=6)(delayed(one)(*j) for j in sorted(jobs, key=lambda j: j[1]))
df = pl.DataFrame(rows).sort("n"); df.write_csv("grid_vs_exact_dev.csv")
with pl.Config(tbl_rows=40): print(df)
print("wall", round(time.time() - t), "s; worst error", df["max_abs_err"].max(), "; total grid s", round(df["grid_s"].sum()), "exact s", round(df["exact_s"].sum()))
