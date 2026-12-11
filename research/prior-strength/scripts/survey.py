"""Sizes and shape parameters of the CalArena development datasets only."""

import numpy as np
import polars as pl

from expectation_isotonic.main import _make_unique
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments

rows = []
for bench in ("tabrepo-binary", "tabarena-binary"):
    table = select_experiments(load_experiments_table(bench), bench, "development")
    for r in table.iter_rows(named=True):
        e = load_experiment(bench, r["dataset"], r["model"])
        x = np.asarray(e.X_cal)
        if x.ndim == 2:
            x = x[:, -1]
        y = np.asarray(e.y_cal, dtype=np.float64)
        order = np.lexsort((y, x))
        _, _, _, a, b = _make_unique(x[order], y[order], np.ones(len(x)))
        rows.append({
            "dataset": r["dataset"],
            "model": r["model"],
            "n": len(y),
            "unique": len(a),
            "max_shape": max(a.max(), b.max()),
            "frac_singleton": ((a + b) == 3).mean(),
        })

pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_width_chars(220)
print(pl.DataFrame(rows))
