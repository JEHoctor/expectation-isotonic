"""Relaxed monotonicity: u_i <= u_j required only when j - i >= k. Blocked Gibbs with truncated Beta conditionals."""
import numpy as np, polars as pl
from scipy.special import betainc, betaincinv
from probmetrics.metrics import Metrics
from probmetrics.utils import flatten_binary_probs
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic.main import _make_unique
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments

def draw(lo, hi, a, b, rng):
    """Truncated Beta(a, b) on [lo, hi]; lo, hi have shape (chains, m)."""
    q = rng.random(lo.shape)
    out = np.empty_like(lo)
    one = (a == 1) & (b == 1); up = (a == 2) & (b == 1); down = (a == 1) & (b == 2); rest = ~(one | up | down)
    out[:, one] = lo[:, one] + q[:, one] * (hi[:, one] - lo[:, one])
    out[:, up] = np.sqrt(lo[:, up]**2 + q[:, up] * (hi[:, up]**2 - lo[:, up]**2))
    out[:, down] = 1 - np.sqrt((1 - lo[:, down])**2 + q[:, down] * ((1 - hi[:, down])**2 - (1 - lo[:, down])**2))
    if rest.any():
        F0, F1 = betainc(a[rest], b[rest], lo[:, rest]), betainc(a[rest], b[rest], hi[:, rest])
        out[:, rest] = betaincinv(a[rest], b[rest], F0 + q[:, rest] * (F1 - F0))
    return np.clip(out, lo, hi)

def sample(s, f, init, k, checkpoints, seed=0):
    """Yield (sweeps, mean per chain over the second half) at each checkpoint."""
    rng = np.random.default_rng(seed)
    u = init.copy(); chains, n = u.shape
    a, b = s + 1.0, f + 1.0
    totals = np.zeros_like(u); history = {}
    marks = sorted({c // 2 for c in checkpoints} | set(checkpoints))
    for sweep in range(1, max(checkpoints) + 1):
        low_all = np.maximum.accumulate(u, axis=1)
        high_all = np.minimum.accumulate(u[:, ::-1], axis=1)[:, ::-1]
        for start in range(0, n, k):
            stop = min(start + k, n)
            idx = np.arange(start, stop)
            lo = np.zeros((chains, stop - start)); hi = np.ones((chains, stop - start))
            has_lo = idx >= k; has_hi = idx + k < n
            lo[:, has_lo] = low_all[:, idx[has_lo] - k]
            hi[:, has_hi] = high_all[:, idx[has_hi] + k]
            u[:, start:stop] = draw(lo, hi, a[start:stop], b[start:stop], rng)
            # refresh the running maximum for the blocks still to come
            previous = low_all[:, start - 1] if start else np.zeros(chains)
            low_all[:, start:stop] = np.maximum(previous[:, None], np.maximum.accumulate(u[:, start:stop], axis=1))
        totals += u
        if sweep in marks:
            history[sweep] = totals.copy()
            if sweep in checkpoints:
                yield sweep, (totals - history[sweep // 2]) / (sweep - sweep // 2)

def check_constraint(u, k):
    return np.all(np.maximum.accumulate(u, axis=1)[:, :-k] <= u[:, k:] + 1e-12)

# 1. No data: does the relaxed prior still pin the curve to a straight line?
for n in (100, 400, 1600):
    k = int(round(n**0.5)); line = np.arange(1, n + 1) / (n + 1)
    starts = np.stack([line, np.sort(np.random.default_rng(1).random(n) ** 4)])
    for sweeps, m in sample(np.zeros(n), np.zeros(n), starts, k, [20000]):
        mid = slice(n // 4, 3 * n // 4)
        print(f"no data n={n} k={k}: rms distance of posterior mean from line, per start: {np.sqrt(((m - line)**2)[:, mid].mean(1)).round(4)} (1/sqrt(n)={n**-0.5:.3f})")

# 2. Dev experiments with at most 1000 unique scores
metrics = Metrics.from_names(["logloss", "brier"])
checkpoints = [1000, 4000, 16000, 64000]
rows = []
import torch
for bench in ("tabrepo-binary", "tabarena-binary"):
    for r in select_experiments(load_experiments_table(bench), bench, "development").iter_rows(named=True):
        e = load_experiment(bench, r["dataset"], r["model"])
        scores = np.asarray(flatten_binary_probs(e.X_cal)); y = np.asarray(e.y_cal, dtype=float)
        order = np.lexsort((y, scores))
        x, mean_y, w, al, be = _make_unique(scores[order], y[order], np.ones(len(y)))
        n = len(x)
        if n > 1000:
            continue
        up = isotonic_regression(mean_y, w, increasing=True); down = isotonic_regression(mean_y, w, increasing=False)
        inc = up.total_log_loss <= down.total_log_loss
        s, f = al - 1, be - 1
        if not inc:
            s, f = s[::-1], f[::-1]
        iso = isotonic_regression(s / (s + f), s + f, increasing=True)
        iso_values = np.repeat(np.add.reduceat(s, iso.blocks[:-1]) / np.add.reduceat(s + f, iso.blocks[:-1]), np.diff(iso.blocks))
        line = np.arange(1, n + 1) / (n + 1)
        init = np.stack([iso_values, iso_values, line, line])
        test = np.asarray(flatten_binary_probs(e.X_test))
        k = int(round(n**0.5))
        for sweeps, m in sample(s, f, init, k, checkpoints):
            for label, values in (("iso-start", m[:2].mean(0)), ("line-start", m[2:].mean(0))):
                v = values if inc else values[::-1]
                p = torch.tensor(np.interp(test, x, v), dtype=torch.float32)
                p2 = torch.stack([1 - p, p], 1)
                out = metrics.compute_all_from_labels_probs(torch.tensor(np.asarray(e.y_test)).long(), p2)
                rows.append(dict(dataset=r["dataset"], model=r["model"], n=n, k=k, sweeps=sweeps, start=label, logloss=float(out["logloss"]), brier=float(out["brier"])))
        print(r["dataset"], r["model"], n, k, flush=True)
        pl.DataFrame(rows).write_csv("band_results.csv")
res = pl.DataFrame(rows)
pl.Config.set_tbl_rows(20)
per = res.group_by("start", "sweeps", "dataset").agg(pl.col("logloss", "brier").mean(), pl.len())
print(per.group_by("start", "sweeps").agg(pl.col("logloss", "brier").mean(), pl.col("len").sum()).sort("start", "sweeps"))
ref = pl.read_csv("laplace_results.csv").join(res.select("dataset", "model").unique(), on=["dataset", "model"])
for name in ("base-model", "affine-scaling", "fb-isotonic-pools", "fb-unpooled", "eir-gibbs"):
    for m in ("logloss", "brier"):
        print(name, m, round(ref.group_by("dataset").agg(pl.col(f"{name}_{m}").mean())[f"{name}_{m}"].mean(), 5))
