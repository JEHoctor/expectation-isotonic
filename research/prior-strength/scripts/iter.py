"""Self-iterate the 'empirical prior' smoother: G_k = logit-KDE of v_k; v_{k+1} = posterior mean of iid-G_k prior on the cone."""
import sys, time
import numpy as np, polars as pl, torch
from probmetrics.calibrators import get_calibrator
from probmetrics.metrics import Metrics
from probmetrics.utils import expand_binary_probs, flatten_binary_probs
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic.main import _make_unique
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments

def grid(L, G):
    core = np.linspace(-15, 15, G + 1)
    tail = np.geomspace(15, L, 300)[1:]
    edges = np.concatenate((-tail[::-1], core, tail))
    return (edges[1:] + edges[:-1]) / 2, np.log(np.diff(edges))
Z, LOGW = grid(30.0, 20000)
LU, LV = -np.logaddexp(0, -Z), -np.logaddexp(0, Z)
EPS = 1e-4

def smooth_step(s, f, v, h, increasing):
    """Posterior mean under u_i iid G (G = logit KDE of v), restricted to the monotone cone."""
    if not increasing:
        return smooth_step(s[::-1], f[::-1], v[::-1], h, True)[::-1]
    c = np.log(v / (1 - v))
    logg = np.zeros(Z.size)
    # KDE: sum over centres of N(z; c_j, h), done by binning centres onto a coarse set to save time
    cs, cnt = np.unique(np.round(c, 3), return_counts=True)
    k = -0.5 * ((Z[:, None] - cs[None, :]) / h) ** 2 + np.log(cnt)[None, :]
    m = k.max(1); logg = m + np.log(np.exp(k - m[:, None]).sum(1))
    base = LOGW + logg
    def cum(m):
        out = np.logaddexp.accumulate(m)
        return np.logaddexp(np.concatenate(([-np.inf], out[:-1])), m - np.log(2))
    n = len(s); fwd = np.empty((n, Z.size)); prev = np.zeros(Z.size)
    for i in range(n):
        fwd[i] = base + s[i] * LU + f[i] * LV + (prev if i == 0 else cum(prev)); fwd[i] -= fwd[i].max(); prev = fwd[i]
    mean = np.empty(n); back = np.zeros(Z.size); u = np.exp(LU)
    for i in range(n - 1, -1, -1):
        mm = fwd[i] + back; p = np.exp(mm - mm.max()); mean[i] = p @ u / p.sum()
        back = cum((base + s[i] * LU + f[i] * LV + back)[::-1])[::-1]; back -= back.max()
    return mean

def laplace_values(s, f, increasing):
    w = s + f
    fit = isotonic_regression(s / w, w, increasing=increasing)
    out = np.empty(len(s))
    for a, b in zip(fit.blocks[:-1], fit.blocks[1:]):
        out[a:b] = (s[a:b].sum() + 1) / (w[a:b].sum() + 2)
    return out

metrics = Metrics.from_names(["logloss", "brier"])
def evaluate(e, thr, v):
    p = np.interp(np.asarray(flatten_binary_probs(e.X_test)), thr, v)
    r = metrics.compute_all_from_labels_probs(torch.as_tensor(e.y_test, dtype=torch.int64), torch.as_tensor(expand_binary_probs(p)))
    return {k: x.item() for k, x in r.items()}

INITS = ("laplace", "isotonic", "platt", "temp-scaling", "affine-scaling", "beta", "quadratic-scaling")
H = float(sys.argv[1]); K = int(sys.argv[2])
rows = []
for b in ("tabrepo-binary", "tabarena-binary"):
    for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
        e = load_experiment(b, r["dataset"], r["model"])
        if len(np.unique(e.X_cal)) > 1000: continue
        scores = np.asarray(flatten_binary_probs(e.X_cal)); labels = np.asarray(e.y_cal, dtype=float)
        o = np.lexsort((labels, scores))
        thr, _, w, al, be = _make_unique(scores[o], labels[o], np.ones(len(scores)))
        s, f = al - 1, be - 1
        up = isotonic_regression(s / w, w, increasing=True); dn = isotonic_regression(s / w, w, increasing=False)
        inc = up.total_log_loss <= dn.total_log_loss
        t0 = time.time()
        for init in INITS:
            if init == "laplace":
                v = laplace_values(s, f, inc)
            else:
                cal = get_calibrator(init); cal.fit(e.X_cal, e.y_cal)
                q = thr if np.ndim(e.X_cal) == 1 else np.asarray(expand_binary_probs(thr))
                v = np.asarray(flatten_binary_probs(cal.predict_proba(q)), dtype=float)
            v = np.clip(v, EPS, 1 - EPS)
            for it in range(K + 1):
                res = evaluate(e, thr, v)
                rows.append(dict(dataset=r["dataset"], model=r["model"], init=init, it=it, **res))
                if it == K: break
                nv = smooth_step(s, f, v, H, inc)
                rows[-1]["step_max"] = float(np.abs(nv - v).max()); rows[-1]["step_rms"] = float(np.sqrt(np.mean((nv - v) ** 2)))
                v = nv
        print(r["dataset"], r["model"], len(thr), f"{time.time()-t0:.0f}s", flush=True)
res = pl.DataFrame(rows); res.write_csv(f"iter_h{H}.csv")
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(10)
agg = res.group_by("init", "it", "dataset").agg(pl.col("logloss", "brier", "step_max", "step_rms").mean()).group_by("init", "it").agg(pl.col("logloss", "brier", "step_max", "step_rms").mean()).sort("init", "it")
print(agg)
