"""Empirical prior with a piecewise-linear CDF in probability space (no bandwidth), with self-iteration."""
import sys, time
sys.argv = ["x", "1", "0"]
src = open("iter.py").read()
exec(src.split("INITS =")[0])

def pl_logg(v, w):
    """log density on the logit grid of G whose CDF is piecewise linear through (0,0), (v_b, midpoint cum weight), (1,1)."""
    vals, inv = np.unique(v, return_inverse=True)
    wt = np.bincount(inv, weights=w)
    cum = (np.cumsum(wt) - wt / 2) / wt.sum()
    kx = np.concatenate(([0.0], vals, [1.0])); cum[0] = min(cum[0], 1 / (len(v) + 1)); cum[-1] = max(cum[-1], 1 - 1 / (len(v) + 1)); ky = np.concatenate(([0.0], cum, [1.0]))
    dens = np.diff(ky) / np.diff(kx)                       # density in u on each segment
    u = np.exp(LU)
    seg = np.clip(np.searchsorted(kx, u) - 1, 0, len(dens) - 1)
    return np.log(dens[seg]) + LU + LV                     # density in z = g_u(u) u (1 - u)

def step(s, f, v, w, increasing):
    if not increasing:
        return step(s[::-1], f[::-1], v[::-1], w[::-1], True)[::-1]
    base = LOGW + pl_logg(v, w)
    def cum(m):
        out = np.logaddexp.accumulate(m)
        return np.logaddexp(np.concatenate(([-np.inf], out[:-1])), m - np.log(2))
    n = len(s); fwd = np.empty((n, Z.size)); prev = np.zeros(Z.size)
    for i in range(n):
        fwd[i] = base + s[i] * LU + f[i] * LV + (prev if i == 0 else cum(prev)); fwd[i] -= fwd[i].max(); prev = fwd[i]
    mean = np.empty(n); back = np.zeros(Z.size); uu = np.exp(LU)
    for i in range(n - 1, -1, -1):
        mm = fwd[i] + back; p = np.exp(mm - mm.max()); mean[i] = p @ uu / p.sum()
        back = cum((base + s[i] * LU + f[i] * LV + back)[::-1])[::-1]; back -= back.max()
    return mean

K = 6; rows = []
for b in ("tabrepo-binary", "tabarena-binary"):
    for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
        e = load_experiment(b, r["dataset"], r["model"])
        if len(np.unique(e.X_cal)) > 1000: continue
        scores = np.asarray(flatten_binary_probs(e.X_cal)); labels = np.asarray(e.y_cal, dtype=float)
        o = np.lexsort((labels, scores))
        thr, _, w, al, be = _make_unique(scores[o], labels[o], np.ones(len(scores)))
        s, f = al - 1, be - 1
        inc = isotonic_regression(s / w, w, increasing=True).total_log_loss <= isotonic_regression(s / w, w, increasing=False).total_log_loss
        v = laplace_values(s, f, inc); t0 = time.time()
        for it in range(K + 1):
            rows.append(dict(dataset=r["dataset"], model=r["model"], it=it, lo=v.min(), hi=v.max(), **evaluate(e, thr, v)))
            if it == K: break
            nv = step(s, f, v, w, inc); rows[-1]["step_max"] = float(np.abs(nv - v).max()); v = nv
        print(r["dataset"], r["model"], len(thr), f"{time.time()-t0:.0f}s", flush=True)
res = pl.DataFrame(rows); res.write_csv("pl_tail_results.csv")
pl.Config.set_tbl_rows(100)
print(res.group_by("it", "dataset").agg(pl.col("logloss", "brier", "step_max").mean()).group_by("it").agg(pl.col("logloss", "brier", "step_max").mean()).sort("it"))
print(res.filter(pl.col("it") == 1).select("dataset", "model", "lo", "hi", "logloss"))
