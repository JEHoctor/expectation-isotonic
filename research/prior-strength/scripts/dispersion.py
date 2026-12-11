"""Empirical-prior smoother with dispersion control.

Variants (all Gaussian kernel in logit space, G built from the current curve's values at the unique scores):
  kde        : centres = logit(v), fixed h = 1 (as in iter.py)
  vp         : variance-preserving KDE, Silverman bandwidth h = 1.06 sd n^(-1/5); centres shrunk toward the mean by
               sqrt(1 - h^2 / sd^2) so G has the same logit variance as the current curve (no tuning parameter)
  vp-anchor  : as vp, but G's variance is held at the starting curve's variance on every step
Dispersion = SD of logit(v) over unique-score positions, the same set the kernel is built from.
"""
import sys, time
sys.argv = ["x", "1", "0"]
exec(open("iter.py").read().split("INITS =")[0])

def step_c(s, f, c, h, increasing):
    if not increasing:
        return step_c(s[::-1], f[::-1], c[::-1], h, True)[::-1]
    cs, cnt = np.unique(np.round(c, 3), return_counts=True)
    k = -0.5 * ((Z[:, None] - cs[None, :]) / h) ** 2 + np.log(cnt)[None, :]
    m = k.max(1); base = LOGW + m + np.log(np.exp(k - m[:, None]).sum(1))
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

def centres(v, variant, sd0):
    c = np.log(v / (1 - v)); mu, sd = c.mean(), c.std()
    if variant == "kde":
        return c, 1.0
    target = sd if variant == "vp" else sd0
    h = 1.06 * target * len(c) ** -0.2
    return mu + (c - mu) * np.sqrt(max(0.0, 1 - h**2 / target**2)) * target / sd, h

rows = []
for b in ("tabrepo-binary", "tabarena-binary"):
    for r in select_experiments(load_experiments_table(b), b, "development").iter_rows(named=True):
        e = load_experiment(b, r["dataset"], r["model"])
        if len(np.unique(e.X_cal)) > 1000: continue
        scores = np.asarray(flatten_binary_probs(e.X_cal)); labels = np.asarray(e.y_cal, dtype=float)
        o = np.lexsort((labels, scores))
        thr, _, w, al, be = _make_unique(scores[o], labels[o], np.ones(len(scores)))
        s, f = al - 1, be - 1
        inc = isotonic_regression(s / w, w, increasing=True).total_log_loss <= isotonic_regression(s / w, w, increasing=False).total_log_loss
        t0 = time.time()
        for init in ("laplace", "isotonic", "temp-scaling"):
            if init == "laplace":
                v0 = laplace_values(s, f, inc)
            else:
                cal = get_calibrator(init); cal.fit(e.X_cal, e.y_cal)
                q = thr if np.ndim(e.X_cal) == 1 else np.asarray(expand_binary_probs(thr))
                v0 = np.asarray(flatten_binary_probs(cal.predict_proba(q)), dtype=float)
            v0 = np.clip(v0, EPS, 1 - EPS); sd0 = np.log(v0 / (1 - v0)).std()
            for variant in ("kde", "vp", "vp-anchor"):
                v = v0
                for it in range(11):
                    lv = np.log(v / (1 - v))
                    rows.append(dict(dataset=r["dataset"], model=r["model"], init=init, variant=variant, it=it,
                                     sd=lv.std(), lo=v.min(), hi=v.max(), **evaluate(e, thr, v)))
                    if it == 10: break
                    c, h = centres(v, variant, sd0)
                    nv = step_c(s, f, c, h, inc); rows[-1]["h"] = h; rows[-1]["step_max"] = float(np.abs(nv - v).max()); v = nv
                np.save(f"curves/{r['dataset']}_{r['model']}_{init}_{variant}.npy", np.stack([thr, v0, v, s, f]))
        print(r["dataset"], r["model"], len(thr), f"{time.time()-t0:.0f}s", flush=True)
res = pl.DataFrame(rows); res.write_csv("dispersion_results.csv")
pl.Config.set_tbl_rows(100)
a = res.group_by("init", "variant", "it", "dataset").agg(pl.col("logloss", "brier", "sd", "step_max").mean()).group_by("init", "variant", "it").agg(pl.col("logloss", "brier", "sd", "step_max").mean())
print(a.filter(pl.col("it").is_in([0, 1, 3, 10])).sort("init", "variant", "it"))
