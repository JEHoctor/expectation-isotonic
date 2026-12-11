import numpy as np
from numpy.random import RandomState
from expectation_isotonic.main import _make_unique
from expectation_isotonic.sampling import GibbsSampler
from expectation_isotonic.initialization import LinearPreconditioningInitialization
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
from expectation_isotonic_dev.forward_backward import posterior_mean

n = 5000
print("prior only, n=5000: max |mean - i/(n+1)| =", np.abs(posterior_mean(np.ones(n), np.ones(n)) - np.arange(1, n+1)/(n+1)).max())

t = select_experiments(load_experiments_table("tabrepo-binary"), "tabrepo-binary", "development")
r = next(r for r in t.iter_rows(named=True) if r["dataset"] == "kdd_el_nino-small")
e = load_experiment("tabrepo-binary", r["dataset"], r["model"])
x, y = np.asarray(e.X_cal), np.asarray(e.y_cal, float); o = np.lexsort((y, x))
th, my, w, a, b = _make_unique(x[o], y[o], np.ones(len(x)))
iso = isotonic_regression(my, w, increasing=True)
fb = posterior_mean(a, b)
def test_loss(v):
    p = np.clip(np.interp(e.X_test, th, v), 1e-15, 1-1e-15)
    return -np.mean(e.y_test*np.log(p) + (1-e.y_test)*np.log1p(-p))
print(r["model"], "unique", len(a), "base rate", y.mean().round(3), "| test logloss: forward-backward", test_loss(fb).round(4))
ramp = np.arange(1, len(a)+1)/(len(a)+1)
print("  mean |value - rank/(n+1)|: forward-backward", np.abs(fb-ramp).mean().round(3), " isotonic", np.abs(iso.x-ramp).mean().round(3))
s = GibbsSampler().build(a, b, RandomState(0), increasing=True)
pts = LinearPreconditioningInitialization().initialize(5, iso, RandomState(0))
total, count, done = 0, 0, 0
for target in (1000, 10000, 100000, 400000):
    window, wc = 0, 0
    while done < target:
        d = s.sample(pts, min(1000, target-done)); pts = d[:, -1].copy(); k = d.shape[1]
        total = total + d.sum((0,1)); count += 5*k; done += k
        if done > target//2: window = window + d.sum((0,1)); wc += 5*k
    all_mean, late = total/count, window/max(wc,1)
    print(f"  {target:>6} rounds: all-draws mean: logloss {test_loss(all_mean):.4f}, rmse to exact {np.sqrt(((all_mean-fb)**2).mean()):.4f} | second half only: logloss {test_loss(late):.4f}, rmse {np.sqrt(((late-fb)**2).mean()):.4f}", flush=True)
