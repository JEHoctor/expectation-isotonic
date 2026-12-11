import numpy as np
from probmetrics.utils import flatten_binary_probs
from expectation_isotonic.main import _make_unique
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic_dev.calarena.data import load_experiment
from expectation_isotonic_dev.grid_forward_backward import posterior_mean, log_kde_prior, Grid
from expectation_isotonic_dev.empirical_prior_calibrator import laplace_values, kernel_centres
e = load_experiment("tabrepo-binary","spambase","RandomForest")
sc = np.asarray(flatten_binary_probs(e.X_cal)); y = np.asarray(e.y_cal, float); o = np.lexsort((y, sc))
thr, my, w, al, be = _make_unique(sc[o], y[o], np.ones(len(sc))); s, f = al-1, be-1
inc = isotonic_regression(my, w, increasing=True).total_log_loss <= isotonic_regression(my, w, increasing=False).total_log_loss
v = np.clip(laplace_values(s, f, increasing=inc), 1e-4, 1-1e-4)
c, h = kernel_centres(v, 1.0, None); lp = log_kde_prior(c, h)
for pm,q in ((3,10),(2,12)):
    m = posterior_mean(s, f, lp, increasing=bool(inc), panel_mass=pm, nodes=q)
    bad = np.flatnonzero(~np.isfinite(m)); print(pm,q,"nan count", bad.size, bad[:10], "s,f", s[bad[:5]], f[bad[:5]])
    g = Grid.for_prior(lp, len(s), panel_mass=pm, nodes=q); print("  grid panels", g.z.shape, "finite prior", np.isfinite(lp(g.z)).all(), "min width", np.diff(g.edges).min())
g = Grid.for_prior(lp, len(s), panel_mass=3, nodes=10); base = lp(g.z)
inc_ = np.zeros_like(g.z)
for i in range(5):
    lv = base + s[i]*g.log_u + f[i]*g.log_v + inc_
    print(i, "lv finite", np.isfinite(lv).all(), lv.max())
    inc_ = g.log_cumulative(lv, from_left=True)
    print("   out nan", np.isnan(inc_).sum(), "inf", np.isinf(inc_).sum(), inc_.max())
