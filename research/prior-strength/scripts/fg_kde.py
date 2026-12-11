import time, numpy as np
from probmetrics.utils import flatten_binary_probs
from expectation_isotonic.main import _make_unique
from expectation_isotonic.isotonic import isotonic_regression
from expectation_isotonic_dev.calarena.data import load_experiment
from expectation_isotonic_dev.grid_forward_backward import posterior_mean, log_kde_prior
from expectation_isotonic_dev.empirical_prior_calibrator import laplace_values, kernel_centres
for b, d, m in (("tabarena-binary","in_vehicle_coupon_recommendation","TabM_GPU"),("tabrepo-binary","spambase","RandomForest"),("tabarena-binary","in_vehicle_coupon_recommendation","Mitra_GPU")):
    e = load_experiment(b, d, m)
    sc = np.asarray(flatten_binary_probs(e.X_cal)); y = np.asarray(e.y_cal, float); o = np.lexsort((y, sc))
    thr, my, w, al, be = _make_unique(sc[o], y[o], np.ones(len(sc))); s, f = al-1, be-1
    inc = isotonic_regression(my, w, increasing=True).total_log_loss <= isotonic_regression(my, w, increasing=False).total_log_loss
    v = np.clip(laplace_values(s, f, increasing=inc), 1e-4, 1-1e-4)
    for bw in (1.0, None):
        c, h = kernel_centres(v, bw, float(np.log(v/(1-v)).std()))
        lp = log_kde_prior(c, h)
        res = {}
        for pm, q in ((3,10),(2,12)):
            t=time.time(); res[(pm,q)] = posterior_mean(s, f, lp, increasing=bool(inc), panel_mass=pm, nodes=q); dt=time.time()-t
            print(d[:10], m, len(s), "h", round(h,3), pm, q, f"{dt:.1f}s", flush=True)
        print("   self-convergence max diff", f"{np.abs(res[(3,10)]-res[(2,12)]).max():.1e}", flush=True)
