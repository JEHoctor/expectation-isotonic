"""Figures for docs/prior-strength.md. Run from the directory holding the result CSVs; writes figures/*.png."""
import os, sys
import numpy as np, polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False, "axes.axisbelow": True,
})
os.makedirs("figures", exist_ok=True)
which = set(sys.argv[1:]) or {"prior", "curves", "sweeps", "iteration", "subset", "dispersion", "tails"}

def dataset_mean(df, cols, by=()):
    """Mean within dataset, then over datasets (the convention used throughout)."""
    return df.group_by(*by, "dataset").agg(pl.col(cols).mean()).group_by(*by).agg(pl.col(cols).mean())

def ref_line(ax, y, label, x, va="bottom"):
    ax.axhline(y, color=REF, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(x, y, f" {label}: {y:.3f}", color=TEXT2, va=va, fontsize=9)

# 1. The prior's marginals tighten as n grows -------------------------------------------------------------------
if "prior" in which:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, n in zip(axes, (10, 100, 1000)):
        i = np.arange(1, n + 1); t = i / (n + 1)
        lo, hi = stats.beta.ppf(0.05, i, n + 1 - i), stats.beta.ppf(0.95, i, n + 1 - i)
        ax.fill_between(t, lo, hi, color=SERIES[0], alpha=0.25, lw=0, label="90% interval of u_i")
        ax.plot(t, t, color=SERIES[0], label="mean i / (n + 1)")
        ax.set_title(f"n = {n}"); ax.set_xlabel("rank t = i / (n + 1)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("u_i before seeing data")
    axes[0].legend(loc="upper left")
    fig.suptitle("The uniform prior on the monotone cone pins every curve to the diagonal as n grows",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig("figures/prior_marginals.png"); plt.close(fig)

# 2. Calibration curves on one experiment ---------------------------------------------------------------------
if "curves" in which:
    exec(open("iter.py").read().split("INITS =")[0].replace("H = float(sys.argv[1]); K = int(sys.argv[2])", ""))
    from expectation_isotonic_dev.forward_backward import posterior_mean
    from expectation_isotonic_dev.forward_backward_calibrator import ForwardBackwardCalibrator
    from expectation_isotonic.main import _make_unique as mu
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (b, d, m) in zip(axes, [("tabrepo-binary", "kdd_el_nino-small", "CatBoost"),
                                    ("tabrepo-binary", "kdd_el_nino-small", "NeuralNetTorch")]):
        e = load_experiment(b, d, m)
        scores = np.asarray(flatten_binary_probs(e.X_cal)); labels = np.asarray(e.y_cal, dtype=float)
        o = np.lexsort((labels, scores))
        thr, _, w, al, be = mu(scores[o], labels[o], np.ones(len(scores)))
        s, f = al - 1, be - 1
        inc = isotonic_regression(s / w, w, increasing=True).total_log_loss <= isotonic_regression(s / w, w, increasing=False).total_log_loss
        t = (np.cumsum(w) - w / 2) / w.sum()
        iso = isotonic_regression(s / w, w, increasing=inc)
        iso_v = np.empty(len(s))
        for a, z in zip(iso.blocks[:-1], iso.blocks[1:]):
            iso_v[a:z] = s[a:z].sum() / w[a:z].sum()
        fb = posterior_mean(al, be, increasing=inc)
        pooled = ForwardBackwardCalibrator("isotonic"); pooled.fit(e.X_cal, e.y_cal)
        pooled_v = np.interp(thr, pooled.thresholds_, pooled.values_)
        v = np.clip(laplace_values(s, f, inc), EPS, 1 - EPS)
        for _ in range(10):
            v = smooth_step(s, f, v, 1.0, inc)
        ts = get_calibrator("temp-scaling"); ts.fit(e.X_cal, e.y_cal)
        q = thr if np.ndim(e.X_cal) == 1 else np.asarray(expand_binary_probs(thr))
        ts_v = np.asarray(flatten_binary_probs(ts.predict_proba(q)))
        # equal-count bins of the raw labels
        cw = np.cumsum(w); edges = np.unique(np.searchsorted(cw, np.linspace(0, cw[-1], 21)[1:-1]))
        edges = edges[(edges > 0) & (edges < len(t))]; bt = [x.mean() for x in np.split(t, edges)]; by = [a.sum() / b.sum() for a, b in zip(np.split(s, edges), np.split(w, edges))]
        ax.scatter(bt, by, s=28, color="#bdbdbd", zorder=2, label="observed rate, 20 equal-count bins")
        ax.plot(t, t, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(0.80, 0.74, "diagonal", color=TEXT2, fontsize=9)
        ax.step(t, iso_v, where="mid", color=SERIES[0], lw=1.5, label="isotonic (MLE)")
        ax.plot(t, fb, color=SERIES[1], label="fb-unpooled (exact posterior mean)")
        ax.plot(t, pooled_v, color=SERIES[2], label="fb-isotonic-pools")
        ax.plot(t, v, color=SERIES[6], label="empirical prior, h = 1, 10 steps")
        ax.plot(t, ts_v, color=SERIES[3], label="temperature scaling")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"kdd_el_nino / {m}", pad=20)
        ax.annotate(f"{len(thr)} unique scores, {int(s.sum())} of {int(w.sum())} calibration points positive", (0, 1.015), xycoords="axes fraction", color=TEXT2, fontsize=8.5, va="bottom")
        ax.set_xlabel("rank of calibration score"); ax.set_ylabel("predicted probability")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig("figures/curves.png"); plt.close(fig)

# 3. Strength sweeps --------------------------------------------------------------------------------------------
if "sweeps" in which:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    weak = pl.read_csv("weak_results.csv").join(pl.read_csv("weak_results_large_c.csv").select("dataset", "model", pl.col("^(dp|jump)-c.*$")), on=["dataset", "model"])
    cs = [1, 3, 10, 30, 100, 300, 1000]
    ax = axes[0]
    for k, (prior, label) in enumerate((("dp", "Dirichlet increments"), ("jump", "jump prior"))):
        c_ok = [c for c in cs if f"{prior}-c{c}_logloss" in weak.columns]
        y = [dataset_mean(weak, f"{prior}-c{c}_logloss")[f"{prior}-c{c}_logloss"][0] for c in c_ok]
        ax.plot(c_ok, y, color=SERIES[k], marker="o", label=label)
    for name, label, va in (("fb-isotonic-pools", "fb-isotonic-pools", "top"), ("base-model", "no calibration", "bottom")):
        ref_line(ax, dataset_mean(weak, f"{name}_logloss")[f"{name}_logloss"][0], label, 1, va)
    ax.set_xscale("log"); ax.set_ylim(0.23, 0.31)
    ax.set_xlabel("prior mass c (log scale)"); ax.set_ylabel("test log loss")
    ax.set_title("Priors that let neighbors tie, unpooled (38 experiments)")
    ax.legend(loc="center left")
    ax = axes[1]
    wt = pl.read_csv("weight_results.csv").filter(pl.col("fit") == "unpooled")
    a = dataset_mean(wt, "logloss", ("w",)).sort("w")
    ax.plot(a["w"], a["logloss"], color=SERIES[0], marker="o", label="unpooled, shapes 1 + w * counts")
    ref = pl.read_csv("laplace_results.csv").join(wt.select("dataset", "model").unique(), on=["dataset", "model"])
    for name, label, va in (("fb-isotonic-pools", "fb-isotonic-pools", "bottom"), ("base-model", "no calibration", "top")):
        ref_line(ax, dataset_mean(ref, f"{name}_logloss")[f"{name}_logloss"][0], label, 1, va)
    ax.set_xscale("log", base=2); ax.set_xlabel("data weight w (log scale)")
    ax.set_title("Up-weighting the data (10-experiment subset)")
    ax.legend(loc="upper right")
    fig.text(0.01, 0.005, "Off scale on the left: Dirichlet c = 1000 (0.383) and fb-unpooled (0.330).", color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figures/sweeps.png"); plt.close(fig)

# 4. Self-iteration -----------------------------------------------------------------------------------------------
if "iteration" in which:
    it = pl.read_csv("iter_h1.0.csv")
    a = dataset_mean(it, ["logloss", "step_max"], ("init", "it")).sort("init", "it")
    order = ["laplace", "isotonic", "platt", "temp-scaling", "affine-scaling", "quadratic-scaling", "beta"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, init in enumerate(order):
        d = a.filter(pl.col("init") == init)
        axes[0].plot(d["it"], d["logloss"], color=SERIES[k], marker="o", ms=4, label=init)
        d2 = d.drop_nulls("step_max")
        axes[1].plot(d2["it"] + 1, d2["step_max"], color=SERIES[k], marker="o", ms=4, label=init)
    axes[0].set_xlabel("step (0 = starting curve)"); axes[0].set_ylabel("test log loss")
    axes[0].set_title("Every start converges to about the same curve (h = 1)")
    axes[1].set_yscale("log"); axes[1].set_xlabel("step"); axes[1].set_ylabel("largest change in any position")
    axes[1].set_title("Step size shrinks geometrically")
    axes[0].legend(loc="upper right", ncols=2, fontsize=8.5)
    fig.text(0.01, 0.005, "Mean over the 10 experiments with <= 1,000 unique scores; this subset is unrepresentative.",
             color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figures/iteration.png"); plt.close(fig)

# 5. Which methods beat no calibration, all 38 vs the 10-experiment subset -------------------------------------------
if "subset" in which:
    r = pl.read_csv("laplace_results.csv")
    sub = pl.read_csv("iter_h1.0.csv").select("dataset", "model").unique()
    methods = ["fb-isotonic-pools", "laplace", "fb-10-bins", "eir-gibbs", "ivap", "affine-scaling", "temp-scaling",
               "quadratic-scaling", "beta", "platt", "fb-unpooled"]
    SHORT = {"kdd_el_nino-small": "kdd_el_nino", "spambase": "spambase", "in_vehicle_coupon_recommendation": "in_vehicle_coupon", "hazelnut-spread-contaminant-detection": "hazelnut"}
    datasets = ["kdd_el_nino-small", "spambase", "in_vehicle_coupon_recommendation", "hazelnut-spread-contaminant-detection"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for ax, (df, title) in zip(axes, ((r, "All 38 development experiments"), (r.join(sub, on=["dataset", "model"]), "The 10-experiment subset"))):
        for k, d in enumerate(datasets):
            dd = df.filter(pl.col("dataset") == d)
            if dd.height == 0: continue
            x = [(dd[f"{m}_logloss"] - dd["base-model_logloss"]).mean() for m in methods]
            ax.scatter(x, np.arange(len(methods)) + (k - 1.5) * 0.12, color=SERIES[k], s=30, zorder=3,
                       label=f"{SHORT[d]} ({dd.height})")
        overall = [dataset_mean(df.with_columns((pl.col(f"{m}_logloss") - pl.col("base-model_logloss")).alias("d")), "d")["d"][0] for m in methods]
        ax.scatter(overall, np.arange(len(methods)), marker="|", s=260, color=TEXT, zorder=4, label="mean over datasets")
        ax.axvline(0, color=REF, lw=1.2, ls=(0, (4, 3)))
        ax.set_xlim(-0.035, 0.03); ax.set_title(title)
        ax.set_xlabel("log loss minus no calibration (left = better)")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
    axes[0].set_yticks(np.arange(len(methods)), methods); axes[0].invert_yaxis()
    fig.text(0.01, 0.005, "fb-unpooled clipped on the right (about +0.08 overall). Legend counts = experiments per dataset.",
             color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figures/subset.png"); plt.close(fig)

# 6. Dispersion control ------------------------------------------------------------------------------------------
if "dispersion" in which and os.path.exists("dispersion_results.csv"):
    dr = pl.read_csv("dispersion_results.csv")
    a = dataset_mean(dr, ["logloss", "sd"], ("init", "variant", "it")).sort("it")
    variants = [("kde", "fixed h = 1"), ("vp", "spread preserved each step, Silverman h"), ("vp-anchor", "spread held at the start's")]
    inits = ["laplace", "isotonic", "temp-scaling"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for j, init in enumerate(inits):
        for k, (v, label) in enumerate(variants):
            d = a.filter((pl.col("init") == init) & (pl.col("variant") == v))
            axes[0, j].plot(d["it"], d["sd"], color=SERIES[k], marker="o", ms=4, label=label)
            axes[1, j].plot(d["it"], d["logloss"], color=SERIES[k], marker="o", ms=4, label=label)
        axes[0, j].set_title(f"start: {init}")
        axes[1, j].set_xlabel("step")
    axes[0, 0].set_ylabel("SD of logit(curve) over positions"); axes[1, 0].set_ylabel("test log loss")
    axes[0, 0].legend(loc="best", fontsize=8.5)
    fig.text(0.01, 0.005, "Mean over the 10 experiments with <= 1,000 unique scores.", color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figures/dispersion.png"); plt.close(fig)

# 7. Tails: lowest fitted value by step -------------------------------------------------------------------------------
if "tails" in which and os.path.exists("dispersion_results.csv"):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    dr = pl.read_csv("dispersion_results.csv").filter(pl.col("init") == "laplace")
    series = [("Gaussian kernel, h = 1", dr.filter(pl.col("variant") == "kde")),
              ("Gaussian, spread held at the start's", dr.filter(pl.col("variant") == "vp-anchor")),
              ("piecewise-linear CDF, tail = half end pool", pl.read_csv("pl_results.csv")),
              ("piecewise-linear CDF, tail <= 1 / (n + 1)", pl.read_csv("pl_tail_results.csv"))]
    for k, (label, df) in enumerate(series):
        g = df.filter(pl.col("dataset") == "kdd_el_nino-small").group_by("it").agg(pl.col("lo").median()).sort("it")
        ax.plot(g["it"], g["lo"], color=SERIES[[0, 6, 1, 2][k]], marker="o", ms=4, label=label)
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("lowest fitted probability (median, log scale)")
    ax.set_title("The lowest fitted value keeps falling under iteration")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.text(0.01, 0.005, "Median over the 8 kdd_el_nino experiments, starting from Laplace-smoothed isotonic (clipped to [1e-4, 1 - 1e-4]). Piecewise-linear runs stop at step 6.", color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figures/tails.png"); plt.close(fig)
