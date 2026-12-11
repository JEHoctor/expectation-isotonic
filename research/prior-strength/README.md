# Prior-strength scratch work

Unpolished scripts, raw results and figures behind `docs/prior-strength.md` (PR #73). They were kept so the work survives
outside the session scratchpad. They are not part of the package, not linted, and not meant to be merged into `main`
(Ruff's `select = ["ALL"]` would reject them). Issue #71 tracks porting the parts worth keeping into the workbench.

## Running

Run from `results/` (the scripts read and write CSVs in the current directory) with this branch's workspace
environment, which includes `expectation_isotonic_dev` from #66:

    cd research/prior-strength/results
    uv run --no-sync python ../scripts/iter.py 1.0 10

Several scripts monkeypatch `expectation_isotonic_dev.forward_backward_calibrator.posterior_mean`. `pl.py`, `pl_tail.py`
and `dispersion.py` `exec` the top of `iter.py`, so keep `iter.py` next to them (copy it into the working directory or
run from `scripts/` with the CSVs alongside). All runs use the CalArena development split only.

Each `curves/*.npy` holds rows (unique thresholds, starting curve, curve after 10 steps, successes, failures).

The unpooled grid forward-backward (`prior.py`, `isoprior.py`, `iter.py`, `pl.py`, `dispersion.py`) is inaccurate when
positions far outnumber grid cells, so those runs are limited to the 10 experiments with at most 1,000 unique scores.
That subset is unrepresentative; see the caveat in `docs/prior-strength.md`.

## Scripts

Prior-strength study (this follow-up to #66):

| script | what it does | results |
|---|---|---|
| `prior.py` | Beta(a, a) per-position prior on the cone, logit-grid forward-backward; `check` compares with the exact method | `prior_results.csv`, `prior_run.txt` |
| `weight.py` | shapes 1 + w * counts (tempered likelihood), exact posterior mean | `weight_results.csv`, `weight_run.txt` |
| `laplace.py` | Laplace-smoothed isotonic on the same pools and interpolation as fb-isotonic-pools | `laplace_results.csv` (also holds every #66 baseline column) |
| `weak.py`, `weak_large.py` | Dirichlet-increment and jump priors, unpooled | `weak_results*.csv` |
| `band.py` | monotonicity only for j - i >= sqrt(n), blocked Gibbs, plus a no-data check | `band_results.csv`, `band_run.txt` |
| `isoprior.py` | empirical prior: logit KDE of Laplace-smoothed isotonic values, one step | `isoprior_results.csv` |
| `iter.py` | empirical prior, self-iterated, from 7 starting curves; argument: h, steps | `iter_h1.0.csv`, `iter_h0.3.csv` |
| `pl.py`, `pl_tail.py` | empirical prior with a piecewise-linear CDF (no bandwidth), two tail-mass rules | `pl_results.csv`, `pl_tail_results.csv` |
| `dispersion.py` | empirical prior with variance-preserving kernels; saves start and final curves | `dispersion_results.csv`, `curves/*.npy` |
| `figures.py` | the figures in `figures/` (also copied to `docs/figures/prior-strength/`); arguments select figures | |

`fb_results.csv` and `fb_summary.txt` are the #66 study output that the scripts above compare against.

Earlier work on truncated Beta sampling and the Gibbs sampler (#62, #63 to #66):

| script | what it does |
|---|---|
| `exact.py`, `exact_check.py` | first grid forward-backward prototype, checked against rejection sampling |
| `survey.py` | sizes and shape parameters of the development datasets |
| `speed.py`, `bench_vec.py`, `probe.py`, `trial.py`, `diagnose.py`, `baseline.py` | sampler timing, vectorization benchmarks and bit-identity checks (#63) |
| `clip.py` | where the inverse-CDF sampler puts mass on interval bounds (#54) |
| `refactor.py` | one-off source rewrite used while splitting the Gibbs module |
| `download.py` | download the CalArena data into the Hugging Face cache |

## Notes

`notes/` holds the PR #62 implementation plan, drafts of PR descriptions and comments, and drafts of issues #67 to #72
as posted.

Not kept: bit-identity snapshots (`*.npz`, up to 34 MB, regenerable with `baseline.py`), text extracted from the papers
in the untracked `Isotonic_regression.zip`, and the `git archive` copy of the #66 sources the scripts were first run
against.

## Spectral grid (branch `dev/fast-grid-forward-backward`)

Prototypes behind `expectation_isotonic_dev.grid_forward_backward`. `fastgrid.py` is the last prototype, which still
contains the window search that was abandoned (see `docs/grid-forward-backward.md` on that branch for why). Run
these with that branch's `dev/src` and `src` on `PYTHONPATH`.

| script | what it does | results |
|---|---|---|
| `fg_check.py`, `fg_check2.py`, `fg_tune.py` | accuracy and speed against the exact method on synthetic data | |
| `fg_old.py` | the old 20,000-cell grid on the same problems | |
| `fg_win.py`, `fg_diag*.py` | diagnosing why windows from a coarse pass fail | |
| `fg_nan.py` | the overflow fixed by the per-panel reference scale | |
| `fg_kde.py` | self-convergence with empirical priors on real experiments | |
| `fg_real.py` | grid against exact on all 38 development experiments | `grid_vs_exact_dev.csv` |

`empirical_prior_dev.csv` and `empirical_prior_dev_run.txt` are the output of
`python -m expectation_isotonic_dev.empirical_prior_study --steps 5 --jobs 6`, run with a 0.5-logit panel floor.
