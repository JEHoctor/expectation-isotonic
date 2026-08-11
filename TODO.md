# TODO

Roadmap items and known follow-up work for `expectation-isotonic`. Not a changelog — remove items once they land.

## Planned investigations

- **Alternative preconditioning strategies.** `_precondition` (in `src/expectation_isotonic/__init__.py`) currently
  separates tied pools with a fixed linear-ramp heuristic (`preconditioning_strength`). Consider alternatives and
  how they affect Gibbs mixing/convergence. See `docs/preconditioning.md` for the design write-up and a
  gradient-informed candidate that isn't implemented yet.
- **Alternative truncated-beta sampling strategies.** The current inverse-CDF approach
  (`_sample_truncated_beta`) is numerically fragile: `scipy.special.betainc`'s CDF can saturate to exactly 0.0/1.0
  at realistic `alpha`/`beta`/interval magnitudes, which can make `betaincinv` return a value outside the intended
  truncation bounds. A defensive `np.clip` guards against this today, but a more robust sampling algorithm (e.g.
  log-space computation, rejection sampling) would remove the need for that clamp rather than just contain it. See
  `dev/tests/test_truncated_beta_numerics.py` for the numerical evidence motivating this.
- **Formalize data allocation for development vs. comparison.** Establish a clear split between data used while
  developing/tuning this method and data used to compare it against other calibration methods, so method
  development doesn't leak into the comparison numbers.
- **Add constraint-boundary landmarks to the PCA Gibbs visualizations.** `DevEIR.plot_gibbs_chains_pca` and its
  variants (`_pca_3d`, `_pca_density`, `_pca_depth`) in `dev/src/expectation_isotonic_dev/dev_eir.py` project
  Gibbs chains into PCA space to check mixing, but don't mark the constraint boundary (e.g. the monotonic
  simplex edge) itself, so it isn't visible whether chains are exploring near the constraint or well inside the
  feasible region.
- **Experiment with bootstrapped isotonic regression.**

## Smaller deferred cleanups

- `_make_unique`'s `y_out` clamp (`min(max(..., 0.0), 1.0)`) is duplicated at two write sites; could be replaced
  with a single `np.clip` pass over the trimmed output array at the end.
- `fit()` rebinds `X, y = self._build_y(...)` to per-threshold arrays under the same names as the original
  per-sample `X, y`; consider renaming to `X_thresholds, y_thresholds` for clarity.
