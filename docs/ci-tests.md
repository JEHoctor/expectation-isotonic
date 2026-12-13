# CI test selection

The quality workflow, which runs on Forgejo Actions and on GitHub Actions for the GitHub mirror, runs the full offline pytest suite with coverage on changes to code, tests,
notebooks, project configuration, or the lockfile. This gives each code change the same runtime checks as
`just test` and lets lockfile updates exercise the project against the newly resolved dependencies.

| Tests | What they cover | When to run |
| --- | --- | --- |
| Core estimator and MCMC strategies (`tests/`) | Fit, prediction, parameter validation, diagnostics, and strategy coordination | Every quality run |
| Workbench tests in `dev/tests/` | Calibrator adapters, initialization helpers, and diagnostics and visualization APIs | Every quality run |
| Truncated-beta sampler regression in `dev/tests/test_truncated_beta_numerics.py` | The project sampler's behavior when the beta CDF saturates | Every quality run, including sampler changes |
| Three floating-point demonstrations in the same module | NumPy precision and SciPy CDF and inverse-CDF behavior | Every quality run while execution cost is negligible |
| CalArena tests marked `network` | Downloaded datasets and results, and parity with published baselines | On demand with `just test-network` |

The three dependency-only demonstrations each took less than 0.01 seconds in a local timing of the suite at
`a53a565` (90 offline tests in about 17 seconds with coverage). The sampler regression took about 0.03 seconds.
A separate workspace or a lockfile-only CI condition would add installation or scheduling work for negligible
runtime savings today.

If dependency-only tests become a meaningful cost, measure them separately before introducing a pytest marker or
dedicated workspace. A selective run should still trigger when the tests, Python version, test configuration, or
lockfile change. Keep project behavior regressions in the regular offline suite even when they share numerical
fixtures with dependency-only tests.
