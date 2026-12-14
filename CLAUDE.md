# CLAUDE.md

This file provides guidance to Claude Code and OpenAI Codex when working with code in this repository.

## What this is

`expectation-isotonic` is a post-hoc calibration method for binary classifiers. `ExpectationIsotonicRegression`
mimics the API of `sklearn.isotonic.IsotonicRegression` but, instead of returning the PAVA point estimate, treats each
unique X value as a truncated-beta posterior (truncated by its monotonic neighbors) and Gibbs-samples that posterior to
produce a calibration curve. Requires Python 3.14 (`.python-version` is authoritative).

## Workspace layout

This is a `uv` workspace with two packages:

- `src/expectation_isotonic/` — the publishable library. Dependencies are deliberately narrow (NumPy, SciPy,
  and scikit-learn).
- `dev/src/expectation_isotonic_dev/` — a private workbench (`Private :: Do Not Upload`) that depends on the library
  plus heavy tooling (ArviZ, probmetrics, plotly, pacmap, huggingface-hub, torch indirectly). See README for the C compiler
  requirement it imposes on `uv sync`.
- `tests/` tests the library; `dev/tests/` tests the workbench. `notebooks/` holds exploratory work and is
  type-checked too.

## Commands

All recipes are in the `justfile`; `just --list` shows them. The important ones:

```bash
just sync          # sync all workspace packages with automatic CPU/CUDA selection (see README)
just check         # lint + fmt-check + typecheck + test, CI-style
just test          # pytest with coverage over tests/ and dev/tests/ (network tests deselected)
just test-network  # only tests marked "network" (downloads CalArena data from HuggingFace/GitHub)
just lint / lint-fix / fmt / fmt-check
just ty            # ty type checker
just mypy          # mypy (strict) + nbqa mypy over notebooks/
```

Run a single test with `uv run --no-sync pytest tests/test_expectation_isotonic_regression.py::test_name -vv`.
Forgejo Actions runs the quality checks in `.forgejo/workflows/quality.yaml`, and GitHub Actions runs the same checks
from `.github/workflows/` on the GitHub mirror. Keep the two sets of workflows in step.
Releases are published to PyPI by running `.github/workflows/publish.yml` by hand on GitHub, with PyPI trusted
publishing through the `pypi` environment. Bump the version in `pyproject.toml` first.
Tests that need the network carry `pytestmark = pytest.mark.network` and are excluded by default via `addopts`.
See [CI test selection](docs/ci-tests.md) for which checks run on each change.

No statistical tests in pytest. Tests check properties of the code, such as which shapes reach which positions; they do
not measure statistical properties of a method, such as how closely a sampler's draws match its target distribution.
Put those comparisons in scripts in the dev workspace. A test may use a seeded random draw to check a property of the
code when a failure can only mean a bug; say so in a comment next to the test.

The dev package exposes a CLI: `uv run --no-sync eir-benchmark --benchmark cv-binary --out results.csv` runs the estimator
against a CalArena benchmark.

## Code conventions enforced by tooling

- Ruff with `select = ["ALL"]`, 120-column lines, **Google-style docstrings** (`convention = "google"`). Docstrings
  use `name (type): description` in `Args:`; multi-valued returns are documented one named component per line under
  `Returns:`.
- mypy runs in `strict` mode and `ty` also runs; both must pass. Suppressions for sklearn's untyped/private API use
  paired comments like `# type: ignore[...]  # ty: ignore[...]`.
- `X`, `unique_X`, `X_cal`, `X_test` are whitelisted names (sklearn convention).

## Architecture of the library (`src/expectation_isotonic/main.py`)

The fit pipeline in `ExpectationIsotonicRegression._build_y` is:

1. **Validate** — `fit()` checks y ∈ [0, 1] (fractional y only if `allow_fractional_y`), and `_validate_params()`
   runs at fit time (not `__init__`) so `set_params`/`clone` round-trip. Parameter validation is hand-rolled
   (`InvalidParameterError`) rather than using sklearn's private `_parameter_constraints`.
2. **Deduplicate** — `_make_unique` sorts/merges duplicate X values (eps-tolerant, so X is kept in its own dtype
   while y is forced to float64) and returns per-unique-X weighted-mean y, summed weight, and the beta-posterior shape
   parameters `alpha`/`beta` (each initialized to 1, incremented by `y*w` and `(1-y)*w`).
3. **Isotonic fit** — `isotonic_regression` wraps `scipy.optimize.isotonic_regression` with a [0, 1] clamp; it is
   run both increasing and decreasing and `_pool_log_loss` (computed directly from PAVA's pools via binary entropy)
   picks the lower total loss when `increasing="auto"`, with ties going to increasing.
4. **Initialize** — `initialization/preconditioning.py` turns flat PAVA pools into ramps and repeats the result
   across chains. Custom initialization strategies receive the isotonic fit and return one starting state per chain.
5. **Sample** — `sampling/gibbs/main.py` uses even/odd index groups. Each parameter is drawn from its beta
   posterior truncated to its neighbors' current values by a strategy from `sampling/gibbs/truncated_beta/`. The
   default inverse CDF strategy clips draws to the bounds even when `betainc` saturates to 0 or 1 (see
   `dev/tests/test_truncated_beta_numerics.py`).
   With diagnostics enabled, the estimator retains draws, both trial isotonic fits, the chosen direction, and every chain's starting curve
   in `diagnostics_`.
6. **Terminate** — the estimator checks the termination strategy between batches. By default, `termination/fixed.py`
   requests 1,000 draws per chain in one batch. `FixedDrawCount(rounds=..., batch_size=...)` stops at the first
   check at or above its requested draw count. The estimator checks `max_draws` per chain at batch boundaries, so
   the final batch can exceed the budget. It averages the batch means and records the outcome in `converged_` and
   `n_draws_`. If the checker rejects the final batch, the predictor is fitted from the available draws and
   `fit()` raises `MCMCConvergenceError` or emits `ConvergenceWarning` according to `on_nonconvergence`.
7. **Build predictor** — the posterior mean at each unique X becomes `X_thresholds_`/`y_thresholds_` and `_build_f`
   installs a linear `interp1d` (rebuilt on unpickle, since `f_` is dropped from state).

Several defensive `[0, 1]` clamps (`_make_unique`, `isotonic_regression`, `sample_truncated_beta`) exist because
downstream `entr`/`log` calls turn a 1-ULP overshoot into NaN; don't remove them.

## Architecture of the dev workbench

- `dev_eir.DevEIR` subclasses the estimator with dev defaults (`diagnostics=True`, `out_of_bounds="clip"`) and adds
  ArviZ conversion plus PCA/PaCMAP chain-mixing plots.
- `calibrator.EIRCalibrator` adapts `DevEIR` to probmetrics' `Calibrator` interface (binary only; compose with
  probmetrics' one-vs-rest/one-vs-one wrappers for multiclass).
- `experiment.Experiment` is the shared `(X_cal, y_cal, X_test, y_test)` record consumed by both data sources:
  `calarena/` (HuggingFace-hosted CalArena benchmark, results compared against CalArena's published GitHub numbers)
  and `synthetic/` (scenarios with known ground-truth calibration functions).

## Project site

`website/` is a Quarto website, published to https://jehoctor.github.io/expectation-isotonic/ by
`.github/workflows/pages.yml` when `main` reaches GitHub. CI installs Quarto with the official setup action, at the
version pinned by `quarto-cli==` in the `site` dependency group. Preview locally with
`uv run --group site quarto preview website`; the group is not installed by default.

The Notebooks section shows notebooks from `notebooks/`, listed in `website/_copy-notebooks.ts`, which copies them into
`website/notebooks/` before each render. They are rendered from their saved outputs, not executed, so save a notebook
with its outputs.

AI-written reports go in `website/reports/` as copies pinned to the commit they describe, not as links to a branch.
Their front matter needs `provenance: ai`, `agent`, `source-branch` and `source-commit` (the full SHA). The filter
`website/_filters/provenance.lua` adds the label at the top of the page from those fields, and fails the build if a report
lacks them.

## Roadmap

Track planned investigations and follow-up work in the repository's Forgejo issue tracker.
See [docs/preconditioning.md](docs/preconditioning.md) for the gradient-informed preconditioning design.

## Agent attribution

- Name branches for AI-initiated exploratory work with the `ai/` prefix. See [docs/branches.md](docs/branches.md)
  for what `ai/` means and what it takes for a change to reach `main`.
- Add a `Co-Authored-By` trailer to commits you contribute to. Codex uses
  `Co-Authored-By: OpenAI Codex <noreply@openai.com>`. Claude Code uses its model name when known, for example
  `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`.
- Identify yourself in Forgejo contributions you publish. Start a pull request or issue description with
  “Opened by Codex, an AI coding agent.” or “Opened by Claude Code, an AI coding agent.”
  Sign comments with “— Codex, AI coding agent” or “— Claude Code, AI coding agent.”
