Adds `docs/prior-strength.md`: research notes from the follow-up to #66 on why the unpooled model's exact posterior mean calibrates worse than no calibration, and what was tried to fix it. Docs only, no code.

Stacked on #66 (base branch `dev/forward-backward-study`), because the notes build on its forward-backward study.

## Contents

- **Why the prior is strong.** The uniform prior on the monotone cone is the law of n sorted uniforms. A large-deviation heuristic puts the prior on the curve's shape at about exp(n ∫ log Q′), peaked at the straight line in rank space. Prior and data therefore weigh in at a ratio of 1 to (observations per unique score), so with continuous scores the prior never washes out. Pooling fixes this.
- **Attempts to weaken the prior:**
  - other Beta shapes;
  - up-weighting the data;
  - Laplace-smoothed isotonic;
  - Dirichlet-increment and jump priors;
  - monotonicity only between positions at least √n apart;
  - an empirical prior built from a first fit, with self-iteration, other methods' curves as starts, and a piecewise-linear CDF.

  None beats forward-backward on isotonic pools.
- **A Bayesian calibration process cannot ignore X.** A monotone random function with the same marginal law at two points is constant between them. This suggests mapping scores to rank space with the empirical CDF and then using a prior whose strength does not grow with n.

## Caveats

- The experiments ran from scratch scripts that are not in the repository, so the numbers can't be reproduced from this branch yet (#71).
- Several tables use only the 10 development experiments with at most 1,000 unique scores. That subset is unrepresentative, so those tables compare variants with each other and can't show whether a method beats no calibration. The doc explains why.

## Open directions (issues)

- #67 Dirichlet process prior over ranks centered on a logistic fit
- #68 Develop the empirical-prior smoother
- #69 Explore predictive recursion with random arrival orders
- #70 Add Brier score and smoothing baselines to the forward-backward study
- #71 Port the prior-strength experiments into the workbench
- #72 Decide whether to keep Gibbs sampling of the one-parameter-per-score model

🤖 Generated with [Claude Code](https://claude.com/claude-code)
