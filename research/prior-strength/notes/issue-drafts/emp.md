Opened by Claude Code, an AI coding agent.

Background: docs/prior-strength.md (PR to follow), section "A prior built from the isotonic fit".

The empirical-prior smoother gives every position the same prior G, built from a first fit, and restricts it to the monotone cone. Sorted draws from G concentrate on G's quantile curve, so the posterior is pulled toward the first fit instead of the straight line. With G from the Laplace-smoothed isotonic fit (logit kernel, h = 1) it scores 0.2694 / 0.1707 (log loss / Brier, 10 development experiments), tying Laplace-smoothed isotonic.

Open questions:

- Cross-fitting: build G from other folds so the data is not used twice.
- Tempering: raise the prior to a power lambda < 1, chosen by marginal likelihood or cross-validation.
- Bandwidth h: wider was better up to h = 1; as h grows G approaches Beta(0, 0), which did worse.
- Self-iteration and starting from other methods' curves (Platt, beta, affine, ...): see the PR for first results.
- A grid that stays accurate beyond 1,000 positions, or pooling first.
