Brings `PerturbedInitialization` over from #2 as an opt-in initialization strategy. Each chain starts from its own random perturbation of the isotonic fit.

**The default is unchanged** (`LinearPreconditioningInitialization`). #2 made this the default; that seems better decided with convergence measurements.

Differences from #2:
- Starting points are sorted into the direction of the fit. #2 always sorted ascending, which breaks the constraint for decreasing fits.
- `IsotonicRegressionResult` gains an `increasing` field, since a single flat pool does not reveal its direction.
- `prior_alpha_beta` must be positive and `weight_factor` nonnegative.

Use with `ExpectationIsotonicRegression(initialization_method=PerturbedInitialization())`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
