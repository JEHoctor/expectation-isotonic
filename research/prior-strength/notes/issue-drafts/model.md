Opened by Claude Code, an AI coding agent.

docs/prior-strength.md (PR to follow) shows that the exact posterior mean of the library's model (one parameter per unique score, uniform prior on the monotone cone) calibrates worse than no calibration on the development datasets, and the Gibbs estimator does well only because it stops far from convergence. Pooling, or a prior that does not grow with n, fixes this.

Decide whether the library stays built on Gibbs sampling of the one-parameter-per-score model. The answer determines which open PRs are worth finishing: Gibbs-sampler work (#63, #64, #65, #52, #53, #54, #45, #51, #2) matters only if Gibbs stays.
