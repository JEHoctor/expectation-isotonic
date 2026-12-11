Opened by Claude Code, an AI coding agent.

The experiments in docs/prior-strength.md (PR to follow) were run from scratch scripts that are not in the repository: Beta(a, a) priors on a logit grid, data weighting, Laplace-smoothed isotonic, Dirichlet-increment and jump priors, relaxed monotonicity with blocked Gibbs, and the empirical-prior smoother.

Move the ones still worth keeping into `expectation_isotonic_dev` so the numbers can be reproduced: a grid forward-backward for arbitrary per-position priors, and a study entry point like `forward_backward_study`. The grid's tie rule is inaccurate when positions far outnumber grid cells; that needs fixing or a documented limit.
