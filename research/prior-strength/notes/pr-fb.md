Tests whether forward-backward is a viable post-hoc calibrator, on the CalArena development split only (4 datasets, 38 experiments). Everything is in `dev/`; the library is unchanged. Full results are in `docs/forward-backward.md`.

**Answer: not for the current model, yes after pooling.**

- For integer shapes, posterior means can be computed exactly with no grid or MCMC (15 s at 8,000 unique scores).
- With one position per unique score, the exact answer is worse than no calibration: the uniform prior over monotone curves pulls hard toward `rank / (n + 1)`.
- Gibbs converges to that same answer given enough rounds. On the experiment checked, **today's estimator does well because it stops far from convergence.**
- Pooling over the isotonic fit first gives the lowest mean log loss of the methods tried (0.2371; next best baseline, IVAP, 0.2399; affine scaling, 0.2444), in under 0.1 s per fit.

**Limits:** competitive, not shown to be better (20 wins, 18 losses against affine scaling). The pooling variant was picked on these results, and no comparison-split data was used.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
