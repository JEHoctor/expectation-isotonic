Brings `CompoundTermination` over from #2 as an opt-in termination strategy: stop once every parameter has bulk ESS above 400 and rank-normalized R-hat below 1.01 (both configurable). Adds `arviz-stats` as a runtime dependency.

**The default is unchanged** (`FixedDrawCount`). I would not make this the default yet; see below.

Differences from #2:
- `n_chains=1` raises a clear error. R-hat is NaN for one chain, so it could never terminate.
- `_period` is now `batch_size`, validated like `FixedDrawCount`'s.
- Progress is logged at debug level.

**Cost on synthetic binary data** (distinct scores, 5 chains, default thresholds, on `main`'s sampler)

| unique scores | result |
|---|---|
| 20 | converged after 10,000 rounds (4 s) |
| 100 | not converged after 24,000 rounds (2 min) |
| 300 | not converged after 13,000 rounds (2 min) |

Most of that time is the diagnostics, not sampling: one check over 100 parameters takes 0.3 s at 1,000 draws per chain and 8 s at 24,000, and it is repeated over all draws every batch. All draws are also kept in memory. Checking at growing intervals, or on a subset of parameters, would be natural follow-ups.

Related: #52 adds ESS and R-hat termination for workbench fits and may be superseded by or merged with this.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
