Sweeps all chains together, removing the Python loop over chains in `GibbsSamplerState.sample`. The loop over rounds stays: each sweep depends on the previous one.

**Behaviour change:** seeded results differ when `n_chains > 1`, because random numbers are now consumed round by round across chains. With one chain they are identical. With a deterministic strategy, old and new draws are identical for 1 and 5 chains at n = 10 to 10,000.

**Microseconds per round, 5 chains** (best of 7; the cheap strategy returns midpoints, exposing loop overhead)

| n | InverseCDF old → new | cheap old → new |
|---|---|---|
| 10 | 128 → 41 | 25 → 7 |
| 100 | 187 → 109 | 26 → 9 |
| 1,000 | 829 → 747 | 37 → 24 |
| 10,000 | 7025 → 6641 | 137 → 114 |

**What a faster sampler could now gain** (all shapes Beta(2,1)/(1,2), closed form vs. inverse CDF, whole sweep; the closed form is a throwaway prototype, not part of this PR)

| n | before | after |
|---|---|---|
| 10 | 0.9x | 1.1x |
| 100 | 1.2x | 2.3x |
| 1,000 | 3.5x | 5.4x |
| 10,000 | 6.4x | 6.5x |

Per draw, the closed form takes about 18 ns against about 120 ns for inverse CDF at these shapes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
