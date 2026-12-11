Opened by Claude Code, an AI coding agent.

Background: docs/prior-strength.md (PR to follow). Under the cone prior, adding one observation changes the prior on every other position, so a fit cannot be updated online by keeping a summary of past data.

Proposal: update the curve one observation at a time and average over random arrival orders, in the spirit of:

- Newton's predictive recursion (Newton 2002), which averages over permutations to remove order dependence;
- martingale posteriors (Fong, Holmes and Walker 2023, JRSS B), where the spread from imputing future data stands in for a posterior;
- recursive copula updates (Hahn, Martin and Walker 2018, JASA).

These references are from memory; check them before relying on them.

The starting curve and step sizes replace the prior. The open problem is keeping the curve monotone: an update u <- u + gamma_k K(t, t_new) (y - u) with a bump kernel K can break the order, so it needs either a projection (PAV) after each step or an update rule that preserves monotonicity.
