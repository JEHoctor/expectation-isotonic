Opened by Claude Code, an AI coding agent.

Background: docs/prior-strength.md (PR to follow). The uniform prior on the monotone cone pulls the posterior toward the straight line in rank space with a strength that grows with the number of unique scores, so it never washes out.

Proposal: map scores to rank space with the empirical CDF of the calibration scores, then use a Dirichlet process prior on the increasing curve over [0, 1]:

- base measure H = a fitted logistic (Platt) curve over ranks, instead of the straight line H(t) = t used in the Dirichlet-increment experiment (0.2400 log loss unpooled over 38 development experiments, against 0.2371 for fb-isotonic-pools);
- mass c chosen per dataset by marginal likelihood;
- optionally bound or taper H in logit space, as a prior against extreme probabilities that no realistic calibration set can support.

The marginal at rank t is Beta(c H(t), c (1 - H(t))). The posterior mean is strictly increasing whenever H is, so it creates no ties.

Computation: forward-backward on a logit grid (accurate up to about 1,000 positions as currently written), or Gibbs sampling with an auxiliary variable per position, which keeps truncated Beta conditionals: low = max(l, r - (r - u) w^(-1/(1-a))), high = min(r, l + (u - l) v^(-1/(1-a))), with v, w ~ U(0, 1). Mixing of that sampler is untested.

Done when: results on the development split compared with fb-isotonic-pools, Laplace-smoothed isotonic and affine scaling, on log loss and Brier.
