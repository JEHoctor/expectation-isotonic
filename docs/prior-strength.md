# The strength of the uniform monotone prior

Research notes. They follow up [forward-backward.md](forward-backward.md), which found that the exact posterior mean of
the unpooled model calibrates worse than no calibration. These notes explain why, record the attempts to fix it, and
list open directions. The open directions have their own issues.

The experiments were scratch scripts and are not in the repository yet. All were run on the CalArena development split
(4 datasets) only; the comparison split was not used. Unless stated otherwise, metrics are averaged within each dataset
and then over datasets. Lower is better.

## The model

The library's model has one parameter per unique score, u_1 <= ... <= u_n, with posterior density proportional to
the product of u_i^(alpha_i - 1) (1 - u_i)^(beta_i - 1), where alpha_i = 1 + successes and beta_i = 1 + failures.

## Why the prior is strong

With Beta(1, 1) shapes the prior density is flat on the monotone cone. Its strength comes from volume, not from the
density: the prior is the law of n sorted independent uniforms. So without data u_i ~ Beta(i, n + 1 - i), with mean
i / (n + 1) and variance about t (1 - t) / n, where t = i / (n + 1). The marginals tighten as n grows.

A large-deviation heuristic (Sanov's theorem, not a proof) shows what this does to the shape of the curve. Write the
curve as a function Q(t) of rank t in [0, 1]. The empirical distribution of n sorted uniforms has rate n KL(mu ||
Uniform), and in terms of Q that is -n times the integral of log Q'(t) dt. So, for large n,

- the prior is roughly proportional to exp(n * integral of log Q'(t) dt). By Jensen's inequality this is largest for
  the straight line Q(t) = t, and it penalizes flat stretches without bound;
- the likelihood is roughly proportional to exp(N * integral of l_t(Q(t)) dt), where N is the number of observations
  and l_t is the mean Bernoulli log likelihood near rank t.

The prior and the data therefore weigh in at a ratio of 1 to m, where m = N / n is the number of observations per
unique score. With continuous scores m is about 1, so the prior never washes out, however much data there is. The n
log n part of log n! is the normalizing constant and does not depend on the shape.

![Prior marginals of u_i for n = 10, 100 and 1,000](figures/prior-strength/prior_marginals.png)

This accounts for the earlier results:

- Pooling into B pools changes the ratio to B to N, which is why pooling works.
- The prior is worst when the true curve in rank space is far from a straight line. When the classifier separates
  the classes well (or the base rate is far from 1/2), the curve sits near 0 or 1 over long stretches of ranks and
  rises sharply between them, and the integral of log Q' punishes exactly that shape. On kdd_el_nino (35% positive)
  the curve is near 0 for the lowest 55% of ranks (figure below).
- The Gibbs estimator does well only because it stops far from convergence.

![Fitted curves against score rank on two kdd_el_nino experiments](figures/prior-strength/curves.png)

The unpooled exact posterior mean (orange) bends only part of the way from the diagonal toward the data. Pooled
forward-backward, temperature scaling and the iterated empirical prior (described below) all follow the data.

## Attempts to weaken the prior

### Other Beta shapes

A Beta(a, a) prior on each u_i, restricted to the cone, computed by forward-backward on a logit grid. Unpooled runs use
the 10 experiments with at most 1,000 unique scores, because the grid is inaccurate beyond that. Pooled runs use all 38.

| prior | unpooled (10) | isotonic pools (38) | 10 bins (38) |
|---|---|---|---|
| Beta(1, 1) | 0.362 | 0.2371 | 0.2382 |
| Beta(0.5, 0.5) | 0.316 | 0.2378 | 0.2373 |
| Beta(0.1, 0.1) | 0.274 | 0.2397 | 0.2372 |
| Beta(0, 0), logit range +-30 | 0.291 | 0.2406 | 0.2375 |
| Beta(0, 0), logit range +-300 | 0.475 | 0.2419 | 0.2381 |

Log loss. On the same 10 experiments, no calibration scores 0.267 and affine scaling 0.268. Beta(0, 0) gives an
improper posterior, so its answer depends on the truncation. Smaller shapes help the unpooled model but do not rescue
it, and they do not help once the scores are pooled. Beta(1, 1) with pooling remains the recommendation.

### Up-weighting or tempering the data

Shapes 1 + w * counts, computed exactly. This is the same as raising the likelihood to the power w.

| w | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| unpooled log loss (10) | 0.362 | 0.333 | 0.307 | 0.287 | 0.277 | 0.273 | 0.273 |

The flat prior makes the posterior mode equal to the isotonic MLE, so as w grows the posterior mean moves from the
prior's straight line to a lightly smoothed isotonic fit. Any slowly growing w restores consistency (by the ratio
above, w much larger than 1 / m is enough), and w = n is far more than needed. But no point on the path beat no
calibration on these experiments.

### Laplace-smoothed isotonic

The isotonic fit's pools with value (successes + 1) / (count + 2) per pool, interpolated in the same way as
forward-backward on isotonic pools. Over the 38 experiments:

| calibrator | log loss | Brier |
|---|---|---|
| fb-isotonic-pools | 0.2371 | 0.1474 |
| Laplace-smoothed isotonic | 0.2375 | 0.1475 |
| fb-10-bins | 0.2382 | 0.1471 |
| affine-scaling | 0.2444 | 0.1479 |
| base-model | 0.2483 | 0.1487 |

fb-isotonic-pools beats Laplace on Brier in 26 of 38 experiments, by a small margin. Most of the gain from
forward-backward on pools comes from smoothing the pooled values and interpolating between them.

### Priors that let neighbors tie

Two priors that do not grow stronger with n, both unpooled, over all 38 experiments (log loss / Brier):

- Dirichlet increments: increments of the curve ~ Dirichlet(c / (n + 1), ...). Over ranks this is a Dirichlet process
  with mass c and a uniform base measure, so it is consistent as n changes.
- Jump prior: u_i = u_(i-1) with probability 1 - c / n, otherwise uniform above u_(i-1).

| c | 1 | 3 | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|---|---|
| Dirichlet increments | 0.2425 / 0.1503 | 0.2410 / 0.1496 | 0.2400 / 0.1487 | 0.2428 / 0.1484 | 0.2592 / 0.1533 | 0.2999 / 0.1734 | 0.3831 / 0.2285 |
| Jump | 0.2448 / 0.1512 | 0.2436 / 0.1507 | 0.2423 / 0.1501 | 0.2415 / 0.1495 | 0.2432 / 0.1491 | 0.2569 / 0.1495 | 0.2686 / 0.1495 |

For comparison, fb-unpooled is 0.3301 / 0.1959 and fb-isotonic-pools 0.2371 / 0.1474. These priors remove the failure
but do not beat pooling. The Dirichlet prior is still centered on the straight line in rank space, which is wrong
whenever the classifier separates the classes well (see #67).

![Log loss against prior mass c and against data weight w](figures/prior-strength/sweeps.png)

### Monotonicity only between distant positions

Require u_i <= u_j only when j - i >= k = round(sqrt(n)). The conditionals are still truncated Betas, and a block of k
neighbors can be updated at once, so a blocked Gibbs sampler works. Chains were started from the isotonic fit and from
the straight line and run up to 64,000 sweeps, over the 11 experiments with at most 1,000 positions.

| calibrator | log loss | Brier |
|---|---|---|
| relaxed monotonicity, k = sqrt(n) | 0.344 | 0.208 |
| strict monotonicity (fb-unpooled) | 0.343 | 0.208 |
| fb-isotonic-pools | 0.263 | 0.167 |
| no calibration | 0.267 | 0.167 |

It does not help. Without data, the posterior mean stays within about 0.005 RMS of the straight line for n = 100, 400
and 1,600. Letting neighbors swap order multiplies the volume by about the same factor for every curve, so the
preference for the straight line is unchanged. A band width proportional to n would weaken the prior, but only by
giving up monotonicity over a fixed fraction of the data; that was not tried. One useful side effect: this sampler
mixes quickly (both starts agree within 0.0015 log loss after 1,000 sweeps), whereas the strict single-site sampler
needed hundreds of thousands of rounds on a kdd_el_nino experiment.

### A prior built from the isotonic fit (empirical prior)

Give every u_i the same prior G, then restrict to the cone. G is the distribution of the Laplace-smoothed isotonic
fitted values, smoothed with a Gaussian kernel of bandwidth h in logit space. Sorted draws from G pile up around G's
quantile curve, which is the isotonic fit, so the prior now pulls toward isotonic instead of the straight line. Over
the 10 experiments with at most 1,000 unique scores:

| calibrator | log loss | Brier |
|---|---|---|
| empirical prior, h = 0.1 | 0.2753 | 0.1719 |
| empirical prior, h = 0.3 | 0.2728 | 0.1714 |
| empirical prior, h = 1.0 | 0.2694 | 0.1707 |
| fb-unpooled | 0.3621 | 0.2169 |
| Laplace-smoothed isotonic | 0.2694 | 0.1706 |
| fb-isotonic-pools | 0.2679 | 0.1701 |
| affine-scaling | 0.2679 | 0.1704 |
| no calibration | 0.2668 | 0.1694 |
| isotonic | 0.5771 | 0.1738 |

It removes the failure but ties Laplace-smoothed isotonic. It uses the data twice, and each isotonic pool becomes a
spike in G that pulls the posterior into a nearly flat stretch, which is why small h does worst.

**These 10 experiments cannot show whether a method beats no calibration.** The 1,000-score limit selects all 8
kdd_el_nino experiments, whose test sets have 79 points (28 positive, so one confidently wrong prediction at
probability 0.02 moves log loss by about 0.05), and only the Mitra model from hazelnut and in_vehicle_coupon, whose
scores are already nearly calibrated. Averaging by dataset gives each Mitra experiment the weight of all 8 kdd_el_nino ones. Over all 38
experiments no calibration is among the worst methods (0.2483). Use these tables to compare variants with each other.

![Log loss relative to no calibration per dataset, all 38 experiments and the 10-experiment subset](figures/prior-strength/subset.png)

#### Self-iteration and other starting curves

Rebuild G from the previous posterior mean and repeat. The start is either the Laplace-smoothed isotonic fit or the
fitted curve of another calibrator, evaluated at the unique calibration scores; step 0 is that curve itself,
interpolated between unique scores. Log loss over the same 10 experiments, Gaussian kernel:

| start | step 0 | h = 1: step 1 | step 3 | step 10 | h = 0.3: step 1 | step 10 |
|---|---|---|---|---|---|---|
| Laplace-smoothed isotonic | 0.2791 | 0.2694 | 0.2683 | 0.2677 | 0.2728 | 0.2687 |
| isotonic | 0.2912 | 0.2757 | 0.2709 | 0.2685 | 0.2785 | 0.2696 |
| platt | 0.2823 | 0.2769 | 0.2732 | 0.2685 | 0.2796 | 0.2731 |
| temp-scaling | 0.2677 | 0.2682 | 0.2677 | 0.2676 | 0.2681 | 0.2680 |
| affine-scaling | 0.2679 | 0.2682 | 0.2677 | 0.2676 | 0.2681 | 0.2680 |
| quadratic-scaling | 0.2682 | 0.2684 | 0.2679 | 0.2676 | 0.2684 | 0.2681 |
| beta | 0.2691 | 0.2692 | 0.2684 | 0.2678 | 0.2692 | 0.2685 |

- It converges in probability space. With h = 1 the largest change in any position shrinks by about half each step,
  to under 0.001 by step 9 for every start except Platt (0.002). h = 0.3 is slower. In logit space it does not settle:
  the lowest fitted values keep falling and the spread keeps growing (see the next section).
- All starts approach the same curve, at about 0.2676 log loss and 0.1700 Brier, so the fixed point seems not to
  depend on the start. That is level with temperature and affine scaling on these experiments, not better.
- It improves the poor starts a lot (isotonic, Laplace, Platt) and leaves good smooth starts almost unchanged.
- Interpolation alone matters: the same Laplace-smoothed values score 0.2791 interpolated between unique scores and
  0.2694 interpolated between pool midpoints (as in the Laplace table above).

![Log loss and step size by iteration for seven starting curves](figures/prior-strength/iteration.png)

#### Holding G's spread fixed

A Gaussian kernel adds h^2 to the logit variance of G on every step. Two variants remove h and control the spread.
Both use Silverman's bandwidth h = 1.06 s n^(-1/5) and shrink the kernel centers toward their mean so that G's logit
variance equals a target s^2:

- spread preserved: s is the current curve's logit SD, so G has exactly the curve's spread on every step;
- spread anchored: s is the starting curve's logit SD on every step.

Logit SD of the curve over positions (curves are clipped to [1e-4, 1 - 1e-4] at the start) and log loss, over the
same 10 experiments:

| start | variant | SD step 0 | SD step 10 | log loss step 1 | log loss step 10 | Brier step 10 |
|---|---|---|---|---|---|---|
| Laplace-smoothed isotonic | fixed h = 1 | 4.30 | 5.21 | 0.2694 | 0.2677 | 0.1701 |
| | spread preserved | 4.30 | 5.01 | 0.2685 | 0.2686 | 0.1699 |
| | spread anchored | 4.30 | 4.44 | 0.2685 | 0.2703 | 0.1702 |
| isotonic | fixed h = 1 | 6.77 | 6.33 | 0.2757 | 0.2685 | 0.1705 |
| | spread preserved | 6.77 | 6.04 | 0.2719 | 0.2674 | 0.1699 |
| | spread anchored | 6.77 | 6.57 | 0.2719 | 0.2680 | 0.1701 |
| temp-scaling | fixed h = 1 | 4.75 | 5.48 | 0.2682 | 0.2676 | 0.1702 |
| | spread preserved | 4.75 | 5.28 | 0.2679 | 0.2680 | 0.1698 |
| | spread anchored | 4.75 | 4.85 | 0.2679 | 0.2689 | 0.1700 |

- Anchoring holds the spread: it levels off within a few steps, slightly above the start.
- Most of the drift does not come from the kernel. Even when G has exactly the curve's spread, the spread grows about
  three quarters as fast as with a fixed h, so the posterior step itself pushes the ends outward. A likely reason (not checked): the lowest positions,
  with no positives, move below most of G's mass, and the next G inherits that.
- Silverman's rule gives h between about 1.4 and 2.2 here, so it does not pick a small bandwidth.
- Accuracy barely changes. All variants are within 0.003 log loss and 0.0007 Brier of each other at step 10, which is
  well inside the noise of this subset.

So yes, the spread can be held fixed without a tuning parameter, but it does not make the method better, and it hides
rather than fixes the tail drift, which comes from the posterior step.

![Logit spread and log loss by step for the three kernel variants](figures/prior-strength/dispersion.png)

#### A piecewise-linear CDF instead of a kernel

To remove h, G's CDF was made piecewise linear in probability space through (0, 0), each distinct fitted value at the
midpoint of its cumulative weight, and (1, 1). That leaves a choice of how much mass goes below the lowest value and
above the highest; the natural choice is half the end pool's weight. Log loss, starting from Laplace-smoothed
isotonic:

| tail mass | step 0 | step 1 | step 2 | step 3 | step 6 |
|---|---|---|---|---|---|
| half the end pool | 0.2791 | 0.2743 | 0.2776 | 0.2835 | 0.3497 |
| at most 1 / (n + 1) | 0.2791 | 0.2849 | 0.2847 | 0.2879 | 0.3588 |

It does worse than the Gaussian kernel and diverges when iterated. A flat density in probability space reaches the
edges, and with half the end pool below the lowest value, up to a fifth of the positions spread down toward 0: the
lowest fitted value falls from about 2.5e-3 to 2e-5 in one step, and after six steps some curves go below 1e-10 (log
loss 1.09 on kdd_el_nino ExtraTrees). Each step's G inherits the previous step's extremes, so the tails run away.
Capping the tail mass slows the fall of the lowest value but the log loss still drifts upward.

The Gaussian kernel's tails vanish faster than any power of u, which acts as a soft floor about 3h below the lowest
fitted logit. That is hard to justify as a belief. It slows the drift but does not stop it: the median lowest value on
kdd_el_nino still falls from 2.5e-3 to about 1.6e-6 in 10 steps. So removing h only moves the tuning into the tails,
and the tails need an explicit, justified model (see #67).

![Lowest fitted value by step for Gaussian and piecewise-linear priors](figures/prior-strength/tails.png)

## A Bayesian calibration process cannot ignore X

Isotonic regression uses only the ranks of the scores. A Bayesian analogue would be a prior on increasing functions
from scores to probabilities that is the same at every score. That is impossible: if a monotone random function has
the same marginal law at x < x', then {u(x') <= a} is contained in {u(x) <= a} and the two events have equal
probability, so u(x) = u(x') almost surely. Identical marginals plus monotonicity means constant functions, whatever
the marginal. A special case: asking every maximum-entropy marginal to be uniform, either by maximizing the sum of the
marginal entropies or the smallest one, picks the all-constant prior.

So a consistent prior has to say where along the scores the curve rises. The cone prior does this through the ranks of
the calibration set, which is why it depends on n, and why adding one observation changes the prior on all the others.
A way to keep isotonic's indifference to monotone transformations of the scores:

1. Map scores to rank space with the empirical CDF of the calibration scores (the nonparametric MLE), possibly
   smoothed. A new score falls in each of the n + 1 gaps with equal probability, so rank space is the natural
   coordinate. The empirical CDF is preferable to a mean and standard deviation of the scores, which would depend on
   whether scores are probabilities or log-odds.
2. Put a prior on increasing functions over [0, 1] whose strength does not grow with n.

The Dirichlet-increment prior above is the simplest such prior. A new score then moves the empirical CDF by O(1 / n)
and leaves the prior otherwise unchanged.

## Open directions

- #67: Dirichlet process over ranks, centered on a fitted logistic curve, with the mass chosen by marginal
  likelihood. Its base measure is also where a prior against extreme logits would go: no calibration set is large
  enough to support probabilities like 1e-30.
- #68: the empirical-prior smoother: cross-fitting G, tempering the prior, and choosing h.
- #69: predictive recursion and martingale posteriors: update the curve one observation at a time and average
  over random arrival orders.
- #70: add Laplace-smoothed isotonic, spline and BBQ baselines and report Brier score in the forward-backward
  study.
- #71: move these experiments from scratch scripts into the workbench so they can be reproduced.
- #72: decide whether the library keeps Gibbs sampling of the one-parameter-per-score model.
