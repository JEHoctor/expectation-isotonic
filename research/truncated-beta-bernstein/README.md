# Bernstein mixture sampler for truncated Beta draws

AI forward-scouting work (Claude Code). It began as scratch prototypes in
[`truncbeta_scratch/`](https://github.com/JEHoctor/scipy/tree/claude/truncated-beta-sampling-2kpb1r/truncbeta_scratch),
on a branch of JEHoctor/scipy, a personal fork of SciPy.

## Question

Can an exact, CDF-free sampler for the Gibbs conditionals, Beta(alpha, beta) truncated to [low, high], improve the
posterior means of `ExpectationIsotonicRegression`?

## Method

For whole-number shapes, substituting x = low + (high - low) y and expanding x^(alpha - 1) (1 - x)^(beta - 1) with the
binomial theorem gives a mixture of untruncated Beta(d0 + 1, d2 + 1) densities in y, with positive weights. Picking a
component and drawing from it is exact, with no cancellation. Fractional shapes use the whole-number parts as a proposal
and correct by rejection. `expectation_isotonic_dev.bernstein_sampler.BernsteinSampler` implements this as a truncated
Beta strategy. Positions with more than 64 components fall back to the inverse CDF sampler.

On CalArena data nearly every unique score has a single label, so the shapes are (2, 1) or (1, 2). The decomposition
then has two components: a uniform and a Beta(2, 1) or Beta(1, 2). Every position in all 38 development experiments
used the mixture path.

`expectation_isotonic_dev.bernstein_study` fits `ExpectationIsotonicRegression` with each sampler, using the default
1,000 draws per chain and the same seed. It compares each fit's posterior means with the exact means from the
forward-backward method.

## Results

All 38 experiments of the CalArena binary development split (352 to 8,449 positions):
[`bernstein_study_dev.csv`](bernstein_study_dev.csv).

| Sampler | Median RMSE to the exact means | Largest error | Total fit time |
| --- | --- | --- | --- |
| Inverse CDF | 0.1829 | 0.435 | 119 s |
| Bernstein mixture | 0.1825 | 0.438 | 589 s |

- **The sampler makes no difference to accuracy.** Per experiment, the RMSE differs by at most 0.0027 between the two
  samplers, and the Bernstein sampler is lower on 21 of the 38 experiments. That spread is Monte Carlo noise.
- **The error comes from the Gibbs chain.** Even the smallest RMSE, 0.038, is far above the sampler differences. The
  chain has not mixed after 1,000 draws, as `docs/forward-backward.md` already found, and a better conditional draw
  does not change that.
- **The Bernstein sampler is slower,** by a median of 4.8 times (3.3 to 14.5). Both samplers are vectorized NumPy, so
  this is not Python against C. In one half-sweep of 352 positions and 5 chains, the inverse CDF takes 0.20 ms and the
  mixture takes 0.87 ms. NumPy's general Beta generator alone takes 0.15 ms of that; the rest is about 20 small array
  operations, each with a temporary. Every component here has a closed-form inverse (U, sqrt(U) or 1 - sqrt(U)), so
  a specialized version would likely beat the inverse CDF. It would still not help, because the bottleneck is mixing.

## Conclusion

Exact conditional draws are not the problem. Improving the Gibbs estimator means improving how the chain moves, or
replacing it with the exact forward-backward computation.
