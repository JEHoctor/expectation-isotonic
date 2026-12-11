# Posterior means for any prior on the monotone cone

## Question

`expectation_isotonic_dev.forward_backward` (#66) computes posterior means on the monotone cone exactly, but only for
the uniform prior and integer counts. The empirical-prior smoother from the prior-strength study (#73, #68) needs other
priors. Its first implementation, a forward-backward pass over a fixed logit grid of 20,000 cells, lost accuracy beyond
about 1,000 positions, so those experiments used 10 of the 38 development experiments. Can that be fixed, so that every
development experiment can be used?

## Method

`expectation_isotonic_dev.grid_forward_backward.posterior_mean(successes, failures, log_prior)` handles any prior
density g on the logits and any nonnegative (not necessarily integer) counts. It is a forward-backward pass in which:

- **High-order integration.** Each message is stored by its logarithm at 10 Gauss-Legendre nodes on each panel. A
  cumulative integral integrates each panel's interpolating polynomial exactly, so its error falls like (panel
  width)^10. The old grid's midpoint rule was second order and needed a rule for ties within a cell.
- **Panels of equal prior mass.** The forward message for position i behaves like G(z)^(i - 1), which in logit space
  has a log-slope of up to n / 4. Fixed-width panels cannot follow that. Panels holding 3 / n of the prior mass each
  can, with a floor of 0.25 logit on panel width for regions the prior hardly reaches.
- **Log domain throughout.** Each panel is exponentiated relative to the larger of its own maximum and the running
  integral, so nothing overflows or underflows. Values such as 0.5^4000 appear routinely and matter.
- **Checkpointing.** The forward pass keeps one message in every sqrt(n). Memory stays near 20 MB at n = 8,400.

The work is O(n^2): about 3n nodes for each of n positions.

### Why not restrict each position to a window

Confining each position to a window holding nearly all its posterior mass would cut the work about tenfold. If every
window held all but ε of its position's mass, the error would be at most nε. The difficulty is finding such windows.
A coarse pass places them systematically too low. Worse, the ordering couples neighbors so tightly that truncating many
windows moves all the positions together, and the truncated posterior then looks consistent at the window edges.
On one synthetic problem a position's mode moved up by 37 panels as its neighbors' windows were widened, while its own
window edges kept passing a check that their mass was below e^-15. So windows are not used.

## Accuracy and speed

Against the exact method (uniform prior, integer counts), maximum absolute difference in posterior mean, on synthetic
data with a steep true curve:

| positions | old grid, 20,000 cells | new grid | exact method |
|---|---|---|---|
| 1,000 | 2.5e-3, 3.3 s | 1.8e-11, 0.5 s | 0.4 s |
| 3,000 | 1.9e-2, 9.1 s | 3.4e-10, 3.2 s | 2.4 s |
| 8,400 | not attempted | 1.7e-10, 22 s | 16 s |

On all 38 development experiments (one position per unique score, 162 to 8,377 positions), the largest difference from
the exact method is 2.3e-9. With a 0.5-logit floor on panel width it was 4e-7 on the two Mitra experiments, whose
heavy ties make some likelihood factors narrow, so the default floor is 0.25. Run 6 at a time, all 38 take 100 s of wall
time (267 s of CPU, against 202 s for the exact method).
`grid_vs_exact_dev.csv` on the research branch has the per-experiment numbers.

With other priors there is no exact answer, so accuracy was checked by self-convergence (panel mass 3 with 10 nodes
against panel mass 2 with 12 nodes). For the empirical prior on the largest experiment (8,377 positions), the
difference was 2e-11 with bandwidth 1 and 2e-7 with Silverman's bandwidth (0.3).

Parameters: `panel_mass` (default 3) and `nodes` (default 10). `panel_mass=4, nodes=8` is about 30% faster with errors
near 2e-5.

## Running the whole development split

- `run_calibrators_on_benchmark(..., n_jobs=6)` runs experiments in worker processes (joblib), largest first. Factories
  may be lambdas.
- `EmpiricalPriorCalibrator(start, bandwidth, steps)` smooths a starting curve ("laplace" or any probmetrics calibrator
  name) with the empirical prior. `bandwidth` is a fixed logit bandwidth or "anchored" (Silverman's bandwidth, with the
  prior's spread held at the starting curve's). It keeps every step's curve, and `predict_proba_at_step` evaluates
  any of them from one fit.
- `python -m expectation_isotonic_dev.empirical_prior_study --steps 5 --jobs 6` runs three starts, two kernels and
  every step on all 38 experiments.

## First results on all 38 experiments

The empirical-prior smoother had only been run on the 10 experiments with at most 1,000 unique scores, an
unrepresentative subset (#73). This is the first run on all 38. It ran before the panel-width floor was lowered, which
changes posterior means by less than 5e-7. Wall time was 29 minutes with 6 workers. Each step on the largest
experiments takes about 35 s.

Log loss, averaged within each dataset and then over the 4 datasets (lower is better):

| start | kernel | step 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| Laplace-smoothed isotonic | h = 1 | 0.2466 | 0.2387 | 0.2385 | 0.2388 | 0.2392 | 0.2395 |
| Laplace-smoothed isotonic | anchored | 0.2466 | 0.2380 | **0.2379** | 0.2382 | 0.2386 | 0.2390 |
| temperature scaling | h = 1 | 0.2395 | 0.2389 | 0.2388 | 0.2391 | 0.2395 | 0.2398 |
| temperature scaling | anchored | 0.2395 | 0.2386 | 0.2383 | 0.2385 | 0.2387 | 0.2389 |
| isotonic | h = 1 | 0.2582 | 0.2452 | 0.2429 | 0.2423 | 0.2421 | 0.2421 |
| isotonic | anchored | 0.2582 | 0.2429 | 0.2412 | 0.2403 | 0.2399 | 0.2397 |

References from the same run: fb-isotonic-pools 0.2371, affine scaling 0.2444, temperature scaling 0.2449, no
calibration 0.2483, isotonic 0.5238. (Step 0 of the temperature-scaling start beats the temperature-scaling reference
because the curve is interpolated between unique calibration scores and held constant beyond their range, which clips
extreme test predictions.)

- **Smoothing helps, and one or two steps are enough.** Every start improves on its own step 0. After step 2, log loss
  rises slowly for the Laplace and temperature-scaling starts, as the curve's spread keeps growing.
- **The anchored kernel is better than h = 1 for every start and step,** and it holds the spread. For the Laplace
  start, the median logit standard deviation goes from 4.24 to 4.27 over 5 steps with the anchored kernel, and to 4.76
  with h = 1.
- **It does not beat fb-isotonic-pools.** The best variant, Laplace start with the anchored kernel after 2 steps, is
  0.0008 behind and loses to it on 25 of 38 experiments. It wins 21 and loses 17 against temperature scaling, and
  ties 19 to 19 against affine scaling. Most of the gap is on hazelnut (0.1422 against 0.1407) and spambase (0.1604
  against 0.1594).
- These variants and step counts were chosen after seeing the subset results, so their numbers are optimistic.

Per-experiment rows (every start, kernel and step, with logit spread and extreme values) are in
`empirical_prior_dev.csv` on the research branch.
