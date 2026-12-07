# Forward-backward posterior means as a calibrator

## Question

Is the exact forward-backward posterior mean a viable post-hoc calibration method?

## Method

`expectation_isotonic_dev.forward_backward.posterior_mean` computes posterior means exactly (to rounding) for integer
shapes, so it needs 0/1 labels and unit weights. There is no grid and no MCMC; time and memory are O(n D) for n
positions and D = observations + n. On synthetic data it takes 0.4 s at n = 1,000 and 15 s at n = 8,000.

Reproduce with:

    uv run python -m expectation_isotonic_dev.forward_backward_study --out forward_backward_results.csv

It runs the development split of `tabrepo-binary` and `tabarena-binary`: 4 datasets and 38 (dataset, model)
experiments. The comparison split was not used.

## Result 1: the unpooled model is not viable

With one position per unique score (the model `ExpectationIsotonicRegression` samples), the exact posterior mean is
worse than not calibrating at all. The uniform prior over monotone curves is strong: with no data the mean of position
i is exactly i / (n + 1), and one observation per position does not move it far.

This is not a numerical error. On a kdd_el_nino CatBoost experiment (669 unique scores), the Gibbs sampler converges
to the forward-backward answer as it runs longer, and test log loss gets worse on the way (one run, 5 chains):

| Gibbs rounds (mean of the second half) | test log loss | RMSE to exact mean |
|---|---|---|
| 1,000 | 0.138 | 0.204 |
| 10,000 | 0.219 | 0.126 |
| 100,000 | 0.338 | 0.017 |
| 400,000 | 0.351 | 0.002 |
| exact | 0.349 | |

So on this experiment the Gibbs estimator performs well because it stops far from convergence, near its isotonic
starting point. Its results then depend on the number of rounds and on the initialization, not only on the model.

## Result 2: pooling first makes it viable

Pooling neighboring scores before forward-backward reduces the number of positions. Five options were tried: no
pooling, the pools of the isotonic fit, and 10, 30 or 100 equal-count bins.

Metrics are averaged within each dataset and then over the 4 datasets. Lower is better.

| calibrator | log loss | Brier | ECE-15 | fb-isotonic-pools wins / losses (log loss) |
|---|---|---|---|---|
| fb-isotonic-pools | 0.2371 | 0.1474 | 0.0386 |  |
| fb-10-bins | 0.2382 | 0.1471 | 0.0397 | 18 / 20 |
| eir-gibbs | 0.2396 | 0.1474 | 0.0416 | 31 / 7 |
| ivap | 0.2399 | 0.1489 | 0.0348 | 32 / 6 |
| fb-30-bins | 0.2430 | 0.1481 | 0.0446 | 30 / 8 |
| quadratic-scaling | 0.2444 | 0.1478 | 0.0386 | 21 / 17 |
| affine-scaling | 0.2444 | 0.1479 | 0.0391 | 20 / 18 |
| temp-scaling | 0.2449 | 0.1483 | 0.0392 | 24 / 14 |
| base-model | 0.2483 | 0.1487 | 0.0445 | 28 / 10 |
| beta | 0.2509 | 0.1482 | 0.0389 | 21 / 17 |
| platt | 0.2510 | 0.1514 | 0.0342 | 33 / 5 |
| fb-100-bins | 0.2588 | 0.1532 | 0.0609 | 31 / 7 |
| fb-unpooled | 0.3301 | 0.1959 | 0.1280 | 38 / 0 |
| cir | 0.5200 | 0.1482 | 0.0378 | 34 / 4 |
| isotonic | 0.5238 | 0.1506 | 0.0314 | 37 / 1 |

Log loss by dataset:

| calibrator | kdd_el_nino | spambase | in_vehicle_coupon | hazelnut |
|---|---|---|---|---|
| fb-isotonic-pools | 0.1655 | 0.1594 | 0.4828 | 0.1407 |
| ivap | 0.1716 | 0.1596 | 0.4836 | 0.1447 |
| eir-gibbs | 0.1690 | 0.1633 | 0.4831 | 0.1431 |
| affine-scaling | 0.1687 | 0.1851 | 0.4828 | 0.1411 |
| beta | 0.1727 | 0.2082 | 0.4830 | 0.1398 |
| base-model | 0.1665 | 0.1902 | 0.4920 | 0.1444 |
| fb-unpooled | 0.3054 | 0.2589 | 0.4903 | 0.2659 |

Pooling over the isotonic fit's pools (`ForwardBackwardCalibrator("isotonic")`) has the lowest mean log loss, needs no
tuning parameter, and fits in under 0.1 s on these datasets.

## How much this shows

- It is viable: competitive with the best baselines. It is not shown to be better than them. Against affine scaling it
  wins about as often as it loses, and on some datasets the leading methods differ only in the fourth decimal place.
- There are only 4 datasets, and experiments on the same dataset are not independent. No significance test was run.
- The variant was chosen after seeing these results, so its numbers are optimistic. A fair test is a single run of
  that one variant on the comparison split.
- Choosing pools with the labels and then conditioning on the same labels is not a coherent Bayesian posterior.
  Fixed bins avoid that, but their number then needs choosing: 10 did well and 100 did not.
- Isotonic and centered isotonic regression have large log loss because they predict exactly 0 or 1.
