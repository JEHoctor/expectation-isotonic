# Expectation Isotonic Regression

Post-hoc calibration technique for binary classification.

## Introduction

Based on the experimental evidence in their paper [CalArena: A Large-Scale Post-Hoc Calibration Benchmark](https://arxiv.org/abs/2605.30188), authors Berta et al. suggest the following conclusion:

> Smooth calibration functions clearly outperform binning-based methods on our benchmarks. This is well illustrated by
> the large performance gap observed between standard isotonic regression and CIR, which is a simple modification of the
> initial function that linearizes the jumps introduced by the PAV algorithm.

The scikit-learn user guide has a [chapter on probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
The [section on isotonic regression](https://scikit-learn.org/stable/modules/calibration.html#isotonic) notes that

> [Isotonic regression] is more general when compared to [Platt scaling] as the only restriction is that the mapping
> function is monotonically increasing. It is thus more powerful as it can correct any monotonic distortion of the
> un-calibrated model. However, it is more prone to overfitting, especially on small datasets.

In [An Empirical Distribution Function for Sampling with Incomplete Information](https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-26/issue-4/An-Empirical-Distribution-Function-for-Sampling-with-Incomplete-Information/10.1214/aoms/1177728423.full), Ayer et al. introduce isotonic regression and the PAV algorithm.
They show that it is a maximum likelihood estimator.

Wikipedia [describes the predictive bias of maximum likelihood estimators](https://en.wikipedia.org/wiki/Maximum_likelihood_estimation#Prediction_bias) like this (emphasis mine):

> Maximum likelihood prediction fails to propagate the uncertainty around the maximum likelihood parameter estimates into the prediction.
> As a result, the predicted probabilities are not well calibrated, and should not be expected to correspond to the frequencies of out-of-sample events.
> In particular, tail exceedance probabilities and tail exceedance quantiles are typically underestimated, sometimes dramatically.
> The underestimation is largest when there is little training data, many parameters being estimated, and for the far tail.
> For cases where this prediction bias is a problem, **Bayesian predictions can provide a solution if the prior is chosen so as to reduce or eliminate the bias.**

Expectation Isotonic Regression (EIR) is a method for improving on isotonic regression by using a hybrid Bayesian model to achieve a smooth, low-bias calibration function as the expectation of the posterior.
It aims to preserve a key property of isotonic regression: no dependence on the raw decision function or probabilities, only on their ordering.

Fitting a monotonic calibration curve is a good choice because it limits the ability of the calibration to override the predictions of the underlying model.
It is assumed that in common practice the calibration set will be much smaller than the training set, justifying this design criterion.
A strictly monotonic calibration function cannot change the Wilcoxon-Mann-Whitney statistic, which is equal to AUROC.
Note that isotonic regression is not *strictly* monotonic, and thus does not enjoy this property.
This is because isotonic regression can introduce ties in calibrated confidence when the underlying model places two items in the same bin/pool.

The project is divided into a core software package, and a dev workspace for experimental code.
The primary package largely consists of a Gibbs sampler designed to estimate the posterior mean using Markov Chain Monte Carlo (MCMC).

Constructing an appropriate prior is ostensibly the most important unsolved challenge facing the EIR approach.
Numerical experiments, theory, and exact solutions on small samples demonstrate that the prior currently used is unsuitable because it has strong bias towards a linear ramp.
This is why the description calls EIR a *hybrid* Bayesian model.
It is not possible to construct a useful stationary isotonic random process for calibration, which would otherwise be a desirable way to think about Bayesian post-hoc calibration.
If you require that a process is stationary and isotonic, then it will only have support on constant functions.
We don't want to use a non-stationary process because that would require a dependence on the raw decision function.
To get around this, we need to make an estimate of "where" the calibration curve is before using Bayesian techniques.
Broadly speaking, I intend to use conventional isotonic regression to make this initial estimation, and then use EIR to smooth the result and attain strict monotonicity.

## Documentation

- [Tuning with GridSearchCV](https://github.com/JEHoctor/expectation-isotonic/blob/main/docs/grid-search.md) covers scoring and convergence.
- [Preconditioning](https://github.com/JEHoctor/expectation-isotonic/blob/main/docs/preconditioning.md) describes the gradient-informed preconditioning design.
- [CI test policy](https://github.com/JEHoctor/expectation-isotonic/blob/main/docs/ci-tests.md) explains when tests run in CI.
- [Branches](https://github.com/JEHoctor/expectation-isotonic/blob/main/docs/branches.md) explains branch names and what it takes to reach `main`.

## Dev dependencies

When installing the development workspace with `just sync`, you will need a C/C++ compiler and the `Python.h` header file matching the version of Python
in this repo (currently 3.14, but see `.python-version`, which is authoritative).
This is because the dev workspace requires `probmetrics[extra]`, which requires `splinecalib`, which only ships as an
sdist with a C/C++ build step.

Fedora:
```bash
sudo dnf install gcc python3.14-devel
```

Ubuntu:
```bash
sudo apt-get install build-essential python3.14-dev
```

The workbench uses PyTorch and XGBoost. Install the workspace with:

```bash
just sync
```

This selects CUDA 13.2 when `nvidia-smi` reports a compatible driver, and CPU otherwise. Detection is a convenience and cannot verify GPU architecture or runtime access. Override it if necessary:

```bash
just sync cpu
just sync cuda
```

The CPU choice uses CPU-only Torch and, on supported platforms, `xgboost-cpu`; the CUDA choice uses CUDA Torch and GPU-capable XGBoost. CI explicitly selects the CPU choice. After syncing, the `just` check and test recipes use the existing environment without changing the selected backend. When running tools directly, use `uv run --no-sync` to preserve it. Run `just sync` again when dependencies change.
