"""Compare the Bernstein and inverse CDF truncated Beta samplers inside the Gibbs sampler.

For each CalArena development experiment, fit `ExpectationIsotonicRegression` once with each sampler, using the same
seed and draw budget, and compare its posterior means with the exact ones from the forward-backward method.

Usage:
    uv run python -m expectation_isotonic_dev.bernstein_study --jobs 6 --out bernstein_study.csv
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from probmetrics.utils import flatten_binary_probs

from expectation_isotonic import ExpectationIsotonicRegression
from expectation_isotonic.main import _make_unique
from expectation_isotonic.sampling import GibbsSampler, InverseCDFSampler, TruncatedBetaSamplerMethod
from expectation_isotonic_dev.bernstein_sampler import BernsteinSampler
from expectation_isotonic_dev.calarena.data import (
    Benchmark,
    load_experiment,
    load_experiments_table,
    select_experiments,
)
from expectation_isotonic_dev.forward_backward import posterior_mean

BENCHMARKS: tuple[Benchmark, ...] = ("tabrepo-binary", "tabarena-binary")
SAMPLERS: dict[str, TruncatedBetaSamplerMethod] = {"inverse-cdf": InverseCDFSampler(), "bernstein": BernsteinSampler()}


def run_experiment(benchmark: Benchmark, dataset: str, model: str) -> list[dict[str, object]]:
    """Fit with each sampler and compare its posterior means with the exact ones."""
    experiment = load_experiment(benchmark, dataset, model)
    scores = np.asarray(flatten_binary_probs(experiment.X_cal), dtype=np.float64)
    labels = np.asarray(experiment.y_cal, dtype=np.float64)
    rows: list[dict[str, object]] = []
    for name, sampler in SAMPLERS.items():
        estimator = ExpectationIsotonicRegression(
            mcmc_sampler_method=GibbsSampler(truncated_beta_sampler=sampler), random_state=0
        )
        start = time.perf_counter()
        estimator.fit(scores, labels)
        seconds = time.perf_counter() - start

        order = np.lexsort((labels, scores))
        thresholds, _, _, alpha, beta = _make_unique(scores[order], labels[order], np.ones(len(scores)))
        exact = posterior_mean(alpha, beta, increasing=bool(estimator.increasing_))
        np.testing.assert_array_equal(thresholds, estimator.X_thresholds_)
        error = estimator.y_thresholds_ - exact
        rows.append(
            {
                "benchmark": benchmark,
                "dataset": dataset,
                "model": model,
                "sampler": name,
                "positions": len(thresholds),
                "mixture_share": float(np.mean(np.floor(alpha) * np.floor(beta) <= BernsteinSampler().max_components)),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "max_error": float(np.abs(error).max()),
                "seconds": seconds,
            }
        )
    return rows


def run_study(n_jobs: int) -> pl.DataFrame:
    """Run every development experiment of both benchmarks in n_jobs processes."""
    tasks = [
        (benchmark, row["dataset"], row["model"])
        for benchmark in BENCHMARKS
        for row in select_experiments(load_experiments_table(benchmark), benchmark, "development").iter_rows(named=True)
    ]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        results = list(pool.map(run_experiment, *zip(*tasks, strict=True)))
    return pl.DataFrame([row for rows in results for row in rows])


def main() -> None:
    """Run the study and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = run_study(args.jobs)
    results.write_csv(args.out)
    with pl.Config(tbl_rows=-1):
        print(  # noqa: T201 # command-line output
            results.group_by("sampler").agg(
                pl.len().alias("experiments"),
                pl.col("mixture_share").median(),
                pl.col("rmse").median().alias("median_rmse"),
                pl.col("max_error").max(),
                pl.col("seconds").sum(),
            )
        )


if __name__ == "__main__":
    main()
