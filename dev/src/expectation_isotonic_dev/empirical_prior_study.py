"""Smooth calibration curves with the empirical prior on every CalArena development experiment.

For each experiment, each starting curve and each kernel, the empirical-prior step is repeated and every step is
evaluated on the test set. Experiments run in parallel processes.

Usage:
    uv run python -m expectation_isotonic_dev.empirical_prior_study --steps 5 --jobs 6 --out empirical_prior.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import torch
from joblib import Parallel, delayed
from probmetrics.calibrators import get_calibrator
from probmetrics.metrics import Metrics
from probmetrics.utils import expand_binary_probs

from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
from expectation_isotonic_dev.empirical_prior_calibrator import EmpiricalPriorCalibrator
from expectation_isotonic_dev.forward_backward_calibrator import ForwardBackwardCalibrator

if TYPE_CHECKING:
    from probmetrics.calibrators import Calibrator

    from expectation_isotonic_dev.calarena.data import Benchmark

BENCHMARKS: tuple[Benchmark, ...] = ("tabrepo-binary", "tabarena-binary")
METRICS = ("logloss", "brier")
STARTS = ("laplace", "temp-scaling", "isotonic")
BANDWIDTHS: tuple[float | Literal["anchored"], ...] = (1.0, "anchored")
REFERENCES = ("base-model", "fb-isotonic-pools", "temp-scaling", "affine-scaling", "isotonic")


def _scores(metrics: Metrics, y: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    computed = metrics.compute_all_from_labels_probs(
        torch.as_tensor(y, dtype=torch.int64), torch.as_tensor(expand_binary_probs(probabilities))
    )
    return {key: value.item() for key, value in computed.items()}


def _reference(name: str) -> Calibrator | None:
    if name == "base-model":
        return None
    if name == "fb-isotonic-pools":
        return ForwardBackwardCalibrator("isotonic")
    return get_calibrator(name)


def run_experiment(benchmark: Benchmark, dataset: str, model: str, steps: int) -> list[dict[str, object]]:
    """Evaluate the references and every (start, bandwidth, step) on one experiment.

    Args:
        benchmark (Benchmark): CalArena benchmark name.
        dataset (str): Dataset name.
        model (str): Model name.
        steps (int): Number of smoothing steps.

    Returns:
        list[dict[str, object]]: One row per evaluated curve.
    """
    metrics = Metrics.from_names(list(METRICS))
    experiment = load_experiment(benchmark, dataset, model)
    key = {"benchmark": benchmark, "dataset": dataset, "model": model}
    rows: list[dict[str, object]] = []
    for name in REFERENCES:
        calibrator = _reference(name)
        probabilities = experiment.X_test
        if calibrator is not None:
            calibrator.fit(expand_binary_probs(experiment.X_cal), experiment.y_cal)
            probabilities = calibrator.predict_proba(expand_binary_probs(experiment.X_test))
        rows.append(
            {**key, "method": name, "bandwidth": "", "step": 0, "seconds": 0.0}
            | _scores(metrics, experiment.y_test, np.asarray(probabilities))
        )
    for start in STARTS:
        for bandwidth in BANDWIDTHS:
            calibrator = EmpiricalPriorCalibrator(start=start, bandwidth=bandwidth, steps=steps)
            began = time.perf_counter()
            calibrator.fit(experiment.X_cal, experiment.y_cal)
            seconds = (time.perf_counter() - began) / steps
            for step, values in enumerate(calibrator.values_history_):
                logits = np.log(values / (1 - values))
                rows.append(
                    {
                        **key,
                        "method": f"ep-{start}",
                        "bandwidth": str(bandwidth),
                        "step": step,
                        "seconds": seconds,
                        "positions": values.size,
                        "logit_sd": float(logits.std()),
                        "lowest": float(values.min()),
                        "highest": float(values.max()),
                    }
                    | _scores(metrics, experiment.y_test, calibrator.predict_proba_at_step(experiment.X_test, step))
                )
    return rows


def run_study(steps: int, jobs: int) -> pl.DataFrame:
    """Run every development experiment, largest first, in `jobs` processes.

    Args:
        steps (int): Number of smoothing steps.
        jobs (int): Number of worker processes.

    Returns:
        pl.DataFrame: One row per (experiment, method, bandwidth, step).
    """
    experiments = [
        (benchmark, row["dataset"], row["model"], int(row["cal_size"]))
        for benchmark in BENCHMARKS
        for row in select_experiments(load_experiments_table(benchmark), benchmark, "development").iter_rows(named=True)
    ]
    experiments.sort(key=lambda experiment: -experiment[3])
    run = delayed(run_experiment)  # type: ignore[no-untyped-call] # joblib ships no annotations
    pool = Parallel(n_jobs=jobs, verbose=10)  # type: ignore[no-untyped-call]
    batches = pool(run(benchmark, dataset, model, steps) for benchmark, dataset, model, _ in experiments)
    return pl.DataFrame([row for batch in batches for row in batch], infer_schema_length=None)


def summarize(results: pl.DataFrame) -> pl.DataFrame:
    """Mean of each metric within each dataset, then over datasets, per (method, bandwidth, step).

    Args:
        results (pl.DataFrame): Output of `run_study`.

    Returns:
        pl.DataFrame: The summary, best log loss first.
    """
    keys = ["method", "bandwidth", "step"]
    return (
        results.group_by([*keys, "dataset"])
        .agg(pl.col(*METRICS).mean())
        .group_by(keys)
        .agg(pl.col(*METRICS).mean(), pl.len().alias("datasets"))
        .sort("logloss")
    )


def main() -> None:
    """Run the study, write the per-experiment rows, and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("empirical_prior.csv"))
    args = parser.parse_args()

    began = time.perf_counter()
    results = run_study(args.steps, args.jobs)
    results.write_csv(args.out)
    with pl.Config(tbl_rows=100, float_precision=4):
        print(summarize(results))  # noqa: T201
    print(f"wall time {time.perf_counter() - began:.0f}s")  # noqa: T201


if __name__ == "__main__":
    main()
