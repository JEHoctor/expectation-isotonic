"""Run and compare calibrators against CalArena benchmarks.

This module's benchmark loop is adapted from CalArena's own `run_benchmark.py`
(https://github.com/probkit/CalArena/blob/main/run_benchmark.py, Apache-2.0 licensed): the same convention of
treating `None` as "no calibration", and the same `Metrics.from_names([...]).compute_all_from_labels_probs(...)`
call, so numbers computed here are directly comparable to CalArena's own published results (see
`expectation_isotonic_dev.calarena.results`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import torch
from joblib import Parallel, delayed
from probmetrics.calibrators import MulticlassOneVsOneCalibrator, MulticlassOneVsRestCalibrator, SklearnCalibrator
from probmetrics.metrics import Metrics
from probmetrics.utils import expand_binary_probs
from tqdm import tqdm

from expectation_isotonic_dev.calarena.data import load_experiment, load_experiments_table, select_experiments
from expectation_isotonic_dev.calarena.results import fetch_published_results
from expectation_isotonic_dev.calibrator import EIRCalibrator
from expectation_isotonic_dev.dev_eir import DevEIR

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from probmetrics.calibrators import Calibrator

    from expectation_isotonic_dev.calarena.data import Benchmark, ExperimentSplit
    from expectation_isotonic_dev.experiment import Experiment

_BINARY_METRIC_NAMES = ["brier", "logloss", "kuiper", "ece-15", "accuracy"]
_MULTICLASS_METRIC_NAMES = ["brier", "logloss", "ece-15", "accuracy"]
_PUBLISHED_SUFFIX = "_published"


def _evaluate_one(calibrator: Calibrator | None, metrics: Metrics, experiment: Experiment) -> dict[str, float]:
    """Fit (if not None) and evaluate one calibrator, matching CalArena's `test_calibrator` convention."""
    p_test: np.ndarray = experiment.X_test
    if calibrator is not None:
        calibrator.fit(experiment.X_cal, experiment.y_cal)
        p_test = calibrator.predict_proba(p_test)
    p_test = expand_binary_probs(p_test)
    computed = metrics.compute_all_from_labels_probs(
        torch.as_tensor(experiment.y_test, dtype=torch.int64), torch.as_tensor(p_test)
    )
    return {key: value.item() for key, value in computed.items()}


def _run_experiment(
    benchmark: Benchmark,
    row: dict[str, object],
    calibrators: dict[str, Callable[[], Calibrator | None]],
    metric_names: list[str],
) -> dict[str, object]:
    """Fit and evaluate every calibrator on one experiment."""
    metrics = Metrics.from_names(metric_names)
    dataset, model = row["dataset"], row["model"]
    experiment = load_experiment(benchmark, str(dataset), str(model))
    result = {"dataset": dataset, "model": model, "cal_size": row["cal_size"], "test_size": row["test_size"]}
    for name, factory in calibrators.items():
        computed = _evaluate_one(factory(), metrics, experiment)
        result.update({f"{name}_{key}": value for key, value in computed.items()})
    return result


def run_calibrators_on_benchmark(
    benchmark: Benchmark,
    calibrators: dict[str, Callable[[], Calibrator | None]],
    metric_names: list[str],
    *,
    split: ExperimentSplit = "all",
    n_jobs: int = 1,
) -> pl.DataFrame:
    """Fit and evaluate calibrators on selected experiments in a CalArena benchmark.

    Args:
        benchmark (Benchmark): Name of the CalArena benchmark to run against, e.g. "cv-binary".
        calibrators (dict[str, Callable[[], Calibrator | None]]): Maps a name to a zero-argument factory producing a
            fresh, unfitted `Calibrator` instance (or `None`, meaning "no calibration" -- matching CalArena's
            `run_benchmark.py` convention for its `"Base-model"` entry).
        metric_names (list[str]): Metric names understood by `probmetrics.metrics.Metrics.from_names`.
        split (ExperimentSplit): Experiments to evaluate. The default includes every experiment.
        n_jobs (int): Experiments run in this many processes (joblib's convention: -1 for one per CPU). Factories
            are sent to the workers with cloudpickle, so lambdas work.

    Returns:
        pl.DataFrame: One row per (dataset, model) experiment, with `{name}_{metric}` columns for each entry in
            `calibrators`, in the same column shape as CalArena's own `results/{benchmark}/{calibrator}.csv` files
            (so it can be directly joined against `expectation_isotonic_dev.calarena.results.fetch_published_results`).
    """
    experiments_table = select_experiments(load_experiments_table(benchmark), benchmark, split)
    rows = list(experiments_table.iter_rows(named=True))
    if n_jobs == 1:
        results = [_run_experiment(benchmark, row, calibrators, metric_names) for row in tqdm(rows, desc=benchmark)]
    else:
        # Largest experiments first, so the slowest ones do not start last.
        rows.sort(key=lambda row: -int(row["cal_size"]))
        run = delayed(_run_experiment)  # type: ignore[no-untyped-call] # joblib ships no annotations
        pool = Parallel(n_jobs=n_jobs)  # type: ignore[no-untyped-call]
        results = list(pool(run(benchmark, row, calibrators, metric_names) for row in rows))
        order = {(row["dataset"], row["model"]): i for i, row in enumerate(experiments_table.iter_rows(named=True))}
        results.sort(key=lambda result: order[result["dataset"], result["model"]])
    return pl.DataFrame(results)


def validate_against_calarena(benchmark: Benchmark = "cv-binary", *, split: ExperimentSplit = "all") -> pl.DataFrame:
    """Sanity-check the evaluation pipeline against CalArena's own published numbers, then compare EIR against them.

    Runs `"Base-model"` (no calibration) and `"Isotonic"` (`probmetrics.calibrators.SklearnCalibrator`) locally and
    joins the results against CalArena's published CSVs for those two calibrators on `(dataset, model)` -- the max
    absolute metric difference should be ~0 for `"Base-model"` and near-0 for `"Isotonic"` (modulo library-version
    drift), which validates that data loading and metric computation reproduce CalArena's own numbers. It then runs
    `DevEIR`, wrapped for multiclass with both `MulticlassOneVsRestCalibrator` ("EIR-ovr") and
    `MulticlassOneVsOneCalibrator` ("EIR-ovo") when `benchmark` is a multiclass benchmark, so its performance can be
    read off directly alongside CalArena's already-published per-method columns for the other ~18/19 methods,
    without recomputing them.

    Args:
        benchmark (Benchmark): Name of the CalArena benchmark to validate against. Defaults to "cv-binary", the
            smallest available benchmark.
        split (ExperimentSplit): Experiments to evaluate. The default includes every experiment.

    Returns:
        pl.DataFrame: One row per (dataset, model) experiment, with locally computed `{name}_{metric}` columns for
            `"Base-model"`, `"Isotonic"`, and the EIR entries, plus the corresponding published columns (suffixed
            `_published`) for `"Base-model"` and `"Isotonic"` to diff against.
    """
    is_multiclass = benchmark.endswith("-multiclass")
    metric_names = _MULTICLASS_METRIC_NAMES if is_multiclass else _BINARY_METRIC_NAMES

    calibrators: dict[str, Callable[[], Calibrator | None]] = {
        "Base-model": lambda: None,
        "Isotonic": lambda: SklearnCalibrator(method="isotonic", cv="prefit"),
    }
    if is_multiclass:
        calibrators["EIR-ovr"] = lambda: MulticlassOneVsRestCalibrator(EIRCalibrator(DevEIR()))
        calibrators["EIR-ovo"] = lambda: MulticlassOneVsOneCalibrator(EIRCalibrator(DevEIR()))
    else:
        calibrators["EIR"] = lambda: EIRCalibrator(DevEIR())

    results = run_calibrators_on_benchmark(benchmark, calibrators, metric_names, split=split)
    if results.is_empty():
        return results

    for published_name in ("Base-model", "Isotonic"):
        published = fetch_published_results(benchmark, published_name)
        rename_map = {col: f"{col}{_PUBLISHED_SUFFIX}" for col in published.columns if col not in ("dataset", "model")}
        results = results.join(published.rename(rename_map), on=("dataset", "model"), how="left")

    return results
