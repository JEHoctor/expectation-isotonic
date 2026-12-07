"""Compare the forward-backward calibrator with probmetrics baselines on the CalArena development datasets.

Usage:
    uv run python -m expectation_isotonic_dev.forward_backward_study --out forward_backward_results.csv
"""

from __future__ import annotations

import argparse
import functools
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import polars as pl
from probmetrics.calibrators import Calibrator, get_calibrator
from probmetrics.utils import expand_binary_probs

from expectation_isotonic_dev.calarena.evaluation import run_calibrators_on_benchmark
from expectation_isotonic_dev.calibrator import EIRCalibrator
from expectation_isotonic_dev.dev_eir import DevEIR
from expectation_isotonic_dev.forward_backward_calibrator import ForwardBackwardCalibrator

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from expectation_isotonic_dev.calarena.data import Benchmark

BENCHMARKS: tuple[Benchmark, ...] = ("tabrepo-binary", "tabarena-binary")
METRICS = ("logloss", "brier", "ece-15", "kuiper", "accuracy")
CANDIDATE = "fb-isotonic-pools"
# Pooling options of the forward-backward calibrator.
VARIANTS: dict[str, Literal["isotonic"] | int | None] = {
    "fb-unpooled": None,
    CANDIDATE: "isotonic",
    "fb-10-bins": 10,
    "fb-30-bins": 30,
    "fb-100-bins": 100,
}
BASELINES = ("temp-scaling", "platt", "affine-scaling", "quadratic-scaling", "beta", "isotonic", "cir", "ivap")


class _Timed(Calibrator):
    """Give the wrapped calibrator two-column probabilities, which some require, and record how long each fit takes."""

    def __init__(self, calibrator: Calibrator, seconds: list[float]) -> None:
        super().__init__()  # type: ignore[no-untyped-call] # probmetrics ships no annotations
        self.calibrator = calibrator
        self.seconds = seconds

    def _fit_impl(self, X: np.ndarray, y: np.ndarray) -> None:
        start = time.perf_counter()
        self.calibrator.fit(expand_binary_probs(X), y)
        self.seconds.append(time.perf_counter() - start)

    def _predict_proba_impl(self, X: np.ndarray) -> np.ndarray:
        return self.calibrator.predict_proba(expand_binary_probs(X))


def _baseline(name: str) -> Callable[[], Calibrator]:
    return lambda: get_calibrator(name)


def run_study() -> tuple[pl.DataFrame, dict[str, list[float]]]:
    """Evaluate every calibrator on the development split of both tabular binary benchmarks.

    Returns:
        results (pl.DataFrame): One row per (benchmark, dataset, model), with `{name}_{metric}` columns.
        seconds (dict[str, list[float]]): Fit times of each calibrator, in experiment order.
    """
    factories: dict[str, Callable[[], Calibrator]] = {name: _baseline(name) for name in BASELINES}
    factories["eir-gibbs"] = lambda: EIRCalibrator(DevEIR(diagnostics=False, random_state=0))
    for name, pooling in VARIANTS.items():
        factories[name] = functools.partial(ForwardBackwardCalibrator, pooling)

    seconds: dict[str, list[float]] = {name: [] for name in factories}
    calibrators: dict[str, Callable[[], Calibrator | None]] = {"base-model": lambda: None}
    for name, factory in factories.items():
        calibrators[name] = lambda factory=factory, name=name: _Timed(factory(), seconds[name])  # type: ignore[misc]

    frames = [
        run_calibrators_on_benchmark(benchmark, calibrators, list(METRICS), split="development").with_columns(
            benchmark=pl.lit(benchmark)
        )
        for benchmark in BENCHMARKS
    ]
    return pl.concat(frames), seconds


def summarize(results: pl.DataFrame, metric: str) -> pl.DataFrame:
    """Summarize one metric, where lower is better except for accuracy.

    Each dataset weighs equally in `mean`, however many models it has. `rank` is the mean rank across experiments, and
    `candidate_wins` counts the experiments where the isotonic-pool forward-backward calibrator is strictly better.
    """
    names = [c.removesuffix(f"_{metric}") for c in results.columns if c.endswith(f"_{metric}")]
    sign = -1.0 if metric == "accuracy" else 1.0
    values = results.select([f"{name}_{metric}" for name in names]).to_numpy() * sign
    ranks = values.argsort(axis=1).argsort(axis=1) + 1
    candidate = values[:, names.index(CANDIDATE)]
    rows = []
    for column, name in enumerate(names):
        per_dataset = results.group_by("dataset").agg(pl.col(f"{name}_{metric}").mean())
        rows.append(
            {
                "calibrator": name,
                "mean": per_dataset[f"{name}_{metric}"].mean(),
                "rank": float(ranks[:, column].mean()),
                "candidate_wins": int((candidate < values[:, column]).sum()),
                "candidate_losses": int((candidate > values[:, column]).sum()),
            }
        )
    return pl.DataFrame(rows).sort("rank")


def main() -> None:
    """Run the study, write the per-experiment results, and print the summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("forward_backward_results.csv"))
    args = parser.parse_args()

    results, seconds = run_study()
    results.write_csv(args.out)
    with pl.Config(tbl_rows=30, float_precision=5):
        for metric in METRICS:
            print(f"\n{metric}\n{summarize(results, metric)}")  # noqa: T201
        for benchmark in BENCHMARKS:
            per_dataset = (
                results.filter(pl.col("benchmark") == benchmark).group_by("dataset").agg(pl.col("^.*_logloss$").mean())
            )
            print(per_dataset.unpivot(index="dataset").pivot(on="dataset", index="variable", values="value"))  # noqa: T201
    for name, values in seconds.items():
        print(f"{name}: median fit {sorted(values)[len(values) // 2]:.3f}s, max {max(values):.3f}s")  # noqa: T201


if __name__ == "__main__":
    main()
