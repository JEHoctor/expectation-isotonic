"""Command-line entrypoint to run `validate_against_calarena` and write the results to a CSV spreadsheet.

Usage:
    uv run eir-benchmark --benchmark cv-binary --out results.csv
    uv run eir-benchmark --benchmark tabrepo-binary --split development --out development.csv
    uv run eir-benchmark --list-benchmarks
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import get_args

from expectation_isotonic_dev.calarena.data import Benchmark, ExperimentSplit
from expectation_isotonic_dev.calarena.evaluation import validate_against_calarena


def main() -> None:
    """Run `validate_against_calarena` for one CalArena benchmark and write the results to a CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=get_args(Benchmark),
        default="cv-binary",
        help='CalArena benchmark to evaluate against. Defaults to "cv-binary", the smallest available benchmark.',
    )
    parser.add_argument(
        "--split",
        choices=get_args(ExperimentSplit),
        default="all",
        help="Select experiments by dataset. Development and comparison are available for binary benchmarks.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eir_benchmark_results.csv"),
        help="Path to write the results CSV to. Defaults to ./eir_benchmark_results.csv.",
    )
    parser.add_argument(
        "--list-benchmarks",
        action="store_true",
        help="List the available CalArena benchmark names and exit, without running anything.",
    )
    args = parser.parse_args()

    if args.list_benchmarks:
        for benchmark in get_args(Benchmark):
            print(benchmark)  # noqa: T201
        return

    results = validate_against_calarena(args.benchmark, split=args.split)
    results.write_csv(args.out)
    print(f"Wrote {results.height} rows to {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
