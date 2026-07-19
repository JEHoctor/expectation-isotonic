"""Downloader for CalArena's own published per-calibrator benchmark results.

Unlike the raw benchmark data (see `expectation_isotonic_dev.calarena.data`), CalArena's published performance
numbers are not on the HuggingFace Hub -- they're produced locally by CalArena's `run_benchmark.py` and committed
directly to the GitHub repository at https://github.com/probkit/CalArena, under `results/{benchmark}/{calibrator}.csv`.
These are small text files, so we fetch just the ones we need directly from GitHub rather than vendoring the
CalArena repository.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import polars as pl
import requests

if TYPE_CHECKING:
    from expectation_isotonic_dev.calarena.data import Benchmark

_REPO = "probkit/CalArena"
_CONTENTS_API_URL = f"https://api.github.com/repos/{_REPO}/contents/results/{{benchmark}}"
_RAW_CONTENT_URL = f"https://raw.githubusercontent.com/{_REPO}/main/results/{{benchmark}}/{{calibrator_name}}.csv"


def list_published_calibrators(benchmark: Benchmark) -> list[str]:
    """List the calibrator names CalArena has published results for, for a given benchmark.

    Args:
        benchmark (Benchmark): Name of the CalArena benchmark, e.g. "cv-binary".

    Returns:
        list[str]: Calibrator names (e.g. "Isotonic", "Base-model") usable with `fetch_published_results`, in the
            order returned by the GitHub API.
    """
    url = _CONTENTS_API_URL.format(benchmark=benchmark)
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return [entry["name"].removesuffix(".csv") for entry in response.json() if entry["name"].endswith(".csv")]


def fetch_published_results(benchmark: Benchmark, calibrator_name: str) -> pl.DataFrame:
    """Download and parse one of CalArena's published per-calibrator results CSVs.

    Args:
        benchmark (Benchmark): Name of the CalArena benchmark, e.g. "cv-binary".
        calibrator_name (str): Name of the calibrator as used in CalArena's `run_benchmark.py`, e.g. "Isotonic" or
            "Base-model". See `list_published_calibrators` to discover what's available for a given benchmark.

    Returns:
        pl.DataFrame: One row per (dataset, model) experiment, with `{calibrator_name}_{metric}` columns matching
            CalArena's own results CSV schema.
    """
    url = _RAW_CONTENT_URL.format(benchmark=benchmark, calibrator_name=calibrator_name)
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return pl.read_csv(io.BytesIO(response.content))
