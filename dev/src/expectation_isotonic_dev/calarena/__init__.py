"""Tools for working with the CalArena post-hoc calibration benchmark (https://github.com/probkit/CalArena).

Data is published on the Hugging Face Hub at https://huggingface.co/datasets/probkit/CalArena; CalArena's own
published performance numbers live in its GitHub repository instead (see `expectation_isotonic_dev.calarena.results`).
"""

from __future__ import annotations

from expectation_isotonic_dev.calarena.data import Benchmark, load_experiment, load_experiments_table
from expectation_isotonic_dev.calarena.evaluation import run_calibrators_on_benchmark, validate_against_calarena
from expectation_isotonic_dev.calarena.results import fetch_published_results, list_published_calibrators

__all__ = [
    "Benchmark",
    "fetch_published_results",
    "list_published_calibrators",
    "load_experiment",
    "load_experiments_table",
    "run_calibrators_on_benchmark",
    "validate_against_calarena",
]
