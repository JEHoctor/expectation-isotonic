from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from expectation_isotonic_dev.calarena import (
    fetch_published_results,
    list_published_calibrators,
    load_experiment,
    load_experiments_table,
    validate_against_calarena,
)

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.network


def test_load_experiments_table_and_experiment() -> None:
    """The HF-hosted experiments table and per-experiment data should load with the expected shape."""
    table = load_experiments_table("cv-binary")
    assert table.height > 0
    assert {"dataset", "model", "cal_size", "test_size"}.issubset(table.columns)

    row = table.row(0, named=True)
    experiment = load_experiment("cv-binary", row["dataset"], row["model"])
    assert len(experiment.X_cal) == row["cal_size"]
    assert len(experiment.X_test) == row["test_size"]
    assert experiment.X_cal.shape == experiment.y_cal.shape


def test_list_and_fetch_published_results() -> None:
    """Published calibrator names and results should be discoverable and downloadable from the CalArena GitHub repo."""
    calibrator_names = list_published_calibrators("cv-binary")
    assert "Isotonic" in calibrator_names
    assert "Base-model" in calibrator_names

    published = fetch_published_results("cv-binary", "Isotonic")
    assert published.height > 0
    assert "Isotonic_brier" in published.columns


def test_validate_against_calarena_reproduces_published_base_model_and_isotonic() -> None:
    """The local evaluation pipeline should reproduce CalArena's own Base-model/Isotonic numbers on cv-binary."""
    results = validate_against_calarena("cv-binary")

    assert results.height == 13  # cv-binary has 13 (dataset, model) experiments

    for name in ("Base-model", "Isotonic"):
        for metric in ("brier", "logloss"):
            local = results[f"{name}_{metric}"].to_numpy()
            published = results[f"{name}_{metric}_published"].to_numpy()
            np.testing.assert_allclose(local, published, atol=1e-4)

        # accuracy is a discrete count over the test set (1/test_size per sample), so a single tie-broken argmax
        # differing between library versions can shift it by exactly that much; allow a couple of samples' worth.
        local_accuracy = results[f"{name}_accuracy"].to_numpy()
        published_accuracy = results[f"{name}_accuracy_published"].to_numpy()
        np.testing.assert_allclose(local_accuracy, published_accuracy, atol=5e-4)

    # EIR should have produced finite metrics for every experiment, even if it isn't the best on every row.
    assert np.all(np.isfinite(results["EIR_brier"].to_numpy()))


def test_parallel_runs_match_serial_runs() -> None:
    """Experiments run in worker processes give the same table, in the same order (development split only)."""
    from probmetrics.calibrators import Calibrator, get_calibrator  # noqa: PLC0415

    from expectation_isotonic_dev.calarena.evaluation import run_calibrators_on_benchmark  # noqa: PLC0415

    calibrators: dict[str, Callable[[], Calibrator | None]] = {
        "base": lambda: None,
        "platt": lambda: get_calibrator("platt"),
    }
    serial = run_calibrators_on_benchmark("tabrepo-binary", calibrators, ["logloss"], split="development")
    parallel = run_calibrators_on_benchmark("tabrepo-binary", calibrators, ["logloss"], split="development", n_jobs=2)

    assert serial.equals(parallel)
