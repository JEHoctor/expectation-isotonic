"""Tests for the CalArena development and comparison split."""

import polars as pl
import pytest

from expectation_isotonic_dev.calarena.data import select_experiments

_TABLE = pl.DataFrame(
    {"dataset": ["spambase", "spambase", "kdd_el_nino-small", "other"], "model": ["one", "two", "one", "one"]}
)


def test_development_and_comparison_partition_by_dataset() -> None:
    """Keep models for the same dataset together in one subset."""
    development = select_experiments(_TABLE, "tabrepo-binary", "development")
    comparison = select_experiments(_TABLE, "tabrepo-binary", "comparison")
    assert development.rows() == [("spambase", "one"), ("spambase", "two"), ("kdd_el_nino-small", "one")]
    assert comparison.rows() == [("other", "one")]
    assert select_experiments(_TABLE, "tabrepo-binary", "all").equals(_TABLE)


def test_cv_binary_is_reserved_for_comparison() -> None:
    """Assign all CV experiments to comparison."""
    assert select_experiments(_TABLE, "cv-binary", "development").is_empty()
    assert select_experiments(_TABLE, "cv-binary", "comparison").equals(_TABLE)


def test_multiclass_is_outside_the_binary_split() -> None:
    """Reject binary subset names for multiclass benchmarks."""
    with pytest.raises(ValueError, match="binary benchmarks"):
        select_experiments(_TABLE, "cv-multiclass", "comparison")
