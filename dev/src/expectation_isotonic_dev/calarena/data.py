"""Loaders for the CalArena post-hoc calibration benchmark.

Data is published on the Hugging Face Hub at https://huggingface.co/datasets/probkit/CalArena.
Each benchmark is a pair of files: a `{benchmark}.h5` file organized as `{dataset}/{model}/{probas,labels}_{cal,test}`,
and a `{benchmark}-experiments.csv` table enumerating the (dataset, model) pairs it contains.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import h5py
import polars as pl
from huggingface_hub import hf_hub_download

from expectation_isotonic_dev.experiment import Experiment

if TYPE_CHECKING:
    import numpy as np

REPO_ID = "probkit/CalArena"

Benchmark = Literal[
    "tabrepo-binary",
    "tabarena-binary",
    "cv-binary",
    "tabrepo-multiclass",
    "tabarena-multiclass",
    "cv-multiclass",
    "imagenet-multiclass",
]


def _read_array(group: h5py.Group, name: str) -> np.ndarray:
    """Read a dataset out of an HDF5 group, checked because h5py can't statically guarantee what a path resolves to."""
    node = group[name]
    if not isinstance(node, h5py.Dataset):
        msg = f"{name!r} in {group.name!r} is not a dataset"
        raise TypeError(msg)
    # h5py's __getitem__ is typed as returning Any, since what a selection yields depends on the dataset.
    array: np.ndarray = node[:]
    return array


def load_experiments_table(benchmark: Benchmark) -> pl.DataFrame:
    """Load the experiments metadata table for a CalArena benchmark."""
    csv_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=f"{benchmark}-experiments.csv")
    return pl.read_csv(csv_path)


def load_experiment(benchmark: Benchmark, dataset: str, model: str) -> Experiment:
    """Load calibration/test probabilities and labels for one (dataset, model) pair."""
    h5_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=f"{benchmark}.h5")
    with h5py.File(h5_path, "r") as f:
        node = f[f"{dataset}/{model}"]
        if not isinstance(node, h5py.Group):
            msg = f"{dataset}/{model} in {h5_path} is not a group"
            raise TypeError(msg)
        return Experiment(
            X_cal=_read_array(node, "probas_cal"),
            y_cal=_read_array(node, "labels_cal"),
            X_test=_read_array(node, "probas_test"),
            y_test=_read_array(node, "labels_test"),
        )
