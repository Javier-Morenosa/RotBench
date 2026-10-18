# -*- coding: utf-8 -*-
"""Loading of the rotated-image benchmark from the Hugging Face Hub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import DatasetDict, load_dataset

# Canonical dataset of the RotBench paper (Niu et al., EACL 2026).
DEFAULT_DATASET_ID = "tianyin/RotBench"


@dataclass(frozen=True)
class BenchmarkData:
    """Container for the benchmark splits ready for evaluation."""

    dataset: DatasetDict
    dataset_id: str
    image_column: str = "image"
    label_column: str = "label"


def load_benchmark(
    dataset_id: str = DEFAULT_DATASET_ID,
    split: str | None = None,
    **load_kwargs: Any,
) -> DatasetDict | Any:
    """Download (with local caching) the rotated-image dataset.

    Parameters
    ----------
    dataset_id:
        Dataset identifier in the Hugging Face Hub.
    split:
        If given, returns only that split (e.g. "test").
    """
    return load_dataset(dataset_id, split=split, **load_kwargs)


def prepare_splits(dataset_id: str = DEFAULT_DATASET_ID) -> BenchmarkData:
    """Load the benchmark as a ``DatasetDict`` with basic validations."""
    ds = load_dataset(dataset_id)
    if not isinstance(ds, DatasetDict):
        raise TypeError(
            f"Expected a DatasetDict, got {type(ds)!r}. "
            "Check the dataset structure in the Hub."
        )
    return BenchmarkData(dataset=ds, dataset_id=dataset_id)