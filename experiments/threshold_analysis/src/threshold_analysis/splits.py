"""Deterministic pair-level cross-fitting splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import RepeatedKFold


@dataclass(frozen=True)
class PairSplit:
    repeat: int
    fold: int
    train_indices: np.ndarray
    test_indices: np.ndarray


def make_pair_splits(n_records: int, *, folds: int = 5, repeats: int = 5, random_state: int = 511):
    if n_records < 2:
        raise ValueError("at least two paired records are required")
    if folds < 2 or folds > n_records:
        raise ValueError(f"folds must be between 2 and n_records, got {folds}")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    splitter = RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=random_state)
    index = np.arange(n_records, dtype=np.int64)
    result = []
    for split_index, (train, test) in enumerate(splitter.split(index)):
        train = np.asarray(train, dtype=np.int64)
        test = np.asarray(test, dtype=np.int64)
        if np.intersect1d(train, test).size:
            raise AssertionError("pair split train/test overlap")
        result.append(PairSplit(split_index // folds, split_index % folds, train, test))
    return tuple(result)
