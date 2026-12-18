"""Paired statistics for Formula formula comparisons."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import roc_auc_score


_BATCH_SIZE = 64


def _batch_auroc(hwt: np.ndarray, mgt: np.ndarray) -> np.ndarray:
    """Compute many AUROCs at once using the rank-sum definition."""

    scores = np.concatenate((hwt, mgt), axis=1)
    positive_count = hwt.shape[1]
    negative_count = mgt.shape[1]
    order = np.argsort(scores, axis=1, kind="mergesort")
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    width = scores.shape[1]
    positions = np.broadcast_to(np.arange(width, dtype=np.float64), sorted_scores.shape)
    starts = np.where(
        np.concatenate((np.ones((len(scores), 1), dtype=bool), sorted_scores[:, 1:] != sorted_scores[:, :-1]), axis=1),
        positions,
        0.0,
    )
    starts = np.maximum.accumulate(starts, axis=1)
    end_markers = np.where(
        np.concatenate((sorted_scores[:, 1:] != sorted_scores[:, :-1], np.ones((len(scores), 1), dtype=bool)), axis=1),
        positions,
        float(width - 1),
    )
    ends = np.minimum.accumulate(end_markers[:, ::-1], axis=1)[:, ::-1]
    average_ranks = (starts + ends + 2.0) / 2.0
    ranks = np.empty_like(average_ranks)
    np.put_along_axis(ranks, order, average_ranks, axis=1)
    positive_rank_sum = ranks[:, :positive_count].sum(axis=1)
    return (positive_rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)


def auroc(hwt: Iterable[float], mgt: Iterable[float]) -> float:
    hwt = np.asarray(list(hwt), dtype=float)
    mgt = np.asarray(list(mgt), dtype=float)
    return float(roc_auc_score(np.r_[np.ones(len(hwt)), np.zeros(len(mgt))], np.r_[hwt, mgt]))


def paired_bootstrap_auroc_delta(new_hwt: Iterable[float], new_mgt: Iterable[float], base_hwt: Iterable[float], base_mgt: Iterable[float], *, repetitions: int = 10_000, confidence: float = 0.95, seed: int = 511) -> dict[str, float]:
    arrays = [np.asarray(list(value), dtype=float) for value in (new_hwt, new_mgt, base_hwt, base_mgt)]
    new_hwt, new_mgt, base_hwt, base_mgt = arrays
    if len({len(value) for value in arrays}) != 1:
        raise ValueError("paired bootstrap inputs must have equal length")
    observed = auroc(new_hwt, new_mgt) - auroc(base_hwt, base_mgt)
    rng = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=float)
    offset = 0
    while offset < repetitions:
        count = min(_BATCH_SIZE, repetitions - offset)
        draws = rng.integers(0, len(new_hwt), size=(count, len(new_hwt)))
        values[offset : offset + count] = (
            _batch_auroc(new_hwt[draws], new_mgt[draws])
            - _batch_auroc(base_hwt[draws], base_mgt[draws])
        )
        offset += count
    tail = (1.0 - confidence) / 2.0
    return {"delta": float(observed), "ci_low": float(np.quantile(values, tail)), "ci_high": float(np.quantile(values, 1.0 - tail))}


def paired_swap_permutation_auroc(new_hwt: Iterable[float], new_mgt: Iterable[float], base_hwt: Iterable[float], base_mgt: Iterable[float], *, repetitions: int = 10_000, seed: int = 511) -> float:
    arrays = [np.asarray(list(value), dtype=float) for value in (new_hwt, new_mgt, base_hwt, base_mgt)]
    new_hwt, new_mgt, base_hwt, base_mgt = arrays
    if len({len(value) for value in arrays}) != 1:
        raise ValueError("paired permutation inputs must have equal length")
    observed = auroc(new_hwt, new_mgt) - auroc(base_hwt, base_mgt)
    rng = np.random.default_rng(seed)
    exceed = 0
    offset = 0
    while offset < repetitions:
        count = min(_BATCH_SIZE, repetitions - offset)
        swap = rng.integers(0, 2, size=(count, len(new_hwt)), dtype=np.int8).astype(bool)
        left_hwt = np.where(swap, base_hwt, new_hwt)
        right_hwt = np.where(swap, new_hwt, base_hwt)
        left_mgt = np.where(swap, base_mgt, new_mgt)
        right_mgt = np.where(swap, new_mgt, base_mgt)
        deltas = np.abs(_batch_auroc(left_hwt, left_mgt) - _batch_auroc(right_hwt, right_mgt))
        exceed += int(np.count_nonzero(deltas >= abs(observed)))
        offset += count
    return float((exceed + 1) / (repetitions + 1))


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - index) * value))
        adjusted[name] = running
    return adjusted
