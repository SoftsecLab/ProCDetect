"""Threshold selection and fixed-threshold F1 metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


PositiveClass = Literal["HWT", "MGT"]


@dataclass(frozen=True)
class ThresholdEstimate:
    threshold: float
    f1: float
    candidate_count: int


def _positive_negative(hwt_scores, mgt_scores, positive_class: PositiveClass):
    hwt = np.asarray(hwt_scores, dtype=np.float64)
    mgt = np.asarray(mgt_scores, dtype=np.float64)
    if hwt.ndim != 1 or mgt.ndim != 1 or len(hwt) == 0 or len(mgt) == 0:
        raise ValueError("HWT and MGT scores must be non-empty one-dimensional arrays")
    if not np.isfinite(hwt).all() or not np.isfinite(mgt).all():
        raise ValueError("HWT and MGT scores must be finite")
    if positive_class == "HWT":
        return hwt, mgt
    if positive_class == "MGT":
        return mgt, hwt
    raise ValueError(f"positive_class must be HWT or MGT, got {positive_class!r}")


def _threshold_counts(positive: np.ndarray, negative: np.ndarray):
    scores = np.concatenate([positive, negative])
    labels = np.concatenate([
        np.ones(len(positive), dtype=np.int64),
        np.zeros(len(negative), dtype=np.int64),
    ])
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_scores)) + 1]
    ends = np.r_[starts[1:] - 1, len(ordered_scores) - 1]
    cumulative_positive = np.cumsum(ordered_labels)
    cumulative_negative = np.cumsum(1 - ordered_labels)
    return (
        ordered_scores[starts],
        cumulative_positive[ends].astype(np.float64),
        cumulative_negative[ends].astype(np.float64),
    )


def _f1(true_positive: np.ndarray, false_positive: np.ndarray, total_positive: int):
    false_negative = float(total_positive) - true_positive
    denominator = 2.0 * true_positive + false_positive + false_negative
    return np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=denominator != 0,
    )


def select_best_f1_threshold(hwt_scores, mgt_scores, *, positive_class: PositiveClass = "HWT") -> ThresholdEstimate:
    """Select the smallest score threshold attaining maximum F1."""

    positive, negative = _positive_negative(hwt_scores, mgt_scores, positive_class)
    thresholds, true_positive, false_positive = _threshold_counts(positive, negative)
    values = _f1(true_positive, false_positive, len(positive))
    best = float(np.max(values))
    candidates = np.flatnonzero(np.isclose(values, best, rtol=0.0, atol=1e-12))
    index = int(candidates[-1])
    return ThresholdEstimate(float(thresholds[index]), best, int(len(candidates)))


def f1_at_threshold(hwt_scores, mgt_scores, threshold: float, *, positive_class: PositiveClass = "HWT") -> float:
    """Evaluate a fixed threshold with the decision rule score >= threshold."""

    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    positive, negative = _positive_negative(hwt_scores, mgt_scores, positive_class)
    true_positive = float(np.count_nonzero(positive >= threshold))
    false_positive = float(np.count_nonzero(negative >= threshold))
    false_negative = float(len(positive)) - true_positive
    denominator = 2.0 * true_positive + false_positive + false_negative
    return float(2.0 * true_positive / denominator) if denominator else 0.0


def threshold_from_quantile(hwt_scores, mgt_scores, quantile: float) -> float:
    quantile = float(quantile)
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    scores = np.concatenate([
        np.asarray(hwt_scores, dtype=np.float64),
        np.asarray(mgt_scores, dtype=np.float64),
    ])
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("scores must be non-empty and finite")
    return float(np.quantile(scores, quantile))
