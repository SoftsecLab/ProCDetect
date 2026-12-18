"""Vectorized weighted metrics for paired and clustered bootstrap analysis."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterator

import numpy as np


def scope_seed(seed: int, *parts: object) -> int:
    payload = ":".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**63 - 1)


def count_batches(pair_count: int, repetitions: int, *, seed: int, batch_size: int) -> Iterator[tuple[int, np.ndarray]]:
    if pair_count < 1 or repetitions < 1 or batch_size < 1:
        raise ValueError("pair_count, repetitions, and batch_size must be positive")
    rng = np.random.default_rng(seed)
    probabilities = np.full(pair_count, 1.0 / pair_count)
    dtype = np.uint16 if pair_count <= np.iinfo(np.uint16).max else np.uint32
    for start in range(0, repetitions, batch_size):
        size = min(batch_size, repetitions - start)
        yield start, rng.multinomial(pair_count, probabilities, size=size).astype(dtype, copy=False)


@dataclass(frozen=True)
class GroupedOrder:
    scores: np.ndarray
    pair_ids: np.ndarray
    positive: np.ndarray
    starts: np.ndarray


def _grouped_order(hwt: np.ndarray, mgt: np.ndarray, *, descending: bool) -> GroupedOrder:
    scores = np.concatenate([np.asarray(hwt, dtype=np.float64), np.asarray(mgt, dtype=np.float64)])
    n = len(hwt)
    positive = np.concatenate([np.ones(n, dtype=bool), np.zeros(n, dtype=bool)])
    pair_ids = np.concatenate([np.arange(n), np.arange(n)])
    order = np.argsort(-scores if descending else scores, kind="stable")
    ordered_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
    return GroupedOrder(
        scores=ordered_scores[starts],
        pair_ids=pair_ids[order].astype(np.int32, copy=False),
        positive=positive[order],
        starts=starts.astype(np.int32, copy=False),
    )


def _group_weights(counts: np.ndarray, order: GroupedOrder) -> tuple[np.ndarray, np.ndarray]:
    weights = counts[:, order.pair_ids]
    positive = np.add.reduceat(weights * order.positive[None, :], order.starts, axis=1)
    negative = np.add.reduceat(weights * (~order.positive)[None, :], order.starts, axis=1)
    return positive, negative


@dataclass(frozen=True)
class WeightedMetricPlan:
    pair_count: int
    ascending: GroupedOrder
    descending: GroupedOrder

    @classmethod
    def from_scores(cls, hwt: np.ndarray, mgt: np.ndarray) -> "WeightedMetricPlan":
        if len(hwt) != len(mgt) or not len(hwt):
            raise ValueError("metrics require equal non-empty HWT/MGT arrays")
        return cls(len(hwt), _grouped_order(hwt, mgt, descending=False), _grouped_order(hwt, mgt, descending=True))

    def evaluate(self, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if counts.ndim != 2 or counts.shape[1] != self.pair_count:
            raise ValueError("bootstrap count shape does not match metric plan")
        positive, negative = _group_weights(counts, self.ascending)
        negative_before = np.cumsum(negative, axis=1) - negative
        total_positive = positive.sum(axis=1)
        total_negative = negative.sum(axis=1)
        auroc = np.sum(positive * (negative_before + 0.5 * negative), axis=1) / (total_positive * total_negative)

        positive, negative = _group_weights(counts, self.descending)
        true_positive = np.cumsum(positive, axis=1)
        false_positive = np.cumsum(negative, axis=1)
        precision = np.divide(true_positive, true_positive + false_positive, out=np.ones_like(true_positive, dtype=np.float64), where=(true_positive + false_positive) != 0)
        recall = true_positive / total_positive[:, None]
        previous_precision = np.concatenate([np.ones((len(counts), 1)), precision[:, :-1]], axis=1)
        previous_recall = np.concatenate([np.zeros((len(counts), 1)), recall[:, :-1]], axis=1)
        pr_auc = np.sum((recall - previous_recall) * (precision + previous_precision) * 0.5, axis=1)
        return auroc.astype(np.float64), pr_auc.astype(np.float64)

    def point(self) -> tuple[float, float]:
        values = self.evaluate(np.ones((1, self.pair_count), dtype=np.uint16))
        return float(values[0][0]), float(values[1][0])


@dataclass(frozen=True)
class WeightedF1Plan:
    pair_count: int
    descending: GroupedOrder

    @classmethod
    def from_scores(cls, hwt: np.ndarray, mgt: np.ndarray) -> "WeightedF1Plan":
        if len(hwt) != len(mgt) or not len(hwt):
            raise ValueError("F1 requires equal non-empty HWT/MGT arrays")
        return cls(len(hwt), _grouped_order(hwt, mgt, descending=True))

    def cumulative(self, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        positive, negative = _group_weights(counts, self.descending)
        return np.cumsum(positive, axis=1), np.cumsum(negative, axis=1), positive.sum(axis=1)

    def best(self, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tp, fp, total_positive = self.cumulative(counts)
        denominator = 2 * tp + fp + total_positive[:, None] - tp
        f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=np.float64), where=denominator != 0)
        indices = np.argmax(f1, axis=1)
        rows = np.arange(len(counts))
        return self.descending.scores[indices], f1[rows, indices]

    def at_thresholds(self, counts: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
        if len(counts) != len(thresholds):
            raise ValueError("one threshold is required per bootstrap repetition")
        tp, fp, total_positive = self.cumulative(counts)
        # descending scores: number of groups satisfying score >= threshold
        indices = np.searchsorted(-self.descending.scores, -np.asarray(thresholds), side="right") - 1
        rows = np.arange(len(counts))
        selected_tp = np.where(indices >= 0, tp[rows, np.maximum(indices, 0)], 0)
        selected_fp = np.where(indices >= 0, fp[rows, np.maximum(indices, 0)], 0)
        denominator = 2 * selected_tp + selected_fp + total_positive - selected_tp
        return np.divide(2 * selected_tp, denominator, out=np.zeros_like(total_positive, dtype=np.float64), where=denominator != 0)


def summarize(values: np.ndarray, point: float, confidence_level: float, *, delta: bool = False) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    alpha = (1 - confidence_level) / 2
    result = {
        "point_estimate" if not delta else "delta": float(point),
        "ci_low": float(np.quantile(values, alpha)),
        "ci_high": float(np.quantile(values, 1 - alpha)),
        "bootstrap_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }
    if delta:
        result["p_value"] = float(min(1.0, 2 * min(np.mean(values <= 0), np.mean(values >= 0))))
    return result


def holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (len(p_values) - rank) * p_values[int(original_index)])
        running = max(running, candidate)
        adjusted[int(original_index)] = running
    return adjusted.tolist()

