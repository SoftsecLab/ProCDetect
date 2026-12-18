"""Fast paired statistics for prompt-ablation reports.

The bootstrap implementation represents a paired resample by one multiplicity
per ``domain:id``.  HWT and MGT therefore always receive the same weight.  Score
orders and tie groups are prepared once, so a bootstrap repetition never calls
scikit-learn and never sorts resampled observations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import KFold


def paired_arrays(raw_results: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    return (
        np.asarray([item["HWT_crit"] for item in raw_results], dtype=np.float64),
        np.asarray([item["MGT_crit"] for item in raw_results], dtype=np.float64),
        [str(item["sample_key"]) for item in raw_results],
    )


def labels_and_scores(hwt: np.ndarray, mgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.concatenate(
        [np.ones(len(hwt), dtype=np.int8), np.zeros(len(mgt), dtype=np.int8)]
    )
    return labels, np.concatenate([hwt, mgt])


def absolute_metrics(hwt: np.ndarray, mgt: np.ndarray) -> dict[str, float]:
    labels, scores = labels_and_scores(hwt, mgt)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(auc(recall, precision)),
    }


def f1_for_thresholds(
    labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray
) -> np.ndarray:
    """Return binary F1 for every threshold without a Python threshold loop."""
    labels_bool = np.asarray(labels, dtype=bool)
    predictions = np.asarray(scores)[:, None] >= np.asarray(thresholds)[None, :]
    true_positive = np.sum(predictions & labels_bool[:, None], axis=0, dtype=np.int64)
    false_positive = np.sum(
        predictions & ~labels_bool[:, None], axis=0, dtype=np.int64
    )
    false_negative = np.sum(
        ~predictions & labels_bool[:, None], axis=0, dtype=np.int64
    )
    denominator = 2 * true_positive + false_positive + false_negative
    return np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator != 0,
    )


def threshold_candidates(scores: np.ndarray, *, maximum: int = 201) -> np.ndarray:
    candidates = np.unique(np.asarray(scores, dtype=np.float64))
    if len(candidates) > maximum:
        candidates = np.quantile(candidates, np.linspace(0, 1, maximum))
    return candidates


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    candidates = threshold_candidates(scores)
    values = f1_for_thresholds(labels, scores, candidates)
    best = int(np.argmax(values))
    return float(candidates[best]), float(values[best])


def nested_cv_f1(
    hwt: np.ndarray,
    mgt: np.ndarray,
    *,
    outer_splits: int,
    inner_splits: int,
    repeats: int,
    seed: int,
) -> dict[str, float]:
    """Nested CV over paired IDs; an ID's HWT/MGT observations never split."""
    pair_count = len(hwt)
    if pair_count < max(outer_splits, inner_splits):
        raise ValueError("not enough paired records for configured nested CV")
    outer_values: list[float] = []
    indices = np.arange(pair_count)
    for repeat in range(repeats):
        outer = KFold(outer_splits, shuffle=True, random_state=seed + repeat)
        for train_pairs, test_pairs in outer.split(indices):
            inner = KFold(
                inner_splits,
                shuffle=True,
                random_state=seed + 1000 + repeat,
            )
            candidates = threshold_candidates(
                np.concatenate([hwt[train_pairs], mgt[train_pairs]])
            )
            threshold_scores = np.zeros(len(candidates), dtype=np.float64)
            for _, validation_rel in inner.split(train_pairs):
                validation = train_pairs[validation_rel]
                labels, scores = labels_and_scores(hwt[validation], mgt[validation])
                threshold_scores += f1_for_thresholds(labels, scores, candidates)
            threshold = float(candidates[int(np.argmax(threshold_scores))])
            labels, scores = labels_and_scores(hwt[test_pairs], mgt[test_pairs])
            outer_values.append(
                float(f1_for_thresholds(labels, scores, np.asarray([threshold]))[0])
            )
    values = np.asarray(outer_values)
    return {
        "mean_f1": float(values.mean()),
        "std_f1": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "folds": len(values),
    }


def scope_seed(seed: int, *parts: object) -> int:
    payload = ":".join([str(seed), *(str(part) for part in parts)])
    value = int.from_bytes(
        hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big"
    )
    return value % (2**63 - 1)


@dataclass(frozen=True)
class _GroupedOrder:
    pair_ids: np.ndarray
    positive: np.ndarray
    starts: np.ndarray


@dataclass(frozen=True)
class WeightedMetricPlan:
    """Pre-sorted representation for exact weighted AUROC and PR-AUC."""

    pair_count: int
    ascending: _GroupedOrder
    descending: _GroupedOrder

    @classmethod
    def from_scores(cls, hwt: np.ndarray, mgt: np.ndarray) -> "WeightedMetricPlan":
        hwt = np.asarray(hwt, dtype=np.float64)
        mgt = np.asarray(mgt, dtype=np.float64)
        if len(hwt) != len(mgt) or not len(hwt):
            raise ValueError("weighted metrics require equal non-empty HWT/MGT arrays")
        scores = np.concatenate([hwt, mgt])
        positive = np.concatenate(
            [np.ones(len(hwt), dtype=bool), np.zeros(len(mgt), dtype=bool)]
        )
        pair_ids = np.concatenate([np.arange(len(hwt)), np.arange(len(mgt))])

        def grouped(descending: bool) -> _GroupedOrder:
            order = np.argsort(-scores if descending else scores, kind="stable")
            ordered_scores = scores[order]
            starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
            return _GroupedOrder(
                pair_ids=pair_ids[order].astype(np.int32, copy=False),
                positive=positive[order],
                starts=starts.astype(np.int32, copy=False),
            )

        return cls(len(hwt), grouped(False), grouped(True))

    @staticmethod
    def _group_weights(
        counts: np.ndarray, order: _GroupedOrder
    ) -> tuple[np.ndarray, np.ndarray]:
        observation_weights = counts[:, order.pair_ids]
        positive_weights = np.add.reduceat(
            observation_weights * order.positive[None, :], order.starts, axis=1
        )
        negative_weights = np.add.reduceat(
            observation_weights * (~order.positive)[None, :], order.starts, axis=1
        )
        return positive_weights, negative_weights

    def evaluate(self, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        counts = np.asarray(counts)
        if counts.ndim != 2 or counts.shape[1] != self.pair_count:
            raise ValueError(
                f"bootstrap counts must have shape (repetitions, {self.pair_count})"
            )
        positive, negative = self._group_weights(counts, self.ascending)
        negative_before = np.cumsum(negative, axis=1) - negative
        total_positive = np.sum(positive, axis=1)
        total_negative = np.sum(negative, axis=1)
        auroc = np.sum(
            positive * (negative_before + 0.5 * negative), axis=1
        ) / (total_positive * total_negative)

        positive, negative = self._group_weights(counts, self.descending)
        true_positive = np.cumsum(positive, axis=1)
        false_positive = np.cumsum(negative, axis=1)
        predicted_positive = true_positive + false_positive
        precision = np.divide(
            true_positive,
            predicted_positive,
            out=np.ones_like(true_positive, dtype=np.float64),
            where=predicted_positive != 0,
        )
        recall = true_positive / total_positive[:, None]
        previous_precision = np.concatenate(
            [np.ones((len(counts), 1)), precision[:, :-1]], axis=1
        )
        previous_recall = np.concatenate(
            [np.zeros((len(counts), 1)), recall[:, :-1]], axis=1
        )
        pr_auc = np.sum(
            (recall - previous_recall) * (precision + previous_precision) * 0.5,
            axis=1,
        )
        return auroc.astype(np.float64), pr_auc.astype(np.float64)


def _summary(values: np.ndarray, point: float, confidence_level: float) -> dict[str, float]:
    alpha = (1 - confidence_level) / 2
    return {
        "delta": float(point),
        "ci_low": float(np.quantile(values, alpha)),
        "ci_high": float(np.quantile(values, 1 - alpha)),
        "p_two_sided": float(
            min(1.0, 2 * min(np.mean(values <= 0), np.mean(values >= 0)))
        ),
    }


def zero_delta_summary() -> dict[str, float]:
    return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}


def bootstrap_count_batches(
    pair_count: int,
    repetitions: int,
    *,
    seed: int,
    batch_size: int,
):
    """Yield statistically exact paired-bootstrap multiplicities."""
    if repetitions < 1 or batch_size < 1:
        raise ValueError("repetitions and batch_size must be positive")
    rng = np.random.default_rng(seed)
    probabilities = np.full(pair_count, 1 / pair_count, dtype=np.float64)
    for start in range(0, repetitions, batch_size):
        size = min(batch_size, repetitions - start)
        counts = rng.multinomial(pair_count, probabilities, size=size)
        yield start, counts.astype(np.uint16, copy=False)


def paired_bootstrap_all(
    reference: tuple[np.ndarray, np.ndarray],
    candidates: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    repetitions: int,
    confidence_level: float,
    seed: int,
    batch_size: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute AUROC and PR-AUC deltas for all conditions with shared draws."""
    ref_h, ref_m = reference
    plans = {
        condition: WeightedMetricPlan.from_scores(*scores)
        for condition, scores in candidates.items()
    }
    reference_plan = WeightedMetricPlan.from_scores(ref_h, ref_m)
    distributions = {
        condition: {
            "auroc": np.empty(repetitions, dtype=np.float64),
            "pr_auc": np.empty(repetitions, dtype=np.float64),
        }
        for condition in candidates
    }
    identical = {
        condition: np.array_equal(scores[0], ref_h) and np.array_equal(scores[1], ref_m)
        for condition, scores in candidates.items()
    }
    for start, counts in bootstrap_count_batches(
        len(ref_h), repetitions, seed=seed, batch_size=batch_size
    ):
        stop = start + len(counts)
        ref_auc, ref_pr = reference_plan.evaluate(counts)
        for condition, plan in plans.items():
            if identical[condition]:
                distributions[condition]["auroc"][start:stop] = 0.0
                distributions[condition]["pr_auc"][start:stop] = 0.0
                continue
            candidate_auc, candidate_pr = plan.evaluate(counts)
            distributions[condition]["auroc"][start:stop] = candidate_auc - ref_auc
            distributions[condition]["pr_auc"][start:stop] = candidate_pr - ref_pr
    reference_point = absolute_metrics(ref_h, ref_m)
    output: dict[str, dict[str, dict[str, float]]] = {}
    for condition, scores in candidates.items():
        if identical[condition]:
            output[condition] = {
                "auroc": zero_delta_summary(),
                "pr_auc": zero_delta_summary(),
            }
            continue
        point = absolute_metrics(*scores)
        output[condition] = {
            "auroc": _summary(
                distributions[condition]["auroc"],
                point["auroc"] - reference_point["auroc"],
                confidence_level,
            ),
            "pr_auc": _summary(
                distributions[condition]["pr_auc"],
                point["pr_auc"] - reference_point["pr_auc"],
                confidence_level,
            ),
        }
    return output


def macro_bootstrap_condition(
    reference: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    candidate: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    *,
    repetitions: int,
    confidence_level: float,
    seed: int,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    """Cluster domain:id across generators for one macro condition."""
    if set(reference) != set(candidate):
        raise ValueError("macro bootstrap cells differ between conditions")
    if all(
        np.array_equal(reference[key][0], candidate[key][0])
        and np.array_equal(reference[key][1], candidate[key][1])
        for key in reference
    ):
        return {"auroc": zero_delta_summary(), "pr_auc": zero_delta_summary()}
    domains = sorted({key[0] for key in reference})
    plans = {
        key: (
            WeightedMetricPlan.from_scores(*reference[key]),
            WeightedMetricPlan.from_scores(*candidate[key]),
        )
        for key in reference
    }
    auc_values = np.zeros(repetitions, dtype=np.float64)
    pr_values = np.zeros(repetitions, dtype=np.float64)
    cell_count = len(reference)
    for domain in domains:
        keys = sorted(key for key in reference if key[0] == domain)
        pair_count = len(reference[keys[0]][0])
        domain_seed = scope_seed(seed, "macro", domain)
        for start, counts in bootstrap_count_batches(
            pair_count, repetitions, seed=domain_seed, batch_size=batch_size
        ):
            stop = start + len(counts)
            for key in keys:
                ref_auc, ref_pr = plans[key][0].evaluate(counts)
                cand_auc, cand_pr = plans[key][1].evaluate(counts)
                auc_values[start:stop] += (cand_auc - ref_auc) / cell_count
                pr_values[start:stop] += (cand_pr - ref_pr) / cell_count
    point_deltas = []
    for key in sorted(reference):
        ref_point = absolute_metrics(*reference[key])
        candidate_point = absolute_metrics(*candidate[key])
        point_deltas.append(
            (
                candidate_point["auroc"] - ref_point["auroc"],
                candidate_point["pr_auc"] - ref_point["pr_auc"],
            )
        )
    return {
        "auroc": _summary(
            auc_values, float(np.mean([item[0] for item in point_deltas])), confidence_level
        ),
        "pr_auc": _summary(
            pr_values, float(np.mean([item[1] for item in point_deltas])), confidence_level
        ),
    }


# Compatibility wrappers retained for callers outside the report orchestrator.
def auroc_metric(hwt: np.ndarray, mgt: np.ndarray) -> float:
    return absolute_metrics(hwt, mgt)["auroc"]


def pr_auc_metric(hwt: np.ndarray, mgt: np.ndarray) -> float:
    return absolute_metrics(hwt, mgt)["pr_auc"]


def paired_bootstrap_delta(
    reference: tuple[np.ndarray, np.ndarray],
    candidate: tuple[np.ndarray, np.ndarray],
    *,
    metric: Callable[[np.ndarray, np.ndarray], float],
    repetitions: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float]:
    metric_name = "auroc" if metric is auroc_metric else "pr_auc"
    result = paired_bootstrap_all(
        reference,
        {"candidate": candidate},
        repetitions=repetitions,
        confidence_level=confidence_level,
        seed=seed,
        batch_size=min(256, repetitions),
    )
    return result["candidate"][metric_name]


def clustered_macro_bootstrap_delta(
    reference: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    candidate: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    *,
    metric: Callable[[np.ndarray, np.ndarray], float],
    repetitions: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float]:
    metric_name = "auroc" if metric is auroc_metric else "pr_auc"
    result = macro_bootstrap_condition(
        reference,
        candidate,
        repetitions=repetitions,
        confidence_level=confidence_level,
        seed=seed,
        batch_size=min(256, repetitions),
    )
    return result[metric_name]


def transferred_f1(
    train_hwt: np.ndarray,
    train_mgt: np.ndarray,
    test_hwt: np.ndarray,
    test_mgt: np.ndarray,
) -> tuple[float, float]:
    train_labels, train_scores = labels_and_scores(train_hwt, train_mgt)
    threshold, _ = best_threshold(train_labels, train_scores)
    labels, scores = labels_and_scores(test_hwt, test_mgt)
    value = f1_for_thresholds(labels, scores, np.asarray([threshold]))[0]
    return threshold, float(value)
