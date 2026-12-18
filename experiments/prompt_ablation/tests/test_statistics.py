from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score

from prompt_ablation.statistics import (
    WeightedMetricPlan,
    absolute_metrics,
    best_threshold,
    bootstrap_count_batches,
    f1_for_thresholds,
    paired_bootstrap_all,
)


def test_weighted_metrics_match_expanded_sklearn_with_ties() -> None:
    hwt = np.asarray([0.9, 0.7, 0.7, 0.2])
    mgt = np.asarray([0.7, 0.4, 0.2, 0.2])
    counts = np.asarray(
        [
            [1, 1, 1, 1],
            [2, 0, 1, 1],
            [0, 3, 1, 0],
        ],
        dtype=np.uint16,
    )
    auroc, pr_auc = WeightedMetricPlan.from_scores(hwt, mgt).evaluate(counts)
    for index, weights in enumerate(counts):
        expanded_hwt = np.repeat(hwt, weights)
        expanded_mgt = np.repeat(mgt, weights)
        expected = absolute_metrics(expanded_hwt, expanded_mgt)
        assert auroc[index] == pytest.approx(expected["auroc"], abs=1e-12)
        assert pr_auc[index] == pytest.approx(expected["pr_auc"], abs=1e-12)


def test_vectorized_thresholds_match_sklearn() -> None:
    labels = np.asarray([1, 1, 1, 0, 0, 0])
    scores = np.asarray([0.8, 0.7, 0.2, 0.7, 0.4, 0.1])
    thresholds = np.asarray([0.1, 0.3, 0.7, 0.9])
    expected = np.asarray(
        [f1_score(labels, scores >= threshold, zero_division=0) for threshold in thresholds]
    )
    assert np.allclose(f1_for_thresholds(labels, scores, thresholds), expected)
    threshold, value = best_threshold(labels, scores)
    candidates = np.unique(scores)
    expected_values = np.asarray(
        [f1_score(labels, scores >= candidate, zero_division=0) for candidate in candidates]
    )
    expected_index = int(np.argmax(expected_values))
    assert threshold == candidates[expected_index]
    assert value == pytest.approx(expected_values[expected_index])


def test_bootstrap_batches_and_results_do_not_depend_on_batch_size() -> None:
    counts_a = np.concatenate(
        [counts for _, counts in bootstrap_count_batches(8, 23, seed=511, batch_size=23)]
    )
    counts_b = np.concatenate(
        [counts for _, counts in bootstrap_count_batches(8, 23, seed=511, batch_size=5)]
    )
    assert np.array_equal(counts_a, counts_b)
    reference = (np.linspace(0.5, 0.9, 8), np.linspace(0.1, 0.6, 8))
    candidate = (reference[0] + 0.02, reference[1] - 0.01)
    first = paired_bootstrap_all(
        reference,
        {"candidate": candidate, "reference": reference},
        repetitions=23,
        confidence_level=0.95,
        seed=511,
        batch_size=23,
    )
    second = paired_bootstrap_all(
        reference,
        {"candidate": candidate, "reference": reference},
        repetitions=23,
        confidence_level=0.95,
        seed=511,
        batch_size=5,
    )
    assert first == second
    assert first["reference"]["auroc"] == {
        "delta": 0.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
        "p_two_sided": 1.0,
    }
