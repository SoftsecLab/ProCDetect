from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from significance_analysis.bootstrap import (
    WeightedF1Plan,
    WeightedMetricPlan,
    count_batches,
    holm_adjust,
)


def _expanded_metrics(hwt, mgt, counts):
    expanded_h = np.repeat(hwt, counts)
    expanded_m = np.repeat(mgt, counts)
    labels = np.r_[np.ones(len(expanded_h)), np.zeros(len(expanded_m))]
    scores = np.r_[expanded_h, expanded_m]
    precision, recall, _ = precision_recall_curve(labels, scores)
    return roc_auc_score(labels, scores), auc(recall, precision)


def test_weighted_metrics_equal_explicit_paired_expansion():
    hwt = np.asarray([0.9, 0.6, 0.2, 0.6])
    mgt = np.asarray([0.7, 0.1, 0.4, 0.6])
    counts = np.asarray([[2, 0, 1, 1], [0, 2, 1, 1]], dtype=np.uint16)
    auroc, pr_auc = WeightedMetricPlan.from_scores(hwt, mgt).evaluate(counts)
    for index, row in enumerate(counts):
        expected = _expanded_metrics(hwt, mgt, row)
        assert np.isclose(auroc[index], expected[0])
        assert np.isclose(pr_auc[index], expected[1])


def test_bootstrap_draws_are_batch_size_invariant():
    full = np.concatenate([counts for _, counts in count_batches(8, 37, seed=511, batch_size=37)])
    split = np.concatenate([counts for _, counts in count_batches(8, 37, seed=511, batch_size=5)])
    assert np.array_equal(full, split)


def test_weighted_f1_reselects_threshold_and_scores_target():
    source = WeightedF1Plan.from_scores(np.asarray([0.9, 0.8, 0.2]), np.asarray([0.7, 0.3, 0.1]))
    target = WeightedF1Plan.from_scores(np.asarray([0.85, 0.4, 0.2]), np.asarray([0.75, 0.35, 0.1]))
    counts = np.asarray([[1, 1, 1], [3, 0, 0]], dtype=np.uint16)
    thresholds, _ = source.best(counts)
    assert thresholds[0] != thresholds[1]
    values = target.at_thresholds(counts, thresholds)
    assert np.all((0 <= values) & (values <= 1))


def test_holm_adjustment_is_monotone_in_sorted_order():
    raw = [0.04, 0.001, 0.03, 0.2]
    adjusted = holm_adjust(raw)
    ordered = np.argsort(raw)
    assert np.all(np.diff(np.asarray(adjusted)[ordered]) >= 0)
    assert adjusted[1] == 0.004

