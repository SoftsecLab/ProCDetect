from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold


def paired_bootstrap_delta(h1, m1, h0, m0, *, repetitions: int, confidence: float, seed: int):
    h1, m1, h0, m0 = map(np.asarray, (h1, m1, h0, m0)); n = len(h1)
    rng = np.random.default_rng(seed); deltas = np.empty(repetitions)
    labels = np.r_[np.ones(n), np.zeros(n)]
    observed = roc_auc_score(labels, np.r_[h1, m1]) - roc_auc_score(labels, np.r_[h0, m0])

    def weighted_auc(scores, counts):
        order = np.argsort(scores, kind="mergesort")
        ordered_scores, ordered_labels = scores[order], labels[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ordered_scores)) + 1]
        pair_indices = order % n
        weights = counts[:, pair_indices]
        positives = weights * ordered_labels
        negatives = weights * (1 - ordered_labels)
        group_pos = np.add.reduceat(positives, starts, axis=1)
        group_neg = np.add.reduceat(negatives, starts, axis=1)
        neg_before = np.cumsum(group_neg, axis=1) - group_neg
        numerator = np.sum(group_pos * (neg_before + .5 * group_neg), axis=1)
        return numerator / (np.sum(group_pos, axis=1) * np.sum(group_neg, axis=1))

    batch = 256
    target_scores, reference_scores = np.r_[h1, m1], np.r_[h0, m0]
    for start in range(0, repetitions, batch):
        size = min(batch, repetitions - start)
        draws = rng.integers(0, n, size=(size, n))
        counts = np.zeros((size, n), dtype=np.int32)
        rows = np.repeat(np.arange(size), n)
        np.add.at(counts, (rows, draws.ravel()), 1)
        deltas[start:start+size] = weighted_auc(target_scores, counts) - weighted_auc(reference_scores, counts)
    alpha = (1 - confidence) / 2
    return {"delta": float(observed), "ci_low": float(np.quantile(deltas, alpha)),
            "ci_high": float(np.quantile(deltas, 1-alpha)),
            "p": float(2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))}


def repeated_paired_cv_f1(hwt, mgt, *, splits: int, repeats: int, seed: int):
    hwt, mgt = np.asarray(hwt), np.asarray(mgt); n = len(hwt)
    pair_labels = np.zeros(n, dtype=int)
    cv = RepeatedStratifiedKFold(n_splits=splits, n_repeats=repeats, random_state=seed)
    # Alternating auxiliary labels keep paired IDs distributed without splitting pairs.
    pair_labels[::2] = 1; values = []
    for train, test in cv.split(np.arange(n), pair_labels):
        train_scores = np.r_[hwt[train], mgt[train]]; train_y = np.r_[np.ones(len(train)), np.zeros(len(train))]
        precision, recall, thresholds = precision_recall_curve(train_y, train_scores)
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
        best_t = thresholds[int(np.argmax(f1))]
        test_scores = np.r_[hwt[test], mgt[test]]; test_y = np.r_[np.ones(len(test)), np.zeros(len(test))]
        values.append(f1_score(test_y, test_scores >= best_t))
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "folds": len(values)}
