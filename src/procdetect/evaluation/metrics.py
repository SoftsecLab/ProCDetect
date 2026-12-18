"""Metric helpers for generated text detection experiments."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve


def get_metrics(
    hwt_preds: list[float],
    mgt_preds: list[float],
    *,
    positive_class: Literal["HWT", "MGT"] = "HWT",
):
    """Compute detection metrics with an explicit score-positive class.

    ``HWT`` remains the default for backward compatibility with the Revise
    experiments. Methods whose scores increase for machine-written text, such
    as Fast-DetectGPT, should pass ``positive_class="MGT"``.
    """
    if positive_class == "HWT":
        labels = [1] * len(hwt_preds) + [0] * len(mgt_preds)
    elif positive_class == "MGT":
        labels = [0] * len(hwt_preds) + [1] * len(mgt_preds)
    else:
        raise ValueError(
            f"positive_class must be 'HWT' or 'MGT', got {positive_class!r}"
        )
    scores = hwt_preds + mgt_preds

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = int(np.argmax(f1))

    return (
        fpr.tolist(),
        tpr.tolist(),
        float(roc_auc),
        precision.tolist(),
        recall.tolist(),
        float(pr_auc),
        float(thresholds[best_idx]),
        float(f1[best_idx]),
    )


def get_threshold_f1(hwt_preds: list[float], mgt_preds: list[float]) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(
        [1] * len(hwt_preds) + [0] * len(mgt_preds), hwt_preds + mgt_preds
    )
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def get_roc_auc(hwt_preds: list[float], mgt_preds: list[float]) -> float:
    return float(
        roc_auc_score([1] * len(hwt_preds) + [0] * len(mgt_preds), hwt_preds + mgt_preds)
    )
