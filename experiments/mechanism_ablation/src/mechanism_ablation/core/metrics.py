"""Metric helpers frozen for the prompt-ablation workspace."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def get_metrics(
    hwt_preds: list[float],
    mgt_preds: list[float],
    *,
    positive_class: Literal["HWT", "MGT"] = "HWT",
):
    if positive_class == "HWT":
        labels = [1] * len(hwt_preds) + [0] * len(mgt_preds)
    elif positive_class == "MGT":
        labels = [0] * len(hwt_preds) + [1] * len(mgt_preds)
    else:
        raise ValueError(f"unsupported positive_class: {positive_class!r}")
    scores = hwt_preds + mgt_preds
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)
    f1 = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-8
    )
    best = int(np.argmax(f1))
    return {
        "metrics": {"roc_auc": float(roc_auc), "fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_metrics": {
            "pr_auc": float(pr_auc),
            "precision": precision[:-1].tolist(),
            "recall": recall[:-1].tolist(),
        },
        "threshold": {"threshold": float(thresholds[best]), "f1": float(f1[best])},
        "loss": float(1 - pr_auc),
    }

