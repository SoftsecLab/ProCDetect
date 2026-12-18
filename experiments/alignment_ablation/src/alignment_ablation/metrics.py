"""Result metric envelope shared by the runner and reports."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def result_metrics(hwt: list[float], mgt: list[float]) -> dict:
    labels = [1] * len(hwt) + [0] * len(mgt)
    scores = hwt + mgt
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
    best = int(np.argmax(f1))
    pr_auc = float(auc(recall, precision))
    return {
        "metrics": {"roc_auc": float(auc(fpr, tpr)), "fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_metrics": {"pr_auc": pr_auc, "precision": precision[:-1].tolist(), "recall": recall[:-1].tolist()},
        "threshold": {"threshold": float(thresholds[best]), "f1": float(f1[best])},
        "loss": 1 - pr_auc,
    }

