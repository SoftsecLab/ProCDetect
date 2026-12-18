"""Paired and correlation statistics for Divergence."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def paired_summary(values1, values2, *, seed: int = 511, repetitions: int = 10000) -> dict[str, Any]:
    x = np.asarray(values1, dtype=float)
    y = np.asarray(values2, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("paired arrays must be one-dimensional and have at least two values")
    diff = y - x
    wil = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    ttest = stats.ttest_rel(x, y)
    sd = float(diff.std(ddof=1))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(repetitions, len(diff)))
    means = diff[indices].mean(axis=1)
    return {
        "n": int(len(diff)),
        "mean_difference": float(diff.mean()),
        "median_difference": float(np.median(diff)),
        "std_difference": sd,
        "cohen_dz": float(diff.mean() / sd) if sd else 0.0,
        "wilcoxon": {"statistic": float(wil.statistic), "p_value": float(wil.pvalue)},
        "paired_t": {"statistic": float(ttest.statistic), "p_value": float(ttest.pvalue)},
        "bootstrap_ci_95": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
    }


def correlation_summary(x, y, *, seed: int = 511, repetitions: int = 10000) -> dict[str, Any]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 3:
        raise ValueError("correlation arrays must be one-dimensional and have at least three values")
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(x), size=(repetitions, len(x)))
    pearson_values = []
    spearman_values = []
    for sample in index:
        pearson_values.append(stats.pearsonr(x[sample], y[sample]).statistic)
        spearman_values.append(stats.spearmanr(x[sample], y[sample]).statistic)
    return {
        "n": int(len(x)),
        "pearson": {"rho": float(pearson.statistic), "p_value": float(pearson.pvalue), "ci_95": [float(np.quantile(pearson_values, .025)), float(np.quantile(pearson_values, .975))]},
        "spearman": {"rho": float(spearman.statistic), "p_value": float(spearman.pvalue), "ci_95": [float(np.quantile(spearman_values, .025)), float(np.quantile(spearman_values, .975))]},
    }


def tertile_summary(similarities, divergences) -> list[dict[str, Any]]:
    similarities = np.asarray(similarities, dtype=float)
    divergences = np.asarray(divergences, dtype=float)
    edges = np.quantile(similarities, [0, 1 / 3, 2 / 3, 1])
    result = []
    for index in range(3):
        mask = (similarities >= edges[index]) & ((similarities <= edges[index + 1]) if index == 2 else (similarities < edges[index + 1]))
        values = divergences[mask]
        result.append({
            "group": index + 1,
            "similarity_low": float(edges[index]),
            "similarity_high": float(edges[index + 1]),
            "n": int(len(values)),
            "mean_divergence": float(values.mean()),
            "std_divergence": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        })
    return result


def benjamini_hochberg(p_values) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 1.0
    for rank in range(len(values) - 1, -1, -1):
        index = order[rank]
        running = min(running, values[index] * len(values) / (rank + 1))
        adjusted[index] = running
    return adjusted.tolist()
