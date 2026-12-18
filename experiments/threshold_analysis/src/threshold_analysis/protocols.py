"""Cross-fitted threshold protocols for Threshold."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Callable

import numpy as np

from .data import ScoreCell
from .metrics import PositiveClass, f1_at_threshold, select_best_f1_threshold, threshold_from_quantile
from .splits import PairSplit


CellKey = tuple[str, str]
ProgressCallback = Callable[[str | None], None]


def _summary_rows(rows: list[dict[str, Any]], group_keys: tuple[str, ...], value_keys: tuple[str, ...]):
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    output = []
    for group, values in sorted(groups.items(), key=lambda item: tuple(str(value) for value in item[0])):
        item = {key: value for key, value in zip(group_keys, group)}
        item["n_splits"] = len(values)
        for key in value_keys:
            numbers = np.asarray([float(row[key]) for row in values if row.get(key) is not None], dtype=float)
            item[f"{key}_mean"] = float(np.mean(numbers)) if numbers.size else None
            item[f"{key}_std"] = float(np.std(numbers, ddof=1)) if numbers.size > 1 else 0.0 if numbers.size else None
            item[f"{key}_q025"] = float(np.quantile(numbers, 0.025)) if numbers.size else None
            item[f"{key}_q975"] = float(np.quantile(numbers, 0.975)) if numbers.size else None
        output.append(item)
    return output


def run_threshold_sensitivity(
    cells: Mapping[CellKey, ScoreCell],
    splits: Iterable[PairSplit],
    *,
    positive_class: PositiveClass,
    threshold_quantiles: Iterable[float],
    progress_callback: ProgressCallback | None = None,
):
    curve_rows = []
    fold_rows = []
    quantiles = tuple(float(value) for value in threshold_quantiles)
    for (dataset, generator), cell in sorted(cells.items()):
        for split in splits:
            train_hwt = cell.hwt_scores[split.train_indices]
            train_mgt = cell.mgt_scores[split.train_indices]
            test_hwt = cell.hwt_scores[split.test_indices]
            test_mgt = cell.mgt_scores[split.test_indices]
            estimate = select_best_f1_threshold(train_hwt, train_mgt, positive_class=positive_class)
            fold_rows.append({
                "dataset": dataset,
                "generator": generator,
                "repeat": split.repeat,
                "fold": split.fold,
                "fit_threshold": estimate.threshold,
                "fit_f1": estimate.f1,
                "heldout_f1_at_fit_threshold": f1_at_threshold(test_hwt, test_mgt, estimate.threshold, positive_class=positive_class),
                "candidate_count": estimate.candidate_count,
            })
            for quantile in quantiles:
                threshold = threshold_from_quantile(train_hwt, train_mgt, quantile)
                curve_rows.append({
                    "dataset": dataset,
                    "generator": generator,
                    "repeat": split.repeat,
                    "fold": split.fold,
                    "threshold_quantile": quantile,
                    "candidate_threshold": threshold,
                    "calibration_f1": f1_at_threshold(train_hwt, train_mgt, threshold, positive_class=positive_class),
                    "heldout_f1": f1_at_threshold(test_hwt, test_mgt, threshold, positive_class=positive_class),
                })
            if progress_callback is not None:
                progress_callback(f"{dataset}/{generator} repeat={split.repeat} fold={split.fold}")
    return {
        "curve_rows": curve_rows,
        "fold_rows": fold_rows,
        "summary_rows": _summary_rows(fold_rows, ("dataset", "generator"), ("fit_threshold", "fit_f1", "heldout_f1_at_fit_threshold")),
    }


def run_cross_generator_transfer(
    cells: Mapping[CellKey, ScoreCell],
    splits: Iterable[PairSplit],
    *,
    datasets: Iterable[str],
    generators: Iterable[str],
    positive_class: PositiveClass,
    progress_callback: ProgressCallback | None = None,
):
    directed_rows = []
    for dataset in datasets:
        for source in generators:
            source_cell = cells[(dataset, source)]
            for target in generators:
                if source == target:
                    continue
                target_cell = cells[(dataset, target)]
                for split in splits:
                    source_train_hwt = source_cell.hwt_scores[split.train_indices]
                    source_train_mgt = source_cell.mgt_scores[split.train_indices]
                    source_test_hwt = source_cell.hwt_scores[split.test_indices]
                    source_test_mgt = source_cell.mgt_scores[split.test_indices]
                    target_test_hwt = target_cell.hwt_scores[split.test_indices]
                    target_test_mgt = target_cell.mgt_scores[split.test_indices]
                    source_estimate = select_best_f1_threshold(source_train_hwt, source_train_mgt, positive_class=positive_class)
                    target_oracle = select_best_f1_threshold(target_test_hwt, target_test_mgt, positive_class=positive_class)
                    fixed_f1 = f1_at_threshold(target_test_hwt, target_test_mgt, source_estimate.threshold, positive_class=positive_class)
                    directed_rows.append({
                        "dataset": dataset,
                        "source_generator": source,
                        "target_generator": target,
                        "repeat": split.repeat,
                        "fold": split.fold,
                        "source_threshold": source_estimate.threshold,
                        "source_calibration_f1": source_estimate.f1,
                        "source_heldout_f1": f1_at_threshold(source_test_hwt, source_test_mgt, source_estimate.threshold, positive_class=positive_class),
                        "target_fixed_f1": fixed_f1,
                        "target_oracle_threshold": target_oracle.threshold,
                        "target_oracle_f1": target_oracle.f1,
                        "oracle_gap": target_oracle.f1 - fixed_f1,
                        "oracle_candidate_count": target_oracle.candidate_count,
                    })
                    if progress_callback is not None:
                        progress_callback(f"{dataset} {source}->{target} repeat={split.repeat} fold={split.fold}")
    return {
        "directed_rows": directed_rows,
        "directed_summary_rows": _summary_rows(directed_rows, ("dataset", "source_generator", "target_generator"), ("source_threshold", "source_calibration_f1", "source_heldout_f1", "target_fixed_f1", "target_oracle_threshold", "target_oracle_f1", "oracle_gap")),
        "source_summary_rows": _summary_rows(directed_rows, ("dataset", "source_generator"), ("source_threshold", "target_fixed_f1", "target_oracle_f1", "oracle_gap")),
    }


def compute_length_boundaries(cells: Mapping[CellKey, ScoreCell], datasets: Iterable[str], quantiles: Iterable[float], progress_callback: ProgressCallback | None = None):
    result = {}
    for dataset in datasets:
        lengths = []
        for (cell_dataset, _), cell in cells.items():
            if cell_dataset == dataset:
                lengths.extend(cell.hwt_lengths.tolist())
                lengths.extend(cell.mgt_lengths.tolist())
        if not lengths:
            raise ValueError(f"no text lengths available for {dataset}")
        result[dataset] = tuple(float(np.quantile(lengths, float(q))) for q in quantiles)
        if progress_callback is not None:
            progress_callback(dataset)
    return result


def _length_groups(lengths: np.ndarray, boundaries: tuple[float, ...]) -> np.ndarray:
    return np.digitize(lengths, np.asarray(boundaries, dtype=float), right=True).astype(np.int64)


def run_length_oracle_diagnostic(
    cells: Mapping[CellKey, ScoreCell],
    splits: Iterable[PairSplit],
    *,
    datasets: Iterable[str],
    positive_class: PositiveClass,
    boundaries: Mapping[str, tuple[float, ...]],
    min_group_count: int,
    progress_callback: ProgressCallback | None = None,
):
    rows = []
    for (dataset, generator), cell in sorted(cells.items()):
        hwt_groups = _length_groups(cell.hwt_lengths, boundaries[dataset])
        mgt_groups = _length_groups(cell.mgt_lengths, boundaries[dataset])
        group_count = len(boundaries[dataset]) + 1
        for split in splits:
            train_hwt = cell.hwt_scores[split.train_indices]
            train_mgt = cell.mgt_scores[split.train_indices]
            fit = select_best_f1_threshold(train_hwt, train_mgt, positive_class=positive_class)
            test_hwt_all = cell.hwt_scores[split.test_indices]
            test_mgt_all = cell.mgt_scores[split.test_indices]
            for group in range(group_count):
                train_hwt_group = train_hwt[hwt_groups[split.train_indices] == group]
                train_mgt_group = train_mgt[mgt_groups[split.train_indices] == group]
                test_hwt = test_hwt_all[hwt_groups[split.test_indices] == group]
                test_mgt = test_mgt_all[mgt_groups[split.test_indices] == group]
                n_hwt, n_mgt = len(test_hwt), len(test_mgt)
                sufficient = n_hwt >= min_group_count and n_mgt >= min_group_count
                oracle = select_best_f1_threshold(test_hwt, test_mgt, positive_class=positive_class) if sufficient else None
                fixed = f1_at_threshold(test_hwt, test_mgt, fit.threshold, positive_class=positive_class) if n_hwt and n_mgt else None
                rows.append({
                    "dataset": dataset,
                    "generator": generator,
                    "repeat": split.repeat,
                    "fold": split.fold,
                    "length_group": f"Q{group + 1}",
                    "group_index": group,
                    "boundary_low": None if group == 0 else boundaries[dataset][group - 1],
                    "boundary_high": None if group == len(boundaries[dataset]) else boundaries[dataset][group],
                    "fit_threshold": fit.threshold,
                    "fixed_f1": fixed,
                    "oracle_threshold": None if oracle is None else oracle.threshold,
                    "oracle_f1": None if oracle is None else oracle.f1,
                    "oracle_gap": None if oracle is None or fixed is None else oracle.f1 - fixed,
                    "n_hwt": n_hwt,
                    "n_mgt": n_mgt,
                    "sufficient": sufficient,
                    "oracle_candidate_count": None if oracle is None else oracle.candidate_count,
                    "train_group_n_hwt": len(train_hwt_group),
                    "train_group_n_mgt": len(train_mgt_group),
                })
            if progress_callback is not None:
                progress_callback(f"{dataset}/{generator} repeat={split.repeat} fold={split.fold}")
    return {
        "rows": rows,
        "summary_rows": _summary_rows(rows, ("dataset", "generator", "length_group"), ("fit_threshold", "fixed_f1", "oracle_threshold", "oracle_f1", "oracle_gap")),
    }


def run_prompt_source_diagnostic(cells_by_source: Mapping[str, Mapping[CellKey, ScoreCell]], splits: Iterable[PairSplit], *, positive_class: PositiveClass, progress_callback: ProgressCallback | None = None):
    rows = []
    for prompt_source, cells in sorted(cells_by_source.items()):
        for (dataset, generator), cell in sorted(cells.items()):
            for split in splits:
                train_hwt = cell.hwt_scores[split.train_indices]
                train_mgt = cell.mgt_scores[split.train_indices]
                test_hwt = cell.hwt_scores[split.test_indices]
                test_mgt = cell.mgt_scores[split.test_indices]
                estimate = select_best_f1_threshold(train_hwt, train_mgt, positive_class=positive_class)
                rows.append({
                    "prompt_source": prompt_source,
                    "dataset": dataset,
                    "generator": generator,
                    "repeat": split.repeat,
                    "fold": split.fold,
                    "fit_threshold": estimate.threshold,
                    "fit_f1": estimate.f1,
                    "heldout_f1": f1_at_threshold(test_hwt, test_mgt, estimate.threshold, positive_class=positive_class),
                })
                if progress_callback is not None:
                    progress_callback(f"{prompt_source} {dataset}/{generator} repeat={split.repeat} fold={split.fold}")
    return {
        "fold_rows": rows,
        "cell_summary_rows": _summary_rows(rows, ("prompt_source", "dataset", "generator"), ("fit_threshold", "fit_f1", "heldout_f1")),
        "source_summary_rows": _summary_rows(rows, ("prompt_source",), ("fit_threshold", "heldout_f1")),
    }


def full_cell_threshold_reference(cells: Mapping[CellKey, ScoreCell], *, positive_class: PositiveClass, progress_callback: ProgressCallback | None = None):
    """Reproduce the existing all-record Best-F1 thresholds for documentation only."""

    rows = []
    for (dataset, generator), cell in sorted(cells.items()):
        estimate = select_best_f1_threshold(cell.hwt_scores, cell.mgt_scores, positive_class=positive_class)
        rows.append({
            "dataset": dataset,
            "generator": generator,
            "positive_class": positive_class,
            "threshold": estimate.threshold,
            "best_f1_in_same_records": estimate.f1,
            "candidate_count": estimate.candidate_count,
            "n_hwt": len(cell.hwt_scores),
            "n_mgt": len(cell.mgt_scores),
            "interpretation": "descriptive_full_cell_reference_not_heldout",
        })
        if progress_callback is not None:
            progress_callback(f"{dataset}/{generator}")
    return rows
