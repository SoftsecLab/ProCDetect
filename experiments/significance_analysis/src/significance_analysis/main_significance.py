"""Cell-level and clustered macro significance calculations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .bootstrap import WeightedMetricPlan, count_batches, holm_adjust, scope_seed, summarize
from .config import AnalysisConfig
from .data import AnalysisData, evaluation_scores
from .cache import cached_npz, settings_key


def _parallel_map(workers: int, function: Callable, tasks: list[tuple]):
    if workers == 1:
        return [function(*task) for task in tasks]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda task: function(*task), tasks))


def _cell_distributions(config: AnalysisConfig, data: AnalysisData, dataset: str, llm: str, cache_root: Path, run_settings_key: str, overwrite: bool):
    names = [method.name for method in config.methods]
    positive_classes = {method.name: method.positive_class for method in config.methods}
    plans = {
        name: WeightedMetricPlan.from_scores(
            *evaluation_scores(data.cells[name][(dataset, llm)], positive_classes[name])
        )
        for name in names
    }
    pair_count = plans[names[0]].pair_count
    cache_path = cache_root / "cells" / f"{dataset}__{llm}.npz"
    item_settings_key = settings_key([run_settings_key, "cell", dataset, llm])

    def compute():
        arrays = {f"{index}__auroc": np.empty(config.bootstrap.repetitions) for index in range(len(names))}
        arrays.update({f"{index}__pr_auc": np.empty(config.bootstrap.repetitions) for index in range(len(names))})
        for start, counts in count_batches(pair_count, config.bootstrap.repetitions, seed=scope_seed(config.bootstrap.seed, "cell", dataset, llm), batch_size=config.bootstrap.batch_size):
            stop = start + len(counts)
            for index, name in enumerate(names):
                auc_values, pr_values = plans[name].evaluate(counts)
                arrays[f"{index}__auroc"][start:stop] = auc_values
                arrays[f"{index}__pr_auc"][start:stop] = pr_values
        return arrays

    arrays = cached_npz(cache_path, item_settings_key, compute, overwrite=overwrite)
    distributions = {name: {metric: arrays[f"{index}__{metric}"] for metric in ("auroc", "pr_auc")} for index, name in enumerate(names)}
    points = {name: dict(zip(("auroc", "pr_auc"), plans[name].point())) for name in names}
    return dataset, llm, distributions, points


def _adjust_cell_pvalues(rows: list[dict]) -> None:
    families: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        families.setdefault((str(row["baseline_method"]), str(row["metric"])), []).append(index)
    for indices in families.values():
        adjusted = holm_adjust([float(rows[index]["p_value"]) for index in indices])
        for index, value in zip(indices, adjusted):
            rows[index]["p_value_holm"] = value
            rows[index]["significant"] = bool(value < 0.05)


def run_cell_analysis(config: AnalysisConfig, data: AnalysisData, cache_root: Path, run_settings_key: str, *, overwrite: bool):
    tasks = [(config, data, dataset, llm, cache_root, run_settings_key, overwrite) for dataset in config.datasets for llm in config.llms]
    results = _parallel_map(config.workers, _cell_distributions, tasks)
    metric_rows: list[dict] = []
    delta_rows: list[dict] = []
    oracle_rows: list[dict] = []
    result_map = {(dataset, llm): (distributions, points) for dataset, llm, distributions, points in results}
    for dataset, llm in [(d, g) for d in config.datasets for g in config.llms]:
        distributions, points = result_map[(dataset, llm)]
        for method in [item.name for item in config.methods]:
            for metric in ("auroc", "pr_auc"):
                metric_rows.append({"method": method, "dataset": dataset, "llm": llm, "metric": metric, **summarize(distributions[method][metric], points[method][metric], config.bootstrap.confidence_level), "repetitions": config.bootstrap.repetitions})
        for baseline in config.comparators:
            for metric in ("auroc", "pr_auc"):
                values = distributions[config.reference_method][metric] - distributions[baseline][metric]
                point = points[config.reference_method][metric] - points[baseline][metric]
                delta_rows.append({"reference_method": config.reference_method, "baseline_method": baseline, "dataset": dataset, "llm": llm, "metric": metric, "reference_value": points[config.reference_method][metric], "baseline_value": points[baseline][metric], **summarize(values, point, config.bootstrap.confidence_level, delta=True)})
        for metric in ("auroc", "pr_auc"):
            baseline_matrix = np.stack([distributions[name][metric] for name in config.oracle_baselines])
            oracle_values = distributions[config.reference_method][metric] - baseline_matrix.max(axis=0)
            baseline_points = {name: points[name][metric] for name in config.oracle_baselines}
            best_name = max(baseline_points, key=baseline_points.get)
            oracle_rows.append({"reference_method": config.reference_method, "baseline_method": "Oracle best zero-shot", "point_best_method": best_name, "dataset": dataset, "llm": llm, "metric": metric, "reference_value": points[config.reference_method][metric], "baseline_value": baseline_points[best_name], **summarize(oracle_values, points[config.reference_method][metric] - baseline_points[best_name], config.bootstrap.confidence_level, delta=True)})
    _adjust_cell_pvalues(delta_rows)
    _adjust_cell_pvalues(oracle_rows)
    return metric_rows, delta_rows, oracle_rows


def _macro_domain(config: AnalysisConfig, data: AnalysisData, dataset: str, cache_root: Path, run_settings_key: str, overwrite: bool):
    names = [method.name for method in config.methods]
    positive_classes = {method.name: method.positive_class for method in config.methods}
    plans = {
        (name, llm): WeightedMetricPlan.from_scores(
            *evaluation_scores(data.cells[name][(dataset, llm)], positive_classes[name])
        )
        for name in names
        for llm in config.llms
    }
    pair_count = next(iter(plans.values())).pair_count
    cache_path = cache_root / "macro" / f"{dataset}.npz"
    item_settings_key = settings_key([run_settings_key, "macro", dataset])

    def compute():
        arrays = {f"{m}__{g}__{metric}": np.empty(config.bootstrap.repetitions) for m in range(len(names)) for g in range(len(config.llms)) for metric in ("auroc", "pr_auc")}
        for start, counts in count_batches(pair_count, config.bootstrap.repetitions, seed=scope_seed(config.bootstrap.seed, "macro", dataset), batch_size=config.bootstrap.batch_size):
            stop = start + len(counts)
            for method_index, name in enumerate(names):
                for llm_index, llm in enumerate(config.llms):
                    auc_values, pr_values = plans[(name, llm)].evaluate(counts)
                    arrays[f"{method_index}__{llm_index}__auroc"][start:stop] = auc_values
                    arrays[f"{method_index}__{llm_index}__pr_auc"][start:stop] = pr_values
        return arrays

    arrays = cached_npz(cache_path, item_settings_key, compute, overwrite=overwrite)
    distributions = {(name, llm, metric): arrays[f"{m}__{g}__{metric}"] for m, name in enumerate(names) for g, llm in enumerate(config.llms) for metric in ("auroc", "pr_auc")}
    points = {(name, llm, metric): plans[(name, llm)].point()[0 if metric == "auroc" else 1] for name in names for llm in config.llms for metric in ("auroc", "pr_auc")}
    return dataset, distributions, points


def run_macro_analysis(config: AnalysisConfig, data: AnalysisData, cache_root: Path, run_settings_key: str, *, overwrite: bool):
    tasks = [(config, data, dataset, cache_root, run_settings_key, overwrite) for dataset in config.datasets]
    results = _parallel_map(min(config.workers, len(tasks)), _macro_domain, tasks)
    by_domain = {dataset: (dist, points) for dataset, dist, points in results}
    names = [method.name for method in config.methods]
    metric_rows: list[dict] = []
    delta_rows: list[dict] = []
    domain_rows: list[dict] = []
    generator_rows: list[dict] = []
    oracle_rows: list[dict] = []
    for metric in ("auroc", "pr_auc"):
        method_distributions = {}
        method_points = {}
        for name in names:
            arrays = [by_domain[d][0][(name, llm, metric)] for d in config.datasets for llm in config.llms]
            points = [by_domain[d][1][(name, llm, metric)] for d in config.datasets for llm in config.llms]
            method_distributions[name] = np.mean(arrays, axis=0)
            method_points[name] = float(np.mean(points))
            metric_rows.append({"scope": "overall", "method": name, "metric": metric, **summarize(method_distributions[name], method_points[name], config.bootstrap.confidence_level)})
        for baseline in config.comparators:
            values = method_distributions[config.reference_method] - method_distributions[baseline]
            point = method_points[config.reference_method] - method_points[baseline]
            delta_rows.append({"scope": "overall", "reference_method": config.reference_method, "baseline_method": baseline, "metric": metric, **summarize(values, point, config.bootstrap.confidence_level, delta=True)})
        oracle_matrix = np.stack(
            [method_distributions[name] for name in config.oracle_baselines]
        )
        oracle_points = {name: method_points[name] for name in config.oracle_baselines}
        point_best = max(oracle_points, key=oracle_points.get)
        oracle_rows.append(
            {
                "scope": "overall",
                "reference_method": config.reference_method,
                "baseline_method": "Oracle best zero-shot",
                "point_best_method": point_best,
                "metric": metric,
                **summarize(
                    method_distributions[config.reference_method]
                    - oracle_matrix.max(axis=0),
                    method_points[config.reference_method] - oracle_points[point_best],
                    config.bootstrap.confidence_level,
                    delta=True,
                ),
            }
        )
        for dataset in config.datasets:
            for baseline in config.comparators:
                ref_values = np.mean([by_domain[dataset][0][(config.reference_method, llm, metric)] for llm in config.llms], axis=0)
                base_values = np.mean([by_domain[dataset][0][(baseline, llm, metric)] for llm in config.llms], axis=0)
                ref_point = np.mean([by_domain[dataset][1][(config.reference_method, llm, metric)] for llm in config.llms])
                base_point = np.mean([by_domain[dataset][1][(baseline, llm, metric)] for llm in config.llms])
                domain_rows.append({"dataset": dataset, "reference_method": config.reference_method, "baseline_method": baseline, "metric": metric, **summarize(ref_values - base_values, float(ref_point - base_point), config.bootstrap.confidence_level, delta=True)})
        for llm in config.llms:
            for baseline in config.comparators:
                ref_values = np.mean([by_domain[d][0][(config.reference_method, llm, metric)] for d in config.datasets], axis=0)
                base_values = np.mean([by_domain[d][0][(baseline, llm, metric)] for d in config.datasets], axis=0)
                ref_point = np.mean([by_domain[d][1][(config.reference_method, llm, metric)] for d in config.datasets])
                base_point = np.mean([by_domain[d][1][(baseline, llm, metric)] for d in config.datasets])
                generator_rows.append({"llm": llm, "reference_method": config.reference_method, "baseline_method": baseline, "metric": metric, **summarize(ref_values - base_values, float(ref_point - base_point), config.bootstrap.confidence_level, delta=True)})
    return metric_rows, delta_rows, domain_rows, generator_rows, oracle_rows
