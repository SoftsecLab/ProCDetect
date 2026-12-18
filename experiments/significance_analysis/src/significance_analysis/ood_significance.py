"""Cross-generator OOD bootstrap with threshold reselection in every draw."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .bootstrap import WeightedF1Plan, count_batches, holm_adjust, scope_seed, summarize
from .config import AnalysisConfig
from .data import AnalysisData, evaluation_scores
from .cache import cached_npz, settings_key


def _ood_task(config: AnalysisConfig, data: AnalysisData, method_index: int, dataset: str, source_llm: str, cache_root: Path, run_settings_key: str, overwrite: bool):
    method = config.methods[method_index].name
    positive_class = config.methods[method_index].positive_class
    source_cell = data.cells[method][(dataset, source_llm)]
    source_plan = WeightedF1Plan.from_scores(
        *evaluation_scores(source_cell, positive_class)
    )
    targets = [llm for llm in config.llms if llm != source_llm]
    target_plans = {
        llm: WeightedF1Plan.from_scores(
            *evaluation_scores(data.cells[method][(dataset, llm)], positive_class)
        )
        for llm in targets
    }
    cache_path = cache_root / "ood" / f"m{method_index}__{dataset}__{source_llm}.npz"
    item_settings_key = settings_key([run_settings_key, "ood", method, dataset, source_llm])

    def compute():
        arrays = {"thresholds": np.empty(config.bootstrap.repetitions)}
        arrays.update({f"target__{index}": np.empty(config.bootstrap.repetitions) for index in range(len(targets))})
        for start, counts in count_batches(source_plan.pair_count, config.bootstrap.repetitions, seed=scope_seed(config.bootstrap.seed, "ood", dataset), batch_size=config.bootstrap.batch_size):
            stop = start + len(counts)
            thresholds, _ = source_plan.best(counts)
            arrays["thresholds"][start:stop] = thresholds
            for index, llm in enumerate(targets):
                arrays[f"target__{index}"][start:stop] = target_plans[llm].at_thresholds(counts, thresholds)
        return arrays

    arrays = cached_npz(cache_path, item_settings_key, compute, overwrite=overwrite)
    ones = np.ones((1, source_plan.pair_count), dtype=np.uint16)
    point_threshold = float(source_plan.best(ones)[0][0])
    distributions = {llm: arrays[f"target__{index}"] for index, llm in enumerate(targets)}
    points = {llm: float(target_plans[llm].at_thresholds(ones, np.asarray([point_threshold]))[0]) for llm in targets}
    return method, dataset, source_llm, arrays["thresholds"], point_threshold, distributions, points


def _holm_sources(rows: list[dict]) -> None:
    families: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        families.setdefault(str(row["baseline_method"]), []).append(index)
    for indices in families.values():
        adjusted = holm_adjust([float(rows[index]["p_value"]) for index in indices])
        for index, value in zip(indices, adjusted):
            rows[index]["p_value_holm"] = value
            rows[index]["significant"] = bool(value < 0.05)


def run_ood_analysis(config: AnalysisConfig, data: AnalysisData, cache_root: Path, run_settings_key: str, *, overwrite: bool):
    tasks = [(config, data, method_index, dataset, source_llm, cache_root, run_settings_key, overwrite) for method_index in range(len(config.methods)) for dataset in config.datasets for source_llm in config.llms]
    if config.workers == 1:
        results = [_ood_task(*task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            results = list(pool.map(lambda task: _ood_task(*task), tasks))

    indexed = {(method, dataset, source): (thresholds, point_threshold, distributions, points) for method, dataset, source, thresholds, point_threshold, distributions, points in results}
    directed_rows: list[dict] = []
    source_rows: list[dict] = []
    threshold_rows: list[dict] = []
    source_distributions: dict[tuple[str, str, str], np.ndarray] = {}
    source_points: dict[tuple[str, str, str], float] = {}
    for method in [item.name for item in config.methods]:
        for dataset in config.datasets:
            for source in config.llms:
                thresholds, point_threshold, distributions, points = indexed[(method, dataset, source)]
                threshold_rows.append({"method": method, "dataset": dataset, "source_llm": source, "point_threshold": point_threshold, "bootstrap_mean": float(thresholds.mean()), "bootstrap_std": float(thresholds.std(ddof=1)), "ci_low": float(np.quantile(thresholds, (1-config.bootstrap.confidence_level)/2)), "ci_high": float(np.quantile(thresholds, 1-(1-config.bootstrap.confidence_level)/2))})
                for target in [llm for llm in config.llms if llm != source]:
                    directed_rows.append({"method": method, "dataset": dataset, "source_llm": source, "target_llm": target, **summarize(distributions[target], points[target], config.bootstrap.confidence_level)})
                mean_distribution = np.mean(list(distributions.values()), axis=0)
                mean_point = float(np.mean(list(points.values())))
                source_distributions[(method, dataset, source)] = mean_distribution
                source_points[(method, dataset, source)] = mean_point
                source_rows.append({"method": method, "dataset": dataset, "source_llm": source, **summarize(mean_distribution, mean_point, config.bootstrap.confidence_level)})

    source_delta_rows: list[dict] = []
    for dataset in config.datasets:
        for source in config.llms:
            for baseline in config.comparators:
                ref_key = (config.reference_method, dataset, source)
                base_key = (baseline, dataset, source)
                source_delta_rows.append({"reference_method": config.reference_method, "baseline_method": baseline, "dataset": dataset, "source_llm": source, **summarize(source_distributions[ref_key] - source_distributions[base_key], source_points[ref_key] - source_points[base_key], config.bootstrap.confidence_level, delta=True)})
    _holm_sources(source_delta_rows)

    macro_rows: list[dict] = []
    macro_distributions: dict[str, np.ndarray] = {}
    macro_points: dict[str, float] = {}
    for method in [item.name for item in config.methods]:
        keys = [(method, dataset, source) for dataset in config.datasets for source in config.llms]
        macro_distributions[method] = np.mean([source_distributions[key] for key in keys], axis=0)
        macro_points[method] = float(np.mean([source_points[key] for key in keys]))
        macro_rows.append({"method": method, **summarize(macro_distributions[method], macro_points[method], config.bootstrap.confidence_level)})
    macro_delta_rows: list[dict] = []
    for baseline in config.comparators:
        macro_delta_rows.append({"reference_method": config.reference_method, "baseline_method": baseline, **summarize(macro_distributions[config.reference_method] - macro_distributions[baseline], macro_points[config.reference_method] - macro_points[baseline], config.bootstrap.confidence_level, delta=True)})
    return directed_rows, source_rows, source_delta_rows, macro_rows, macro_delta_rows, threshold_rows
