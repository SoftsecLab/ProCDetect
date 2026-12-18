#!/usr/bin/env python3
"""Run the Threshold threshold generalization analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


from procdetect.utils.paths import REPO_ROOT as ROOT, project_path

from threshold_analysis.data import assert_equal_sizes, assert_shared_human_records, assert_shared_records, load_score_cell  # noqa: E402
from threshold_analysis.protocols import compute_length_boundaries, full_cell_threshold_reference, run_cross_generator_transfer, run_length_oracle_diagnostic, run_prompt_source_diagnostic, run_threshold_sensitivity  # noqa: E402
from threshold_analysis.reporting import write_threshold_report  # noqa: E402
from threshold_analysis.splits import make_pair_splits  # noqa: E402
from shared_utils.runtime import RuntimeProgress, callback_for, resolve_progress_mode  # noqa: E402


def load_config(path: Path) -> dict[str, Any]:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Threshold config must be a YAML mapping")
    base = path.parent
    data = raw["data"]
    protocol = raw["protocol"]
    output = raw["output"]
    data["release_dir"] = str(project_path(data["release_dir"]))
    data["prompt_source_result_dirs"] = {key: str(project_path(value)) for key, value in data["prompt_source_result_dirs"].items()}
    output["report_dir"] = str(project_path(output["report_dir"]))
    if protocol["positive_class"] not in {"HWT", "MGT"}:
        raise ValueError("protocol.positive_class must be HWT or MGT")
    if protocol["decision_rule"] != "score >= threshold" or protocol["objective"] != "best_f1":
        raise ValueError("Threshold requires Best-F1 and score >= threshold")
    return raw


def _load_cells(config: dict[str, Any], *, max_records: int | None = None, progress_callback=None):
    data = config["data"]
    release_dir = Path(data["release_dir"])
    expected_records = int(data["expected_records"])
    cells_by_source = {}
    input_files = {}
    for source, result_dir_value in data["prompt_source_result_dirs"].items():
        result_dir = Path(result_dir_value)
        cells = {}
        for dataset in data["datasets"]:
            for generator in data["generators"]:
                result_path = result_dir / f"{dataset}_{generator}_result.json"
                release_path = release_dir / f"{dataset}_{generator}.json"
                if not result_path.is_file():
                    raise FileNotFoundError(f"missing result file: {result_path}")
                if not release_path.is_file():
                    raise FileNotFoundError(f"missing release file: {release_path}")
                cell = load_score_cell(
                    result_path,
                    release_path,
                    prompt_source=source,
                    dataset=dataset,
                    generator=generator,
                    expected_records=expected_records,
                    max_records=max_records,
                )
                cells[(dataset, generator)] = cell
                input_files[str(result_path)] = str(result_path)
                input_files[str(release_path)] = str(release_path)
                if progress_callback is not None:
                    progress_callback(f"{source} {dataset}/{generator}")
        cells_by_source[source] = cells

    primary_name = str(data["primary_prompt_source"])
    if primary_name not in cells_by_source:
        raise ValueError(f"primary prompt source {primary_name!r} is not configured")
    primary = cells_by_source[primary_name]
    for cells in cells_by_source.values():
        for key, cell in cells.items():
            assert_shared_records(primary[key], cell)
    for dataset in data["datasets"]:
        reference = primary[(dataset, data["generators"][0])]
        for generator in data["generators"][1:]:
            assert_shared_human_records(reference, primary[(dataset, generator)])
    assert_equal_sizes(primary.values())
    return primary, cells_by_source, input_files


def verify(config: dict[str, Any], *, max_records: int | None = None, progress_mode: str = "auto") -> int:
    progress_mode = resolve_progress_mode(progress_mode)
    sources = config["data"]["prompt_source_result_dirs"]
    cells_total = len(sources) * len(config["data"]["datasets"]) * len(config["data"]["generators"])
    with RuntimeProgress(cells_total, "Threshold verify", "cell", mode=progress_mode) as progress:
        primary, cells_by_source, _ = _load_cells(config, max_records=max_records, progress_callback=callback_for(progress))
    protocol = config["protocol"]
    n_records = next(iter(primary.values())).size
    folds = min(int(protocol["folds"]), n_records)
    if folds < 2:
        raise ValueError("verification requires at least two records")
    splits = make_pair_splits(n_records, folds=folds, repeats=int(protocol["repeats"]), random_state=int(protocol["random_state"]))
    boundaries = compute_length_boundaries(primary, config["data"]["datasets"], protocol["length_quantiles"])
    print(json.dumps({"status": "verified", "cells": len(primary), "prompt_sources": sorted(cells_by_source), "records_per_cell": n_records, "splits": len(splits), "length_boundaries": boundaries}, ensure_ascii=False))
    return 0


def run(config: dict[str, Any], *, smoke: bool = False, progress_mode: str = "auto") -> Path:
    progress_mode = resolve_progress_mode(progress_mode)
    protocol = dict(config["protocol"])
    max_records = None
    report_dir = Path(config["output"]["report_dir"])
    if smoke:
        max_records = min(40, int(config["data"]["expected_records"]))
        protocol["folds"] = min(2, max_records)
        protocol["repeats"] = 1
        protocol["min_group_count"] = 1
        report_dir = report_dir.parent / "smoke"

    sources = config["data"]["prompt_source_result_dirs"]
    cells_total = len(sources) * len(config["data"]["datasets"]) * len(config["data"]["generators"])
    with RuntimeProgress(cells_total, "Threshold load", "cell", mode=progress_mode) as progress:
        primary, cells_by_source, input_files = _load_cells(config, max_records=max_records, progress_callback=callback_for(progress))
    n_records = next(iter(primary.values())).size
    splits = make_pair_splits(n_records, folds=min(int(protocol["folds"]), n_records), repeats=int(protocol["repeats"]), random_state=int(protocol["random_state"]))
    with RuntimeProgress(len(config["data"]["datasets"]), "Threshold length boundaries", "dataset", mode=progress_mode) as progress:
        boundaries = compute_length_boundaries(primary, config["data"]["datasets"], protocol["length_quantiles"], callback_for(progress))
    split_count = len(splits)
    with RuntimeProgress(len(primary) * split_count, "Threshold threshold sensitivity", "split", mode=progress_mode) as progress:
        sensitivity = run_threshold_sensitivity(primary, splits, positive_class=protocol["positive_class"], threshold_quantiles=protocol["threshold_quantiles"], progress_callback=callback_for(progress))
    transfer_total = len(config["data"]["datasets"]) * len(config["data"]["generators"]) * (len(config["data"]["generators"]) - 1) * split_count
    with RuntimeProgress(transfer_total, "Threshold generator transfer", "split", mode=progress_mode) as progress:
        transfer = run_cross_generator_transfer(primary, splits, datasets=config["data"]["datasets"], generators=config["data"]["generators"], positive_class=protocol["positive_class"], progress_callback=callback_for(progress))
    with RuntimeProgress(len(primary) * split_count, "Threshold length diagnostic", "split", mode=progress_mode) as progress:
        length = run_length_oracle_diagnostic(primary, splits, datasets=config["data"]["datasets"], positive_class=protocol["positive_class"], boundaries=boundaries, min_group_count=int(protocol["min_group_count"]), progress_callback=callback_for(progress))
    with RuntimeProgress(len(cells_by_source) * len(primary) * split_count, "Threshold prompt sources", "split", mode=progress_mode) as progress:
        prompt = run_prompt_source_diagnostic(cells_by_source, splits, positive_class=protocol["positive_class"], progress_callback=callback_for(progress))
    with RuntimeProgress(len(primary), "Threshold full-cell reference", "cell", mode=progress_mode) as progress:
        full_cell_thresholds = full_cell_threshold_reference(primary, positive_class=protocol["positive_class"], progress_callback=callback_for(progress))
    report_config = json.loads(json.dumps(config))
    report_config["protocol"] = protocol
    report_config["runtime"] = {"smoke": smoke, "max_records": max_records, "compute_device": "cpu", "progress_mode": progress_mode}
    write_threshold_report(report_dir, config=report_config, input_files=input_files, threshold_sensitivity=sensitivity, transfer=transfer, length_diagnostic=length, prompt_diagnostic=prompt, full_cell_thresholds=full_cell_thresholds, boundaries=boundaries, repo_root=ROOT)
    print(json.dumps({"status": "complete", "report_dir": str(report_dir), "records_per_cell": n_records, "splits": len(splits), "transfer_rows": len(transfer["directed_rows"]), "length_rows": len(length["rows"]), "prompt_rows": len(prompt["fold_rows"])}, ensure_ascii=False))
    return report_dir


