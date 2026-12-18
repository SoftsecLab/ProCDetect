"""Cell-oriented runner with audit-first loading and conflict-safe resume."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, LAB_ROOT, load_experiment_config
from .data import CellData, load_cell, dataset_inventory
from .result_io import atomic_write_json, validate_complete_result
from .scorer import PromptAblationScorer

LOGGER = logging.getLogger("prompt_ablation.runner")


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def config_settings(config: ExperimentConfig) -> str:
    payload = json.dumps(_jsonable(config), sort_keys=True, ensure_ascii=False)
    return payload


def build_settings(config):
    return {"positive_class":"HWT", "score_direction":"higher_is_human", "experiment_name": config.name, "run_settings": config_settings(config), "model1": config.scoring.model1_name, "model2": config.scoring.model2_name, "num_samples": config.scoring.num_samples, "time_samples": config.scoring.time_samples, "denominator_mode": config.scoring.denominator_mode, "token_alignment_mode": config.scoring.token_alignment_mode, "cross_vocab_backend": config.scoring.cross_vocab_backend, "sampling_seed_mode": config.scoring.sampling_seed_mode, "seed": config.seed}


def result_path(config: ExperimentConfig, condition: str, cell: CellData) -> Path:
    return config.result_dir / condition / f"{cell.dataset}_{cell.llm}_result.json"


def _configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)


def _audit_all(config: ExperimentConfig) -> tuple[list[CellData], dict[str, Any]]:
    manifest = dataset_inventory(config.release_dir)
    cells: list[CellData] = []
    for dataset in config.datasets:
        for llm in config.llms:
            cells.append(
                load_cell(
                    config.release_dir,
                    dataset=dataset,
                    llm=llm,
                    prompt_source=config.prompt_source,
                    expected_records=config.expected_records,
                )
            )
    audit = {
        "status": "complete",
        "release_dir": str(config.release_dir),
        "selection_conditioned_evaluation": True,
        "selection_note": (
            "main was assembled with AUROC guard and baseline selection; "
            "results are conditional on that selection."
        ),
        "expected_records_per_cell": config.expected_records,
        "cell_count": len(cells),
        "cells": [cell.audit for cell in cells],
    }
    return cells, audit


def _cell_resume_state(
    config: ExperimentConfig,
    cell: CellData,
    settings: dict[str, Any],
    *,
    overwrite: bool,
) -> tuple[bool, dict[str, str]]:
    statuses = {}
    for condition in config.conditions:
        complete, reason = validate_complete_result(
            result_path(config, condition, cell),
            condition=condition,
            dataset_name=f"{cell.dataset}_{cell.llm}",
            expected_records=config.expected_records,
            expected_settings=settings,
        )
        if complete and not overwrite:
            from procdetect.utils.inputs import validate_scored_inputs
            saved = json.loads(result_path(config, condition, cell).read_text())
            validate_scored_inputs(saved["raw_results"], cell.records, prompts=False)
            if saved.get("info", {}).get("input_prompts") != [{"id": r["id"], "HWT_prompt": r["HWT_prompt"], "MGT_prompt": r["MGT_prompt"]} for r in cell.records]:
                raise ValueError("saved prompt inputs differ; use --overwrite")
        statuses[condition] = reason
        if "settings conflict" in reason and not overwrite:
            raise RuntimeError(
                f"existing result conflicts for {cell.dataset}/{cell.llm}/{condition}: "
                f"{reason}; pass --overwrite to replace it"
            )
    return all(reason == "complete" for reason in statuses.values()), statuses


def run_experiment(
    config_or_path: ExperimentConfig | str | Path,
    *,
    overwrite: bool = False,
    scorer_factory=PromptAblationScorer,
) -> list[Path]:
    config = (
        config_or_path
        if isinstance(config_or_path, ExperimentConfig)
        else load_experiment_config(config_or_path)
    )
    _configure_logging(config.log_dir)
    config.result_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Auditing every configured dataset/prompt cell before model loading")
    cells, audit = _audit_all(config)
    atomic_write_json(config.result_dir / "data_audit.json", audit)
    settings = build_settings(config)
    manifest_path = config.result_dir / "run_status.json"
    run_manifest: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
        "cells": {},
    }
    atomic_write_json(manifest_path, run_manifest)
    pending: list[CellData] = []
    output_paths: list[Path] = []
    for cell in cells:
        key = f"{cell.dataset}/{cell.llm}"
        complete, statuses = _cell_resume_state(
            config, cell, settings, overwrite=overwrite
        )
        if complete and config.resume and not overwrite:
            run_manifest["cells"][key] = {"status": "skipped_complete", "conditions": statuses}
            LOGGER.info("Skipping complete cell %s", key)
            output_paths.extend(result_path(config, condition, cell) for condition in config.conditions)
        else:
            run_manifest["cells"][key] = {"status": "pending", "conditions": statuses}
            pending.append(cell)
    atomic_write_json(manifest_path, run_manifest)
    if not pending:
        run_manifest["status"] = "complete"
        run_manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(manifest_path, run_manifest)
        return output_paths

    LOGGER.info("Data audit passed; loading scoring models for %d pending cells", len(pending))
    scorer = scorer_factory(config)
    try:
        for cell in pending:
            key = f"{cell.dataset}/{cell.llm}"
            LOGGER.info("Scoring cell %s", key)
            try:
                results = scorer.score_cell(cell, settings)
                if set(results) != set(config.conditions):
                    raise RuntimeError("scorer did not return every configured condition")
                # Nothing is replaced until all seven condition results exist in memory.
                for condition in config.conditions:
                    path = result_path(config, condition, cell)
                    results[condition]["info"]["input_prompts"] = [{"id": r["id"], "HWT_prompt": r["HWT_prompt"], "MGT_prompt": r["MGT_prompt"]} for r in cell.records]
                    atomic_write_json(path, results[condition])
                    output_paths.append(path)
                run_manifest["cells"][key] = {
                    "status": "complete",
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                }
                LOGGER.info("Completed cell %s", key)
            except BaseException as exc:
                run_manifest["cells"][key] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                }
                run_manifest["status"] = "failed"
                atomic_write_json(manifest_path, run_manifest)
                LOGGER.exception("Failed cell %s", key)
                raise
            atomic_write_json(manifest_path, run_manifest)
    finally:
        for handler in LOGGER.handlers:
            handler.flush()
    run_manifest["status"] = "complete"
    run_manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(manifest_path, run_manifest)
    return output_paths
