"""Conflict-safe cell runner with pair-level JSONL checkpoints."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import platform
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from .conditions import stable_seed
from .config import ExperimentConfig, LAB_ROOT, load_experiment_config
from .data import CellData, load_cell, dataset_inventory
from .io import append_jsonl, atomic_json, load_jsonl
from .metrics import result_metrics
from .scorer import AlignmentAblationScorer
from .timing import pair_timing_path, session_log_path, summarize_session_events

LOGGER = logging.getLogger("alignment_ablation.runner")


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value): return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    return value


def settings_key(value: Any) -> str:
    payload = json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return payload


def build_settings(config, seed):
    return {"positive_class":"HWT", "score_direction":"higher_is_human", "experiment_name": config.name, "profile": config.profile, "run_settings": settings_key(config), "model1": config.model1_name, "model2": config.model2_name, "seed": seed, "num_samples": config.num_samples, "time_samples": config.time_samples, "backend": config.backend, "conditions": list(config.conditions)}


def _configure_logging(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    LOGGER.handlers.clear(); LOGGER.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(path / "run.log", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter); LOGGER.addHandler(handler)


def _checkpoint_paths(config: ExperimentConfig, seed: int, cell: CellData):
    base = config.result_dir / config.profile / str(seed) / "checkpoints"
    stem = f"{cell.dataset}_{cell.llm}"
    return base / f"{stem}.jsonl", base / f"{stem}.meta.json"


def _result_path(config: ExperimentConfig, seed: int, condition: str, cell: CellData):
    return config.result_dir / config.profile / str(seed) / condition / f"{cell.dataset}_{cell.llm}_result.json"


def _validate_existing_result(
    path: Path,
    condition: str,
    settings: dict[str, Any],
    expected_records: int,
) -> None:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"unreadable existing result: {path}") from exc
    info = result.get("info", {})
    if info.get("condition") != condition:
        raise RuntimeError(f"condition conflict in existing result: {path}")
    conflicts = [key for key, value in settings.items() if info.get(key) != value]
    if conflicts:
        raise RuntimeError(
            f"settings conflict in existing result: {path}; "
            f"keys={conflicts}; pass --overwrite"
        )
    raw = result.get("raw_results")
    predictions = result.get("predictions", {})
    hwt = predictions.get("HWT")
    mgt = predictions.get("MGT")
    if not isinstance(raw, list) or not isinstance(hwt, list) or not isinstance(mgt, list):
        raise RuntimeError(f"malformed existing result: {path}")
    if len(raw) != expected_records or len(hwt) != expected_records or len(mgt) != expected_records:
        raise RuntimeError(f"record-count conflict in existing result: {path}")
    ids = [row.get("id") for row in raw if isinstance(row, dict)]
    if len(ids) != expected_records or len(ids) != len(set(ids)):
        raise RuntimeError(f"invalid IDs in existing result: {path}")
    if not all(math.isfinite(float(value)) for value in [*hwt, *mgt]):
        raise RuntimeError(f"non-finite score in existing result: {path}")


def _prepare_checkpoint(config, seed, cell, settings, *, overwrite, resume):
    checkpoint, metadata = _checkpoint_paths(config, seed, cell)
    if overwrite:
        checkpoint.unlink(missing_ok=True); metadata.unlink(missing_ok=True)
    if checkpoint.exists() and not resume:
        raise RuntimeError(f"checkpoint exists while --no-resume is active: {checkpoint}")
    if metadata.exists():
        existing = json.loads(metadata.read_text(encoding="utf-8"))
        if existing != settings:
            raise RuntimeError(f"checkpoint settings conflict: {metadata}; pass --overwrite")
    elif checkpoint.exists():
        raise RuntimeError(f"checkpoint has no settings metadata: {checkpoint}")
    else:
        atomic_json(metadata, settings)
    rows = load_jsonl(checkpoint, repair_truncated_tail=True)
    ids = [row.get("id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate checkpoint IDs: {checkpoint}")
    return checkpoint, rows


def _row(
    record, hwt, mgt, hwt_seed, mgt_seed, session_id,
    pair_scoring_seconds, conditions,
):
    return {
        "id": record["id"], "sample_key": record["sample_key"],
        "HWT": record["HWT"], "MGT": record["MGT"],
        "HWT_prompt": record["HWT_prompt"], "MGT_prompt": record["MGT_prompt"],
        "sampling_seed_hwt": hwt_seed, "sampling_seed_mgt": mgt_seed,
        "timing_session_id": session_id,
        "pair_scoring_seconds": pair_scoring_seconds,
        "scores": {
            condition: {
                "HWT": hwt["scores"][condition],
                "MGT": mgt["scores"][condition],
            }
            for condition in conditions
        },
        "sampling_plan_hash_hwt": hwt["diagnostics"]["sampling_plan_hash"],
        "sampling_plan_hash_mgt": mgt["diagnostics"]["sampling_plan_hash"],
        "diagnostics": {"HWT": hwt["diagnostics"], "MGT": mgt["diagnostics"]},
        "position_details": {"HWT": hwt["position_details"], "MGT": mgt["position_details"]},
    }


def _record_failure(config, seed, cell, record, label, settings, exc):
    path = (
        config.result_dir / config.profile / str(seed) / "failures"
        / f"{cell.dataset}_{cell.llm}.json"
    )
    atomic_json(path, {
        "status": "failed",
        "failed_at": datetime.now(timezone.utc).isoformat(),
        "dataset": cell.dataset,
        "llm": cell.llm,
        "id": record["id"],
        "sample_key": record["sample_key"],
        "label": label,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "settings": settings,
    })


def _finalize(config, seed, cell, rows, settings):
    paths = []
    for condition in config.conditions:
        raw = [{
            **{key: row[key] for key in ("id", "sample_key", "HWT", "MGT", "HWT_prompt", "MGT_prompt", "sampling_seed_hwt", "sampling_seed_mgt", "sampling_plan_hash_hwt", "sampling_plan_hash_mgt", "timing_session_id", "pair_scoring_seconds")},
            "HWT_crit": row["scores"][condition]["HWT"],
            "MGT_crit": row["scores"][condition]["MGT"],
            "scores": row["scores"],
            "diagnostics": row["diagnostics"], "position_details": row["position_details"],
        } for row in rows]
        hwt = [item["HWT_crit"] for item in raw]; mgt = [item["MGT_crit"] for item in raw]
        result = {
            "name": "alignment_ablation_procdetect",
            "info": {"condition": condition, "dataset": f"{cell.dataset}_{cell.llm}", "domain": cell.dataset, "llm": cell.llm, "text_num": len(raw), **settings},
            "predictions": {"HWT": hwt, "MGT": mgt}, "raw_results": raw,
            **result_metrics(hwt, mgt),
        }
        path = _result_path(config, seed, condition, cell); atomic_json(path, result); paths.append(path)
    return paths


def _run_experiment_loaded(
    config: ExperimentConfig, *, overwrite: bool = False,
    cell_filter: tuple[str, str] | None = None, seed_filter: int | None = None,
    resume: bool = True, scorer_factory=AlignmentAblationScorer,
    timing_state: dict[str, Any], session_id: str,
) -> list[Path]:
    setup_started = time.perf_counter()
    _configure_logging(config.log_dir / config.profile)
    dataset_inventory(config.release_dir)
    cells = [load_cell(config.release_dir, dataset, llm, config.prompt_source, config.expected_records) for dataset in config.datasets for llm in config.llms]
    if cell_filter:
        cells = [cell for cell in cells if (cell.dataset, cell.llm) == cell_filter]
        if not cells: raise ValueError(f"configured cell not found: {cell_filter}")
    seeds = [seed for seed in config.seeds if seed_filter is None or seed == seed_filter]
    if not seeds: raise ValueError(f"configured seed not found: {seed_filter}")
    timing_state["expected_pairs"] = config.expected_records * len(cells) * len(seeds)
    audit = {
        "status": "complete", "selection_conditioned_evaluation": True,
        "selection_note": "main was assembled with AUROC guard and baseline selection; estimates are conditional on that selection.",
        "cells": [cell.audit for cell in cells],
    }
    atomic_json(config.result_dir / config.profile / "data_audit.json", audit)
    pending = []
    for seed in seeds:
        settings = build_settings(config, seed)
        for cell in cells:
            expected = {
                condition: _result_path(config, seed, condition, cell)
                for condition in config.conditions
            }
            if overwrite:
                for path in expected.values():
                    path.unlink(missing_ok=True)
            else:
                for condition, path in expected.items():
                    if path.exists():
                        _validate_existing_result(
                            path, condition, settings, config.expected_records
                        )
                        from procdetect.utils.inputs import validate_scored_inputs
                        validate_scored_inputs(json.loads(path.read_text())["raw_results"], cell.records)
            if all(path.exists() for path in expected.values()):
                LOGGER.info("Skipping complete cell seed=%d %s/%s", seed, cell.dataset, cell.llm)
                continue
            checkpoint, rows = _prepare_checkpoint(config, seed, cell, settings, overwrite=overwrite, resume=resume)
            from procdetect.utils.inputs import validate_scored_inputs
            validate_scored_inputs(rows, cell.records)
            expected_ids = {record["id"] for record in cell.records}
            checkpoint_ids = {row.get("id") for row in rows}
            if not checkpoint_ids <= expected_ids:
                raise RuntimeError(f"checkpoint contains IDs outside current cell: {checkpoint}")
            pending.append((seed, cell, settings, checkpoint, rows))
    timing_state["data_and_settings_seconds"] = time.perf_counter() - setup_started
    timing_state["resumed_from_pairs"] = sum(len(rows) for *_, rows in pending)
    if not pending:
        return [path for seed in seeds for cell in cells for condition in config.conditions if (path := _result_path(config, seed, condition, cell)).exists()]
    model_started = time.perf_counter()
    scorer = scorer_factory(config)
    timing_state["model_initialization_seconds"] = time.perf_counter() - model_started
    timing_state["scoring_seconds"] = 0.0
    timing_state["checkpoint_io_seconds"] = 0.0
    timing_state["result_finalization_seconds"] = 0.0
    timing_state["processed_pairs"] = 0
    outputs = []
    remaining_pairs = sum(config.expected_records - len(rows) for *_, rows in pending)
    with tqdm(
        total=remaining_pairs,
        desc=f"{','.join(name.split('_', 1)[0].upper() for name in config.conditions)} {config.profile}",
        unit="pair",
        dynamic_ncols=True,
        mininterval=0.5,
        smoothing=0.1,
    ) as progress:
        for seed, cell, settings, checkpoint, rows in pending:
            complete_ids = {row["id"] for row in rows}
            pair_timing_log = pair_timing_path(
                config.result_dir, config.profile, seed, cell.dataset, cell.llm
            )
            if overwrite:
                pair_timing_log.unlink(missing_ok=True)
            existing_pair_timing = load_jsonl(
                pair_timing_log, repair_truncated_tail=True
            )
            timed_ids = {row.get("id") for row in existing_pair_timing}
            for recovered_id in sorted(complete_ids - timed_ids, key=str):
                append_jsonl(pair_timing_log, {
                    "id": recovered_id,
                    "session_id": None,
                    "status": "unavailable_due_to_interrupted_post_checkpoint_timing",
                    "pair_scoring_seconds": None,
                    "checkpoint_io_seconds": None,
                    "pair_wall_seconds": None,
                })
            LOGGER.info("Scoring seed=%d cell=%s/%s from %d/%d", seed, cell.dataset, cell.llm, len(rows), config.expected_records)
            progress.set_postfix(
                seed=seed,
                cell=f"{cell.dataset}/{cell.llm}",
                cell_done=f"{len(rows)}/{config.expected_records}",
                refresh=True,
            )
            for record in cell.records:
                if record["id"] in complete_ids:
                    continue
                pair_started = time.perf_counter()
                hwt_seed = stable_seed(seed, cell.dataset, cell.llm, record["id"], "HWT", "sampling")
                mgt_seed = stable_seed(seed, cell.dataset, cell.llm, record["id"], "MGT", "sampling")
                scoring_started = time.perf_counter()
                try:
                    hwt = scorer.score_side(record["HWT"], record["HWT_prompt"], hwt_seed)
                except Exception as exc:
                    _record_failure(config, seed, cell, record, "HWT", settings, exc)
                    raise
                try:
                    mgt = scorer.score_side(record["MGT"], record["MGT_prompt"], mgt_seed)
                except Exception as exc:
                    _record_failure(config, seed, cell, record, "MGT", settings, exc)
                    raise
                pair_scoring_seconds = time.perf_counter() - scoring_started
                value = _row(
                    record, hwt, mgt, hwt_seed, mgt_seed,
                    session_id, pair_scoring_seconds, config.conditions,
                )
                checkpoint_started = time.perf_counter()
                append_jsonl(checkpoint, value)
                checkpoint_io_seconds = time.perf_counter() - checkpoint_started
                pair_wall_seconds = time.perf_counter() - pair_started
                append_jsonl(pair_timing_log, {
                    "id": record["id"],
                    "sample_key": record["sample_key"],
                    "session_id": session_id,
                    "status": "complete",
                    "pair_scoring_seconds": pair_scoring_seconds,
                    "hwt_scoring_seconds": hwt["diagnostics"]["timing_seconds"]["joint_score_total"],
                    "mgt_scoring_seconds": mgt["diagnostics"]["timing_seconds"]["joint_score_total"],
                    "checkpoint_io_seconds": checkpoint_io_seconds,
                    "pair_wall_seconds": pair_wall_seconds,
                })
                timing_state["scoring_seconds"] += pair_scoring_seconds
                timing_state["checkpoint_io_seconds"] += checkpoint_io_seconds
                timing_state["processed_pairs"] += 1
                rows.append(value)
                progress.update(1)
                progress.set_postfix(
                    seed=seed,
                    cell=f"{cell.dataset}/{cell.llm}",
                    cell_done=f"{len(rows)}/{config.expected_records}",
                    refresh=False,
                )
            if len(rows) != config.expected_records:
                raise RuntimeError(f"checkpoint count mismatch for {cell.dataset}/{cell.llm}")
            finalize_started = time.perf_counter()
            outputs.extend(_finalize(config, seed, cell, rows, settings))
            timing_state["result_finalization_seconds"] += (
                time.perf_counter() - finalize_started
            )
    complete_paths = [
        _result_path(config, seed, condition, cell)
        for seed in seeds for cell in cells for condition in config.conditions
    ]
    if not all(path.exists() for path in complete_paths):
        raise RuntimeError("run finished without every configured result file")
    manifest = {
        "status": "complete", "finished_at": datetime.now(timezone.utc).isoformat(),
        "profile": config.profile, "seeds": seeds, "cells": [f"{c.dataset}/{c.llm}" for c in cells],
        "result_count": len(complete_paths),
        "timing": timing_state,
    }
    atomic_json(config.result_dir / config.profile / "run_status.json", manifest)
    return outputs


def run_experiment(
    config_or_path: ExperimentConfig | str | Path, *, overwrite: bool = False,
    cell_filter: tuple[str, str] | None = None, seed_filter: int | None = None,
    resume: bool = True, scorer_factory=AlignmentAblationScorer,
) -> list[Path]:
    invocation_started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    config_started = time.perf_counter()
    config = (
        config_or_path
        if isinstance(config_or_path, ExperimentConfig)
        else load_experiment_config(config_or_path)
    )
    timing_state: dict[str, Any] = {
        "mode": config.timing_mode,
        "cuda_synchronize": config.timing_cuda_synchronize,
        "config_load_seconds": time.perf_counter() - config_started,
    }
    session_id = uuid.uuid4().hex
    sessions = session_log_path(config.result_dir, config.profile)
    if config.record_job_wall_time:
        append_jsonl(sessions, {
            "event": "start",
            "session_id": session_id,
            "started_at": started_at,
            "profile": config.profile,
            "overwrite": overwrite,
        })
    status = "failed"
    outputs: list[Path] = []
    error: BaseException | None = None
    try:
        outputs = _run_experiment_loaded(
            config,
            overwrite=overwrite,
            cell_filter=cell_filter,
            seed_filter=seed_filter,
            resume=resume,
            scorer_factory=scorer_factory,
            timing_state=timing_state,
            session_id=session_id,
        )
        status = "complete"
        return outputs
    except BaseException as exc:
        error = exc
        raise
    finally:
        if config.record_job_wall_time:
            ended_at = datetime.now(timezone.utc).isoformat()
            end_event = {
                "event": "end",
                "session_id": session_id,
                "status": status,
                "started_at": started_at,
                "ended_at": ended_at,
                "invocation_wall_seconds": time.perf_counter() - invocation_started,
                "resumed_from_pairs": int(timing_state.get("resumed_from_pairs", 0)),
                "processed_pairs": int(timing_state.get("processed_pairs", 0)),
                "expected_pairs": int(timing_state.get("expected_pairs", 0)),
                "phases": timing_state,
                "error_type": type(error).__name__ if error is not None else None,
                "error": str(error) if error is not None else None,
            }
            append_jsonl(sessions, end_event)
            if status == "complete":
                manifest_path = config.result_dir / config.profile / "run_status.json"
                manifest = (
                    json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest_path.exists() else {}
                )
                manifest["job_timing"] = summarize_session_events(
                    sessions, int(timing_state.get("expected_pairs", 0))
                )
                atomic_json(manifest_path, manifest)
