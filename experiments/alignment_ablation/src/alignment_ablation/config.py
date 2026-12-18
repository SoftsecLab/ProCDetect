"""Strict configuration loading with writable paths confined to the lab."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import yaml
from procdetect.utils.paths import REPO_ROOT, project_path

from .conditions import A4, ALL_CONDITIONS, SUPPORTED_CONDITIONS

LAB_ROOT = Path(__file__).resolve().parents[2]
BASE_ROOT = REPO_ROOT


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _path(value: str | Path, *, writable: bool, label: str) -> Path:
    return project_path(value)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    profile: str
    release_dir: Path
    prompt_source: str
    expected_records: int
    result_dir: Path
    log_dir: Path
    datasets: tuple[str, ...]
    llms: tuple[str, ...]
    seeds: tuple[int, ...]
    conditions: tuple[str, ...]
    model1_name: str
    model2_name: str
    device: str
    num_samples: int
    time_samples: int
    backend: str
    continuation_batch_size: int
    denominator_mode: str
    model_paths: dict[str, str]
    detail_percent: int
    evaluation_scope: str
    timing_mode: str
    timing_cuda_synchronize: bool
    record_job_wall_time: bool


@dataclass(frozen=True)
class ReportConfig:
    name: str
    profile: str
    result_dir: Path
    report_dir: Path
    datasets: tuple[str, ...]
    llms: tuple[str, ...]
    seeds: tuple[int, ...]
    conditions: tuple[str, ...]
    supplemental_condition_profiles: dict[str, str]
    expected_records: int
    a0_reference_mode: str
    evaluation_scope: str
    pilot_reused_records: int
    bootstrap_repetitions: int
    confidence_level: float
    bootstrap_seed: int
    noninferiority_margin: float
    outer_splits: int
    inner_splits: int
    cv_repeats: int
    cv_seed: int


def _conditions(raw: Any) -> tuple[str, ...]:
    aliases = {
        "a0": SUPPORTED_CONDITIONS[0],
        "a1": SUPPORTED_CONDITIONS[1],
        "a2": SUPPORTED_CONDITIONS[2],
        "a3": SUPPORTED_CONDITIONS[3],
        "a4": SUPPORTED_CONDITIONS[4],
        "a5": SUPPORTED_CONDITIONS[5],
    }
    values = tuple(aliases.get(str(item), str(item)) for item in (raw or ()))
    if not values or len(values) != len(set(values)):
        raise ValueError("conditions must be a non-empty unique list")
    unknown = sorted(set(values) - set(SUPPORTED_CONDITIONS))
    if unknown:
        raise ValueError(f"unsupported conditions: {unknown}")
    return values


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment config must be a mapping")
    data = _mapping(raw, "data")
    output = _mapping(raw, "output")
    models = _mapping(raw, "models")
    sampling = _mapping(raw, "sampling")
    scoring = _mapping(raw, "scoring")
    timing = raw.get("timing") or {}
    if not isinstance(timing, dict):
        raise ValueError("timing must be a mapping")
    datasets = tuple(str(item) for item in raw.get("datasets", ()))
    llms = tuple(str(item) for item in raw.get("llms", ()))
    seeds = tuple(int(item) for item in raw.get("seeds", ()))
    if not datasets or not llms or not seeds:
        raise ValueError("datasets, llms, and seeds must be non-empty")
    config = ExperimentConfig(
        name=str(raw["name"]),
        profile=str(raw["profile"]),
        release_dir=_path(data["release_dir"], writable=False, label="release_dir"),
        prompt_source=str(data.get("prompt_source", "api")),
        expected_records=int(data["expected_records"]),
        result_dir=_path(output["result_dir"], writable=True, label="result_dir"),
        log_dir=_path(output["log_dir"], writable=True, label="log_dir"),
        datasets=datasets,
        llms=llms,
        seeds=seeds,
        conditions=_conditions(raw.get("conditions")),
        model1_name=str(models["model1_name"]),
        model2_name=str(models["model2_name"]),
        # DEVICE overrides the YAML value for command-line experiment runs.
        device=os.environ.get("DEVICE", str(models.get("device", "cuda:0"))),
        num_samples=int(sampling.get("num_samples", 10)),
        time_samples=int(sampling.get("time_samples", 3)),
        backend=str(scoring.get("backend", "kv_branch")),
        continuation_batch_size=int(scoring.get("continuation_batch_size", 32)),
        denominator_mode=str(scoring.get("denominator_mode", "cross_entropy_log_abs_difference")),
        model_paths=dict(models.get("model_paths") or {}),
        detail_percent=int(output.get("detail_percent", 1)),
        evaluation_scope=str(raw.get("evaluation_scope", "multi_cell")),
        timing_mode=str(timing.get("mode", "joint_condition_equivalent")),
        timing_cuda_synchronize=bool(timing.get("cuda_synchronize", True)),
        record_job_wall_time=bool(timing.get("record_job_wall_time", True)),
    )
    if config.expected_records < 1 or config.num_samples < 1 or config.time_samples < 1:
        raise ValueError("record and sampling counts must be positive")
    if config.backend not in {"kv_branch", "reference_full_prefix"}:
        raise ValueError("backend must be kv_branch or reference_full_prefix")
    if config.continuation_batch_size < 1 or not 0 <= config.detail_percent <= 100:
        raise ValueError("invalid continuation_batch_size or detail_percent")
    if config.denominator_mode != "cross_entropy_log_abs_difference":
        raise ValueError("only cross_entropy_log_abs_difference is supported")
    if config.timing_mode != "joint_condition_equivalent":
        raise ValueError("only joint_condition_equivalent timing is supported")
    if config.evaluation_scope not in {"multi_cell", "single_cell_alignment_stress_test"}:
        raise ValueError("unsupported evaluation_scope")
    if config.evaluation_scope == "single_cell_alignment_stress_test" and (
        len(config.datasets) != 1 or len(config.llms) != 1 or len(config.seeds) != 1
    ):
        raise ValueError("single-cell stress tests require exactly one dataset, llm, and seed")
    return config


def load_report_config(path: str | Path) -> ReportConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("report config must be a mapping")
    bootstrap = _mapping(raw, "bootstrap")
    nested = _mapping(raw, "nested_cv")
    confidence = float(bootstrap.get("confidence_level", 0.95))
    supplemental_raw = raw.get("supplemental_condition_profiles") or {}
    if not isinstance(supplemental_raw, dict):
        raise ValueError("supplemental_condition_profiles must be a mapping")
    supplemental_profiles = {
        _conditions([condition])[0]: str(profile)
        for condition, profile in supplemental_raw.items()
    }
    if any(not profile for profile in supplemental_profiles.values()):
        raise ValueError("supplemental profile names must be non-empty")
    config = ReportConfig(
        name=str(raw["name"]), profile=str(raw["profile"]),
        result_dir=_path(raw["result_dir"], writable=True, label="result_dir"),
        report_dir=_path(raw["report_dir"], writable=True, label="report_dir"),
        datasets=tuple(str(x) for x in raw.get("datasets", ())),
        llms=tuple(str(x) for x in raw.get("llms", ())),
        seeds=tuple(int(x) for x in raw.get("seeds", ())),
        conditions=_conditions(raw.get("conditions")),
        supplemental_condition_profiles=supplemental_profiles,
        expected_records=int(raw["expected_records"]),
        a0_reference_mode=str(raw.get("a0_reference_mode", "required")),
        evaluation_scope=str(raw.get("evaluation_scope", "multi_cell")),
        pilot_reused_records=int(raw.get("pilot_reused_records", 0)),
        bootstrap_repetitions=int(bootstrap.get("repetitions", 10000)),
        confidence_level=confidence,
        bootstrap_seed=int(bootstrap.get("seed", 511)),
        noninferiority_margin=float(bootstrap.get("noninferiority_margin", 0.005)),
        outer_splits=int(nested.get("outer_splits", 5)),
        inner_splits=int(nested.get("inner_splits", 5)),
        cv_repeats=int(nested.get("repeats", 5)),
        cv_seed=int(nested.get("seed", 42)),
    )
    if not config.datasets or not config.llms or not config.seeds:
        raise ValueError("report datasets, llms, and seeds must be non-empty")
    if config.conditions != ALL_CONDITIONS:
        raise ValueError("reports require all A0-A3 conditions in canonical order")
    if set(config.supplemental_condition_profiles) & set(config.conditions):
        raise ValueError("supplemental conditions must not duplicate base conditions")
    if set(config.supplemental_condition_profiles) - {A4}:
        raise ValueError("only A4 is supported as a supplemental report condition")
    if config.supplemental_condition_profiles and config.evaluation_scope != "single_cell_alignment_stress_test":
        raise ValueError("supplemental condition profiles are only supported for single-cell reports")
    if config.a0_reference_mode not in {"required", "skip"}:
        raise ValueError("a0_reference_mode must be required or skip")
    if config.evaluation_scope not in {"multi_cell", "single_cell_alignment_stress_test"}:
        raise ValueError("unsupported evaluation_scope")
    if config.evaluation_scope == "single_cell_alignment_stress_test" and (
        len(config.datasets) != 1 or len(config.llms) != 1 or len(config.seeds) != 1
    ):
        raise ValueError("single-cell stress-test reports require one dataset, llm, and seed")
    if not 0 <= config.pilot_reused_records <= config.expected_records:
        raise ValueError("pilot_reused_records must be between zero and expected_records")
    if not 0 < confidence < 1 or config.bootstrap_repetitions < 1:
        raise ValueError("invalid bootstrap configuration")
    if min(config.outer_splits, config.inner_splits, config.cv_repeats) < 1:
        raise ValueError("invalid nested CV configuration")
    return config
