"""Configuration loading with all writable paths confined to the lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from procdetect.utils.paths import REPO_ROOT, project_path

from .conditions import ALL_CONDITIONS

LAB_ROOT = Path(__file__).resolve().parents[2]
BASE_ROOT = REPO_ROOT


def _within_lab(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside {LAB_ROOT}, got {resolved}") from exc
    return resolved


def _lab_path(value: str | Path, *, writable: bool, label: str) -> Path:
    return project_path(value)


@dataclass(frozen=True)
class ScoringConfig:
    model1_name: str
    model2_name: str
    device: str
    num_samples: int
    time_samples: int
    denominator_mode: str
    token_alignment_mode: str
    cross_vocab_backend: str
    sampling_seed_mode: str
    model_paths: dict[str, str]


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    release_dir: Path
    prompt_source: str
    expected_records: int
    result_dir: Path
    log_dir: Path
    resume: bool
    datasets: tuple[str, ...]
    llms: tuple[str, ...]
    conditions: tuple[str, ...]
    scoring: ScoringConfig
    seed: int


@dataclass(frozen=True)
class ReportConfig:
    name: str
    result_dir: Path
    report_dir: Path
    datasets: tuple[str, ...]
    llms: tuple[str, ...]
    conditions: tuple[str, ...]
    bootstrap_repetitions: int
    confidence_level: float
    bootstrap_seed: int
    outer_splits: int
    inner_splits: int
    cv_repeats: int
    cv_seed: int
    workers: int = 8
    bootstrap_batch_size: int = 256
    progress: bool = True
    report_resume: bool = True


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _validate_conditions(values: Any) -> tuple[str, ...]:
    conditions = tuple(str(item) for item in values or ())
    if not conditions or len(conditions) != len(set(conditions)):
        raise ValueError("conditions must be a non-empty unique list")
    unknown = sorted(set(conditions) - set(ALL_CONDITIONS))
    if unknown:
        raise ValueError(f"unsupported conditions: {unknown}")
    return conditions


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment config must be a mapping")
    data = _mapping(raw, "data")
    output = _mapping(raw, "output")
    scoring_raw = _mapping(raw, "scoring")
    datasets = tuple(str(item) for item in raw.get("datasets", ()))
    llms = tuple(str(item) for item in raw.get("llms", ()))
    if not datasets or not llms:
        raise ValueError("datasets and llms must be non-empty")
    scoring = ScoringConfig(
        model1_name=str(scoring_raw["model1_name"]),
        model2_name=str(scoring_raw["model2_name"]),
        device=str(scoring_raw.get("device", "cuda:0")),
        num_samples=int(scoring_raw.get("num_samples", 10)),
        time_samples=int(scoring_raw.get("time_samples", 3)),
        denominator_mode=str(
            scoring_raw.get("denominator_mode", "cross_entropy_log_abs_difference")
        ),
        token_alignment_mode=str(
            scoring_raw.get("token_alignment_mode", "sampled_cross_vocab")
        ),
        cross_vocab_backend=str(scoring_raw.get("cross_vocab_backend", "optimized")),
        sampling_seed_mode=str(
            scoring_raw.get("sampling_seed_mode", "per_record_common")
        ),
        model_paths=dict(scoring_raw.get("model_paths") or {}),
    )
    if scoring.num_samples < 1 or scoring.time_samples < 1:
        raise ValueError("num_samples and time_samples must be positive")
    if scoring.cross_vocab_backend != "optimized":
        raise ValueError("the isolated ablation scorer supports only optimized backend")
    if scoring.token_alignment_mode != "sampled_cross_vocab":
        raise ValueError("the isolated ablation scorer supports sampled_cross_vocab only")
    if scoring.sampling_seed_mode != "per_record_common":
        raise ValueError("sampling_seed_mode must be per_record_common")
    return ExperimentConfig(
        name=str(raw["name"]),
        release_dir=_lab_path(data["release_dir"], writable=False, label="release_dir"),
        prompt_source=str(data.get("prompt_source", "api")),
        expected_records=int(data.get("expected_records", 1000)),
        result_dir=_lab_path(output["result_dir"], writable=True, label="result_dir"),
        log_dir=_lab_path(output["log_dir"], writable=True, label="log_dir"),
        resume=bool(output.get("resume", True)),
        datasets=datasets,
        llms=llms,
        conditions=_validate_conditions(raw.get("conditions")),
        scoring=scoring,
        seed=int(raw.get("seed", 511)),
    )


def load_report_config(path: str | Path) -> ReportConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("report config must be a mapping")
    bootstrap = _mapping(raw, "bootstrap")
    nested = _mapping(raw, "nested_cv")
    performance = raw.get("performance") or {}
    if not isinstance(performance, dict):
        raise ValueError("performance must be a mapping")
    confidence = float(bootstrap.get("confidence_level", 0.95))
    if not 0 < confidence < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    config = ReportConfig(
        name=str(raw["name"]),
        result_dir=_lab_path(raw["result_dir"], writable=True, label="result_dir"),
        report_dir=_lab_path(raw["report_dir"], writable=True, label="report_dir"),
        datasets=tuple(str(item) for item in raw.get("datasets", ())),
        llms=tuple(str(item) for item in raw.get("llms", ())),
        conditions=_validate_conditions(raw.get("conditions")),
        bootstrap_repetitions=int(bootstrap.get("repetitions", 10000)),
        confidence_level=confidence,
        bootstrap_seed=int(bootstrap.get("seed", 511)),
        outer_splits=int(nested.get("outer_splits", 5)),
        inner_splits=int(nested.get("inner_splits", 5)),
        cv_repeats=int(nested.get("repeats", 5)),
        cv_seed=int(nested.get("seed", 42)),
        workers=int(performance.get("workers", 8)),
        bootstrap_batch_size=int(performance.get("bootstrap_batch_size", 256)),
        progress=bool(performance.get("progress", True)),
        report_resume=bool(performance.get("resume", True)),
    )
    if config.bootstrap_repetitions < 1:
        raise ValueError("bootstrap repetitions must be positive")
    if config.outer_splits < 2 or config.inner_splits < 2 or config.cv_repeats < 1:
        raise ValueError("nested CV splits must be >= 2 and repeats must be positive")
    if config.workers < 1 or config.bootstrap_batch_size < 1:
        raise ValueError("performance workers and bootstrap_batch_size must be positive")
    return config
