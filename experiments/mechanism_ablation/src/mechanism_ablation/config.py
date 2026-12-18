from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from procdetect.utils.paths import REPO_ROOT, project_path

from .conditions import CONDITIONS

LAB_ROOT = Path(__file__).resolve().parents[2]
BASE_ROOT = REPO_ROOT


def _path(value: str, *, writable: bool) -> Path:
    return project_path(value)


@dataclass(frozen=True)
class ModelPair:
    id: str
    model1: str
    model2: str
    family1: str
    family2: str
    kind: str
    alignment: str


@dataclass(frozen=True)
class Config:
    name: str
    release_dir: Path
    prompt_source: str
    expected_records: int
    result_dir: Path
    report_dir: Path
    log_dir: Path
    datasets: tuple[str, ...]
    llms: tuple[str, ...]
    pairs: tuple[ModelPair, ...]
    device: str
    num_samples: int
    time_samples: int
    seed: int
    checkpoint_every: int
    bootstrap_repetitions: int
    confidence_level: float
    cv_splits: int
    cv_repeats: int
    model_paths: dict[str, str] | None = None


def load_config(path: str | Path) -> Config:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    pairs = tuple(ModelPair(**item) for item in raw["model_pairs"])
    if len({p.id for p in pairs}) != len(pairs):
        raise ValueError("model pair ids must be unique")
    for pair in pairs:
        if pair.alignment not in {"cross_vocab", "same_vocab"}:
            raise ValueError(f"invalid alignment for {pair.id}")
    output, scoring, report = raw["output"], raw["scoring"], raw["report"]
    return Config(
        name=str(raw["name"]), release_dir=_path(raw["data"]["release_dir"], writable=False),
        prompt_source=str(raw["data"].get("prompt_source", "api")),
        expected_records=int(raw["data"]["expected_records"]),
        result_dir=_path(output["result_dir"], writable=True),
        report_dir=_path(output["report_dir"], writable=True),
        log_dir=_path(output["log_dir"], writable=True),
        datasets=tuple(raw["datasets"]), llms=tuple(raw["llms"]), pairs=pairs,
        device=str(scoring.get("device", "cuda:0")), num_samples=int(scoring.get("num_samples", 10)),
        time_samples=int(scoring.get("time_samples", 3)), seed=int(raw.get("seed", 511)),
        checkpoint_every=int(output.get("checkpoint_every", 10)),
        bootstrap_repetitions=int(report.get("bootstrap_repetitions", 10000)),
        confidence_level=float(report.get("confidence_level", .95)),
        model_paths=dict(scoring.get("model_paths", raw.get("model_paths", {}))),
        cv_splits=int(report.get("cv_splits", 5)), cv_repeats=int(report.get("cv_repeats", 5)),
    )

