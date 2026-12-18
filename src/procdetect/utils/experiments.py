"""Shared configuration, validation, and result helpers for detector baselines."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np

from procdetect.data import dump_json, load_dataset
from procdetect.evaluation.metrics import get_metrics

PositiveClass = Literal["HWT", "MGT"]
SUPPORTED_ENV_DEVICES = ("cuda:0", "cuda:1")


def resolve_device(configured: Any = "cuda:0") -> str:
    """Resolve a validated per-process DEVICE override."""
    override = os.environ.get("DEVICE")
    if override is None:
        return str(configured)
    if override not in SUPPORTED_ENV_DEVICES:
        choices = " or ".join(SUPPORTED_ENV_DEVICES)
        raise ValueError(f"DEVICE must be {choices}, got {override!r}")
    return override


@dataclass
class CommonExperimentConfig:
    data_dir: Path
    output_dir: Path
    datasets: list[str]
    llms: list[str]
    text_num: int = 1000
    seed: int = 511
    device: str = "cuda:0"
    batch_size: int = 1
    model_paths: dict[str, str] | None = None

    def validate(self) -> None:
        if not self.datasets or not self.llms:
            raise ValueError("datasets and llms must not be empty")
        if self.text_num <= 0 or self.batch_size <= 0:
            raise ValueError("text_num and batch_size must be greater than zero")


def common_config_kwargs(
    raw: Mapping[str, Any], *, repo_root: str | Path, default_output: str
) -> dict[str, Any]:
    root = Path(repo_root)
    return {
        "data_dir": root / raw.get("data_dir", "datasets"),
        "output_dir": root / raw.get("output_dir", default_output),
        "datasets": list(raw["datasets"]),
        "llms": list(raw["llms"]),
        "text_num": int(raw.get("text_num", 1000)),
        "seed": int(raw.get("seed", 511)),
        "device": resolve_device(raw.get("device", "cuda:0")),
        "batch_size": int(raw.get("batch_size", 1)),
        "model_paths": dict(raw.get("model_paths") or {}),
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def selected_records(
    config: CommonExperimentConfig, dataset: str, llm: str
) -> list[dict[str, Any]]:
    records = load_dataset(config.data_dir, dataset, llm)
    if len(records) < config.text_num:
        raise ValueError(
            f"{dataset}_{llm} contains {len(records)} records, fewer than "
            f"configured text_num={config.text_num}"
        )
    selected = records[: config.text_num]
    seen: set[Any] = set()
    for index, item in enumerate(selected):
        record_id = item.get("id")
        if record_id is None or record_id in seen:
            raise ValueError(f"{dataset}_{llm} has missing/duplicate id at index {index}")
        seen.add(record_id)
        for field in ("HWT", "MGT"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(
                    f"{dataset}_{llm} id={record_id!r} has missing or empty {field}"
                )
    return selected


def result_envelope(
    *,
    name: str,
    dataset_name: str,
    raw_results: list[dict[str, Any]],
    info: Mapping[str, Any],
    positive_class: PositiveClass,
    score_direction: str,
) -> dict[str, Any]:
    predictions = {
        "HWT": [float(item["HWT_crit"]) for item in raw_results],
        "MGT": [float(item["MGT_crit"]) for item in raw_results],
    }
    for field, values in predictions.items():
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError(f"{dataset_name} produced invalid {field} predictions")
    fpr, tpr, roc_auc, precision, recall, pr_auc, threshold, f1 = get_metrics(
        predictions["HWT"], predictions["MGT"], positive_class=positive_class
    )
    metadata = {
        "dataset": dataset_name,
        "text_num": len(raw_results),
        "positive_class": positive_class,
        "score_direction": score_direction,
        **dict(info),
    }
    return {
        "name": name,
        "positive_class": positive_class,
        "score_direction": score_direction,
        "info": metadata,
        "predictions": predictions,
        "raw_results": raw_results,
        "metrics": {"roc_auc": roc_auc, "fpr": fpr, "tpr": tpr},
        "pr_metrics": {"pr_auc": pr_auc, "precision": precision, "recall": recall},
        "threshold": {"threshold": threshold, "f1": f1},
        "loss": 1 - pr_auc,
    }


def write_result(config: CommonExperimentConfig, method: str, dataset_name: str, result):
    path = config.output_dir / method / f"{dataset_name}_result.json"
    dump_json(path, result)  # type: ignore[arg-type]
    return path
