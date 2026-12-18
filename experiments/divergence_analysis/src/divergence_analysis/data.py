"""Strict machine-text and prompt loading for Divergence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DivergenceRecord:
    dataset: str
    generator: str
    record_id: int | str
    sample_key: str
    text: str
    reference_prompt: str
    reconstructed_prompt: str


def load_cell(release_dir, dataset, generator, *, prompt_source="api", max_samples=None):
    from procdetect.data import load_dataset_with_prompts
    rows = load_dataset_with_prompts(release_dir, prompt_source, dataset, generator)
    if max_samples is not None:
        rows = rows[:max_samples]
    return [DivergenceRecord(dataset, generator, row["id"], f"{dataset}:{generator}:{row['id']}", row["MGT"], row["prompt"], row["MGT_prompt"]) for row in rows]


def load_all_cells(config: dict[str, Any], *, smoke: bool = False) -> list[DivergenceRecord]:
    limit = min(int(config.get("max_samples", 1000)), 2) if smoke else int(config.get("max_samples", 1000))
    rows = []
    for dataset in config["datasets"]:
        for generator in config["generators"]:
            rows.extend(load_cell(Path(config["release_dir"]), dataset, generator, prompt_source=config.get("prompt_source", "api"), max_samples=limit))
    return rows
