from __future__ import annotations

import json
from procdetect.data import load_dataset_with_prompts, load_json

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Cell:
    dataset: str
    llm: str
    records: tuple[dict[str, Any], ...]


def load_cell(release: Path, dataset: str, llm: str, prompt_source: str, count: int) -> Cell:
    rows = load_dataset_with_prompts(release, prompt_source, dataset, llm, expected_records=count)[:count]
    return Cell(dataset, llm, tuple({**row, "sample_key": f"{dataset}:{row['id']}"} for row in rows))


def validate_release(release: Path, datasets, llms, prompt_source: str, count: int):
    return [load_cell(release, d, l, prompt_source, count) for d in datasets for l in llms]

