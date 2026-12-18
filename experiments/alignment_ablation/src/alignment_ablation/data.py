"""Strict ID-aligned release loading."""

from __future__ import annotations

import json
from procdetect.data import load_dataset_with_prompts, load_json

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CellData:
    dataset: str
    llm: str
    records: tuple[dict[str, Any], ...]
    audit: dict[str, Any]


def dataset_inventory(release_dir: Path):
    return {"status": "complete", "files": [p.name for p in sorted(Path(release_dir).glob("*.json"))]}


def load_cell(release_dir: Path, dataset: str, llm: str, prompt_source: str, expected: int) -> CellData:
    rows = load_dataset_with_prompts(release_dir, prompt_source, dataset, llm, expected_records=expected)[:expected]
    return CellData(dataset, llm, tuple({**row, "sample_key": f"{dataset}:{row['id']}"} for row in rows), {"records": len(rows)})


