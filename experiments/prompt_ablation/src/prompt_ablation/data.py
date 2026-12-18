"""Strict ID-aligned loading for the main release."""

from __future__ import annotations

import json
from procdetect.data import load_dataset_with_prompts, load_json

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


WORD_RE = re.compile(r"\b[\w]+(?:['-][\w]+)?\b")


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


@dataclass(frozen=True)
class CellData:
    dataset: str
    llm: str
    records: tuple[dict[str, Any], ...]
    audit: dict[str, Any]


def dataset_inventory(release_dir: Path):
    return {"status": "complete", "files": [p.name for p in sorted(Path(release_dir).glob("*.json"))]}


def load_cell(release_dir: Path, *, dataset: str, llm: str, prompt_source: str, expected_records: int) -> CellData:
    rows = load_dataset_with_prompts(release_dir, prompt_source, dataset, llm, expected_records=expected_records)[:expected_records]
    records = tuple({**row, "sample_key": f"{dataset}:{row['id']}", "origin": "evaluation", "orig_id": row['id'], "target_word_count": word_count(row["HWT"]), "target_word_count_source": "recomputed_from_hwt"} for row in rows)
    return CellData(dataset, llm, records, {"records": len(rows), "fallback_word_count": len(rows), "fallback_source_id": len(rows), "origins": {"evaluation": len(rows)}})

