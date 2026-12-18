"""Dataset and read-only reference-result handling for Formula."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


OLD_CONDITION_MAP = {
    "baseline": "no_correction",
    "n_only_log": "delta_n_only",
    "d_only_log": "delta_d_only",
    "product_log": "delta_n_delta_d",
}


def load_formula_cell(release_dir, dataset, generator, prompt_source, count):
    from procdetect.data import load_dataset_with_prompts
    rows = load_dataset_with_prompts(release_dir, prompt_source, dataset, generator, expected_records=count)[:count]
    return [{**row, "sample_key": f"{dataset}:{row['id']}"} for row in rows]


def load_existing_mechanism_cell(result_dir: Path, dataset: str, generator: str, expected_records: int) -> list[dict[str, Any]]:
    path = result_dir / "p1_falcon3i_to_llama3i" / f"{dataset}_{generator}_result.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    info = value.get("info", {})
    if info.get("dataset") != dataset or info.get("llm") != generator:
        raise ValueError(f"old result metadata mismatch for {dataset}/{generator}")
    if info.get("pair", {}).get("id") != "p1_falcon3i_to_llama3i":
        raise ValueError("old result is not the P1 Falcon3I-to-Llama3I result")
    raw = value.get("raw_results", [])
    if len(raw) != expected_records:
        raise ValueError(f"old result record count mismatch: {path}")
    conditions = value.get("conditions", {})
    missing = [name for name in OLD_CONDITION_MAP.values() if name not in conditions]
    if missing:
        raise ValueError(f"old result missing conditions {missing}: {path}")
    predictions = {name: conditions[name]["predictions"] for name in OLD_CONDITION_MAP.values()}
    for condition, prediction in predictions.items():
        if len(prediction.get("HWT", [])) != expected_records or len(prediction.get("MGT", [])) != expected_records:
            raise ValueError(f"old result prediction count mismatch for {condition}: {path}")
    records = []
    seen = set()
    for index, item in enumerate(raw):
        record_id = item.get("id")
        sample_key = item.get("sample_key", f"{dataset}:{record_id}")
        if record_id in seen:
            raise ValueError(f"duplicate old result id {record_id}: {path}")
        seen.add(record_id)
        scores = {side: {variant: float(predictions[old_name][side][index]) for variant, old_name in OLD_CONDITION_MAP.items()} for side in ("HWT", "MGT")}
        records.append({"id": record_id, "sample_key": sample_key, "scores": scores})
    return records


def load_new_extension_cell(extension_dir: Path, dataset: str, generator: str, expected_records: int) -> list[dict[str, Any]]:
    path = extension_dir / f"{dataset}_{generator}_result.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("info", {}).get("experiment") != "formula_formula_ablation_extension_v1":
        raise ValueError(f"unexpected extension experiment in {path}")
    raw = value.get("raw_results", [])
    if len(raw) != expected_records:
        raise ValueError(f"new result record count mismatch: {path}")
    required = {"sum_log", "max_log", "product_linear", "product_sqrt"}
    records = []
    seen = set()
    for item in raw:
        record_id = item.get("id")
        if record_id in seen:
            raise ValueError(f"duplicate new result id {record_id}: {path}")
        seen.add(record_id)
        for side in ("HWT", "MGT"):
            actual = set(item.get("scores", {}).get(side, {}))
            if actual != required:
                raise ValueError(f"new result condition mismatch in {path}: {actual}")
        records.append(item)
    return records


def join_reference_and_extension(old_records: list[dict[str, Any]], new_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old_by_key = {item["sample_key"]: item for item in old_records}
    new_by_key = {item["sample_key"]: item for item in new_records}
    if len(old_by_key) != len(old_records) or len(new_by_key) != len(new_records):
        raise ValueError("reference or extension contains duplicate sample keys")
    if set(old_by_key) != set(new_by_key):
        raise ValueError("sample-key mismatch between reference and extension")
    joined = []
    for old in old_records:
        new = new_by_key[old["sample_key"]]
        joined.append({"id": old["id"], "sample_key": old["sample_key"], "scores": {side: {**old["scores"][side], **new["scores"][side]} for side in ("HWT", "MGT")}})
    return joined
