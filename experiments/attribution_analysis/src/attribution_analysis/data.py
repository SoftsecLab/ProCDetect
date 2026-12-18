"""Strictly validate and join full-method C2 results for Attribution."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from prompt_ablation.data import CellData, load_cell, dataset_inventory


def load_attribution_cell(
    *,
    release_dir: Path,
    full_method_result_dir: Path,
    dataset: str,
    generator: str,
    prompt_source: str,
    expected_records: int,
    expected_model1: str,
    expected_model2: str,
    num_samples: int,
    time_samples: int,
    seed: int,
    limit: int | None = None,
) -> tuple[CellData, list[dict[str, Any]], Path]:
    cell = load_cell(
        release_dir,
        dataset=dataset,
        llm=generator,
        prompt_source=prompt_source,
        expected_records=expected_records,
    )
    if limit is not None:
        if limit < 1 or limit > expected_records:
            raise ValueError("record limit must be within 1..expected_records")
        cell = CellData(cell.dataset, cell.llm, cell.records[:limit], cell.audit)

    result_path = full_method_result_dir / f"{dataset}_{generator}_result.json"  # upstream result
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load full-method result {result_path}: {exc}") from exc
    info = result.get("info", {})
    required = {
        "condition": "c2_reconstructed_prompt",
        "dataset": f"{dataset}_{generator}",
        "model1": expected_model1,
        "model2": expected_model2,
        "num_samples": num_samples,
        "time_samples": time_samples,
        "denominator_mode": "cross_entropy_log_abs_difference",
        "token_alignment_mode": "sampled_cross_vocab",
        "cross_vocab_backend": "optimized",
        "sampling_seed_mode": "per_record_common",
        "seed": seed,
    }
    conflicts = {key: (info.get(key), value) for key, value in required.items() if info.get(key) != value}
    if conflicts:
        raise ValueError(f"full-method settings mismatch in {result_path}: {conflicts}")
    if len(cell.records) != expected_records and limit is None:
        raise ValueError(f"input record count mismatch for {dataset}/{generator}")
    raw = result.get("raw_results")
    if not isinstance(raw, list) or len(raw) != expected_records:
        raise ValueError(f"full-method result count mismatch in {result_path}")

    by_id: dict[Any, dict[str, Any]] = {}
    for index, item in enumerate(raw):
        record_id = item.get("id")
        if record_id is None or record_id in by_id:
            raise ValueError(f"missing/duplicate full-method id at {result_path}:{index}")
        by_id[record_id] = item
    joined: list[dict[str, Any]] = []
    for record in cell.records:
        item = by_id.get(record["id"])
        if item is None or item.get("sample_key") != record["sample_key"]:
            raise ValueError(f"full-method IDs do not align for {record['sample_key']}")
        if item.get("HWT_prompt_used") != record["HWT_prompt"] or item.get("MGT_prompt_used") != record["MGT_prompt"]:
            raise ValueError(f"full-method prompt does not match current release for {record['sample_key']}")
        for field in ("HWT", "MGT", "source_id"):
            if item.get(field) != record.get(field):
                raise ValueError(
                    f"full-method {field} does not match current release for {record['sample_key']}"
                )
        hwt_score = item.get("HWT_crit")
        mgt_score = item.get("MGT_crit")
        if not isinstance(hwt_score, (int, float)) or not isinstance(mgt_score, (int, float)):
            raise ValueError(f"missing full-method scores for {record['sample_key']}")
        if not math.isfinite(float(hwt_score)) or not math.isfinite(float(mgt_score)):
            raise ValueError(f"non-finite full-method scores for {record['sample_key']}")
        joined.append(
            {
                "id": record["id"],
                "sample_key": record["sample_key"],
                "HWT": float(hwt_score),
                "MGT": float(mgt_score),
                "HWT_prompt_source_id": item.get("HWT_prompt_source_id"),
                "MGT_prompt_source_id": item.get("MGT_prompt_source_id"),
            }
        )
    return cell, joined, result_path
