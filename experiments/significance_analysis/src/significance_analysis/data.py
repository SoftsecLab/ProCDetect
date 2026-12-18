"""ID-aligned, read-only loading and validation of detector result files."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import AnalysisConfig, MethodSpec, PositiveClass

CellKey = tuple[str, str]


@dataclass(frozen=True)
class ScoreCell:
    ids: tuple[str, ...]
    hwt: np.ndarray
    mgt: np.ndarray
    hwt_hashes: tuple[str, ...]
    mgt_hashes: tuple[str, ...]
    path: Path


@dataclass(frozen=True)
class AnalysisData:
    cells: dict[str, dict[CellKey, ScoreCell]]
    input_paths: tuple[Path, ...]


def canonical_id(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def text_hash(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("HWT and MGT text fields must be strings")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _finite(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context} is not numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} is not numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{context} is not finite")
    return result


def load_score_cell(path: Path, method: MethodSpec, sample_limit: int | None) -> ScoreCell:
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual_positive = payload.get("positive_class", payload.get("info", {}).get("positive_class"))
    if actual_positive is not None and actual_positive != method.positive_class:
        raise ValueError("method config and result positive_class differ")
    raw = payload.get("raw_results")
    predictions = payload.get("predictions")
    if not isinstance(raw, list) or not raw or not isinstance(predictions, dict):
        raise ValueError("result requires non-empty raw_results and predictions")
    pred_h = predictions.get("HWT")
    pred_m = predictions.get("MGT")
    if not isinstance(pred_h, list) or not isinstance(pred_m, list):
        raise ValueError("predictions.HWT/MGT must be lists")
    if len(raw) != len(pred_h) or len(raw) != len(pred_m):
        raise ValueError("raw_results and prediction lengths differ")

    indexed: dict[str, tuple[float, float, str, str]] = {}
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or "id" not in item:
            raise ValueError(f"raw_results[{index}] lacks id")
        item_id = canonical_id(item["id"])
        if item_id in indexed:
            raise ValueError(f"duplicate id {item_id}")
        hwt = _finite(item.get("HWT_crit"), f"raw_results[{index}].HWT_crit")
        mgt = _finite(item.get("MGT_crit"), f"raw_results[{index}].MGT_crit")
        if not np.isclose(hwt, _finite(pred_h[index], f"predictions.HWT[{index}]"), rtol=1e-10, atol=1e-12):
            raise ValueError(f"HWT prediction mismatch at id {item_id}")
        if not np.isclose(mgt, _finite(pred_m[index], f"predictions.MGT[{index}]"), rtol=1e-10, atol=1e-12):
            raise ValueError(f"MGT prediction mismatch at id {item_id}")
        indexed[item_id] = (hwt, mgt, text_hash(item.get("HWT")), text_hash(item.get("MGT")))

    ids = sorted(indexed)
    if sample_limit is not None:
        ids = ids[:sample_limit]
    return ScoreCell(
        ids=tuple(ids),
        hwt=np.asarray([indexed[item][0] for item in ids], dtype=np.float64),
        mgt=np.asarray([indexed[item][1] for item in ids], dtype=np.float64),
        hwt_hashes=tuple(indexed[item][2] for item in ids),
        mgt_hashes=tuple(indexed[item][3] for item in ids),
        path=path,
    )


def evaluation_scores(cell: ScoreCell, positive_class: PositiveClass) -> tuple[np.ndarray, np.ndarray]:
    """Return positive-class scores first while retaining paired ID positions."""
    return (cell.hwt, cell.mgt) if positive_class == "HWT" else (cell.mgt, cell.hwt)


def load_analysis_data(config: AnalysisConfig) -> tuple[AnalysisData | None, list[dict[str, str]]]:
    issues: list[dict[str, str]] = []
    cells: dict[str, dict[CellKey, ScoreCell]] = {method.name: {} for method in config.methods}
    paths: list[Path] = []
    for method in config.methods:
        for dataset in config.datasets:
            for llm in config.llms:
                path = method.result_dir / f"{dataset}_{llm}_result.json"
                if not path.is_file():
                    issues.append({"severity": "error", "path": str(path), "message": "missing result file"})
                    continue
                try:
                    cell = load_score_cell(path, method, config.sample_limit)
                except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                    issues.append({"severity": "error", "path": str(path), "message": str(exc)})
                    continue
                cells[method.name][(dataset, llm)] = cell
                paths.append(path)

    for dataset in config.datasets:
        for llm in config.llms:
            key = (dataset, llm)
            available = [(name, method_cells[key]) for name, method_cells in cells.items() if key in method_cells]
            if not available:
                continue
            reference_name, reference = available[0]
            for name, cell in available[1:]:
                if cell.ids != reference.ids:
                    issues.append({"severity": "error", "path": str(cell.path), "message": f"ID set/order differs from {reference_name} for {dataset}/{llm}"})
                elif cell.hwt_hashes != reference.hwt_hashes or cell.mgt_hashes != reference.mgt_hashes:
                    issues.append({"severity": "error", "path": str(cell.path), "message": f"text hashes differ from {reference_name} for {dataset}/{llm}"})

            release_path = config.release_dir / f"{dataset}_{llm}.json"
            if not release_path.is_file():
                issues.append({"severity": "error", "path": str(release_path), "message": "missing release file"})
            elif available:
                try:
                    release_raw = json.loads(release_path.read_text(encoding="utf-8"))
                    if not isinstance(release_raw, list):
                        raise ValueError("release root must be a list")
                    release_index = {
                        canonical_id(item["id"]): (text_hash(item.get("HWT")), text_hash(item.get("MGT")))
                        for item in release_raw
                    }
                    reference = available[0][1]
                    expected = {
                        item_id: (hwt_hash, mgt_hash)
                        for item_id, hwt_hash, mgt_hash in zip(
                            reference.ids, reference.hwt_hashes, reference.mgt_hashes
                        )
                    }
                    if any(release_index.get(item_id) != hashes for item_id, hashes in expected.items()):
                        raise ValueError("release IDs/texts differ from result raw_results")
                    paths.append(release_path)
                except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    issues.append({"severity": "error", "path": str(release_path), "message": str(exc)})

    # The same human record must remain identical across generators in a domain.
    first_method = config.reference_method
    for dataset in config.datasets:
        domain_cells = [cells[first_method].get((dataset, llm)) for llm in config.llms]
        if any(cell is None for cell in domain_cells):
            continue
        reference = domain_cells[0]
        assert reference is not None
        for llm, cell in zip(config.llms[1:], domain_cells[1:]):
            assert cell is not None
            if cell.ids != reference.ids or cell.hwt_hashes != reference.hwt_hashes:
                issues.append({"severity": "error", "path": str(cell.path), "message": f"HWT identity differs across generators for {dataset}/{llm}"})

    if issues:
        return None, issues
    return AnalysisData(cells=cells, input_paths=tuple(sorted(set(paths)))), []
