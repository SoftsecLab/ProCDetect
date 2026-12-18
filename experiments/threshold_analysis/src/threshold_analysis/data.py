"""Data loading and settings checks for Threshold."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


_WORD_PATTERN = re.compile(r"\b[\w]+(?:['-][\w]+)?\b")


def canonical_id(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def text_hash(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("HWT and MGT text fields must be strings")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(_WORD_PATTERN.findall(text))


def _finite_score(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context} is not numeric")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} is not numeric") from exc
    if not math.isfinite(score):
        raise ValueError(f"{context} is not finite")
    return score


@dataclass(frozen=True)
class ScoreCell:
    prompt_source: str
    dataset: str
    generator: str
    ids: tuple[str, ...]
    hwt_scores: np.ndarray
    mgt_scores: np.ndarray
    hwt_lengths: np.ndarray
    mgt_lengths: np.ndarray
    hwt_hashes: tuple[str, ...]
    mgt_hashes: tuple[str, ...]
    source_path: Path
    release_path: Path

    @property
    def size(self) -> int:
        return len(self.ids)


def _load_list(path):
    from procdetect.data import load_json
    rows = load_json(path)
    if not rows:
        raise ValueError(f"empty release: {path}")
    return rows


def _index_release_records(path: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(_load_list(path)):
        if "id" not in item:
            raise ValueError(f"release record {index} in {path} lacks id")
        item_id = canonical_id(item["id"])
        if item_id in indexed:
            raise ValueError(f"duplicate release id {item_id} in {path}")
        for field in ("HWT", "MGT"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"release record {item_id} has invalid {field}")
        indexed[item_id] = item
    return indexed


def load_score_cell(
    result_path: Path,
    release_path: Path,
    *,
    prompt_source: str,
    dataset: str,
    generator: str,
    expected_records: int | None = None,
    max_records: int | None = None,
) -> ScoreCell:
    """Load scores and verify alignment against the immutable release."""

    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid result JSON from {result_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"result root must be an object: {result_path}")
    info = payload.get("info", {})
    positive = payload.get("positive_class", info.get("positive_class", "HWT"))
    direction = payload.get("score_direction", info.get("score_direction", "higher_is_human"))
    if positive != "HWT" or direction != "higher_is_human":
        raise ValueError("threshold analysis requires Revise scores with higher_is_human polarity")
    raw_results = payload.get("raw_results")
    predictions = payload.get("predictions")
    if not isinstance(raw_results, list) or not raw_results:
        raise ValueError(f"raw_results must be a non-empty list: {result_path}")
    if not isinstance(predictions, dict):
        raise ValueError(f"predictions must be an object: {result_path}")
    pred_hwt = predictions.get("HWT")
    pred_mgt = predictions.get("MGT")
    if not isinstance(pred_hwt, list) or not isinstance(pred_mgt, list):
        raise ValueError(f"predictions.HWT/MGT must be lists: {result_path}")
    if len(raw_results) != len(pred_hwt) or len(raw_results) != len(pred_mgt):
        raise ValueError(f"raw_results and predictions lengths differ: {result_path}")
    if expected_records is not None and len(raw_results) < expected_records:
        raise ValueError(
            f"{result_path} has {len(raw_results)} records, expected at least {expected_records}"
        )

    release_index = _index_release_records(release_path)
    limit = len(raw_results) if max_records is None else min(max_records, len(raw_results))
    if limit < 1:
        raise ValueError("max_records must leave at least one record")
    ids: list[str] = []
    hwt_scores: list[float] = []
    mgt_scores: list[float] = []
    hwt_lengths: list[int] = []
    mgt_lengths: list[int] = []
    hwt_hashes: list[str] = []
    mgt_hashes: list[str] = []
    seen: set[str] = set()

    for index, item in enumerate(raw_results[:limit]):
        if not isinstance(item, dict) or "id" not in item:
            raise ValueError(f"raw_results[{index}] lacks id: {result_path}")
        item_id = canonical_id(item["id"])
        if item_id in seen:
            raise ValueError(f"duplicate result id {item_id}: {result_path}")
        seen.add(item_id)
        release_item = release_index.get(item_id)
        if release_item is None:
            raise ValueError(f"result id {item_id} is absent from {release_path}")
        for field in ("HWT", "MGT"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"raw_results[{index}] has invalid {field}: {result_path}")
            if text_hash(item[field]) != text_hash(release_item[field]):
                raise ValueError(
                    f"{field} text mismatch for id {item_id} between {result_path} and {release_path}"
                )
        hwt = _finite_score(item.get("HWT_crit"), f"raw_results[{index}].HWT_crit")
        mgt = _finite_score(item.get("MGT_crit"), f"raw_results[{index}].MGT_crit")
        stored_hwt = _finite_score(pred_hwt[index], f"predictions.HWT[{index}]")
        stored_mgt = _finite_score(pred_mgt[index], f"predictions.MGT[{index}]")
        if not np.isclose(hwt, stored_hwt, rtol=1e-10, atol=1e-12):
            raise ValueError(f"HWT prediction mismatch at id {item_id}: {result_path}")
        if not np.isclose(mgt, stored_mgt, rtol=1e-10, atol=1e-12):
            raise ValueError(f"MGT prediction mismatch at id {item_id}: {result_path}")
        ids.append(item_id)
        hwt_scores.append(hwt)
        mgt_scores.append(mgt)
        hwt_lengths.append(word_count(release_item["HWT"]))
        mgt_lengths.append(word_count(release_item["MGT"]))
        hwt_hashes.append(text_hash(release_item["HWT"]))
        mgt_hashes.append(text_hash(release_item["MGT"]))

    return ScoreCell(
        prompt_source=prompt_source,
        dataset=dataset,
        generator=generator,
        ids=tuple(ids),
        hwt_scores=np.asarray(hwt_scores, dtype=np.float64),
        mgt_scores=np.asarray(mgt_scores, dtype=np.float64),
        hwt_lengths=np.asarray(hwt_lengths, dtype=np.int32),
        mgt_lengths=np.asarray(mgt_lengths, dtype=np.int32),
        hwt_hashes=tuple(hwt_hashes),
        mgt_hashes=tuple(mgt_hashes),
        source_path=result_path,
        release_path=release_path,
    )


def assert_shared_records(reference: ScoreCell, candidate: ScoreCell) -> None:
    if reference.ids != candidate.ids:
        raise ValueError(f"record IDs differ: {reference.source_path} vs {candidate.source_path}")
    if reference.hwt_hashes != candidate.hwt_hashes or reference.mgt_hashes != candidate.mgt_hashes:
        raise ValueError(f"record texts differ: {reference.source_path} vs {candidate.source_path}")


def assert_shared_human_records(reference: ScoreCell, candidate: ScoreCell) -> None:
    """Validate paired identity across generators, where MGT text should differ."""

    if reference.dataset != candidate.dataset:
        raise ValueError("cross-generator pairing requires the same dataset")
    if reference.ids != candidate.ids or reference.hwt_hashes != candidate.hwt_hashes:
        raise ValueError(
            f"record IDs or HWT texts differ across generators: "
            f"{reference.source_path} vs {candidate.source_path}"
        )


def assert_equal_sizes(cells: Iterable[ScoreCell]) -> int:
    values = list(cells)
    if not values:
        raise ValueError("at least one score cell is required")
    sizes = {cell.size for cell in values}
    if len(sizes) != 1:
        raise ValueError(f"score cells have inconsistent sizes: {sorted(sizes)}")
    return sizes.pop()
