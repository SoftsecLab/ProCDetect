"""Atomic JSON result I/O and result settings validation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_npz(path: Path, **arrays: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".npz", dir=path.parent
    )
    os.close(descriptor)
    try:
        np.savez_compressed(temporary, **arrays)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_complete_result(
    path: Path,
    *,
    condition: str,
    dataset_name: str,
    expected_records: int,
    expected_settings: dict[str, Any],
) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    try:
        result = load_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(result, dict) or not isinstance(result.get("info"), dict):
        return False, "missing result info"
    info = result["info"]
    required = {
        "condition": condition,
        "dataset": dataset_name,
        **expected_settings,
    }
    conflicts = {
        key: (info.get(key), expected)
        for key, expected in required.items()
        if info.get(key) != expected
    }
    if conflicts:
        return False, f"settings conflict: {conflicts}"
    predictions = result.get("predictions")
    if not isinstance(predictions, dict):
        return False, "missing predictions"
    if any(
        not isinstance(predictions.get(field), list)
        or len(predictions[field]) != expected_records
        for field in ("HWT", "MGT")
    ):
        return False, "prediction count mismatch"
    raw_results = result.get("raw_results")
    if not isinstance(raw_results, list) or len(raw_results) != expected_records:
        return False, "raw result count mismatch"
    return True, "complete"
