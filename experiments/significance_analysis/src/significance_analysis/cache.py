"""Fingerprints and resumable cache helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np


ALGORITHM_VERSION = "paired_cluster_bootstrap_v1"


def settings_key(value):
    return json.dumps(value, sort_keys=True, default=str)


def cached_npz(path: Path, expected_settings_key: str, compute: Callable[[], dict[str, np.ndarray]], *, overwrite: bool) -> dict[str, np.ndarray]:
    if path.is_file() and not overwrite:
        with np.load(path, allow_pickle=False) as payload:
            stored = str(payload["__settings_key__"].item())
            if stored != expected_settings_key:
                raise ValueError(f"cache settings_key mismatch: {path}; use --overwrite")
            return {key: payload[key] for key in payload.files if key != "__settings_key__"}
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, __settings_key__=np.asarray(expected_settings_key), **result)
    temporary.replace(path)
    return result

