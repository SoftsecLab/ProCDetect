"""Condition identifiers and deterministic seed helpers."""

from __future__ import annotations

import hashlib
from typing import Any

A0 = "a0_legacy_first_coupled"
A1 = "a1_first_independent_raw"
A2 = "a2_sequence_independent_raw"
A3 = "a3_sequence_independent_normalized"
A4 = "a4_first_independent_cached_raw"
A5 = "a5_both_text_only"
ALL_CONDITIONS = (A0, A1, A2, A3)
SUPPORTED_CONDITIONS = (*ALL_CONDITIONS, A4, A5)


def stable_seed(seed: int, *parts: Any) -> int:
    payload = ":".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")
