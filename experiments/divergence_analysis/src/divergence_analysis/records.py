"""Result records and schema helpers for Divergence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DivergenceRecord:
    sample_key: str
    dataset: str
    generator: str
    condition: str
    delta_d_values: tuple[float, ...]
    delta_d_mean: float
    delta_d_std: float
    num_scored_positions: int
    target_logprob_model1: float
    target_logprob_model2: float
    prompt_source: str
    sampling_plan_hash: str
    settings: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def code_settings_key() -> str:
    return "shared-support-delta-d-v1"


def write_records(path, rows):
    from procdetect.data import dump_json
    dump_json(path, rows)
