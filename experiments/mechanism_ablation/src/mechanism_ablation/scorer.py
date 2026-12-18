from __future__ import annotations

import hashlib
from typing import Any

from .config import Config, ModelPair
from .core.revise import ReviseConfig, ReviseScorer


def stable_seed(base: int, *parts: Any) -> int:
    payload = "|".join(map(str, (base, *parts))).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


class MechanismScorer:
    def __init__(self, config: Config, pair: ModelPair, core=None):
        self.config, self.pair = config, pair
        self.core = core or ReviseScorer(ReviseConfig(
            model1_name=pair.model1, model2_name=pair.model2, device=config.device,
            num_samples=config.num_samples, time_samples=config.time_samples,
            alignment_mode=pair.alignment, model_paths=config.model_paths,
        ))

    def score_record(self, record: dict[str, Any], dataset: str, llm: str) -> dict[str, Any]:
        result = {"id": record["id"], "sample_key": record["sample_key"], "scores": {}, "mechanism": {}}
        result.update({k: record[k] for k in ("HWT", "MGT", "HWT_prompt", "MGT_prompt")})
        for side in ("HWT", "MGT"):
            prepared = self.core.prepare_text(record[side])
            scores, mechanism = self.core.score_all_conditions(
                prepared, record[f"{side}_prompt"],
                stable_seed(self.config.seed, dataset, llm, record["id"], side, "sampling"),
            )
            result["scores"][side] = scores
            result["mechanism"][side] = mechanism
        return result
