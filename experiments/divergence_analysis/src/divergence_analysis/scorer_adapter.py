"""Adapter around alignment_ablation's shared-support Divergence scorer."""

from __future__ import annotations

import sys
from pathlib import Path

from alignment_ablation.scorer import AlignmentAblationScorer

from .records import DivergenceRecord, code_settings_key


class DivergenceScorer:
    def __init__(self, config):
        self.config = config
        self.scorer = AlignmentAblationScorer(config)

    def score(self, record, sampling_seed: int) -> list[DivergenceRecord]:
        result = self.scorer.score_divergence_conditions(
            record.text,
            record.reference_prompt,
            record.reconstructed_prompt,
            sampling_seed,
        )
        settings = {
            "code_settings_key": code_settings_key(),
            "model1": self.config.model1_name,
            "model2": self.config.model2_name,
            "num_samples": self.config.num_samples,
            "time_samples": self.config.time_samples,
            "seed": sampling_seed,
            "metric": "delta_d",
            "aggregation": "mean",
            "alignment_backend": self.config.backend,
        }
        output = []
        for condition, prompt_source in (
            ("text_only", "none"),
            ("reference_prompt", "reference"),
            ("reconstructed_prompt", "reconstructed"),
        ):
            values = result["conditions"][condition]
            output.append(DivergenceRecord(
                sample_key=record.sample_key,
                dataset=record.dataset,
                generator=record.generator,
                condition=condition,
                delta_d_values=tuple(values["delta_d_values"]),
                delta_d_mean=float(values["delta_d_mean"]),
                delta_d_std=float(values["delta_d_std"]),
                num_scored_positions=int(values["num_scored_positions"]),
                target_logprob_model1=float(values["target_logprob_model1"]),
                target_logprob_model2=float(values["target_logprob_model2"]),
                prompt_source=prompt_source,
                sampling_plan_hash=result["sampling_plan_hash"],
                settings=settings,
            ))
        if len({item.sampling_plan_hash for item in output}) != 1:
            raise RuntimeError("Divergence conditions did not share a sampling plan")
        return output
