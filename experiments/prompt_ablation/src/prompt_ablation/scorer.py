"""Seven-condition scoring with prepared-text and repeated-prompt reuse."""

from __future__ import annotations

from typing import Any, Protocol

from .conditions import C0, mismatch_maps, prompts_for_record, stable_seed
from .config import ExperimentConfig
from .core.metrics import get_metrics
from .core.revise import ReviseConfig, ReviseScorer
from .data import CellData


class PreparedScorer(Protocol):
    def prepare_text(self, text: str): ...

    def score_same_m1_nll(self, prepared) -> float: ...

    def score_prepared_with_prompt(
        self, prepared, prompt: str, sampling_seed: int
    ) -> float: ...


def build_core_scorer(config: ExperimentConfig) -> ReviseScorer:
    scoring = config.scoring
    return ReviseScorer(
        ReviseConfig(
            model1_name=scoring.model1_name,
            model2_name=scoring.model2_name,
            device=scoring.device,
            num_samples=scoring.num_samples,
            time_samples=scoring.time_samples,
            denominator_mode=scoring.denominator_mode,
            model_paths=scoring.model_paths,
        )
    )


class PromptAblationScorer:
    def __init__(self, config: ExperimentConfig, core: PreparedScorer | None = None):
        self.config = config
        self.core = core or build_core_scorer(config)

    def _score_side(
        self,
        prepared,
        assignments: dict[str, dict[str, Any]],
        *,
        side: str,
        sampling_seed: int,
    ) -> dict[str, float]:
        scores = {C0: self.core.score_same_m1_nll(prepared)}
        prompt_cache: dict[str, float] = {}
        for condition in self.config.conditions:
            if condition == C0:
                continue
            prompt = assignments[condition][side].text
            if prompt is None:
                raise AssertionError(f"{condition}/{side} unexpectedly has no prompt")
            if prompt not in prompt_cache:
                prompt_cache[prompt] = self.core.score_prepared_with_prompt(
                    prepared, prompt, sampling_seed
                )
            scores[condition] = prompt_cache[prompt]
        return scores

    def score_cell(self, cell: CellData, settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
        records = list(cell.records)
        records_by_id = {item["id"]: item for item in records}
        mismatch = mismatch_maps(
            records, seed=self.config.seed, dataset=cell.dataset, llm=cell.llm
        )
        raw_by_condition = {condition: [] for condition in self.config.conditions}
        for record in records:
            assignments = prompts_for_record(
                record,
                records_by_id=records_by_id,
                mismatch=mismatch,
                domain=cell.dataset,
            )
            hwt_seed = stable_seed(
                self.config.seed, cell.dataset, cell.llm, record["id"], "HWT", "sampling"
            )
            mgt_seed = stable_seed(
                self.config.seed, cell.dataset, cell.llm, record["id"], "MGT", "sampling"
            )
            prepared_hwt = self.core.prepare_text(record["HWT"])
            prepared_mgt = self.core.prepare_text(record["MGT"])
            hwt_scores = self._score_side(
                prepared_hwt, assignments, side="HWT", sampling_seed=hwt_seed
            )
            mgt_scores = self._score_side(
                prepared_mgt, assignments, side="MGT", sampling_seed=mgt_seed
            )
            for condition in self.config.conditions:
                hwt_prompt = assignments[condition]["HWT"]
                mgt_prompt = assignments[condition]["MGT"]
                raw_by_condition[condition].append(
                    {
                        "id": record["id"],
                        "sample_key": record["sample_key"],
                        "origin": record["origin"],
                        "orig_id": record["orig_id"],
                        "source_id": record.get("source_id"),
                        "HWT": record["HWT"],
                        "MGT": record["MGT"],
                        "HWT_crit": hwt_scores[condition],
                        "MGT_crit": mgt_scores[condition],
                        "HWT_prompt_used": hwt_prompt.text,
                        "MGT_prompt_used": mgt_prompt.text,
                        "HWT_prompt_source_id": hwt_prompt.source_id,
                        "MGT_prompt_source_id": mgt_prompt.source_id,
                        "target_word_count": record["target_word_count"],
                        "target_word_count_source": record["target_word_count_source"],
                        "sampling_seed_hwt": hwt_seed,
                        "sampling_seed_mgt": mgt_seed,
                    }
                )
        dataset_name = f"{cell.dataset}_{cell.llm}"
        results: dict[str, dict[str, Any]] = {}
        for condition, raw_results in raw_by_condition.items():
            predictions = {
                "HWT": [item["HWT_crit"] for item in raw_results],
                "MGT": [item["MGT_crit"] for item in raw_results],
            }
            metrics = get_metrics(predictions["HWT"], predictions["MGT"])
            results[condition] = {
                "name": "prompt_ablation_procdetect",
                "info": {
                    "condition": condition,
                    "dataset": dataset_name,
                    "domain": cell.dataset,
                    "llm": cell.llm,
                    "text_num": len(raw_results),
                    **settings,
                },
                "predictions": predictions,
                "raw_results": raw_results,
                **metrics,
            }
        return results
