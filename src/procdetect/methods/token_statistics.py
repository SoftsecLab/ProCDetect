"""Likelihood, rank, log-rank, entropy, and LRR detector baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from tqdm import tqdm

from procdetect.utils.experiments import (
    CommonExperimentConfig,
    common_config_kwargs,
    result_envelope,
    seed_everything,
    selected_records,
    write_result,
)
from procdetect.utils.models import ModelRegistry, load_causal_lm, load_tokenizer

SUPPORTED_METHODS = ("likelihood", "rank", "logrank", "entropy", "lrr")
METHOD_METADATA = {
    "likelihood": ("MGT", "higher_is_machine"),
    "rank": ("HWT", "higher_is_human"),
    "logrank": ("HWT", "higher_is_human"),
    "entropy": ("HWT", "higher_is_human"),
    "lrr": ("HWT", "higher_is_human"),
}


def token_statistic_batch_scores(logits, labels, attention_mask=None) -> dict[str, list[float]]:
    """Compute all five per-sequence statistics from one batched forward pass."""
    import torch
    import torch.nn.functional as F

    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError(
            f"expected logits [B,T,V] aligned with labels [B,T], got "
            f"{tuple(logits.shape)} and {tuple(labels.shape)}"
        )
    if attention_mask is None:
        attention_mask = torch.ones_like(labels)
    if attention_mask.shape != labels.shape:
        raise ValueError("attention_mask must have the same shape as labels")
    mask = attention_mask.to(logits.device).float()
    counts = mask.sum(1)
    if (counts <= 0).any():
        raise ValueError("each sequence must contain at least one scored token")
    log_probs = F.log_softmax(logits, dim=-1)
    token_ll = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    ranks = (logits > logits.gather(-1, labels.unsqueeze(-1))).sum(-1).float() + 1
    log_ranks = torch.log(ranks)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    mean_ll = (token_ll * mask).sum(1) / counts
    mean_rank = (ranks * mask).sum(1) / counts
    mean_logrank = (log_ranks * mask).sum(1) / counts
    mean_entropy = (entropy * mask).sum(1) / counts
    return {
        "likelihood": mean_ll.cpu().tolist(),
        "rank": mean_rank.cpu().tolist(),
        "logrank": mean_logrank.cpu().tolist(),
        "entropy": mean_entropy.cpu().tolist(),
        "lrr": (mean_ll / mean_logrank.clamp_min(1e-12)).cpu().tolist(),
    }


def token_statistic_scores(logits, labels) -> dict[str, float]:
    if logits.shape[0] != 1:
        raise ValueError("token_statistic_scores is the single-sequence convenience API")
    return {
        method: values[0]
        for method, values in token_statistic_batch_scores(logits, labels).items()
    }


@dataclass
class TokenStatisticsConfig(CommonExperimentConfig):
    scoring_model_name: str = "EleutherAI/gpt-neo-2.7B"
    methods: list[str] | None = None

    def validate(self) -> None:
        super().validate()
        methods = self.methods or list(SUPPORTED_METHODS)
        unknown = sorted(set(methods) - set(SUPPORTED_METHODS))
        if unknown:
            raise ValueError(f"unsupported token-statistics methods: {unknown}")


def token_statistics_config_from_mapping(
    raw: Mapping[str, Any], *, repo_root: str | Path
) -> TokenStatisticsConfig:
    config = TokenStatisticsConfig(
        **common_config_kwargs(
            raw,
            repo_root=repo_root,
            default_output="outputs/results/token_statistics/main",
        ),
        scoring_model_name=str(raw.get("scoring_model_name", "EleutherAI/gpt-neo-2.7B")),
        methods=list(raw.get("methods") or SUPPORTED_METHODS),
    )
    config.validate()
    return config


class TokenStatisticsScorer:
    def __init__(self, config: TokenStatisticsConfig, *, tokenizer=None, model=None):
        config.validate()
        self.config = config
        registry = ModelRegistry.from_mapping(config.model_paths)
        self.tokenizer = tokenizer or load_tokenizer(config.scoring_model_name, registry)
        self.model = model or load_causal_lm(
            config.scoring_model_name, device=config.device, registry=registry
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError(
                    "the scoring tokenizer has neither a padding token nor an EOS "
                    "token that can be used for padding"
                )
            self.tokenizer.pad_token = self.tokenizer.eos_token
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def score_batch(self, texts: list[str], *, context: str) -> list[dict[str, float]]:
        import torch

        encoded = self.tokenizer(
            texts,
            padding=True,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        input_ids = encoded["input_ids"]
        limit = getattr(self.model.config, "max_position_embeddings", None)
        lengths = encoded["attention_mask"].sum(1)
        if limit and int(lengths.max()) > limit:
            raise ValueError(f"{context} has {int(lengths.max())} tokens, model limit is {limit}")
        encoded = {key: value.to(self.config.device) for key, value in encoded.items()}
        if int(lengths.min()) < 2:
            raise ValueError(f"{context} contains fewer than two tokens")
        with torch.inference_mode():
            logits = self.model(**encoded).logits[:, :-1]
        scores = token_statistic_batch_scores(
            logits,
            encoded["input_ids"][:, 1:],
            encoded["attention_mask"][:, 1:],
        )
        return [
            {method: scores[method][index] for method in scores}
            for index in range(len(texts))
        ]

    def run(self) -> list[Path]:
        seed_everything(self.config.seed)
        methods = self.config.methods or list(SUPPORTED_METHODS)
        outputs: list[Path] = []
        for llm in self.config.llms:
            for dataset in self.config.datasets:
                dataset_name = f"{dataset}_{llm}"
                records = selected_records(self.config, dataset, llm)
                by_method = {method: [] for method in methods}
                for start in tqdm(
                    range(0, len(records), self.config.batch_size),
                    desc=f"Token statistics {dataset_name}",
                ):
                    batch = records[start : start + self.config.batch_size]
                    scores = {}
                    for field in ("HWT", "MGT"):
                        scores[field] = self.score_batch(
                            [item[field] for item in batch],
                            context=(
                                f"{dataset_name} ids="
                                f"{[item['id'] for item in batch]!r} field={field}"
                            ),
                        )
                    for index, item in enumerate(batch):
                        for method in methods:
                            by_method[method].append(
                                {
                                    "id": item["id"],
                                    "HWT": item["HWT"],
                                    "HWT_crit": scores["HWT"][index][method],
                                    "MGT": item["MGT"],
                                    "MGT_crit": scores["MGT"][index][method],
                                }
                            )
                for method in methods:
                    positive_class, direction = METHOD_METADATA[method]
                    result = result_envelope(
                        name=f"{method}_threshold",
                        dataset_name=dataset_name,
                        raw_results=by_method[method],
                        info={
                            "scoring_model": self.config.scoring_model_name,
                            "seed": self.config.seed,
                        },
                        positive_class=positive_class,  # type: ignore[arg-type]
                        score_direction=direction,
                    )
                    outputs.append(write_result(self.config, method, dataset_name, result))
        return outputs


def run_token_statistics(config: TokenStatisticsConfig) -> list[Path]:
    return TokenStatisticsScorer(config).run()
