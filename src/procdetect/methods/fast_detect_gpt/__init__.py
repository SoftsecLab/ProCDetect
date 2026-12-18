# Copyright (c) Guangsheng Bao.
#
# Portions of this module are adapted from the MIT-licensed Fast-DetectGPT
# implementation: https://github.com/baoguangsheng/fast-detect-gpt
"""Fast-DetectGPT scoring for ProCDetect dataset releases."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from tqdm import tqdm

from procdetect.data import dump_json, load_dataset
from procdetect.utils.experiments import resolve_device
from procdetect.evaluation.metrics import get_metrics
from procdetect.utils.models import ModelRegistry, load_causal_lm, load_tokenizer

MONTE_CARLO = "monte_carlo"
ANALYTIC = "analytic"
SUPPORTED_DISCREPANCY_MODES = (MONTE_CARLO, ANALYTIC)


@dataclass
class FastDetectConfig:
    data_dir: Path
    output_dir: Path
    datasets: list[str]
    llms: list[str]
    sampling_model_name: str
    scoring_model_name: str
    device: str = "cuda:0"
    text_num: int = 200
    seed: int = 511
    discrepancy_mode: str = MONTE_CARLO
    monte_carlo_samples: int = 10_000
    model_paths: dict[str, str] | None = None

    def validate(self) -> None:
        if not self.datasets:
            raise ValueError("datasets must not be empty")
        if not self.llms:
            raise ValueError("llms must not be empty")
        if not self.sampling_model_name:
            raise ValueError("sampling_model_name must not be empty")
        if not self.scoring_model_name:
            raise ValueError("scoring_model_name must not be empty")
        if self.text_num <= 0:
            raise ValueError("text_num must be greater than zero")
        if self.discrepancy_mode not in SUPPORTED_DISCREPANCY_MODES:
            raise ValueError(
                "discrepancy_mode must be one of "
                f"{SUPPORTED_DISCREPANCY_MODES}, got {self.discrepancy_mode!r}"
            )
        if self.monte_carlo_samples < 2:
            raise ValueError("monte_carlo_samples must be at least 2")


def fast_detect_config_from_mapping(
    raw: Mapping[str, Any], *, repo_root: str | Path
) -> FastDetectConfig:
    """Build and validate a config from a YAML-compatible mapping."""
    root = Path(repo_root)
    config = FastDetectConfig(
        data_dir=root / raw.get("data_dir", "datasets"),
        output_dir=root / raw.get("output_dir", "outputs/results/fast_detect"),
        datasets=list(raw["datasets"]),
        llms=list(raw["llms"]),
        sampling_model_name=str(raw["sampling_model_name"]),
        scoring_model_name=str(raw["scoring_model_name"]),
        device=resolve_device(raw.get("device", "cuda:0")),
        text_num=int(raw.get("text_num", 200)),
        seed=int(raw.get("seed", 511)),
        discrepancy_mode=str(raw.get("discrepancy_mode", MONTE_CARLO)),
        monte_carlo_samples=int(raw.get("monte_carlo_samples", 10_000)),
        model_paths=dict(raw.get("model_paths") or {}),
    )
    config.validate()
    return config


def _validate_discrepancy_inputs(logits_ref, logits_score, labels) -> int:
    import torch

    if logits_ref.ndim != 3 or logits_score.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            "expected logits_ref/logits_score with 3 dimensions and labels "
            f"with 2 dimensions, got {logits_ref.shape}, {logits_score.shape}, "
            f"{labels.shape}"
        )
    if logits_ref.shape[0] != 1 or logits_score.shape[0] != 1 or labels.shape[0] != 1:
        raise ValueError("Fast-DetectGPT currently requires batch size 1")
    if logits_ref.shape[:2] != logits_score.shape[:2]:
        raise ValueError(
            "sampling and scoring logits have incompatible sequence shapes: "
            f"{logits_ref.shape[:2]} != {logits_score.shape[:2]}"
        )
    if logits_score.shape[1] != labels.shape[1]:
        raise ValueError(
            "logit/label sequence length mismatch: "
            f"logits={logits_score.shape[1]} labels={labels.shape[1]}"
        )

    vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
    if vocab_size <= 0:
        raise ValueError("model vocabulary must not be empty")
    if labels.numel() and (
        torch.min(labels).item() < 0 or torch.max(labels).item() >= vocab_size
    ):
        raise ValueError(
            "a label token id falls outside the shared effective vocabulary "
            f"(size={vocab_size})"
        )
    return vocab_size


def _crop_shared_vocabulary(logits_ref, logits_score, labels):
    vocab_size = _validate_discrepancy_inputs(logits_ref, logits_score, labels)
    return logits_ref[..., :vocab_size], logits_score[..., :vocab_size]


def get_likelihood(logits, labels):
    """Return sequence-average log likelihood for one or many label samples."""
    import torch

    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    log_probs = torch.log_softmax(logits, dim=-1)
    return log_probs.gather(dim=-1, index=labels).mean(dim=1)


def get_sampling_discrepancy(
    logits_ref, logits_score, labels, *, num_samples: int = 10_000
) -> float:
    """Estimate conditional probability curvature through token sampling."""
    import torch

    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")
    logits_ref, logits_score = _crop_shared_vocabulary(
        logits_ref, logits_score, labels
    )
    reference_distribution = torch.distributions.Categorical(logits=logits_ref)
    samples = reference_distribution.sample([num_samples]).permute(1, 2, 0)
    log_likelihood_x = get_likelihood(logits_score, labels)
    sampled_likelihoods = get_likelihood(logits_score, samples)
    sampled_mean = sampled_likelihoods.mean(dim=-1)
    sampled_std = sampled_likelihoods.std(dim=-1)
    discrepancy = (
        log_likelihood_x.squeeze(-1) - sampled_mean
    ) / sampled_std
    return float(discrepancy.item())


def get_sampling_discrepancy_analytic(logits_ref, logits_score, labels) -> float:
    """Compute conditional probability curvature analytically."""
    import torch

    logits_ref, logits_score = _crop_shared_vocabulary(
        logits_ref, logits_score, labels
    )
    labels = labels.unsqueeze(-1)
    log_probs_score = torch.log_softmax(logits_score, dim=-1)
    probs_ref = torch.softmax(logits_ref, dim=-1)
    log_likelihood = log_probs_score.gather(dim=-1, index=labels).squeeze(-1)
    mean_ref = (probs_ref * log_probs_score).sum(dim=-1)
    variance_ref = (
        probs_ref * torch.square(log_probs_score)
    ).sum(dim=-1) - torch.square(mean_ref)
    # Floating-point roundoff can make a theoretically non-negative variance
    # very slightly negative.
    variance_ref = variance_ref.clamp_min(0)
    discrepancy = (
        log_likelihood.sum(dim=-1) - mean_ref.sum(dim=-1)
    ) / variance_ref.sum(dim=-1).sqrt()
    return float(discrepancy.mean().item())


class FastDetectScorer:
    def __init__(
        self,
        config: FastDetectConfig,
        *,
        tokenizer_loader: Callable[..., Any] = load_tokenizer,
        model_loader: Callable[..., Any] = load_causal_lm,
    ):
        config.validate()
        self.config = config
        self.registry = ModelRegistry.from_mapping(config.model_paths)

        self.scoring_tokenizer = tokenizer_loader(
            config.scoring_model_name, registry=self.registry
        )
        self.scoring_model = model_loader(
            config.scoring_model_name,
            device=config.device,
            registry=self.registry,
        )
        if config.sampling_model_name == config.scoring_model_name:
            self.sampling_tokenizer = self.scoring_tokenizer
            self.sampling_model = self.scoring_model
        else:
            self.sampling_tokenizer = tokenizer_loader(
                config.sampling_model_name, registry=self.registry
            )
            from procdetect.utils.models import validate_shared_token_ids
            validate_shared_token_ids(self.scoring_tokenizer, self.sampling_tokenizer)
            self.sampling_model = model_loader(
                config.sampling_model_name,
                device=config.device,
                registry=self.registry,
            )

    @staticmethod
    def _usable_context_limit(tokenizer, model) -> int | None:
        candidates = []
        tokenizer_limit = getattr(tokenizer, "model_max_length", None)
        model_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        for value in (tokenizer_limit, model_limit):
            if isinstance(value, int) and 1 < value < 1_000_000:
                candidates.append(value)
        return min(candidates) if candidates else None

    @staticmethod
    def _tokenize(tokenizer, text: str):
        return tokenizer(
            text,
            return_tensors="pt",
            return_token_type_ids=False,
        )

    def _validate_context_length(
        self, token_count: int, *, dataset_name: str, record_id: Any, field: str
    ) -> None:
        limits = [
            self._usable_context_limit(self.scoring_tokenizer, self.scoring_model),
            self._usable_context_limit(self.sampling_tokenizer, self.sampling_model),
        ]
        active_limits = [limit for limit in limits if limit is not None]
        if active_limits and token_count > min(active_limits):
            raise ValueError(
                f"{dataset_name} id={record_id!r} field={field} contains "
                f"{token_count} tokens, exceeding model context limit "
                f"{min(active_limits)}; Fast-DetectGPT does not truncate inputs"
            )

    def _criterion(self, logits_ref, logits_score, labels) -> float:
        if self.config.discrepancy_mode == ANALYTIC:
            return get_sampling_discrepancy_analytic(
                logits_ref, logits_score, labels
            )
        return get_sampling_discrepancy(
            logits_ref,
            logits_score,
            labels,
            num_samples=self.config.monte_carlo_samples,
        )

    def score_text(
        self, text: str, *, dataset_name: str, record_id: Any, field: str
    ) -> float:
        import torch

        context = f"{dataset_name} id={record_id!r} field={field}"
        scoring_inputs = self._tokenize(self.scoring_tokenizer, text)
        token_count = int(scoring_inputs.input_ids.shape[1])
        if token_count < 2:
            raise ValueError(
                f"{context} must contain at least two scoring-model tokens"
            )
        self._validate_context_length(
            token_count,
            dataset_name=dataset_name,
            record_id=record_id,
            field=field,
        )
        scoring_inputs = scoring_inputs.to(self.config.device)
        labels = scoring_inputs.input_ids[:, 1:]

        with torch.inference_mode():
            logits_score = self.scoring_model(**scoring_inputs).logits[:, :-1]
            if self.sampling_model is self.scoring_model:
                logits_ref = logits_score
            else:
                sampling_inputs = self._tokenize(self.sampling_tokenizer, text)
                sampling_ids = sampling_inputs.input_ids
                scoring_ids = scoring_inputs.input_ids.detach().cpu()
                if sampling_ids.shape != scoring_ids.shape or not torch.equal(
                    sampling_ids.cpu(), scoring_ids
                ):
                    raise ValueError(
                        f"{context} has incompatible sampling/scoring tokenizers; "
                        "Fast-DetectGPT requires identical token IDs"
                    )
                sampling_inputs = sampling_inputs.to(self.config.device)
                logits_ref = self.sampling_model(**sampling_inputs).logits[:, :-1]

            try:
                score = self._criterion(logits_ref, logits_score, labels)
            except ValueError as exc:
                raise ValueError(f"{context}: {exc}") from exc

        if not math.isfinite(score):
            raise ValueError(f"{context} produced a non-finite discrepancy score")
        return score

    @staticmethod
    def _seed_everything(seed: int) -> None:
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def process_records(
        self, records: list[dict[str, Any]], dataset_name: str
    ) -> dict[str, Any]:
        self._seed_everything(self.config.seed)
        raw_results = []
        text_num = min(self.config.text_num, len(records))
        progress = tqdm(
            records[:text_num],
            desc=f"Fast-DetectGPT {dataset_name} [{self.config.discrepancy_mode}]",
            total=text_num,
            unit="record",
            dynamic_ncols=True,
        )
        for item in progress:
            record_id = item.get("id")
            for field in ("HWT", "MGT"):
                if not isinstance(item.get(field), str) or not item[field]:
                    raise ValueError(
                        f"{dataset_name} id={record_id!r} has missing or empty {field}"
                    )
            raw_results.append(
                {
                    "id": record_id,
                    "HWT": item["HWT"],
                    "HWT_crit": self.score_text(
                        item["HWT"],
                        dataset_name=dataset_name,
                        record_id=record_id,
                        field="HWT",
                    ),
                    "MGT": item["MGT"],
                    "MGT_crit": self.score_text(
                        item["MGT"],
                        dataset_name=dataset_name,
                        record_id=record_id,
                        field="MGT",
                    ),
                }
            )

        predictions = {
            "HWT": [item["HWT_crit"] for item in raw_results],
            "MGT": [item["MGT_crit"] for item in raw_results],
        }
        fpr, tpr, roc_auc, precision, recall, pr_auc, threshold, f1 = get_metrics(
            predictions["HWT"],
            predictions["MGT"],
            positive_class="MGT",
        )
        mode_name = (
            "sampling_discrepancy_analytic"
            if self.config.discrepancy_mode == ANALYTIC
            else "sampling_discrepancy"
        )
        return {
            "name": f"fast_detect_{mode_name}_threshold",
            "info": {
                "dataset": dataset_name,
                "text_num": text_num,
                "sampling_model": self.config.sampling_model_name,
                "scoring_model": self.config.scoring_model_name,
                "discrepancy_mode": self.config.discrepancy_mode,
                "monte_carlo_samples": (
                    self.config.monte_carlo_samples
                    if self.config.discrepancy_mode == MONTE_CARLO
                    else None
                ),
                "seed": self.config.seed,
                "positive_class": "MGT",
                "score_direction": "higher_is_machine",
            },
            "predictions": predictions,
            "raw_results": raw_results,
            "metrics": {"roc_auc": roc_auc, "fpr": fpr, "tpr": tpr},
            "pr_metrics": {
                "pr_auc": pr_auc,
                "precision": precision,
                "recall": recall,
            },
            "threshold": {"threshold": threshold, "f1": f1},
            "loss": 1 - pr_auc,
        }

    def run(self) -> list[Path]:
        output_paths = []
        for llm in self.config.llms:
            for dataset in self.config.datasets:
                dataset_name = f"{dataset}_{llm}"
                records = load_dataset(self.config.data_dir, dataset, llm)
                result = self.process_records(records, dataset_name)
                output_path = self.config.output_dir / f"{dataset_name}_result.json"
                dump_json(output_path, result)  # type: ignore[arg-type]
                output_paths.append(output_path)
        return output_paths


def run_fast_detect(config: FastDetectConfig) -> list[Path]:
    return FastDetectScorer(config).run()
