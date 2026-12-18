# Adapted from https://github.com/ahans30/Binoculars (BSD-3-Clause).
"""Binoculars zero-shot detector."""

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

SUPPORTED_TORCH_DTYPES = ("bfloat16", "float16", "float32")


def resolve_torch_dtype(name: str):
    import torch

    if name not in SUPPORTED_TORCH_DTYPES:
        raise ValueError(
            f"torch_dtype must be one of {SUPPORTED_TORCH_DTYPES}, got {name!r}"
        )
    return getattr(torch, name)


def binoculars_scores(encodings, observer_logits, performer_logits):
    import torch
    import torch.nn.functional as F

    if observer_logits.shape != performer_logits.shape:
        raise ValueError(
            "observer and performer logits must have identical shapes, got "
            f"{tuple(observer_logits.shape)} and {tuple(performer_logits.shape)}"
        )
    labels = encodings["input_ids"][:, 1:]
    mask = encodings["attention_mask"][:, 1:].float()
    performer = performer_logits[:, :-1]
    observer = observer_logits[:, :-1]
    token_nll = F.cross_entropy(
        performer.transpose(1, 2), labels, reduction="none"
    )
    perplexity = (token_nll * mask).sum(1) / mask.sum(1)
    observer_probs = F.softmax(observer_logits, dim=-1)
    cross_entropy = -(
        observer_probs * F.log_softmax(performer_logits, dim=-1)
    ).sum(-1)
    full_mask = encodings["attention_mask"].float()
    cross_perplexity = (cross_entropy * full_mask).sum(1) / full_mask.sum(1)
    scores = perplexity / cross_perplexity
    if not torch.isfinite(scores).all():
        raise ValueError("Binoculars produced non-finite scores")
    return scores


@dataclass
class BinocularsConfig(CommonExperimentConfig):
    observer_model_name: str = "tiiuae/falcon-7b"
    performer_model_name: str = "tiiuae/falcon-7b-instruct"
    max_length: int = 512
    torch_dtype: str = "bfloat16"

    def validate(self) -> None:
        super().validate()
        if self.max_length <= 0:
            raise ValueError("max_length must be greater than zero")
        if self.torch_dtype not in SUPPORTED_TORCH_DTYPES:
            raise ValueError(
                f"torch_dtype must be one of {SUPPORTED_TORCH_DTYPES}, "
                f"got {self.torch_dtype!r}"
            )


def binoculars_config_from_mapping(
    raw: Mapping[str, Any], *, repo_root: str | Path
) -> BinocularsConfig:
    config = BinocularsConfig(
        **common_config_kwargs(
            raw, repo_root=repo_root, default_output="outputs/results/binoculars/main"
        ),
        observer_model_name=str(raw.get("observer_model_name", "tiiuae/falcon-7b")),
        performer_model_name=str(raw.get("performer_model_name", "tiiuae/falcon-7b-instruct")),
        max_length=int(raw.get("max_length", 512)),
        torch_dtype=str(raw.get("torch_dtype", "bfloat16")),
    )
    config.validate()
    return config


class BinocularsScorer:
    def __init__(self, config: BinocularsConfig, *, tokenizer=None, observer=None, performer=None, performer_tokenizer=None):
        config.validate()
        self.config = config
        registry = ModelRegistry.from_mapping(config.model_paths)
        self.tokenizer = tokenizer or load_tokenizer(config.observer_model_name, registry)
        from procdetect.utils.models import validate_shared_token_ids
        other = performer_tokenizer or load_tokenizer(config.performer_model_name, registry)
        validate_shared_token_ids(self.tokenizer, other)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        torch_dtype = resolve_torch_dtype(config.torch_dtype)
        self.observer = observer or load_causal_lm(
            config.observer_model_name,
            device=config.device,
            registry=registry,
            torch_dtype=torch_dtype,
        )
        self.performer = performer or load_causal_lm(
            config.performer_model_name,
            device=config.device,
            registry=registry,
            torch_dtype=torch_dtype,
        )

    def score_batch(self, texts: list[str], *, context: str) -> list[float]:
        import torch

        encoded = self.tokenizer(
            texts,
            padding="longest" if len(texts) > 1 else False,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        encoded = {key: value.to(self.config.device) for key, value in encoded.items()}
        with torch.inference_mode():
            observer_logits = self.observer(**encoded).logits
            performer_logits = self.performer(**encoded).logits
        return binoculars_scores(encoded, observer_logits, performer_logits).cpu().tolist()

    def run(self) -> list[Path]:
        seed_everything(self.config.seed)
        outputs = []
        for llm in self.config.llms:
            for dataset in self.config.datasets:
                dataset_name = f"{dataset}_{llm}"
                records = selected_records(self.config, dataset, llm)
                raw_results = []
                for start in tqdm(
                    range(0, len(records), self.config.batch_size),
                    desc=f"Binoculars {dataset_name}",
                ):
                    batch = records[start : start + self.config.batch_size]
                    hwt = self.score_batch(
                        [item["HWT"] for item in batch], context=f"{dataset_name} HWT"
                    )
                    mgt = self.score_batch(
                        [item["MGT"] for item in batch], context=f"{dataset_name} MGT"
                    )
                    raw_results.extend(
                        {
                            "id": item["id"],
                            "HWT": item["HWT"],
                            "HWT_crit": hwt[index],
                            "MGT": item["MGT"],
                            "MGT_crit": mgt[index],
                        }
                        for index, item in enumerate(batch)
                    )
                result = result_envelope(
                    name="binoculars_threshold",
                    dataset_name=dataset_name,
                    raw_results=raw_results,
                    info={
                        "observer_model": self.config.observer_model_name,
                        "performer_model": self.config.performer_model_name,
                        "torch_dtype": self.config.torch_dtype,
                        "max_length": self.config.max_length,
                        "truncation": True,
                        "seed": self.config.seed,
                    },
                    positive_class="HWT",
                    score_direction="higher_is_human",
                )
                outputs.append(write_result(self.config, "", dataset_name, result))
        return outputs


def run_binoculars(config: BinocularsConfig) -> list[Path]:
    return BinocularsScorer(config).run()
