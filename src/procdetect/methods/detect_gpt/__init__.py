# Copyright (c) 2023 Eric Mitchell
# Adapted from the MIT-licensed DetectGPT implementation:
# https://github.com/eric-mitchell/detect-gpt
"""Shared T5 perturbations for DetectGPT and NPR."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from tqdm import tqdm

from procdetect.data import dump_json, load_json
from procdetect.utils.experiments import (
    CommonExperimentConfig,
    common_config_kwargs,
    result_envelope,
    seed_everything,
    selected_records,
    write_result,
)
from procdetect.utils.models import (
    ModelRegistry,
    load_causal_lm,
    load_seq2seq_lm,
    load_tokenizer,
)

SUPPORTED_METHODS = ("detect_gpt", "npr")
_EXTRA_ID = re.compile(r"<extra_id_(\d+)>")


@dataclass
class PerturbationConfig(CommonExperimentConfig):
    artifact_dir: Path = Path("outputs/artifacts/perturbations/main")
    mask_model_name: str = "google-t5/t5-base"
    scoring_model_name: str = "EleutherAI/gpt-neo-2.7B"
    methods: list[str] | None = None
    overwrite_artifacts: bool = False
    n_perturbations: int = 10
    pct_words_masked: float = 0.3
    span_length: int = 2
    mask_top_p: float = 1.0
    max_retries: int = 5
    max_length: int = 512
    perturb_batch_size: int = 1
    score_batch_size: int = 1

    def validate(self) -> None:
        super().validate()
        if sorted(set(self.methods or SUPPORTED_METHODS) - set(SUPPORTED_METHODS)):
            raise ValueError("methods must contain only detect_gpt and/or npr")
        if self.n_perturbations <= 0 or self.span_length <= 0 or self.max_retries <= 0:
            raise ValueError("perturbation counts, span_length, and max_retries must be positive")
        if self.perturb_batch_size <= 0 or self.score_batch_size <= 0:
            raise ValueError("perturb_batch_size and score_batch_size must be positive")
        if not 0 < self.pct_words_masked < 1:
            raise ValueError("pct_words_masked must be between zero and one")


def perturbation_config_from_mapping(
    raw: Mapping[str, Any], *, repo_root: str | Path
) -> PerturbationConfig:
    root = Path(repo_root)
    config = PerturbationConfig(
        **common_config_kwargs(
            raw, repo_root=root, default_output="outputs/results/perturbation/main"
        ),
        artifact_dir=root
        / raw.get("artifact_dir", "outputs/artifacts/perturbations/main"),
        mask_model_name=str(raw.get("mask_model_name", "google-t5/t5-base")),
        scoring_model_name=str(raw.get("scoring_model_name", "EleutherAI/gpt-neo-2.7B")),
        methods=list(raw.get("methods") or SUPPORTED_METHODS),
        overwrite_artifacts=bool(raw.get("overwrite_artifacts", False)),
        n_perturbations=int(raw.get("n_perturbations", 10)),
        pct_words_masked=float(raw.get("pct_words_masked", 0.3)),
        span_length=int(raw.get("span_length", 2)),
        mask_top_p=float(raw.get("mask_top_p", 1.0)),
        max_retries=int(raw.get("max_retries", 5)),
        max_length=int(raw.get("max_length", 512)),
        perturb_batch_size=int(
            raw.get("perturb_batch_size", raw.get("batch_size", 1))
        ),
        score_batch_size=int(raw.get("score_batch_size", raw.get("batch_size", 1))),
    )
    config.validate()
    return config


def mask_text(text: str, *, pct: float, span_length: int, rng) -> tuple[str, int]:
    words = text.split()
    if len(words) <= span_length + 2:
        raise ValueError("text is too short to perturb")
    buffer_size = 1
    target = min(int(pct * len(words) / (span_length + 2 * buffer_size)), 27)
    target = max(target, 1)
    masked = list(words)
    spans: list[tuple[int, int]] = []
    attempts = 0
    while len(spans) < target and attempts < len(words) * 20:
        attempts += 1
        start = int(rng.integers(0, len(words) - span_length + 1))
        end = start + span_length
        overlaps = any(
            start < other_end + buffer_size and end > other_start - buffer_size
            for other_start, other_end in spans
        )
        if overlaps:
            continue
        spans.append((start, end))
    if not spans:
        raise ValueError("could not select a perturbation span")
    for sentinel, (start, end) in reversed(list(enumerate(sorted(spans)))):
        masked[start:end] = [f"<extra_id_{sentinel}>"]
    return " ".join(masked), len(spans)


def apply_fills(masked: str, generated: str, expected: int) -> str:
    parts = _EXTRA_ID.split(generated)
    fills: dict[int, str] = {}
    for index in range(1, len(parts), 2):
        fills[int(parts[index])] = parts[index + 1].strip()
    result = masked
    for sentinel in range(expected):
        fill = fills.get(sentinel)
        if not fill:
            return ""
        result = result.replace(f"<extra_id_{sentinel}>", fill)
    return result.strip()


def likelihood_and_logrank_batch(
    logits, labels, attention_mask=None
) -> list[tuple[float, float]]:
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
    token_likelihood = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    target = logits.gather(-1, labels.unsqueeze(-1))
    ranks = (logits > target).sum(-1).float() + 1
    likelihood = (token_likelihood * mask).sum(1) / counts
    logrank = (torch.log(ranks) * mask).sum(1) / counts
    return list(zip(likelihood.cpu().tolist(), logrank.cpu().tolist()))


def likelihood_and_logrank(logits, labels) -> tuple[float, float]:
    if logits.shape[0] != 1:
        raise ValueError("likelihood_and_logrank is the single-sequence convenience API")
    return likelihood_and_logrank_batch(logits, labels)[0]


def detect_gpt_score(original_ll: float, perturbed_ll: list[float]) -> float:
    std = float(np.std(perturbed_ll))
    return (original_ll - float(np.mean(perturbed_ll))) / (std if std > 0 else 1.0)


def npr_score(original_logrank: float, perturbed_logranks: list[float]) -> float:
    if original_logrank <= 0:
        raise ValueError("NPR original log-rank must be positive")
    return float(np.mean(perturbed_logranks)) / original_logrank


class PerturbationScorer:
    def __init__(
        self,
        config: PerturbationConfig,
        *,
        mask_tokenizer=None,
        mask_model=None,
        scoring_tokenizer=None,
        scoring_model=None,
    ):
        config.validate()
        self.config = config
        registry = ModelRegistry.from_mapping(config.model_paths)
        self.mask_tokenizer = mask_tokenizer or load_tokenizer(config.mask_model_name, registry)
        self.mask_model = mask_model or load_seq2seq_lm(
            config.mask_model_name, device=config.device, registry=registry
        )
        self.scoring_tokenizer = scoring_tokenizer or load_tokenizer(
            config.scoring_model_name, registry
        )
        self.scoring_model = scoring_model or load_causal_lm(
            config.scoring_model_name, device=config.device, registry=registry
        )
        if self.scoring_tokenizer.pad_token_id is None:
            if self.scoring_tokenizer.eos_token_id is None:
                raise ValueError(
                    "the scoring tokenizer has neither a padding token nor an EOS "
                    "token that can be used for padding"
                )
            self.scoring_tokenizer.pad_token = self.scoring_tokenizer.eos_token
            if self.scoring_tokenizer.pad_token_id is None:
                self.scoring_tokenizer.pad_token_id = self.scoring_tokenizer.eos_token_id
        self.scoring_model.config.pad_token_id = self.scoring_tokenizer.pad_token_id
        self.rng = np.random.default_rng(config.seed)

    def perturb_once(self, text: str) -> str:
        return self.perturb_batch([text])[0]

    def prepare_text(self, text: str) -> str:
        """Return the exact text prefix that the mask model can process."""
        encoded = self.mask_tokenizer(text, return_tensors="pt")
        input_ids = encoded["input_ids"][0]
        if input_ids.shape[0] <= self.config.max_length:
            return text
        truncated = self.mask_tokenizer.decode(
            input_ids[: self.config.max_length], skip_special_tokens=True
        ).strip()
        if len(truncated.split()) <= self.config.span_length + 2:
            raise ValueError(
                "text is too short to perturb after mask-model token truncation"
            )
        return truncated

    def perturb_batch(self, texts: list[str]) -> list[str]:
        import torch

        if not texts:
            return []
        prepared_by_text = {text: self.prepare_text(text) for text in dict.fromkeys(texts)}
        source_texts = [prepared_by_text[text] for text in texts]
        results: list[str | None] = [None] * len(texts)
        for start in range(0, len(texts), self.config.perturb_batch_size):
            indices = list(
                range(start, min(start + self.config.perturb_batch_size, len(texts)))
            )
            pending = indices
            for _ in range(self.config.max_retries):
                if not pending:
                    break
                masked_items = [
                    mask_text(
                        source_texts[index],
                        pct=self.config.pct_words_masked,
                        span_length=self.config.span_length,
                        rng=self.rng,
                    )
                    for index in pending
                ]
                encoded = self.mask_tokenizer(
                    [masked for masked, _ in masked_items],
                    padding=True,
                    return_tensors="pt",
                )
                lengths = encoded["attention_mask"].sum(1)
                if int(lengths.max()) > self.config.max_length:
                    raise ValueError(
                        f"masked text has {int(lengths.max())} tokens, configured "
                        f"mask-model limit is {self.config.max_length}"
                    )
                encoded = {
                    key: value.to(self.config.device) for key, value in encoded.items()
                }
                with torch.inference_mode():
                    output = self.mask_model.generate(
                        **encoded,
                        do_sample=True,
                        top_p=self.config.mask_top_p,
                        max_length=self.config.max_length,
                    )
                generated_items = self.mask_tokenizer.batch_decode(
                    output, skip_special_tokens=False
                )
                if len(generated_items) != len(pending):
                    raise RuntimeError(
                        "mask model returned a different number of sequences than "
                        "the perturbation batch"
                    )
                retry = []
                for index, (masked, count), generated in zip(
                    pending, masked_items, generated_items
                ):
                    filled = apply_fills(masked, generated, count)
                    if filled and filled != source_texts[index]:
                        results[index] = filled
                    else:
                        retry.append(index)
                pending = retry
            if pending:
                raise RuntimeError(
                    "failed to generate a valid perturbation after "
                    f"{self.config.max_retries} attempts for batch indices {pending}"
                )
        if any(result is None for result in results):
            raise RuntimeError("perturbation batch completed with missing outputs")
        return [str(result) for result in results]

    def _artifact_path(self, dataset_name: str) -> Path:
        return self.config.artifact_dir / f"{dataset_name}.json"

    def _artifact_metadata(self) -> dict[str, Any]:
        return {
            "mask_model": self.config.mask_model_name,
            "n_perturbations": self.config.n_perturbations,
            "pct_words_masked": self.config.pct_words_masked,
            "span_length": self.config.span_length,
            "mask_top_p": self.config.mask_top_p,
            "max_length": self.config.max_length,
            "seed": self.config.seed,
        }

    def load_or_generate_artifacts(
        self, records: list[dict[str, Any]], dataset_name: str
    ) -> list[dict[str, Any]]:
        path = self._artifact_path(dataset_name)
        existing = load_json(path) if path.exists() and not self.config.overwrite_artifacts else []
        if len(existing) > len(records):
            raise ValueError(f"{path} contains more records than the selected dataset")
        for index, item in enumerate(existing):
            if item.get("id") != records[index]["id"]:
                raise ValueError(f"{path} id mismatch at index {index}")
            if (
                item.get("HWT") != records[index]["HWT"]
                or item.get("MGT") != records[index]["MGT"]
            ):
                raise ValueError(f"{path} text mismatch at index {index}")
            artifact_config = dict(item.get("artifact_config") or {})
            # Artifacts written before long-text truncation metadata was recorded
            # used the only then-supported value, max_length=512.
            artifact_config.setdefault("max_length", 512)
            if artifact_config != self._artifact_metadata():
                raise ValueError(f"{path} perturbation configuration mismatch at index {index}")
            for field in ("perturbed_HWT", "perturbed_MGT"):
                if len(item.get(field, [])) != self.config.n_perturbations:
                    raise ValueError(f"{path} has invalid {field} at index {index}")
            for field in ("scored_HWT", "scored_MGT"):
                if field in item and (
                    not isinstance(item[field], str) or not item[field].strip()
                ):
                    raise ValueError(f"{path} has invalid {field} at index {index}")
        artifacts = list(existing)
        for item in tqdm(records[len(artifacts) :], desc=f"Perturb {dataset_name}"):
            scored_hwt = self.prepare_text(item["HWT"])
            scored_mgt = self.prepare_text(item["MGT"])
            perturbed = self.perturb_batch(
                [scored_hwt] * self.config.n_perturbations
                + [scored_mgt] * self.config.n_perturbations
            )
            artifacts.append(
                {
                    "id": item["id"],
                    "HWT": item["HWT"],
                    "MGT": item["MGT"],
                    "scored_HWT": scored_hwt,
                    "scored_MGT": scored_mgt,
                    "artifact_config": self._artifact_metadata(),
                    "perturbed_HWT": perturbed[: self.config.n_perturbations],
                    "perturbed_MGT": perturbed[self.config.n_perturbations :],
                }
            )
            dump_json(path, artifacts)
        return artifacts

    def score_batch(self, texts: list[str], *, context: str) -> list[tuple[float, float]]:
        import torch

        encoded = self.scoring_tokenizer(
            texts,
            padding=True,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        lengths = encoded["attention_mask"].sum(1)
        if int(lengths.min()) < 2:
            raise ValueError(f"{context} contains fewer than two tokens")
        limit = getattr(self.scoring_model.config, "max_position_embeddings", None)
        if limit and int(lengths.max()) > limit:
            raise ValueError(f"{context} exceeds scoring-model context length {limit}")
        encoded = {key: value.to(self.config.device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = self.scoring_model(**encoded).logits[:, :-1]
        return likelihood_and_logrank_batch(
            logits,
            encoded["input_ids"][:, 1:],
            encoded["attention_mask"][:, 1:],
        )

    def score_texts(
        self, texts: list[str], *, context: str
    ) -> list[tuple[float, float]]:
        scores = []
        for start in range(0, len(texts), self.config.score_batch_size):
            scores.extend(
                self.score_batch(
                    texts[start : start + self.config.score_batch_size],
                    context=f"{context} batch_start={start}",
                )
            )
        return scores

    def score_text(self, text: str, *, context: str) -> tuple[float, float]:
        return self.score_texts([text], context=context)[0]

    def process(self, artifacts: list[dict[str, Any]], dataset_name: str):
        methods = self.config.methods or list(SUPPORTED_METHODS)
        results = {method: [] for method in methods}
        for item in tqdm(artifacts, desc=f"Score perturbations {dataset_name}"):
            per_field = {}
            for field in ("HWT", "MGT"):
                original = item.get(f"scored_{field}", item[field])
                scores = self.score_texts(
                    [original, *item[f"perturbed_{field}"]],
                    context=f"{dataset_name} id={item['id']} field={field}",
                )
                original, perturbed = scores[0], scores[1:]
                per_field[field] = {
                    "detect_gpt": detect_gpt_score(original[0], [score[0] for score in perturbed]),
                    "npr": npr_score(original[1], [score[1] for score in perturbed]),
                }
            for method in methods:
                results[method].append(
                    {
                        "id": item["id"],
                        "HWT": item["HWT"],
                        "HWT_crit": per_field["HWT"][method],
                        "MGT": item["MGT"],
                        "MGT_crit": per_field["MGT"][method],
                    }
                )
        return results

    def run(self) -> list[Path]:
        seed_everything(self.config.seed)
        outputs = []
        for llm in self.config.llms:
            for dataset in self.config.datasets:
                dataset_name = f"{dataset}_{llm}"
                records = selected_records(self.config, dataset, llm)
                artifacts = self.load_or_generate_artifacts(records, dataset_name)
                by_method = self.process(artifacts, dataset_name)
                for method, raw_results in by_method.items():
                    result = result_envelope(
                        name=f"{method}_threshold",
                        dataset_name=dataset_name,
                        raw_results=raw_results,
                        info={
                            "scoring_model": self.config.scoring_model_name,
                            "mask_model": self.config.mask_model_name,
                            "n_perturbations": self.config.n_perturbations,
                            "perturb_batch_size": self.config.perturb_batch_size,
                            "score_batch_size": self.config.score_batch_size,
                            "seed": self.config.seed,
                        },
                        positive_class="MGT",
                        score_direction="higher_is_machine",
                    )
                    outputs.append(write_result(self.config, method, dataset_name, result))
        return outputs


def run_perturbation_detectors(config: PerturbationConfig) -> list[Path]:
    return PerturbationScorer(config).run()
