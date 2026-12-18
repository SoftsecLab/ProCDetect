"""Raw-text dual-network preference-divergence detector.

This implements the Base-minus-Chat mean next-token log-likelihood score used
by the LLaMA2-13B comparison.  The two checkpoints must use precisely the
same vocabulary because each likelihood is evaluated on the same token IDs.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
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
)
from procdetect.utils.models import ModelRegistry, load_causal_lm, load_tokenizer


SUPPORTED_TORCH_DTYPES = ("bfloat16", "float16", "float32")


def resolve_torch_dtype(name: str):
    """Resolve an explicitly configured dtype without eager torch imports."""
    import torch

    if name not in SUPPORTED_TORCH_DTYPES:
        raise ValueError(f"torch_dtype must be one of {SUPPORTED_TORCH_DTYPES}, got {name!r}")
    return getattr(torch, name)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def tokenizer_fingerprint(tokenizer) -> dict[str, Any]:
    vocabulary = tokenizer.get_vocab()
    return {
        "vocab_size": len(vocabulary),
        "vocab_sha256": hashlib.sha256(_canonical_json(vocabulary).encode("utf-8")).hexdigest(),
        "special_tokens_map": json.loads(_canonical_json(getattr(tokenizer, "special_tokens_map", {}))),
    }


def validate_compatible_tokenizers(base_tokenizer, chat_tokenizer) -> dict[str, Any]:
    """Reject pairs whose token IDs do not denote the same token events."""
    if base_tokenizer.get_vocab() != chat_tokenizer.get_vocab():
        raise ValueError("base and chat tokenizers must have identical token-to-ID vocabularies")
    if _canonical_json(getattr(base_tokenizer, "special_tokens_map", {})) != _canonical_json(
        getattr(chat_tokenizer, "special_tokens_map", {})
    ):
        raise ValueError("base and chat tokenizers must have identical special-token mappings")
    return tokenizer_fingerprint(base_tokenizer)


def _model_vocab_size(model) -> int | None:
    configured = getattr(getattr(model, "config", None), "vocab_size", None)
    embeddings = getattr(getattr(model, "get_input_embeddings", lambda: None)(), "num_embeddings", None)
    if configured is not None and embeddings is not None and int(configured) != int(embeddings):
        raise ValueError(f"model config vocab_size does not match its input embeddings: {configured} != {embeddings}")
    return int(configured if configured is not None else embeddings) if configured is not None or embeddings is not None else None


def validate_model_vocabulary(model, tokenizer, role: str) -> None:
    model_size = _model_vocab_size(model)
    if model_size is not None and model_size != len(tokenizer.get_vocab()):
        raise ValueError(f"{role} model vocab_size={model_size} differs from tokenizer size={len(tokenizer.get_vocab())}")


def preference_divergence_scores(base_logits, chat_logits, input_ids, attention_mask):
    """Return mean Base-minus-Chat next-token log likelihood for each text."""
    import torch
    import torch.nn.functional as F

    if base_logits.shape != chat_logits.shape:
        raise ValueError(f"base and chat logits must have identical shapes, got {tuple(base_logits.shape)} and {tuple(chat_logits.shape)}")
    if base_logits.ndim != 3 or input_ids.shape != base_logits.shape[:2] or attention_mask.shape != input_ids.shape:
        raise ValueError("logits, input_ids, and attention_mask must align as [batch, sequence]")
    labels = input_ids[:, 1:]
    mask = attention_mask[:, 1:].to(base_logits.device).bool()
    counts = mask.sum(dim=1)
    if (counts <= 0).any():
        raise ValueError("each text must contain at least two non-padding tokens")
    base_ll = F.log_softmax(base_logits[:, :-1], dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    chat_ll = F.log_softmax(chat_logits[:, :-1], dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    deltas = base_ll - chat_ll
    scores = (deltas * mask).sum(dim=1) / counts
    if not torch.isfinite(scores).all():
        raise ValueError("preference divergence produced non-finite scores")
    return scores, base_ll, chat_ll, deltas, mask


def mean_token_log_likelihood_scores(logits, input_ids, attention_mask):
    """Return a sequence's mean next-token log likelihood."""
    import torch
    import torch.nn.functional as F

    if logits.ndim != 3 or input_ids.shape != logits.shape[:2] or attention_mask.shape != input_ids.shape:
        raise ValueError("logits, input_ids, and attention_mask must align as [batch, sequence]")
    labels = input_ids[:, 1:]
    mask = attention_mask[:, 1:].to(logits.device).bool()
    counts = mask.sum(dim=1)
    if (counts <= 0).any():
        raise ValueError("each text must contain at least two non-padding tokens")
    values = F.log_softmax(logits[:, :-1], dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    scores = (values * mask).sum(dim=1) / counts
    if not torch.isfinite(scores).all():
        raise ValueError("model produced non-finite token log-likelihood scores")
    return scores, values, mask


@dataclass
class PreferenceDivergenceConfig(CommonExperimentConfig):
    base_model_name: str = "meta-llama/Llama-2-13b-hf"
    chat_model_name: str = "meta-llama/Llama-2-13b-chat-hf"
    max_length: int | None = None
    torch_dtype: str = "float16"
    sequential_model_loading: bool = True

    def validate(self) -> None:
        super().validate()
        if not self.base_model_name or not self.chat_model_name or self.base_model_name == self.chat_model_name:
            raise ValueError("base_model_name and chat_model_name must be distinct and non-empty")
        if self.max_length is not None and self.max_length <= 0:
            raise ValueError("max_length must be positive when set")
        if self.torch_dtype not in SUPPORTED_TORCH_DTYPES:
            raise ValueError(f"unsupported torch_dtype: {self.torch_dtype!r}")


def preference_divergence_config_from_mapping(raw: Mapping[str, Any], *, repo_root: str | Path) -> PreferenceDivergenceConfig:
    raw_max_length = raw.get("max_length")
    config = PreferenceDivergenceConfig(
        **common_config_kwargs(raw, repo_root=repo_root, default_output="outputs/results/preference_divergence/main/llama2_13b"),
        base_model_name=str(raw.get("base_model_name", "meta-llama/Llama-2-13b-hf")),
        chat_model_name=str(raw.get("chat_model_name", "meta-llama/Llama-2-13b-chat-hf")),
        max_length=None if raw_max_length is None else int(raw_max_length),
        torch_dtype=str(raw.get("torch_dtype", "float16")),
        sequential_model_loading=bool(raw.get("sequential_model_loading", True)),
    )
    config.validate()
    return config


class PreferenceDivergenceScorer:
    def __init__(self, config: PreferenceDivergenceConfig, *, tokenizer=None, chat_tokenizer=None, base_model=None, chat_model=None):
        config.validate()
        self.config = config
        self.registry = ModelRegistry.from_mapping(config.model_paths)
        self.tokenizer = tokenizer or load_tokenizer(config.base_model_name, self.registry)
        self.chat_tokenizer = chat_tokenizer or load_tokenizer(config.chat_model_name, self.registry)
        self.tokenizer_fingerprint = validate_compatible_tokenizers(self.tokenizer, self.chat_tokenizer)
        self._set_padding_token()
        self.torch_dtype = resolve_torch_dtype(config.torch_dtype)
        self.base_model = base_model
        self.chat_model = chat_model
        if not config.sequential_model_loading:
            self.base_model = self.base_model or self._load_model("base")
            self.chat_model = self.chat_model or self._load_model("chat")

    def _set_padding_token(self) -> None:
        if self.tokenizer.pad_token_id is not None:
            return
        if self.tokenizer.eos_token_id is None or self.tokenizer.eos_token is None:
            raise ValueError("base tokenizer needs a pad token or EOS token usable for padding")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _load_model(self, role: str):
        attribute, name = ("base_model", self.config.base_model_name) if role == "base" else ("chat_model", self.config.chat_model_name)
        model = getattr(self, attribute)
        if model is None:
            model = load_causal_lm(name, device=self.config.device, registry=self.registry, torch_dtype=self.torch_dtype)
            setattr(self, attribute, model)
        validate_model_vocabulary(model, self.tokenizer, role)
        return model

    def _unload_model(self, role: str) -> None:
        if role not in {"base", "chat"}:
            raise ValueError(f"unsupported model role: {role}")
        setattr(self, f"{role}_model", None)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _encode(self, texts: list[str], *, context: str, model):
        kwargs: dict[str, Any] = {"padding": len(texts) > 1, "return_tensors": "pt", "return_token_type_ids": False, "truncation": self.config.max_length is not None}
        if self.config.max_length is not None:
            kwargs["max_length"] = self.config.max_length
        encoded = self.tokenizer(texts, **kwargs)
        lengths = encoded["attention_mask"].sum(dim=1)
        if int(lengths.min()) < 2:
            raise ValueError(f"{context} contains fewer than two non-padding tokens")
        if self.config.max_length is None:
            limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
            if limit is not None and int(lengths.max()) > int(limit):
                raise ValueError(f"{context} has {int(lengths.max())} tokens, exceeding model context limit {limit}; set max_length explicitly to opt into truncation")
        return {key: value.to(self.config.device) for key, value in encoded.items()}

    def _score_model_batch(self, texts: list[str], *, model, context: str) -> list[float]:
        import torch
        encoded = self._encode(texts, context=context, model=model)
        with torch.inference_mode():
            logits = model(**encoded).logits
        scores, _, _ = mean_token_log_likelihood_scores(logits, encoded["input_ids"], encoded["attention_mask"])
        return scores.detach().cpu().tolist()

    def score_batch(self, texts: list[str], *, context: str) -> list[float]:
        import torch
        if self.config.sequential_model_loading:
            raise RuntimeError("score_batch is unavailable in sequential_model_loading mode; use run()")
        encoded = self._encode(texts, context=context, model=self.base_model)
        with torch.inference_mode():
            base_logits = self.base_model(**encoded).logits
            chat_logits = self.chat_model(**encoded).logits
        scores, *_ = preference_divergence_scores(base_logits, chat_logits, encoded["input_ids"], encoded["attention_mask"])
        return scores.detach().cpu().tolist()

    def _result_info(self, elapsed_seconds: float) -> dict[str, Any]:
        return {"base_model": self.config.base_model_name, "chat_model": self.config.chat_model_name, "tokenizer": self.tokenizer_fingerprint, "torch_dtype": self.config.torch_dtype, "max_length": self.config.max_length, "truncation": self.config.max_length is not None, "batch_size": self.config.batch_size, "sequential_model_loading": self.config.sequential_model_loading, "seed": self.config.seed, "code_version": "preference_divergence_v1", "elapsed_seconds": elapsed_seconds}

    def _score_collections_with_model(self, collections: list[tuple[str, list[dict[str, Any]]]], role: str) -> tuple[dict[str, tuple[list[float], list[float]]], dict[str, float]]:
        model = self._load_model(role)
        scores_by_dataset: dict[str, tuple[list[float], list[float]]] = {}
        elapsed_by_dataset: dict[str, float] = {}
        for dataset_name, records in collections:
            started = time.perf_counter()
            hwt_scores: list[float] = []
            mgt_scores: list[float] = []
            for start in tqdm(range(0, len(records), self.config.batch_size), desc=f"{role.title()} log likelihood {dataset_name}"):
                batch = records[start : start + self.config.batch_size]
                ids = [item["id"] for item in batch]
                hwt_scores.extend(self._score_model_batch([item["HWT"] for item in batch], model=model, context=f"{dataset_name} ids={ids!r} field=HWT"))
                mgt_scores.extend(self._score_model_batch([item["MGT"] for item in batch], model=model, context=f"{dataset_name} ids={ids!r} field=MGT"))
            scores_by_dataset[dataset_name] = (hwt_scores, mgt_scores)
            elapsed_by_dataset[dataset_name] = time.perf_counter() - started
        del model
        self._unload_model(role)
        return scores_by_dataset, elapsed_by_dataset

    def _run_sequential(self) -> list[Path]:
        collections = [(f"{dataset}_{llm}", selected_records(self.config, dataset, llm)) for llm in self.config.llms for dataset in self.config.datasets]
        base_scores, base_elapsed = self._score_collections_with_model(collections, "base")
        chat_scores, chat_elapsed = self._score_collections_with_model(collections, "chat")
        outputs: list[Path] = []
        for dataset_name, records in collections:
            base_hwt, base_mgt = base_scores[dataset_name]
            chat_hwt, chat_mgt = chat_scores[dataset_name]
            raw_results = [{"id": item["id"], "HWT": item["HWT"], "HWT_crit": base_hwt[index] - chat_hwt[index], "MGT": item["MGT"], "MGT_crit": base_mgt[index] - chat_mgt[index]} for index, item in enumerate(records)]
            result = result_envelope(name="dual_network_preference_divergence", dataset_name=dataset_name, raw_results=raw_results, info=self._result_info(base_elapsed[dataset_name] + chat_elapsed[dataset_name]), positive_class="HWT", score_direction="higher_is_human")
            path = self.config.output_dir / f"{dataset_name}_result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            outputs.append(path)
        return outputs

    def _run_joint(self) -> list[Path]:
        outputs: list[Path] = []
        for llm in self.config.llms:
            for dataset in self.config.datasets:
                dataset_name = f"{dataset}_{llm}"
                records = selected_records(self.config, dataset, llm)
                started = time.perf_counter()
                raw_results = []
                for start in tqdm(range(0, len(records), self.config.batch_size), desc=f"Preference divergence {dataset_name}"):
                    batch = records[start : start + self.config.batch_size]
                    ids = [item["id"] for item in batch]
                    hwt = self.score_batch([item["HWT"] for item in batch], context=f"{dataset_name} ids={ids!r} field=HWT")
                    mgt = self.score_batch([item["MGT"] for item in batch], context=f"{dataset_name} ids={ids!r} field=MGT")
                    raw_results.extend({"id": item["id"], "HWT": item["HWT"], "HWT_crit": hwt[index], "MGT": item["MGT"], "MGT_crit": mgt[index]} for index, item in enumerate(batch))
                result = result_envelope(name="dual_network_preference_divergence", dataset_name=dataset_name, raw_results=raw_results, info=self._result_info(time.perf_counter() - started), positive_class="HWT", score_direction="higher_is_human")
                path = self.config.output_dir / f"{dataset_name}_result.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                outputs.append(path)
        return outputs

    def run(self) -> list[Path]:
        seed_everything(self.config.seed)
        return self._run_sequential() if self.config.sequential_model_loading else self._run_joint()


def run_preference_divergence(config: PreferenceDivergenceConfig) -> list[Path]:
    return PreferenceDivergenceScorer(config).run()
