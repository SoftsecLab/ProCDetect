"""Model loading helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelRegistry:
    """Resolve model aliases to local paths or Hugging Face identifiers."""

    models: dict[str, str] = field(default_factory=dict)

    def resolve(self, name_or_path: str) -> str:
        return self.models.get(name_or_path, name_or_path)

    @classmethod
    def from_mapping(cls, mapping: dict[str, str] | None) -> "ModelRegistry":
        from procdetect.utils.paths import project_path
        return cls(models={k: str(project_path(v)) for k,v in (mapping or {}).items()})


def load_tokenizer(model_name: str, registry: ModelRegistry | None = None):
    from transformers import AutoTokenizer

    model_path = (registry or ModelRegistry()).resolve(model_name)
    return AutoTokenizer.from_pretrained(model_path)


def load_causal_lm(
    model_name: str,
    *,
    device: str,
    registry: ModelRegistry | None = None,
    torch_dtype=None,
    device_map: str | dict | None = None,
    max_memory: dict | None = None,
):
    from transformers import AutoModelForCausalLM

    model_path = (registry or ModelRegistry()).resolve(model_name)
    kwargs = {}

    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype

    if device_map is not None:
        kwargs["device_map"] = device_map

    if max_memory is not None:
        kwargs["max_memory"] = max_memory

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)

    # Accelerate handles placement when device_map is set; do not call model.to(device).
    if device_map is None:
        model.to(device)

    model.eval()
    return model


def load_seq2seq_lm(
    model_name: str,
    *,
    device: str,
    registry: ModelRegistry | None = None,
    torch_dtype=None,
):
    from transformers import AutoModelForSeq2SeqLM

    model_path = (registry or ModelRegistry()).resolve(model_name)
    kwargs = {"dtype": torch_dtype} if torch_dtype is not None else {}
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **kwargs)
    model.to(device)
    model.eval()
    return model


def load_sequence_classifier(
    model_name: str,
    *,
    device: str,
    registry: ModelRegistry | None = None,
    num_labels: int | None = None,
):
    from transformers import AutoModelForSequenceClassification

    model_path = (registry or ModelRegistry()).resolve(model_name)
    kwargs = {"num_labels": num_labels} if num_labels is not None else {}
    model = AutoModelForSequenceClassification.from_pretrained(model_path, **kwargs)
    model.to(device)
    model.eval()
    return model


def validate_shared_token_ids(left, right):
    """Probability comparisons require each ID to denote the same token."""
    if left.get_vocab() != right.get_vocab():
        raise ValueError("model pair requires identical token-to-ID vocabularies")
