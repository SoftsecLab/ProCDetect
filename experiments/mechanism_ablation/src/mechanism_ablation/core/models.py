"""FP32 model loading helpers frozen for the mechanism-ablation workspace."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelRegistry:
    models: dict[str, str] = field(default_factory=dict)

    def resolve(self, name_or_path: str) -> str:
        return self.models.get(name_or_path, name_or_path)

    @classmethod
    def from_mapping(cls, mapping: dict[str, str] | None) -> "ModelRegistry":
        from procdetect.utils.paths import project_path
        return cls(models={k: str(project_path(v)) for k,v in (mapping or {}).items()})


def load_tokenizer(model_name: str, registry: ModelRegistry | None = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        (registry or ModelRegistry()).resolve(model_name)
    )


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

    kwargs = {}
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    if max_memory is not None:
        kwargs["max_memory"] = max_memory
    model = AutoModelForCausalLM.from_pretrained(
        (registry or ModelRegistry()).resolve(model_name), **kwargs
    )
    if device_map is None:
        model.to(device)
    model.eval()
    return model
