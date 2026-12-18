from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from efficiency_benchmark.config import BenchmarkConfig, input_path


MODEL_FIELDS = (
    "model1_name",
    "model2_name",
    "scoring_model_name",
    "sampling_model_name",
    "mask_model_name",
    "observer_model_name",
    "performer_model_name",
    "base_model_name",
    "chat_model_name",
)


def read_records(path):
    from procdetect.data import load_json
    return load_json(path)


def run_preflight(
    config: BenchmarkConfig, methods: list[str] | None = None
) -> dict[str, Any]:
    records = read_records(config.dataset_path)
    prompts = read_records(config.prompt_path)
    if len(records) < config.text_num or len(prompts) < config.text_num:
        raise ValueError(
            f"benchmark requires {config.text_num} records, got "
            f"dataset={len(records)} prompts={len(prompts)}"
        )
    for index, (record, prompt) in enumerate(zip(records[: config.text_num], prompts)):
        if record.get("id") != prompt.get("id"):
            raise ValueError(f"dataset/API-prompt id mismatch at index {index}")
        for field in ("HWT", "MGT"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(f"invalid {field} at index {index}")
            prompt_field = f"{field}_prompt"
            if not isinstance(prompt.get(prompt_field), str) or not prompt[prompt_field].strip():
                raise ValueError(f"invalid {prompt_field} at index {index}")
    model_paths = set()
    selected_methods = methods or list(config.methods)
    unknown = sorted(set(selected_methods) - set(config.methods))
    if unknown:
        raise ValueError(f"unknown methods for preflight: {unknown}")
    for method in selected_methods:
        raw = config.methods[method]
        for field in MODEL_FIELDS:
            value = raw.get(field)
            if isinstance(value, str) and Path(value).is_absolute():
                model_paths.add(Path(value))
    missing = sorted(str(path) for path in model_paths if not path.is_dir())
    if missing:
        raise FileNotFoundError(f"missing local model directories: {missing}")
    return {
        "dataset": f"{config.dataset}_{config.llm}",
        "records_available": len(records),
        "records_selected": config.text_num,
        "texts_selected": config.text_num * 2,
        "api_prompts_available": len(prompts),
        "dataset_path": input_path(config.dataset_path),
        "api_prompts_path": input_path(config.prompt_path),
        "local_models": sorted(str(path) for path in model_paths),
    }
