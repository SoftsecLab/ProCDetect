"""Generate reconstructed prompts for HWT and MGT texts."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from alive_progress import alive_bar

from procdetect.data import (
    dataset_filename,
    dump_json,
    load_dataset,
    load_json,
    prompt_dir_for_source,
)
from procdetect.utils.experiments import resolve_device
from procdetect.generation.mgt_generation import (
    clean_generated_text,
    extract_completion_content,
    extract_completion_finish_reason,
    resolve_api_base_url,
    run_with_retries,
    torch_dtype_from_name,
)
from procdetect.generation.quality import (
    GenerationQualityError,
    QualityPolicy,
    raise_for_quality,
    validate_finish_reason,
    validate_prompt,
)
from procdetect.utils.models import load_causal_lm, load_tokenizer

SYSTEM_PROMPT = (
    "You are an expert prompt engineer. Your task is to analyze a given text and "
    "infer a possible prompt that could have generated it. The prompt should be "
    "clear, concise, and reflect the intention or request behind the text. Do not "
    "include explanation or reasoning, only provide the result."
)


@dataclass(frozen=True)
class PromptGenerationConfig:
    name: str
    data_dir: Path
    prompt_source: str
    datasets: list[str]
    llms: list[str]
    text_num: int = 200
    mode: str = "api"
    device: str = "cuda:0"
    api_model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_base_url: str | None = None
    api_base_url_env: str | None = "OPENAI_BASE_URL"
    api_temperature: float = 0.7
    api_max_tokens: int = 512
    api_timeout: int = 120
    api_retries: int = 5
    api_concurrency: int = 1
    api_reasoning_effort: str | None = None
    local_model_name: str | None = None
    local_model_path: str | None = None
    local_temperature: float = 0.7
    local_max_new_tokens: int = 512
    local_torch_dtype: str = "float16"
    output_dir: Path | None = None
    overwrite: bool = False
    quality_policy: QualityPolicy = QualityPolicy()


@dataclass(frozen=True)
class PromptGenerationStats:
    dataset: str
    llm: str
    output_path: Path
    total: int
    generated: int
    skipped: int
    failed: int = 0
    failed_items: tuple[str, ...] = ()
    failed_reasons: tuple[str, ...] = ()


def build_openai_prompt_generator(
    *,
    api_model: str,
    api_key_env: str = "OPENAI_API_KEY",
    base_url: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: int = 120,
    reasoning_effort: str | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> Callable[[str], str]:
    """Build an OpenAI-compatible prompt reconstruction callable."""
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"missing API key environment variable: {api_key_env}")
    if client_factory is None:
        from openai import OpenAI

        client_factory = OpenAI
    client = client_factory(api_key=api_key, base_url=base_url, timeout=timeout)

    def generate(text: str) -> str:
        request: dict[str, Any] = {
            "model": api_model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Text: {text}\nPrompt: "},
            ],
        }
        if reasoning_effort is not None:
            request["reasoning_effort"] = reasoning_effort
        completion = client.chat.completions.create(**request)
        raise_for_quality(validate_finish_reason(extract_completion_finish_reason(completion)))
        return clean_generated_text(extract_completion_content(completion))

    return generate


def generate_local_prompt(
    text: str,
    *,
    tokenizer: Any,
    model: Any,
    temperature: float = 0.7,
    max_new_tokens: int = 512,
) -> str:
    """Reconstruct one prompt with an already loaded local chat model."""
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([formatted], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    if generated_ids and len(generated_ids[0]) >= max_new_tokens:
        raise GenerationQualityError(validate_finish_reason("length"))
    return clean_generated_text(
        tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    )


def build_local_prompt_generator(
    model_name_or_path: str,
    *,
    device: str,
    temperature: float = 0.7,
    max_new_tokens: int = 512,
    torch_dtype: str = "float16",
) -> Callable[[str], str]:
    """Load a local model once and build a prompt reconstruction callable."""
    tokenizer = load_tokenizer(model_name_or_path)
    model = load_causal_lm(
        model_name_or_path,
        device=device,
        torch_dtype=torch_dtype_from_name(torch_dtype),
    )

    def generate(text: str) -> str:
        return generate_local_prompt(
            text,
            tokenizer=tokenizer,
            model=model,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )

    return generate


def _validate_source_records(records: list[dict[str, Any]]) -> None:
    seen_ids: set[Any] = set()
    for index, item in enumerate(records):
        if "id" not in item:
            raise ValueError(f"dataset record {index} is missing id")
        if item["id"] in seen_ids:
            raise ValueError(f"duplicate dataset id: {item['id']!r}")
        seen_ids.add(item["id"])
        for field in ("HWT", "MGT"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"dataset record {index} has invalid {field}")


def _existing_prompts_by_id(
    existing: list[dict[str, Any]], source_ids: set[Any]
) -> dict[Any, dict[str, Any]]:
    existing_by_id: dict[Any, dict[str, Any]] = {}
    for index, item in enumerate(existing):
        item_id = item.get("id")
        if item_id not in source_ids:
            raise ValueError(f"prompt record {index} has unknown id: {item_id!r}")
        if item_id in existing_by_id:
            raise ValueError(f"duplicate prompt id: {item_id!r}")
        existing_by_id[item_id] = item
    return existing_by_id


def generate_prompt_file(
    *,
    data_dir: Path,
    prompt_source: str,
    dataset: str,
    llm: str,
    text_num: int,
    generator: Callable[[str], str],
    retries: int = 1,
    concurrency: int = 1,
    show_progress: bool = True,
    quality_policy: QualityPolicy | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
    generation_settings: dict | None = None,
) -> PromptGenerationStats:
    """Generate one prompt file, resuming valid fields by record ID."""
    if text_num < 1:
        raise ValueError("text_num must be at least 1")
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    quality_policy = quality_policy or QualityPolicy()

    all_records = load_dataset(data_dir, dataset, llm)
    records = all_records[:text_num]
    _validate_source_records(records)
    output_path = (
        (Path(output_dir) if output_dir is not None else prompt_dir_for_source(data_dir, prompt_source))
        / dataset_filename(dataset, llm)
    )
    existing = load_json(output_path) if output_path.exists() else []
    source_ids = {item["id"] for item in all_records}
    existing_by_id = _existing_prompts_by_id(existing, source_ids)
    source_by_id = {row["id"]: row for row in all_records}
    for old in existing:
        if generation_settings is not None and not overwrite and any(old.get(field) and old.get("generation_settings", {}).get(field) != generation_settings for field in ("HWT_prompt","MGT_prompt")):
            raise ValueError("prompt generation settings differ; use --overwrite")
        if old.get("reconstructor", prompt_source) != prompt_source:
            raise ValueError("prompt reconstructor mismatch; choose a new output directory")
        if old.get("input_texts") not in (None, {k: source_by_id[old["id"]][k] for k in ("HWT", "MGT")}):
            if not overwrite:
                raise ValueError("prompt input changed; use --overwrite")

    prompt_records: list[dict[str, Any]] = []
    pending: list[tuple[int, str, str]] = []
    skipped = 0
    for index, item in enumerate(records):
        previous = existing_by_id.get(item["id"], {})
        output = {"id": item["id"], "HWT_prompt": previous.get("HWT_prompt"), "MGT_prompt": previous.get("MGT_prompt"), "reconstructor": prompt_source, "input_texts": dict(previous.get("input_texts", {k: item[k] for k in ("HWT", "MGT")}))}
        output["generation_settings"] = dict(previous.get("generation_settings", {}))
        for text_field, prompt_field in (
            ("HWT", "HWT_prompt"),
            ("MGT", "MGT_prompt"),
        ):
            previous_prompt = previous.get(prompt_field)
            if not overwrite and not validate_prompt(previous_prompt, policy=quality_policy):
                output[prompt_field] = clean_generated_text(previous_prompt)
                skipped += 1
            else:
                pending.append((index, prompt_field, item[text_field]))
        prompt_records.append(output)

    def save_prompts():
        merged = {row["id"]: row for row in existing}
        merged.update({row["id"]: row for row in prompt_records})
        dump_json(output_path, [merged[row["id"]] for row in all_records if row["id"] in merged])

    save_prompts()
    generated = 0
    failed_items: list[str] = []
    failed_reasons: dict[str, str] = {}

    def apply_result(index: int, prompt_field: str, result: str) -> None:
        nonlocal generated
        prompt_records[index][prompt_field] = result
        side = prompt_field.removesuffix("_prompt")
        prompt_records[index]["input_texts"][side] = records[index][side]
        if generation_settings is not None:
            prompt_records[index]["generation_settings"][prompt_field] = generation_settings
        generated += 1
        save_prompts()

    progress_context = (
        alive_bar(
            len(pending),
            title=f"{dataset}_{llm} [{prompt_source}]",
            enrich_print=False,
        )
        if show_progress
        else nullcontext(lambda count=1: None)
    )
    with progress_context as advance:
        if concurrency > 1:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(
                        run_with_retries,
                        lambda text=text: generator(text),
                        retries=retries,
                        validator=lambda result: validate_prompt(
                            result, policy=quality_policy
                        ),
                    ): (index, prompt_field)
                    for index, prompt_field, text in pending
                }
                for future in as_completed(futures):
                    index, prompt_field = futures[future]
                    try:
                        apply_result(index, prompt_field, future.result())
                    except Exception as exc:  # noqa: BLE001 - report all failed API items.
                        item_key = f"{prompt_records[index]['id']}:{prompt_field}"
                        failed_items.append(item_key)
                        failed_reasons[item_key] = str(exc)
                    finally:
                        advance()
        else:
            for index, prompt_field, text in pending:
                try:
                    result = run_with_retries(
                        lambda text=text: generator(text),
                        retries=retries,
                        validator=lambda output: validate_prompt(
                            output, policy=quality_policy
                        ),
                    )
                    apply_result(index, prompt_field, result)
                except Exception as exc:  # noqa: BLE001 - checkpoint and report failures.
                    item_key = f"{prompt_records[index]['id']}:{prompt_field}"
                    failed_items.append(item_key)
                    failed_reasons[item_key] = str(exc)
                finally:
                    advance()

    save_prompts()
    return PromptGenerationStats(
        dataset=dataset,
        llm=llm,
        output_path=output_path,
        total=len(records) * 2,
        generated=generated,
        skipped=skipped,
        failed=len(failed_items),
        failed_items=tuple(failed_items),
        failed_reasons=tuple(
            f"{item}: {failed_reasons[item]}" for item in failed_items
        ),
    )


def build_generator_from_config(
    config: PromptGenerationConfig,
) -> tuple[Callable[[str], str], int, int]:
    if config.mode == "api":
        if not config.api_model:
            raise ValueError("api.model is required for API prompt generation")
        return (
            build_openai_prompt_generator(
                api_model=config.api_model,
                api_key_env=config.api_key_env,
                base_url=resolve_api_base_url(
                    config.api_base_url, config.api_base_url_env
                ),
                temperature=config.api_temperature,
                max_tokens=config.api_max_tokens,
                timeout=config.api_timeout,
                reasoning_effort=config.api_reasoning_effort,
            ),
            config.api_retries,
            config.api_concurrency,
        )
    if config.mode == "local":
        model_name_or_path = config.local_model_path or config.local_model_name
        if not model_name_or_path:
            raise ValueError(
                "local.model_path or local.model_name is required for local prompt generation"
            )
        return (
            build_local_prompt_generator(
                model_name_or_path,
                device=config.device,
                temperature=config.local_temperature,
                max_new_tokens=config.local_max_new_tokens,
                torch_dtype=config.local_torch_dtype,
            ),
            config.quality_policy.max_attempts,
            1,
        )
    raise ValueError(f"unsupported prompt generation mode: {config.mode}")


def run_prompt_generation(
    config: PromptGenerationConfig,
    generator: Callable[[str], str] | None = None,
    show_progress: bool = True,
) -> list[PromptGenerationStats]:
    retries = config.api_retries if config.mode == "api" else 1
    if config.mode != "api":
        retries = config.quality_policy.max_attempts
    concurrency = config.api_concurrency if config.mode == "api" else 1
    if generator is None:
        generator, retries, concurrency = build_generator_from_config(config)

    stats = []
    for dataset in config.datasets:
        for llm in config.llms:
            stats.append(
                generate_prompt_file(
                    data_dir=config.data_dir,
                    prompt_source=config.prompt_source,
                    dataset=dataset,
                    llm=llm,
                    text_num=config.text_num,
                    generator=generator,
                    retries=retries,
                    concurrency=concurrency,
                    show_progress=show_progress,
                    quality_policy=config.quality_policy,
                    output_dir=config.output_dir, overwrite=config.overwrite,
                    generation_settings={"dtype":config.local_torch_dtype, "endpoint": resolve_api_base_url(config.api_base_url, config.api_base_url_env) if config.mode == "api" else None, "checkpoint": config.local_model_path if config.mode == "local" else None, "mode": config.mode, "model": config.api_model if config.mode == "api" else config.local_model_name, "temperature": config.api_temperature if config.mode == "api" else config.local_temperature, "max_tokens": config.api_max_tokens if config.mode == "api" else config.local_max_new_tokens},
                )
            )
    return stats


def load_prompt_config(
    path: str | Path, *, repo_root: Path
) -> PromptGenerationConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    api = raw.get("api", {}) or {}
    local = raw.get("local", {}) or {}
    quality_policy = QualityPolicy.from_mapping(raw.get("quality"))
    concurrency = int(api.get("concurrency", 1))
    if concurrency < 1:
        raise ValueError("api.concurrency must be at least 1")
    return PromptGenerationConfig(
        name=raw["name"],
        data_dir=repo_root / raw.get("data_dir", "datasets"),
        prompt_source=raw["prompt_source"],
        datasets=list(raw["datasets"]),
        llms=list(raw["llms"]),
        text_num=int(raw.get("text_num", 200)),
        mode=raw["mode"],
        device=resolve_device(raw.get("device", "cuda:0")),
        api_model=api.get("model"),
        api_key_env=api.get("key_env", "OPENAI_API_KEY"),
        api_base_url=api.get("base_url"),
        api_base_url_env=api.get("base_url_env", "OPENAI_BASE_URL"),
        api_temperature=float(api.get("temperature", 0.7)),
        api_max_tokens=int(api.get("max_tokens", 512)),
        api_timeout=int(api.get("timeout", 120)),
        api_retries=int(api.get("retries", quality_policy.max_attempts)),
        api_concurrency=concurrency,
        api_reasoning_effort=api.get("reasoning_effort"),
        local_model_name=local.get("model_name"),
        local_model_path=str(repo_root / (local.get("model_path") or raw.get("model_paths", {}).get(local.get("model_name")))) if (local.get("model_path") or raw.get("model_paths", {}).get(local.get("model_name"))) else None,
        local_temperature=float(local.get("temperature", 0.7)),
        local_max_new_tokens=int(local.get("max_new_tokens", 512)),
        local_torch_dtype=local.get("torch_dtype", "float16"),
        quality_policy=quality_policy,
        output_dir=repo_root / raw.get("output_dir", f"outputs/generated_prompts/{raw['prompt_source']}"),
    )


def format_stats(stats: PromptGenerationStats) -> str:
    summary = (
        f"{stats.dataset}_{stats.llm}: total={stats.total}, "
        f"generated={stats.generated}, skipped={stats.skipped}, "
        f"failed={stats.failed}, output={stats.output_path}"
    )
    if stats.failed_items:
        summary += f", failed_items={','.join(stats.failed_items)}"
    if stats.failed_reasons:
        summary += f", failed_reasons={'; '.join(stats.failed_reasons)}"
    return summary


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--subset", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    from procdetect.utils.paths import REPO_ROOT, subset_count
    from dataclasses import replace
    repo_root = REPO_ROOT
    config = load_prompt_config(args.config, repo_root=repo_root)
    config = replace(config, text_num=subset_count(args.subset) if args.subset is not None else config.text_num, overwrite=args.overwrite)
    stats = run_prompt_generation(config)
    for item in stats:
        print(format_stats(item))
    return 1 if any(item.failed for item in stats) else 0
