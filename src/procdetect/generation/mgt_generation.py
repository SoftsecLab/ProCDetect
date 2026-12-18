"""Generate machine-generated texts from cleaned human source records."""

from __future__ import annotations

import argparse
import copy
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml
from alive_progress import alive_bar

from procdetect.data import dump_json, load_json
from procdetect.utils.experiments import resolve_device
from procdetect.generation.quality import (
    GenerationQualityError,
    QualityPolicy,
    raise_for_quality,
    validate_finish_reason,
    validate_mgt,
)
from procdetect.utils.models import load_causal_lm, load_tokenizer

DOMAINS = {"arxiv", "writing_prompt", "xsum"}


@dataclass(frozen=True)
class MGTGenerationConfig:
    name: str
    source_dir: Path
    output_dir: Path
    mode: str
    domains: list[str]
    subsets: list[str]
    text_num: int
    seed: int = 511
    device: str = "cuda:0"
    api_model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_base_url: str | None = None
    api_base_url_env: str | None = "OPENAI_BASE_URL"
    api_temperature: float = 0.7
    api_max_tokens: int = 1024
    api_timeout: int = 120
    api_retries: int = 5
    api_concurrency: int = 1
    api_reasoning_effort: str | None = None
    local_model_name: str | None = None
    local_model_path: str | None = None
    local_temperature: float = 0.7
    local_max_new_tokens: int = 1024
    local_torch_dtype: str = "float16"
    local_device_map: str | None = None
    local_max_memory: dict | None = None
    source_model: str = "gpt-4o"
    overwrite: bool = False
    quality_policy: QualityPolicy = QualityPolicy()


@dataclass(frozen=True)
class MGTGenerationStats:
    domain: str
    output_path: Path
    total: int
    generated: int
    skipped: int
    failed: int = 0
    failed_ids: tuple[Any, ...] = ()
    failed_reasons: tuple[str, ...] = ()






def generation_filename(domain: str, generator_name: str) -> str:
    safe_name = generator_name.rsplit("/", 1)[-1]
    return f"{domain}_{safe_name}.json"


def build_generation_prompt(domain: str, prompt: str, length_limit: int) -> str:
    if domain == "xsum":
        return (
            f"Given the news article summary, write a news article of about {length_limit} words. "
            "Do not include any headers, comments, or explanations.\n"
            f"news article summary: {prompt}\n"
            "news article: "
        )
    if domain == "arxiv":
        return (
            f"Given the academic title, write an academic article abstract of about {length_limit} words. "
            "Do not include any headers, comments, or explanations.\n"
            f"title: {prompt}\n"
            "abstract: "
        )
    if domain == "writing_prompt":
        return (
            f"Given the writing prompt, write a story of about {length_limit} words. "
            "Do not include any headers, comments, or explanations.\n"
            f"writing prompt: {prompt}\n"
            "story: "
        )
    raise ValueError(f"unsupported domain: {domain}")


def clean_generated_text(text: Any) -> str:
    cleaned = "" if text is None else str(text)
    cleaned = re.sub(r"^\s+", "", cleaned)
    cleaned = re.sub(r"\nUser\s*$", "", cleaned)
    return cleaned.strip()


def normalize_api_base_url(base_url: str | None) -> str | None:
    if not base_url:
        return None
    value = base_url.rstrip("/")
    parsed = urlparse(value)
    if parsed.scheme and parsed.netloc and parsed.path in ("", "/"):
        return f"{value}/v1"
    return value


def resolve_api_base_url(base_url: str | None, base_url_env: str | None) -> str | None:
    value = base_url or (os.environ.get(base_url_env) if base_url_env else None)
    return normalize_api_base_url(value)


def is_valid_generated_text(text: Any) -> bool:
    cleaned = clean_generated_text(text)
    if not cleaned:
        return False
    lower = cleaned[:512].lower()
    if lower.startswith("<!doctype html") or lower.startswith("<html"):
        return False
    if "<html" in lower and "</html>" in cleaned.lower():
        return False
    return True


def run_with_retries(
    operation: Callable[[], str],
    *,
    retries: int,
    validator: Callable[[str], tuple[Any, ...]] | None = None,
) -> str:
    last_error: Exception | None = None
    attempts = max(1, retries)
    for attempt in range(attempts):
        try:
            result = clean_generated_text(operation())
            if not result:
                raise RuntimeError("empty generation response")
            if not is_valid_generated_text(result):
                raise RuntimeError(
                    "invalid generation response: received HTML instead of model text; "
                    "check OPENAI_BASE_URL, it usually must end with /v1"
                )
            if validator is not None:
                raise_for_quality(validator(result))
            return result
        except Exception as exc:  # noqa: BLE001 - preserve final provider exception context.
            last_error = exc
            if attempt + 1 == attempts:
                break
            if not isinstance(exc, GenerationQualityError):
                time.sleep(min(2 ** attempt, 8))
    assert last_error is not None
    raise last_error


def extract_completion_content(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        choices = completion.get("choices") or []
        if choices:
            message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
            content = message.get("content") if isinstance(message, dict) else None
            if content is not None:
                return str(content)
        content = completion.get("content")
        if content is not None:
            return str(content)
    return completion.choices[0].message.content


def extract_completion_finish_reason(completion: Any) -> Any:
    if isinstance(completion, dict):
        choices = completion.get("choices") or []
        if choices and isinstance(choices[0], dict):
            return choices[0].get("finish_reason")
        return completion.get("finish_reason")
    choices = getattr(completion, "choices", None) or []
    return getattr(choices[0], "finish_reason", None) if choices else None


def build_openai_mgt_generator(
    *,
    api_model: str,
    api_key_env: str = "OPENAI_API_KEY",
    base_url: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    timeout: int = 120,
    reasoning_effort: str | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> Callable[[str], str]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"missing API key environment variable: {api_key_env}")
    if client_factory is None:
        from openai import OpenAI

        client_factory = OpenAI
    client = client_factory(api_key=api_key, base_url=base_url, timeout=timeout)

    def generate(prompt: str) -> str:
        request = {
            "model": api_model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        }
        if reasoning_effort is not None:
            request["reasoning_effort"] = reasoning_effort
        completion = client.chat.completions.create(**request)
        raise_for_quality(validate_finish_reason(extract_completion_finish_reason(completion)))
        return extract_completion_content(completion)

    return generate


def generate_local_text(
    prompt: str,
    *,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> str:
    import torch

    try:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:  # noqa: BLE001 - tokenizers differ in chat-template support.
        formatted = prompt

    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    input_device = (
        get_input_embeddings().weight.device
        if get_input_embeddings is not None
        else model.device
    )
    inputs = tokenizer([formatted], return_tensors="pt").to(input_device)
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
    return clean_generated_text(tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0])


def torch_dtype_from_name(name: str):
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"unsupported torch dtype: {name}") from exc


def build_local_mgt_generator(
    *,
    model_name_or_path: str,
    device: str,
    temperature: float = 0.7,
    max_new_tokens: int = 1024,
    torch_dtype: str = "float16",
    device_map: str | dict | None = None,
    max_memory: dict | None = None,
) -> Callable[[str], str]:
    tokenizer = load_tokenizer(model_name_or_path)
    model = load_causal_lm(
        model_name_or_path,
        device=device,
        torch_dtype=torch_dtype_from_name(torch_dtype),
        device_map=device_map,
        max_memory=max_memory,
    )

    def generate(prompt: str) -> str:
        return generate_local_text(
            prompt,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    return generate


def build_output_record(source, *, mgt, generator_name, generation_mode):
    return {"id": source["id"], "prompt": source["prompt"], "HWT": source["HWT"], "MGT": mgt, "generator": generator_name}



def output_record_matches_source(record, source):
    return all(record.get(key) == source.get(key) for key in ("id", "prompt", "HWT"))



def _pending_output_record(
    builder: Callable[[dict[str, Any], str | None], dict[str, Any]],
    source: dict[str, Any],
) -> dict[str, Any]:
    record = builder(source, None)
    if "generator" in record:
        record["generation_status"] = "pending"
        record.pop("generation_attempts", None)
        record.pop("generation_failure_reason", None)
    return record


def _completed_output_record(
    builder: Callable[[dict[str, Any], str | None], dict[str, Any]],
    source: dict[str, Any],
    mgt: str,
) -> dict[str, Any]:
    record = builder(source, mgt)
    if "generator" in record:
        record["generation_status"] = "complete"
        record.pop("generation_attempts", None)
        record.pop("generation_failure_reason", None)
    return record


def _failed_output_record(
    builder: Callable[[dict[str, Any], str | None], dict[str, Any]],
    source: dict[str, Any],
    *,
    attempts: int,
    reason: str,
) -> dict[str, Any]:
    record = builder(source, None)
    if "generator" in record:
        record["generation_status"] = "failed"
        record["generation_attempts"] = attempts
        record["generation_failure_reason"] = reason
    return record






def _generate_records_file(
    *,
    domain: str,
    source_records: list[dict[str, Any]],
    output_path: Path,
    generator: Callable[[str], str],
    generator_name: str,
    generation_mode: str,
    output_record_builder: Callable[[dict[str, Any], str | None], dict[str, Any]],
    retries: int = 1,
    concurrency: int = 1,
    show_progress: bool = True,
    quality_policy: QualityPolicy | None = None,
    overwrite: bool = False,
) -> MGTGenerationStats:
    quality_policy = quality_policy or QualityPolicy()
    existing_records = load_json(output_path) if output_path.exists() else []
    existing_by_id = {item.get("id"): item for item in existing_records}

    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    output_by_id: dict[Any, dict[str, Any]] = dict(existing_by_id)
    if len(existing_by_id) != len(existing_records):
        raise ValueError("duplicate existing output IDs")
    source_order = {row["id"]: i for i, row in enumerate(existing_records)}
    source_order.update({source.get("id"): index for index, source in enumerate(source_records)})
    pending: list[tuple[dict[str, Any], str]] = []
    generated = 0
    skipped = 0
    failed_ids: list[Any] = []
    failed_reasons: dict[Any, str] = {}

    def ordered_output() -> list[dict[str, Any]]:
        return sorted(output_by_id.values(), key=lambda item: source_order[item.get("id")])

    progress_context = (
        alive_bar(
            len(source_records),
            title=f"{domain} [{generator_name}]",
            enrich_print=False,
        )
        if show_progress
        else nullcontext(lambda count=1: None)
    )
    with progress_context as advance:
        for source in source_records:
            source_id = source.get("id")
            existing = existing_by_id.get(source_id)
            expected_words = int(source.get("word") or 0)
            if existing and not overwrite and not output_record_matches_source(existing, source):
                raise ValueError("existing output inputs differ; choose a new directory or --overwrite")
            if existing and existing.get("generator", generator_name) != generator_name:
                raise ValueError("existing generator differs; choose a new output directory")
            existing_issues = validate_mgt(
                existing.get("MGT") if existing else None,
                expected_words=expected_words,
                policy=quality_policy,
            )
            if (
                existing is not None
                and not overwrite
                and not existing_issues
                and output_record_matches_source(existing, source)
            ):
                output_by_id[source_id] = existing
                skipped += 1
                advance()
                continue
            if existing is None:
                output_by_id[source_id] = _pending_output_record(output_record_builder, source)
            prompt = build_generation_prompt(
                domain, source["prompt"], expected_words
            )
            pending.append((source, prompt))

        if pending:
            dump_json(output_path, ordered_output())

        if generation_mode == "api":
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(
                        run_with_retries,
                        lambda prompt=prompt: generator(prompt),
                        retries=retries,
                        validator=lambda text, source=source: validate_mgt(
                            text,
                            expected_words=int(source.get("word") or 0),
                            policy=quality_policy,
                        ),
                    ): source
                    for source, prompt in pending
                }
                for future in as_completed(futures):
                    source = futures[future]
                    source_id = source.get("id")
                    try:
                        mgt = future.result()
                    except Exception as exc:  # noqa: BLE001 - report after all API work completes.
                        failed_ids.append(source_id)
                        failed_reasons[source_id] = str(exc)
                        output_by_id[source_id] = existing_by_id.get(source_id) or _failed_output_record(
                            output_record_builder,
                            source,
                            attempts=retries,
                            reason=str(exc),
                        )
                        dump_json(output_path, ordered_output())
                    else:
                        output_by_id[source_id] = _completed_output_record(
                            output_record_builder, source, mgt
                        )
                        generated += 1
                        dump_json(output_path, ordered_output())
                    finally:
                        advance()
        else:
            for source, prompt in pending:
                try:
                    mgt = run_with_retries(
                        lambda: generator(prompt),
                        retries=retries,
                        validator=lambda text, source=source: validate_mgt(
                            text,
                            expected_words=int(source.get("word") or 0),
                            policy=quality_policy,
                        ),
                    )
                    output_by_id[source.get("id")] = _completed_output_record(
                        output_record_builder, source, mgt
                    )
                    generated += 1
                    dump_json(output_path, ordered_output())
                except Exception as exc:  # noqa: BLE001 - summarize exhausted local failures.
                    source_id = source.get("id")
                    failed_ids.append(source_id)
                    failed_reasons[source_id] = str(exc)
                    output_by_id[source_id] = existing_by_id.get(source_id) or _failed_output_record(
                        output_record_builder,
                        source,
                        attempts=retries,
                        reason=str(exc),
                    )
                    dump_json(output_path, ordered_output())
                finally:
                    advance()

    output_records = ordered_output()
    dump_json(output_path, output_records)
    failed_ids.sort(key=source_order.__getitem__)
    return MGTGenerationStats(
        domain=domain,
        output_path=output_path,
        total=len(source_records),
        generated=generated,
        skipped=skipped,
        failed=len(failed_ids),
        failed_ids=tuple(failed_ids),
        failed_reasons=tuple(
            f"{item_id}: {failed_reasons[item_id]}" for item_id in failed_ids
        ),
    )


def generate_domain_file(
    *, domain: str, source_dir: str | Path, output_dir: str | Path,
    subsets: list[str], text_num: int, generator: Callable[[str], str],
    generator_name: str, generation_mode: str, retries: int = 1,
    concurrency: int = 1, show_progress: bool = True,
    quality_policy: QualityPolicy | None = None, source_model: str = "gpt-4o",
    overwrite: bool = False,
    generation_settings: dict | None = None,
) -> MGTGenerationStats:
    from procdetect.data import load_dataset
    if text_num < 1:
        raise ValueError("text_num must be positive")
    all_rows = load_dataset(source_dir, domain, source_model)
    sources = [{**row, "word": len(re.findall(r"\b[\w]+(?:['-][\w]+)?\b", row["HWT"]))} for row in all_rows[:text_num]]
    output_path = Path(output_dir) / generation_filename(domain, generator_name)
    if output_path.resolve() == (Path(source_dir) / generation_filename(domain, source_model)).resolve():
        raise ValueError("generation output must be separate from the input dataset")
    if output_path.exists():
        known = {row["id"] for row in all_rows}
        if any(row.get("id") not in known for row in load_json(output_path)):
            raise ValueError("existing output has IDs outside the source dataset")
    if output_path.exists() and not overwrite and generation_settings is not None:
        if any(row.get("MGT") and row.get("generation_settings") != generation_settings for row in load_json(output_path)):
            raise ValueError("MGT generation settings differ; use --overwrite")
    return _generate_records_file(
        domain=domain, source_records=sources, output_path=output_path,
        generator=generator, generator_name=generator_name, generation_mode=generation_mode,
        output_record_builder=lambda source, mgt: {
            "id": source["id"], "prompt": source["prompt"], "HWT": source["HWT"],
            "MGT": mgt, "generator": generator_name, "generation_settings": generation_settings,
        }, retries=retries, concurrency=concurrency, show_progress=show_progress,
        quality_policy=quality_policy, overwrite=overwrite,
    )


def load_mgt_config(path: str | Path, *, repo_root: Path) -> MGTGenerationConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    api = raw.get("api", {}) or {}
    local = raw.get("local", {}) or {}
    quality_policy = QualityPolicy.from_mapping(raw.get("quality"))
    api_concurrency = int(api.get("concurrency", 1))
    if api_concurrency < 1:
        raise ValueError("api.concurrency must be at least 1")
    return MGTGenerationConfig(
        name=raw["name"],
        source_dir=repo_root / raw.get("source_dir", "datasets"),
        output_dir=repo_root / raw["output_dir"],
        mode=raw["mode"],
        domains=list(raw.get("domains", ["arxiv", "writing_prompt", "xsum"])),
        subsets=list(raw.get("subsets", ["main"])),
        text_num=int(raw.get("text_num", 1000)),
        seed=int(raw.get("seed", 511)),
        device=resolve_device(raw.get("device", "cuda:0")),
        api_model=api.get("model"),
        api_key_env=api.get("key_env", "OPENAI_API_KEY"),
        api_base_url=api.get("base_url"),
        api_base_url_env=api.get("base_url_env", "OPENAI_BASE_URL"),
        api_temperature=float(api.get("temperature", 0.7)),
        api_max_tokens=int(api.get("max_tokens", 1024)),
        api_timeout=int(api.get("timeout", 120)),
        api_retries=int(api.get("retries", quality_policy.max_attempts)),
        api_concurrency=api_concurrency,
        api_reasoning_effort=api.get("reasoning_effort"),
        local_model_name=local.get("model_name"),
        local_model_path=str(repo_root / (local.get("model_path") or raw.get("model_paths", {}).get(local.get("model_name")))) if (local.get("model_path") or raw.get("model_paths", {}).get(local.get("model_name"))) else None,
        local_temperature=float(local.get("temperature", 0.7)),
        local_max_new_tokens=int(local.get("max_new_tokens", 1024)),
        local_torch_dtype=local.get("torch_dtype", "float16"),
        local_device_map=local.get("device_map"),
        local_max_memory=local.get("max_memory"),
        quality_policy=quality_policy,
        source_model=raw.get("source_model", "gpt-4o"),
    )


def build_generator_from_config(config: MGTGenerationConfig) -> tuple[Callable[[str], str], str, int]:
    if config.mode == "api":
        if not config.api_model:
            raise ValueError("api.model is required for API MGT generation")
        return (
            build_openai_mgt_generator(
                api_model=config.api_model,
                api_key_env=config.api_key_env,
                base_url=resolve_api_base_url(config.api_base_url, config.api_base_url_env),
                temperature=config.api_temperature,
                max_tokens=config.api_max_tokens,
                timeout=config.api_timeout,
                reasoning_effort=config.api_reasoning_effort,
            ),
            config.api_model,
            config.api_retries,
        )
    if config.mode == "local":
        model_name_or_path = config.local_model_path or config.local_model_name
        if not model_name_or_path:
            raise ValueError("local.model_path or local.model_name is required for local MGT generation")
        generator_name = config.local_model_name or Path(model_name_or_path).name
        return (
            build_local_mgt_generator(
                model_name_or_path=model_name_or_path,
                device=config.device,
                temperature=config.local_temperature,
                max_new_tokens=config.local_max_new_tokens,
                torch_dtype=config.local_torch_dtype,
                device_map=config.local_device_map,
                max_memory=config.local_max_memory,
            ),
            generator_name,
            config.quality_policy.max_attempts,
        )
    raise ValueError(f"unsupported MGT generation mode: {config.mode}")


def run_mgt_generation(
    config: MGTGenerationConfig,
    generator: Callable[[str], str] | None = None,
    generator_name: str | None = None,
    show_progress: bool = True,
) -> list[MGTGenerationStats]:
    from procdetect.utils.experiments import seed_everything
    seed_everything(config.seed)
    retries = (
        config.api_retries
        if config.mode == "api"
        else config.quality_policy.max_attempts
    )
    if generator is None or generator_name is None:
        generator, generator_name, retries = build_generator_from_config(config)

    stats = []
    for domain in config.domains:
        stats.append(
            generate_domain_file(
                domain=domain,
                source_dir=config.source_dir,
                output_dir=config.output_dir,
                subsets=config.subsets,
                source_model=config.source_model, overwrite=config.overwrite,
                generation_settings={"seed":config.seed, "reasoning_effort":config.api_reasoning_effort, "dtype":config.local_torch_dtype, "endpoint": resolve_api_base_url(config.api_base_url, config.api_base_url_env) if config.mode == "api" else None, "checkpoint": config.local_model_path if config.mode == "local" else None, "mode": config.mode, "model": config.api_model if config.mode == "api" else config.local_model_name, "temperature": config.api_temperature if config.mode == "api" else config.local_temperature, "max_tokens": config.api_max_tokens if config.mode == "api" else config.local_max_new_tokens},
                text_num=config.text_num,
                generator=generator,
                generator_name=generator_name,
                generation_mode=config.mode,
                retries=retries,
                concurrency=config.api_concurrency if config.mode == "api" else 1,
                show_progress=show_progress,
                quality_policy=config.quality_policy,
            )
        )
    return stats










def format_stats(stats: MGTGenerationStats) -> str:
    message = (
        f"{stats.domain}: total={stats.total}, generated={stats.generated}, "
        f"skipped={stats.skipped}, failed={stats.failed}, output={stats.output_path}"
    )
    if stats.failed_ids:
        message += f", failed_ids={list(stats.failed_ids)}"
    if stats.failed_reasons:
        message += f", failed_reasons={list(stats.failed_reasons)}"
    return message


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--subset", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def run_cli(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from procdetect.utils.paths import REPO_ROOT, subset_count
    from dataclasses import replace
    repo_root = REPO_ROOT
    config = load_mgt_config(args.config, repo_root=repo_root)
    config = replace(config, text_num=subset_count(args.subset) if args.subset is not None else config.text_num, overwrite=args.overwrite)
    results = run_mgt_generation(config)
    for stats in results:
        print(format_stats(stats))
    return 1 if any(stats.failed for stats in results) else 0




