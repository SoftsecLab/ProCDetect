from __future__ import annotations

import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from efficiency_benchmark.config import BenchmarkConfig, input_path, stable_hash


def read_records(path):
    from procdetect.data import load_json
    return load_json(path)


def _sync_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_cuda_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _cuda_metrics() -> dict[str, float | None]:
    import torch

    if not torch.cuda.is_available():
        return {"torch_peak_allocated_mib": None, "torch_peak_reserved_mib": None}
    divisor = 1024**2
    return {
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / divisor,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / divisor,
    }


def _seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _common_mapping(config: BenchmarkConfig, raw: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    return {
        **raw,
        "data_dir": str(config.data_dir.relative_to(config.repo_root)),
        "output_dir": str(output_dir.relative_to(config.repo_root)),
        "datasets": [config.dataset],
        "llms": [config.llm],
        "text_num": config.text_num,
        "seed": int(raw.get("seed", 511)),
        "device": config.device,
    }


def _build_method(config: BenchmarkConfig, method: str, run_dir: Path):
    raw = dict(config.methods[method])
    kind = raw.pop("kind")
    output_dir = run_dir / "method_outputs"
    mapping = _common_mapping(config, raw, output_dir)
    if kind in {"procdetect_score", "procdetect_end_to_end"}:
        from procdetect.methods.revise import ReviseConfig, ReviseScorer

        if kind == "procdetect_end_to_end" and mapping.get("prompt_generator") != "model1":
            raise ValueError("ProCDetect end-to-end prompt_generator must be model1")
        revise = ReviseConfig(
            data_dir=config.data_dir,
            output_dir=output_dir,
            prompt_source=config.prompt_source,
            datasets=[config.dataset],
            llms=[config.llm],
            model1_name=str(mapping["model1_name"]),
            model2_name=str(mapping["model2_name"]),
            device=config.device,
            text_num=config.text_num,
            num_samples=int(mapping.get("num_samples", 10)),
            time_samples=int(mapping.get("time_samples", 3)),
            seed=int(mapping.get("seed", 511)),
            denominator_mode=str(mapping.get("denominator_mode", "cross_entropy_log_abs_difference")),
            token_alignment_mode=str(mapping.get("token_alignment_mode", "sampled_cross_vocab")),
            cross_vocab_backend=str(mapping.get("cross_vocab_backend", "optimized")),
            model_paths=dict(mapping.get("model_paths") or {}),
        )
        return kind, ReviseScorer(revise), revise, mapping
    if kind == "token_statistics":
        from procdetect.methods.token_statistics import (
            TokenStatisticsScorer,
            token_statistics_config_from_mapping,
        )

        parsed = token_statistics_config_from_mapping(mapping, repo_root=config.repo_root)
        return kind, TokenStatisticsScorer(parsed), parsed, mapping
    if kind == "perturbation":
        from procdetect.methods.detect_gpt import (
            PerturbationScorer,
            perturbation_config_from_mapping,
        )

        mapping["artifact_dir"] = str((run_dir / "perturbations").relative_to(config.repo_root))
        parsed = perturbation_config_from_mapping(mapping, repo_root=config.repo_root)
        return kind, PerturbationScorer(parsed), parsed, mapping
    if kind == "fast_detect":
        from procdetect.methods.fast_detect_gpt import FastDetectScorer, fast_detect_config_from_mapping

        parsed = fast_detect_config_from_mapping(mapping, repo_root=config.repo_root)
        return kind, FastDetectScorer(parsed), parsed, mapping
    if kind == "binoculars":
        from procdetect.methods.binoculars import BinocularsScorer, binoculars_config_from_mapping

        parsed = binoculars_config_from_mapping(mapping, repo_root=config.repo_root)
        return kind, BinocularsScorer(parsed), parsed, mapping
    if kind == "preference_divergence":
        from procdetect.methods.preference_divergence import (
            PreferenceDivergenceScorer,
            preference_divergence_config_from_mapping,
        )

        parsed = preference_divergence_config_from_mapping(mapping, repo_root=config.repo_root)
        if parsed.sequential_model_loading:
            raise ValueError("efficiency benchmark requires joint Preference Divergence model loading")
        return kind, PreferenceDivergenceScorer(parsed), parsed, mapping
    raise ValueError(f"unsupported method kind: {kind}")


def _warmup(kind: str, scorer, config: BenchmarkConfig, parsed) -> None:
    from procdetect.data import load_dataset, load_prompt_records

    records = load_dataset(config.data_dir, config.dataset, config.llm)[: config.warmup_pairs]
    if not records:
        return
    if kind == "procdetect_score":
        prompts = load_prompt_records(
            config.data_dir, config.prompt_source, config.dataset, config.llm
        )
        for index, item in enumerate(records):
            scorer.score_text(item["HWT"], prompts[index]["HWT_prompt"])
    elif kind == "procdetect_end_to_end":
        from procdetect.generation.mgt_generation import run_with_retries
        from procdetect.generation.prompt_reconstruction import generate_local_prompt
        from procdetect.generation.quality import QualityPolicy, validate_prompt

        mapping = config.methods["procdetect_end_to_end"]
        policy = QualityPolicy(
            prompt_min_words=int(mapping.get("prompt_min_words", 5)),
            max_attempts=int(mapping.get("max_attempts", 5)),
        )
        for item in records:
            prompt = run_with_retries(
                lambda text=item["HWT"]: generate_local_prompt(
                    text,
                    tokenizer=scorer.tokenizer1,
                    model=scorer.model1,
                    temperature=float(mapping.get("prompt_temperature", 0.7)),
                    max_new_tokens=int(mapping.get("prompt_max_new_tokens", 512)),
                ),
                retries=policy.max_attempts,
                validator=lambda value: validate_prompt(value, policy=policy),
            )
            scorer.score_text(item["HWT"], prompt)
    elif kind == "token_statistics":
        scorer.score_batch([records[0]["HWT"]], context="benchmark warmup")
    elif kind == "perturbation":
        text = scorer.prepare_text(records[0]["HWT"])
        perturbed = scorer.perturb_batch([text])
        scorer.score_texts([text, *perturbed], context="benchmark warmup")
        scorer.rng = np.random.default_rng(parsed.seed)
    elif kind == "fast_detect":
        scorer.score_text(
            records[0]["HWT"],
            dataset_name=f"{config.dataset}_{config.llm}",
            record_id=records[0]["id"],
            field="HWT",
        )
    elif kind in {"binoculars", "preference_divergence"}:
        scorer.score_batch([records[0]["HWT"]], context="benchmark warmup")
    _sync_cuda()


def _run_procdetect(kind: str, scorer, config: BenchmarkConfig, mapping):
    from procdetect.data import load_dataset, load_prompt_records
    from procdetect.generation.mgt_generation import run_with_retries
    from procdetect.generation.prompt_reconstruction import generate_local_prompt
    from procdetect.generation.quality import QualityPolicy, validate_prompt
    from procdetect.evaluation.metrics import get_metrics

    records = load_dataset(config.data_dir, config.dataset, config.llm)[: config.text_num]
    prompt_records = None
    if kind == "procdetect_score":
        prompt_records = load_prompt_records(
            config.data_dir, config.prompt_source, config.dataset, config.llm
        )[: config.text_num]
    policy = QualityPolicy(
        prompt_min_words=int(mapping.get("prompt_min_words", 5)),
        max_attempts=int(mapping.get("max_attempts", 5)),
    )
    generated = []
    raw_results = []
    dataset_name = f"{config.dataset}_{config.llm}"
    for index, item in enumerate(tqdm(records, desc=f"Benchmark {kind}")):
        used_prompts = {}
        row = {"id": item["id"], "HWT": item["HWT"], "MGT": item["MGT"]}
        for field in ("HWT", "MGT"):
            if prompt_records is not None:
                prompt = prompt_records[index][f"{field}_prompt"]
            else:
                prompt = run_with_retries(
                    lambda text=item[field]: generate_local_prompt(
                        text,
                        tokenizer=scorer.tokenizer1,
                        model=scorer.model1,
                        temperature=float(mapping.get("prompt_temperature", 0.7)),
                        max_new_tokens=int(mapping.get("prompt_max_new_tokens", 512)),
                    ),
                    retries=policy.max_attempts,
                    validator=lambda value: validate_prompt(value, policy=policy),
                )
            used_prompts[field] = prompt
            row[f"{field}_prompt"] = prompt
            row[f"{field}_crit"] = scorer.score_text(item[field], prompt)
        generated.append({"id": item["id"], "HWT_prompt": used_prompts["HWT"], "MGT_prompt": used_prompts["MGT"]})
        raw_results.append(row)
    predictions = {
        "HWT": [float(item["HWT_crit"]) for item in raw_results],
        "MGT": [float(item["MGT_crit"]) for item in raw_results],
    }
    fpr, tpr, auroc, precision, recall, pr_auc, threshold, f1 = get_metrics(
        predictions["HWT"], predictions["MGT"]
    )
    result = {
        "name": kind,
        "info": {"dataset": dataset_name, "text_num": len(records), "prompt_mode": kind},
        "predictions": predictions,
        "raw_results": raw_results,
        "metrics": {"roc_auc": auroc, "fpr": fpr, "tpr": tpr},
        "pr_metrics": {"pr_auc": pr_auc, "precision": precision, "recall": recall},
        "threshold": {"threshold": threshold, "f1": f1},
    }
    return result, generated if kind == "procdetect_end_to_end" else None


def _run_baseline(kind: str, scorer, config: BenchmarkConfig, parsed) -> dict[str, Any]:
    from procdetect.utils.experiments import selected_records

    records = selected_records(parsed, config.dataset, config.llm)
    dataset_name = f"{config.dataset}_{config.llm}"
    if kind == "token_statistics":
        methods = parsed.methods or []
        totals = {method: 0.0 for method in methods}
        for start in tqdm(
            range(0, len(records), parsed.batch_size),
            desc=f"Benchmark token statistics {dataset_name}",
        ):
            batch = records[start : start + parsed.batch_size]
            for field in ("HWT", "MGT"):
                scores = scorer.score_batch(
                    [item[field] for item in batch],
                    context=f"{dataset_name} field={field} start={start}",
                )
                for item_scores in scores:
                    for method in methods:
                        totals[method] += float(item_scores[method])
        return {"score_checksums": totals}
    if kind == "perturbation":
        artifacts = []
        for item in tqdm(records, desc=f"Benchmark perturb {dataset_name}"):
            scored_hwt = scorer.prepare_text(item["HWT"])
            scored_mgt = scorer.prepare_text(item["MGT"])
            perturbed = scorer.perturb_batch(
                [scored_hwt] * parsed.n_perturbations
                + [scored_mgt] * parsed.n_perturbations
            )
            artifacts.append(
                {
                    "id": item["id"],
                    "HWT": item["HWT"],
                    "MGT": item["MGT"],
                    "scored_HWT": scored_hwt,
                    "scored_MGT": scored_mgt,
                    "perturbed_HWT": perturbed[: parsed.n_perturbations],
                    "perturbed_MGT": perturbed[parsed.n_perturbations :],
                }
            )
        by_method = scorer.process(artifacts, dataset_name)
        return {
            "score_checksums": {
                method: sum(float(row["HWT_crit"]) + float(row["MGT_crit"]) for row in rows)
                for method, rows in by_method.items()
            }
        }
    if kind == "fast_detect":
        result = scorer.process_records(records, dataset_name)
        return {
            "score_checksum": sum(result["predictions"]["HWT"])
            + sum(result["predictions"]["MGT"])
        }
    if kind in {"binoculars", "preference_divergence"}:
        checksum = 0.0
        for start in tqdm(
            range(0, len(records), parsed.batch_size),
            desc=f"Benchmark {kind} {dataset_name}",
        ):
            batch = records[start : start + parsed.batch_size]
            for field in ("HWT", "MGT"):
                checksum += sum(
                    scorer.score_batch(
                        [item[field] for item in batch],
                        context=f"{dataset_name} field={field} start={start}",
                    )
                )
        return {"score_checksum": checksum}
    raise ValueError(f"unsupported baseline kind: {kind}")


def execute(config: BenchmarkConfig, method: str, repeat: int, run_dir: Path) -> dict[str, Any]:
    import torch

    if method not in config.methods:
        raise KeyError(f"unknown benchmark method: {method}")
    try:
        run_dir.resolve().relative_to(config.workspace.resolve())
    except ValueError as exc:
        raise ValueError("run_dir must stay inside the benchmark workspace") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the formal efficiency benchmark")
    run_dir.mkdir(parents=True, exist_ok=True)
    model_started = time.perf_counter()
    kind, scorer, parsed, mapping = _build_method(config, method, run_dir)
    _sync_cuda()
    model_load_seconds = time.perf_counter() - model_started
    _warmup(kind, scorer, config, parsed)
    _seed(int(mapping.get("seed", 511)))
    _reset_cuda_peak()
    _sync_cuda()
    compute_started = time.perf_counter()
    if kind.startswith("procdetect_"):
        result, generated = _run_procdetect(kind, scorer, config, mapping)
        output_summary = {
            "score_checksum": sum(result["predictions"]["HWT"])
            + sum(result["predictions"]["MGT"])
        }
    else:
        output_summary = _run_baseline(kind, scorer, config, parsed)
    _sync_cuda()
    compute_seconds = time.perf_counter() - compute_started
    texts = config.text_num * 2
    row = {
        "schema_version": 2,
        "status": "complete",
        "method": method,
        "kind": kind,
        "repeat": repeat,
        "dataset": f"{config.dataset}_{config.llm}",
        "records": config.text_num,
        "texts": texts,
        "model_load_seconds": model_load_seconds,
        "compute_seconds": compute_seconds,
        "seconds_per_text": compute_seconds / texts,
        "texts_per_second": texts / compute_seconds,
        "dataset_path": input_path(config.dataset_path),
        "prompt_path": input_path(config.prompt_path) if kind == "procdetect_score" else None,
        "method_settings": stable_hash(config.methods[method]),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": config.device,
        **_cuda_metrics(),
    }
    path = run_dir / "worker_metrics.json"
    path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    output_dir = run_dir / "method_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(output_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if kind.startswith("procdetect_"):
        from procdetect.data import dump_json

        dump_json(output_dir / f"{config.dataset}_{config.llm}_result.json", result)
        if generated is not None:
            dump_json(
                run_dir / "generated_prompts" / f"{config.dataset}_{config.llm}.json",
                generated,
            )
    return row
