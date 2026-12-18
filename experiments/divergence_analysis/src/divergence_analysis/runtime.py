#!/usr/bin/env python3
"""Unified Divergence runner: smoke, experiment-a, experiment-b, report."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from procdetect.utils.paths import REPO_ROOT as ROOT, project_path

from divergence_analysis.data import load_all_cells
from divergence_analysis.progress import DivergenceProgress
from divergence_analysis.records import write_records
from divergence_analysis.scorer_adapter import DivergenceScorer
from divergence_analysis.statistics_v2 import benjamini_hochberg, correlation_summary, paired_summary, tertile_summary
from shared_utils.runtime import resolve_device, validate_device


def config_path() -> Path:
    return ROOT / "experiments/divergence_analysis/configs/main.yaml"


def load_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def selected_device(config: dict, cli_device: str | None = None) -> str:
    return resolve_device(cli_device, str(config.get("models", {}).get("device", "cuda:0")))


def load_alignment_config(path: Path, device: str | None = None):
    from alignment_ablation.config import load_experiment_config
    if device is None:
        return load_experiment_config(path)
    previous = os.environ.get("DEVICE")
    os.environ["DEVICE"] = device
    try:
        return load_experiment_config(path)
    finally:
        if previous is None:
            os.environ.pop("DEVICE", None)
        else:
            os.environ["DEVICE"] = previous


def output_root(config):
    return project_path(config["output"]["result_dir"])


def _progress(total: int, title: str, unit: str, mode: str):
    if mode == "auto":
        return DivergenceProgress(total, title, unit)
    return DivergenceProgress(total, title, unit, mode=mode)


def validate_paired_inputs(config, cells=None):
    from dataclasses import asdict
    if cells is None:
        cells = load_all_cells(config["analysis"] | {"release_dir": str(project_path(config["data"]["release_dir"])), "datasets":config["datasets"], "generators":config["llms"], "max_samples":int(config["data"]["expected_records"])})
    root = output_root(config)/"experiment_a"
    saved = json.loads((root/"inputs.json").read_text())
    if saved["inputs"] != [asdict(r) for r in cells] or any(saved["config"][k] != config[k] for k in ("data","models","sampling","scoring","datasets","llms","seeds")):
        raise ValueError("paired divergence inputs/settings differ; rerun the paired phase")
    scores = json.loads((root/"raw_divergence_records.json").read_text())
    expected = {(r.sample_key,c) for r in cells for c in ("text_only","reference_prompt","reconstructed_prompt")}
    actual = [(r["sample_key"],r["condition"]) for r in scores]
    if len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError("paired divergence score IDs/conditions differ")


def _json_report(path, value):
    import math
    from procdetect.data import dump_json
    def clean(x):
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        if isinstance(x,float) and not math.isfinite(x): return None
        return x
    dump_json(path,clean(value))


def _correlation(x,y,**kwargs):
    if len(x)<3:
        return {"n":len(x),"status":"insufficient_pairs","minimum_pairs":3}
    return correlation_summary(x,y,**kwargs)


def _reuse_binding(config, cells, phase, overwrite):
    from dataclasses import asdict
    binding = {"config":config, "inputs":[asdict(r) for r in cells]}
    if phase == "experiment_b":
        validate_paired_inputs(config, cells)
        binding["paired_scores"] = json.loads((output_root(config)/"experiment_a/raw_divergence_records.json").read_text())
    path = output_root(config) / phase / "inputs.json"
    if path.exists() and not overwrite:
        if json.loads(path.read_text()) != binding:
            raise ValueError("divergence inputs/settings differ; use --overwrite")
        return None
    return binding


def run_a(smoke: bool, *, device: str | None = None, progress_mode: str = "auto", overwrite=False) -> Path:
    import pandas as pd
    config = load_yaml(config_path())
    cells = load_all_cells(config["analysis"] | {"release_dir": str(project_path(config["data"]["release_dir"])), "datasets": config["datasets"], "generators": config["llms"], "max_samples": int(config["data"]["expected_records"])}, smoke=smoke)
    reuse = _reuse_binding(config, cells, "experiment_a", overwrite)
    if reuse is None:
        return output_root(config) / "experiment_a"
    resolved_device = selected_device(config, device)
    validate_device(resolved_device)
    alignment = load_alignment_config(config_path(), resolved_device) if device is not None else load_alignment_config(config_path())
    scorer = DivergenceScorer(alignment)
    stats_kwargs = {"seed":int(config["seeds"][0]),"repetitions":int(config["analysis"].get("bootstrap_repetitions",10000))}
    rows = []
    out = output_root(config) / "experiment_a"
    out.mkdir(parents=True, exist_ok=True)
    failures = []
    with _progress(len(cells), "Experiment A", "sample", progress_mode) as progress:
        for record in cells:
            progress.set_cell(record.dataset, record.generator)
            try:
                scored = scorer.score(record, int(config["seeds"][0]))
            except Exception as exc:
                failures.append({
                    "sample_key": record.sample_key,
                    "dataset": record.dataset,
                    "generator": record.generator,
                    "stage": "experiment-a",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                progress.fail()
                continue
            rows.extend(
                item.to_dict() | {"delta_d_values": list(item.delta_d_values)}
                for item in scored
            )
            progress.update()
    write_records(out / "failures.json", failures)
    if failures:
        raise RuntimeError(
            f"Experiment A failed for {len(failures)} of {len(cells)} samples; "
            f"see {out / 'failures.json'}. No summary results were written."
        )
    write_records(out / "raw_divergence_records.json", rows)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "raw_divergence_records.csv", index=False)
    frame.to_parquet(out / "raw_divergence_records.parquet", index=False)
    pivot = frame.pivot(index=["sample_key", "dataset", "generator"], columns="condition", values="delta_d_mean").reset_index()
    pivot["difference_reference_minus_text_only"] = pivot["reference_prompt"] - pivot["text_only"]
    pivot["difference_reconstructed_minus_text_only"] = pivot["reconstructed_prompt"] - pivot["text_only"]
    pivot.to_csv(out / "paired_divergence.csv", index=False)
    summary = {
        "scope": {"smoke": smoke, "records": int(len(cells)), "cells": len({(r.dataset, r.generator) for r in cells})},
        "primary_reference_vs_text_only": paired_summary(pivot["text_only"], pivot["reference_prompt"], **stats_kwargs),
        "extension_reconstructed_vs_text_only": paired_summary(pivot["text_only"], pivot["reconstructed_prompt"], **stats_kwargs),
    }
    by_cell = []
    for (dataset, generator), group in pivot.groupby(["dataset", "generator"], sort=True):
        result = paired_summary(group["text_only"], group["reference_prompt"], **stats_kwargs)
        by_cell.append({"dataset": dataset, "generator": generator, **result})
    corrected = benjamini_hochberg([item["wilcoxon"]["p_value"] for item in by_cell])
    for item, value in zip(by_cell, corrected):
        item["wilcoxon_p_bh"] = value
    _json_report(out / "experiment_a_summary.json", summary)
    pd.DataFrame(by_cell).to_csv(out / "experiment_a_by_cell.csv", index=False)
    (out / "experiment_a_report.md").write_text(
        "# Divergence Experiment A\n\n"
        f"Samples: {len(pivot)}\n\n"
        f"Reference minus text-only mean difference: {summary['primary_reference_vs_text_only']['mean_difference']:.8f}\n",
        encoding="utf-8",
    )
    from procdetect.data import dump_json
    dump_json(out / "inputs.json", reuse)
    return out


def run_b(smoke: bool, *, device: str | None = None, progress_mode: str = "auto", overwrite=False) -> Path:
    import pandas as pd
    config = load_yaml(config_path())
    cells = load_all_cells(config["analysis"] | {"release_dir": str(project_path(config["data"]["release_dir"])), "datasets": config["datasets"], "generators": config["llms"], "max_samples": int(config["data"]["expected_records"])}, smoke=smoke)
    reuse = _reuse_binding(config, cells, "experiment_b", overwrite)
    if reuse is None:
        return output_root(config) / "experiment_b"
    exp_a = output_root(config) / "experiment_a" / "raw_divergence_records.csv"
    if not exp_a.exists():
        raise FileNotFoundError("run experiment-a before experiment-b")
    scores = pd.DataFrame(json.loads(exp_a.with_suffix(".json").read_text()))
    score_map = scores.set_index(["sample_key", "condition"])["delta_d_mean"]
    out = output_root(config) / "experiment_b"
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    stats_kwargs = {"seed":int(config["seeds"][0]),"repetitions":int(config["analysis"].get("bootstrap_repetitions",10000))}
    try:
        validate_device(selected_device(config, device))
        from prompt_ablation.similarity import BGEEncoder, EmbeddingStore, collect_unique_texts, semantic_similarity, text_hash
        encoder = BGEEncoder(config["analysis"]["similarity_model"], device=selected_device(config, device), dtype="float32" if selected_device(config,device)=="cpu" else "float16", batch_size=64, chunk_tokens=480, chunk_overlap=96)
    except Exception as exc:
        raise RuntimeError(f"BGE similarity analysis requires local model/dependencies: {exc}") from exc
    for label, prompt_field, condition in (
        ("reference", "reference_prompt", "reference_prompt"),
        ("reconstructed", "reconstructed_prompt", "reconstructed_prompt"),
    ):
        records = []
        with _progress(len(cells), f"Experiment B | prepare {label}", "sample", progress_mode) as progress:
            for item in cells:
                progress.set_cell(item.dataset, item.generator)
                digest_prompt = text_hash(getattr(item, prompt_field))
                digest_text = text_hash(item.text)
                records.append({
                    "sample_key": item.sample_key,
                    "dataset": item.dataset,
                    "generator": item.generator,
                    "prompt": getattr(item, prompt_field),
                    "text": item.text,
                    "prompt_hash": digest_prompt,
                    "text_hash": digest_text,
                    "divergence": float(score_map[(item.sample_key, condition)]),
                })
                progress.update()
        cache = out / "embedding_cache" / label
        if overwrite and cache.exists():
            import shutil
            shutil.rmtree(cache)
        store = EmbeddingStore(cache, json.dumps({"model":config["analysis"]["similarity_model"],"chunk_tokens":480,"chunk_overlap":96},sort_keys=True))
        store_values = collect_unique_texts(records, ("prompt", "text"))
        pending_count = sum(digest not in store for digest in store_values)
        if pending_count:
            with _progress(pending_count, f"Experiment B | encode {label}", "text", progress_mode) as progress:
                encoder.encode_missing(
                    store_values,
                    store,
                    progress=False,
                    progress_callback=progress.update,
                )
        with _progress(len(records), f"Experiment B | merge {label}", "sample", progress_mode) as progress:
            for row in records:
                progress.set_cell(row["dataset"], row["generator"])
                row["similarity"] = semantic_similarity(
                    store[text_hash(row["prompt"])],
                    store[text_hash(row["text"])],
                )["cosine"]
                progress.update()
        frame = pd.DataFrame(records)
        frame.to_csv(out / f"{label}_similarity_divergence.csv", index=False)
        by_cell = []
        groups = list(frame.groupby(["dataset", "generator"], sort=True))
        with _progress(len(groups) + 1, f"Experiment B | statistics {label}", "group", progress_mode) as progress:
            for (dataset, generator), group in groups:
                progress.set_cell(dataset, generator)
                by_cell.append({
                    "dataset": dataset,
                    "generator": generator,
                    "correlation": _correlation(group["similarity"], group["divergence"], **stats_kwargs),
                    "tertiles": tertile_summary(group["similarity"], group["divergence"]) if len(group)>=3 else [],
                })
                progress.update()
            progress.set_detail("aggregate all cells")
            aggregate_correlation = _correlation(frame["similarity"], frame["divergence"], **stats_kwargs)
            aggregate_tertiles = tertile_summary(frame["similarity"], frame["divergence"]) if len(frame)>=3 else []
            progress.update()
        _json_report(out / f"{label}_by_cell.json", by_cell)
        result[label] = {
            "correlation": aggregate_correlation,
            "tertiles": aggregate_tertiles,
            "by_cell": by_cell,
        }
    _json_report(out / "experiment_b_summary.json", result)
    from procdetect.data import dump_json
    dump_json(out / "inputs.json", reuse)
    return out


