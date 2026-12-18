#!/usr/bin/env python3
"""Run only the new Formula formula variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from procdetect.utils.paths import REPO_ROOT as ROOT, project_path

from formula_ablation.data import load_formula_cell
from formula_ablation.formulas import NEW_VARIANTS
from formula_ablation.scorer import build_scorer
from shared_utils.runtime import RuntimeProgress, resolve_device, resolve_progress_mode, validate_device


def load_config(path: Path, *, device: str | None = None) -> dict:
    import yaml

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.parent
    for section, keys in (("data", ("release_dir",)), ("reference", ("mechanism_result_dir",)), ("output", ("extension_dir", "report_dir"))):
        for key in keys:
            config[section][key] = str(project_path(config[section][key]))
    config["models"]["device"] = resolve_device(device, config["models"].get("device"))
    return config


def stable_seed(base: int, dataset: str, generator: str, record_id: object, side: str) -> int:
    payload = "|".join(map(str, (base, dataset, generator, record_id, side, "sampling"))).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def config_path() -> Path:
    return ROOT / "experiments/formula_ablation/configs/main.yaml"


def verify(config: dict, *, progress_mode: str = "auto") -> None:
    release = Path(config["data"]["release_dir"])
    reference = Path(config["reference"]["mechanism_result_dir"])
    datasets = config["data"]["datasets"]
    generators = config["data"]["generators"]
    with RuntimeProgress(len(datasets) * len(generators), "Formula verify", "cell", mode=progress_mode) as progress:
        for dataset in datasets:
            for generator in generators:
                progress.set_cell(dataset, generator)
                load_formula_cell(release, dataset, generator, config["data"]["prompt_source"], int(config["data"]["expected_records"]))
                from formula_ablation.data import load_existing_mechanism_cell
                current = load_formula_cell(release, dataset, generator, config["data"]["prompt_source"], int(config["data"]["expected_records"]))
                old_rows = load_existing_mechanism_cell(reference, dataset, generator, len(current))
                if [r["id"] for r in old_rows] != [r["id"] for r in current]:
                    raise ValueError("mechanism reference IDs differ")
                import json
                old = reference / "p1_falcon3i_to_llama3i" / f"{dataset}_{generator}_result.json"
                if not old.exists():
                    progress.fail()
                    raise FileNotFoundError(f"missing read-only reference result: {old}")
                payload = json.loads(old.read_text())
                info = payload.get("info", {})
                pair = info.get("pair", {})
                if pair.get("model1") != config["models"]["model1_name"] or pair.get("model2") != config["models"]["model2_name"]:
                    raise ValueError("mechanism reference model pair differs")
                if any(info.get(k) != config["sampling"][k] for k in ("num_samples", "time_samples", "seed")):
                    raise ValueError("mechanism reference sampling settings differ")
                for row, record in zip(payload["raw_results"], current, strict=True):
                    for side in ("HWT", "MGT"):
                        if row.get(side) != record[side] or row.get(f"{side}_prompt") != record[f"{side}_prompt"]:
                            raise ValueError("mechanism reference text/prompt differs")
                progress.update()
    print("Formula verification passed; mechanism_ablation was not modified.")


def run(config: dict, *, smoke: bool = False, overwrite: bool = False, progress_mode: str = "auto") -> Path:
    progress_mode = resolve_progress_mode(progress_mode)
    verify(config, progress_mode=progress_mode)
    output_dir = Path(config["output"]["extension_dir"])
    max_records = int(config["data"]["expected_records"])
    if smoke:
        output_dir = output_dir / "smoke"
        max_records = min(2, max_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    validate_device(config["models"]["device"])
    scorer = build_scorer(config)
    datasets = config["data"]["datasets"]
    generators = config["data"]["generators"]
    total_records = len(datasets) * len(generators) * max_records
    with RuntimeProgress(total_records, "Formula run", "record", mode=progress_mode) as run_progress:
        for dataset in datasets:
            for generator in generators:
                run_progress.set_detail(f"{dataset}/{generator}")
                path = output_dir / f"{dataset}_{generator}_result.json"
                records = load_formula_cell(Path(config["data"]["release_dir"]), dataset, generator, config["data"]["prompt_source"], max_records)
                reuse_settings = {k: config[k] for k in ("models", "sampling", "data")}
                if path.exists() and not overwrite:
                    from procdetect.utils.inputs import validate_scored_inputs
                    saved = json.loads(path.read_text())
                    if saved.get("info", {}).get("scoring_settings") != reuse_settings or len(saved["raw_results"]) != len(records):
                        raise ValueError("formula settings differ; use --overwrite")
                    validate_scored_inputs(saved["raw_results"], records)
                    run_progress.skip(max_records)
                    continue
                raw = []
                for record in records:
                    try:
                        scores = {}
                        mechanism = {}
                        for side in ("HWT", "MGT"):
                            prepared = scorer.prepare_text(record[side])
                            side_scores, side_stats = scorer.score_new_variants(prepared, record[f"{side}_prompt"], stable_seed(int(config["sampling"]["seed"]), dataset, generator, record["id"], side))
                            scores[side] = side_scores
                            mechanism[side] = side_stats
                        raw.append({**{k: record[k] for k in ("HWT", "MGT", "HWT_prompt", "MGT_prompt")}, "id": record["id"], "sample_key": record["sample_key"], "scores": scores, "mechanism": mechanism})
                    except Exception:
                        run_progress.fail()
                        raise
                    run_progress.update()
                payload = {
                    "name": "formula_formula_ablation_extension",
                    "info": {
                        "experiment": "formula_formula_ablation_extension_v1",
                        "positive_class":"HWT", "score_direction":"higher_is_human",
                        "scoring_settings": reuse_settings,
                        "dataset": dataset,
                        "llm": generator,
                        "text_num": len(raw),
                        "model1": config["models"]["model1_name"],
                        "model2": config["models"]["model2_name"],
                        "device": config["models"]["device"],
                        "progress_mode": progress_mode,
                        "num_samples": config["sampling"]["num_samples"],
                        "time_samples": config["sampling"]["time_samples"],
                        "seed": config["sampling"]["seed"],
                        "new_variants": list(NEW_VARIANTS),
                        "normalization_mode": "none",
                        "aligned_probability_renormalized": False,
                    },
                    "raw_results": raw,
                }
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                tmp.replace(path)
                print(path)
    return output_dir


