from __future__ import annotations

import gc, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

from alive_progress import alive_bar

from .conditions import CONDITIONS
from .config import Config, ModelPair
from .core.metrics import get_metrics
from .data import Cell, validate_release
from .result_io import atomic_json, load_json
from .scorer import MechanismScorer


def settings(config, pair):
    raw = {"positive_class":"HWT", "score_direction":"higher_is_human", "experiment": config.name, "pair": pair.__dict__, "precision": "fp32", "num_samples": config.num_samples, "time_samples": config.time_samples, "seed": config.seed}
    return {**raw, "settings_key": json.dumps(raw, sort_keys=True)}


def result_path(config: Config, pair: ModelPair, cell: Cell) -> Path:
    return config.result_dir / pair.id / f"{cell.dataset}_{cell.llm}_result.json"


def _valid_final(path: Path, expected: int, settings_key: str) -> tuple[bool, str]:
    if not path.exists(): return False, "missing"
    try: value = load_json(path)
    except Exception as exc: return False, f"invalid JSON: {exc}"
    if value.get("info", {}).get("settings_key") != settings_key: return False, "settings conflict"
    if len(value.get("raw_results", [])) != expected: return False, "record count mismatch"
    return True, "complete"


def _finalize(config: Config, pair: ModelPair, cell: Cell, raw: list[dict], info: dict) -> dict:
    conditions = {}
    for condition in CONDITIONS:
        hwt = [r["scores"]["HWT"][condition] for r in raw]
        mgt = [r["scores"]["MGT"][condition] for r in raw]
        conditions[condition] = {"predictions": {"HWT": hwt, "MGT": mgt}, **get_metrics(hwt, mgt)}
    return {"name": "mechanism_ablation", "info": {**info, "dataset": cell.dataset,
            "llm": cell.llm, "text_num": len(raw)}, "conditions": conditions, "raw_results": raw}


def run(config: Config, *, overwrite: bool = False, progress: bool = True,
        scorer_factory=MechanismScorer) -> list[Path]:
    cells = validate_release(config.release_dir, config.datasets, config.llms,
                             config.prompt_source, config.expected_records)
    config.result_dir.mkdir(parents=True, exist_ok=True); config.log_dir.mkdir(parents=True, exist_ok=True)
    outputs, manifest = [], {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(), "cells": {}}
    manifest_path = config.result_dir / "run_status.json"; atomic_json(manifest_path, manifest)
    for pair in config.pairs:
        info = settings(config, pair)
        pending = []
        for cell in cells:
            path = result_path(config, pair, cell); valid, reason = _valid_final(path, config.expected_records, info["settings_key"])
            key = f"{pair.id}/{cell.dataset}/{cell.llm}"
            if valid and not overwrite:
                from procdetect.utils.inputs import validate_scored_inputs
                validate_scored_inputs(load_json(path)["raw_results"], cell.records)
                manifest["cells"][key] = "skipped_complete"; outputs.append(path)
            elif reason == "settings conflict" and not overwrite:
                raise RuntimeError(f"{path}: settings conflict; pass --overwrite")
            else: pending.append(cell)
        if not pending: continue
        remaining = 0
        for cell in pending:
            partial = result_path(config, pair, cell).with_suffix(".partial.json")
            resumed = 0 if overwrite or not partial.exists() else len(load_json(partial).get("raw_results", []))
            remaining += max(0, len(cell.records) - resumed)
        with alive_bar(remaining, title=f"Score {pair.id}", unit="record",
                       disable=not progress, dual_line=True, enrich_print=False) as bar:
            bar.text = "loading FP32 model pair"
            scorer = scorer_factory(config, pair)
            try:
                for cell in pending:
                    bar.text = f"{cell.dataset}/{cell.llm}"
                    path = result_path(config, pair, cell); partial = path.with_suffix(".partial.json")
                    raw = [] if overwrite or not partial.exists() else load_json(partial).get("raw_results", [])
                    if raw and load_json(partial).get("settings_key") != info["settings_key"]:
                        raise RuntimeError(f"{partial}: settings conflict")
                    from procdetect.utils.inputs import validate_scored_inputs
                    validate_scored_inputs(raw, cell.records)
                    done = {str(item["id"]) for item in raw}
                    for record in cell.records:
                        if str(record["id"]) in done: continue
                        raw.append(scorer.score_record(record, cell.dataset, cell.llm)); bar()
                        if len(raw) % config.checkpoint_every == 0:
                            atomic_json(partial, {"settings_key": info["settings_key"], "raw_results": raw})
                    atomic_json(path, _finalize(config, pair, cell, raw, info)); outputs.append(path)
                    if partial.exists(): partial.unlink()
                    manifest["cells"][f"{pair.id}/{cell.dataset}/{cell.llm}"] = "complete"
                    atomic_json(manifest_path, manifest)
            finally:
                del scorer; gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                except ImportError: pass
    manifest["status"] = "complete"; manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json(manifest_path, manifest)
    return outputs
