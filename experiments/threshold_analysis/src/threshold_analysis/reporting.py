"""Reports and publication figures for Threshold."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


GENERATOR_LABELS = {
    "claude-3-5-sonnet-20241022": "Claude",
    "gpt-4o": "GPT-4o",
    "gemini-2.5-flash": "Gemini",
    "phi-4": "Phi-4",
}

PROMPT_SOURCE_LABELS = {
    "api": "GPT-3.5-Turbo API",
    "falcon3_3b": "Falcon3-3B-Instruct",
    "falcon3_7b": "Falcon3-7B-Instruct",
}


def _fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    names = []
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    return names


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(fieldnames) if fieldnames is not None else _fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_threshold_report(report_dir: Path, *, config: Mapping[str, Any], input_files: Mapping[str, str], threshold_sensitivity: Mapping[str, list[dict[str, Any]]], transfer: Mapping[str, list[dict[str, Any]]], length_diagnostic: Mapping[str, list[dict[str, Any]]], prompt_diagnostic: Mapping[str, list[dict[str, Any]]], full_cell_thresholds: list[dict[str, Any]], boundaries: Mapping[str, tuple[float, ...]], repo_root: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    write_csv(report_dir / "threshold_sensitivity_curve.csv", threshold_sensitivity["curve_rows"])
    write_csv(report_dir / "threshold_sensitivity_folds.csv", threshold_sensitivity["fold_rows"])
    write_csv(report_dir / "threshold_sensitivity_summary.csv", threshold_sensitivity["summary_rows"])
    write_csv(report_dir / "threshold_transfer_directed.csv", transfer["directed_rows"])
    write_csv(report_dir / "threshold_transfer_directed_summary.csv", transfer["directed_summary_rows"])
    write_csv(report_dir / "threshold_transfer_source_summary.csv", transfer["source_summary_rows"])
    write_csv(report_dir / "length_oracle_folds.csv", length_diagnostic["rows"])
    write_csv(report_dir / "length_oracle_summary.csv", length_diagnostic["summary_rows"])
    write_csv(report_dir / "prompt_source_threshold_folds.csv", prompt_diagnostic["fold_rows"])
    write_csv(report_dir / "prompt_source_threshold_cell_summary.csv", prompt_diagnostic["cell_summary_rows"])
    write_csv(report_dir / "prompt_source_threshold_summary.csv", prompt_diagnostic["source_summary_rows"])
    write_csv(report_dir / "full_cell_threshold_reference.csv", full_cell_thresholds)
    manifest = {
        "experiment": "threshold_threshold_generalization_v1",
        "compute_device": "cpu",
        "progress_mode": dict(config.get("runtime") or {}).get("progress_mode", "auto"),
        "config": dict(config),
        "input_files": dict(input_files),
        "length_boundaries": {key: list(value) for key, value in boundaries.items()},
        "protocols": {
            "threshold_selection": "best_f1_on_calibration_split",
            "decision_rule": "score >= threshold",
            "cross_generator": "source calibration threshold fixed on target heldout split",
            "oracle": "target heldout labels used for diagnosis only",
            "split_unit": "paired record",
        },
    }
    (report_dir / "analysis_settings.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (report_dir / "report.md").write_text(
        "# Threshold: Threshold generalization\n\n"
        "This is a CPU-only offline analysis over existing prediction files; no model inference is performed.\n\n"
        "Thresholds are selected by Best-F1 on calibration records and evaluated with score >= threshold.\n\n"
        "The full-cell threshold reference reproduces the current all-record Best-F1 protocol for description only; its same-record F1 is not a held-out estimate and it is not used by cross-fitted transfer.\n\n"
        "- Primary condition: ProCDetect API prompts with the optimized backend.\n"
        "- Cross-generator transfer is within the same text domain.\n"
        "- Oracle thresholds use held-out labels for diagnosis only.\n"
        "- Without labeled calibration data or additional distribution assumptions, an unlabeled score set cannot guarantee an F1-optimal threshold. Mixture and quantile rules remain unvalidated candidates.\n",
        encoding="utf-8",
    )


