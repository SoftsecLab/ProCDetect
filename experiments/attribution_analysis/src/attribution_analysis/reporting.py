"""Pairwise macro-AUROC summaries and cautious interpretation for Attribution."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from prompt_ablation.statistics import macro_bootstrap_condition
from prompt_ablation.result_io import atomic_write_json, atomic_write_text

CONDITIONS = ("A", "B", "D")
CONTRASTS = (("B-A", "A", "B"), ("D-B", "B", "D"), ("D-A", "A", "D"))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, stream.getvalue())


def _cell_arrays(raw: list[dict[str, Any]], condition: str) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([item[condition]["HWT"] for item in raw], dtype=np.float64),
        np.asarray([item[condition]["MGT"] for item in raw], dtype=np.float64),
    )


def _read_all(config: dict[str, Any]):
    root = Path(config["output"]["result_dir"])
    expected = int(config["data"]["expected_records"])
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for dataset in config["data"]["datasets"]:
        for generator in config["data"]["generators"]:
            path = root / f"{dataset}_{generator}_result.json"
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"missing or invalid Attribution result {path}: {exc}") from exc
            info = result.get("info", {})
            if info.get("dataset") != dataset or info.get("generator") != generator:
                raise ValueError(f"cell metadata mismatch in {path}")
            raw = result.get("raw_results")
            if not isinstance(raw, list) or len(raw) != expected:
                raise ValueError(f"record count mismatch in {path}")
            seen: set[str] = set()
            seen_ids: set[Any] = set()
            for row in raw:
                key = row.get("sample_key")
                record_id = row.get("id")
                if (
                    record_id is None
                    or record_id in seen_ids
                    or key != f"{dataset}:{record_id}"
                    or key in seen
                ):
                    raise ValueError(f"missing/duplicate sample_key in {path}")
                seen.add(key)
                seen_ids.add(record_id)
                for condition in CONDITIONS:
                    for side in ("HWT", "MGT"):
                        value = row.get(condition, {}).get(side)
                        if not isinstance(value, (int, float)) or not np.isfinite(value):
                            raise ValueError(f"invalid {condition}/{side} score for {key}")
            cells[(dataset, generator)] = raw
    return cells


def _macro_scores(cells: dict[tuple[str, str], list[dict[str, Any]]]):
    arrays = {
        key: {condition: _cell_arrays(raw, condition) for condition in CONDITIONS}
        for key, raw in cells.items()
    }
    points = {
        condition: float(
            np.mean(
                [
                    roc_auc_score(
                        np.r_[np.ones(len(pair[condition][0])), np.zeros(len(pair[condition][1]))],
                        np.r_[pair[condition][0], pair[condition][1]],
                    )
                    for pair in arrays.values()
                ]
            )
        )
        for condition in CONDITIONS
    }
    return arrays, points


def generate_report(config: dict[str, Any]) -> Path:
    cells = _read_all(config)
    expected_cell_count = len(config["data"]["datasets"]) * len(config["data"]["generators"])
    if len(cells) != expected_cell_count:
        raise ValueError(f"expected {expected_cell_count} domain-generator cells; got {len(cells)}")

    arrays, points = _macro_scores(cells)
    reps = int(config["statistics"]["bootstrap_repetitions"])
    confidence = float(config["statistics"]["confidence_level"])
    seed = int(config["statistics"]["seed"])
    batch_size = int(config["statistics"].get("batch_size", 256))

    per_cell_rows = []
    for (dataset, generator), raw in sorted(cells.items()):
        for condition in CONDITIONS:
            hwt, mgt = arrays[(dataset, generator)][condition]
            labels = np.r_[np.ones(len(hwt)), np.zeros(len(mgt))]
            per_cell_rows.append(
                {
                    "dataset": dataset,
                    "generator": generator,
                    "condition": condition,
                    "record_pairs": len(raw),
                    "auroc": float(roc_auc_score(labels, np.r_[hwt, mgt])),
                }
            )
    _write_csv(
        Path(config["output"]["report_dir"]) / "per_cell_auroc.csv",
        per_cell_rows,
        ["dataset", "generator", "condition", "record_pairs", "auroc"],
    )

    absolute_rows = [
        {
            "condition": condition,
            "macro_auroc": points[condition],
            "cell_count": len(cells),
            "scoring": {"A": "M2 NLL, empty prompt", "B": "M2 NLL, matched reconstructed prompt", "D": "full cross-model correction, reconstructed prompt"}[condition],
        }
        for condition in CONDITIONS
    ]
    _write_csv(
        Path(config["output"]["report_dir"]) / "condition_macro_auroc.csv",
        absolute_rows,
        ["condition", "macro_auroc", "cell_count", "scoring"],
    )

    contrast_rows = []
    bootstrap_details = {}
    for index, (name, reference_condition, candidate_condition) in enumerate(CONTRASTS):
        reference = {key: pair[reference_condition] for key, pair in arrays.items()}
        candidate = {key: pair[candidate_condition] for key, pair in arrays.items()}
        summary = macro_bootstrap_condition(
            reference,
            candidate,
            repetitions=reps,
            confidence_level=confidence,
            seed=seed + index,
            batch_size=batch_size,
        )["auroc"]
        point_delta = points[candidate_condition] - points[reference_condition]
        if not np.isclose(summary["delta"], point_delta, atol=1e-12):
            raise AssertionError(f"bootstrap point estimate disagrees for {name}")
        contrast_rows.append(
            {
                "contrast": name,
                "reference": reference_condition,
                "candidate": candidate_condition,
                "delta_macro_auroc": point_delta,
                "ci_low": summary["ci_low"],
                "ci_high": summary["ci_high"],
                "bootstrap_repetitions": reps,
                "confidence_level": confidence,
                "bootstrap_seed": seed + index,
            }
        )
        bootstrap_details[name] = summary
    if not np.isclose(contrast_rows[2]["delta_macro_auroc"], contrast_rows[0]["delta_macro_auroc"] + contrast_rows[1]["delta_macro_auroc"], atol=1e-12):
        raise AssertionError("D-A must equal (B-A) + (D-B) for point estimates")
    report_dir = Path(config["output"]["report_dir"])
    _write_csv(
        report_dir / "paired_attribution_deltas.csv",
        contrast_rows,
        ["contrast", "reference", "candidate", "delta_macro_auroc", "ci_low", "ci_high", "bootstrap_repetitions", "confidence_level", "bootstrap_seed"],
    )

    lines = [
        "# Attribution: performance gain attribution",
        "",
        f"Macro AUROC averages the {len(cells)} configured domain–generator cell AUROCs. Paired bootstrap resamples record IDs within domain, sharing each draw across configured generators; HWT/MGT remain paired.",
        "",
        "| Condition | Macro AUROC | Definition |",
        "|---|---:|---|",
    ]
    for row in absolute_rows:
        lines.append(f"| {row['condition']} | {row['macro_auroc']:.6f} | {row['scoring']} |")
    lines.extend(["", "| Contrast | Δ macro AUROC | Paired bootstrap 95% CI | Interpretation |", "|---|---:|---:|---|"])
    descriptions = {"B-A": "prompt-condition increment under M2 NLL", "D-B": "full cross-model correction increment conditional on reconstructed prompts", "D-A": "full-system increment over the prompt-free M2 NLL reference"}
    for row in contrast_rows:
        lines.append(f"| {row['contrast']} | {row['delta_macro_auroc']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] | {descriptions[row['contrast']]} |")
    lines.extend(
        [
            "",
            "These are path-specific increments for the configured models, data release, and scoring protocol. They are not independent component contribution percentages; condition C and the prompt–correction interaction are not estimated. The evaluation release was assembled with AUROC guard/baseline selection, so conclusions are conditional on that release selection.",
            "",
            f"Bootstrap repetitions: {reps}; confidence level: {confidence:.3f}; seed base: {seed}.",
        ]
    )
    atomic_write_text(report_dir / "report.md", "\n".join(lines) + "\n")
    summary_payload = {
        "conditions": absolute_rows,
        "contrasts": contrast_rows,
        "bootstrap": {"repetitions": reps, "confidence_level": confidence, "seed": seed, "scope": "paired domain:id resampling; shared across generators within domain; HWT/MGT paired"},
        "interpretation_limit": "path-specific increments; no independent contribution percentages or interaction estimate",
    }
    atomic_write_json(report_dir / "summary.json", summary_payload)
    return report_dir
