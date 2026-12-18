"""Join upstream results with the new-only Formula extension."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import join_reference_and_extension, load_existing_mechanism_cell, load_new_extension_cell
from .formulas import COMBINATION_TABLE_VARIANTS, TRANSFORM_TABLE_VARIANTS, UNIQUE_VARIANTS
from .statistics import auroc, holm_adjust, paired_bootstrap_auroc_delta, paired_swap_permutation_auroc
from shared_utils.runtime import RuntimeProgress, resolve_progress_mode

GENERATOR_LABELS = {
    "claude-3-5-sonnet-20241022": "Claude",
    "gpt-4o": "GPT-4o",
    "gemini-2.5-flash": "Gemini",
    "phi-4": "Phi-4",
}

VARIANT_LABELS = {
    "baseline": "No correction",
    "n_only_log": r"$\Delta_N$ only",
    "d_only_log": r"$\Delta_D$ only",
    "sum_log": "Sum combination",
    "max_log": "Max combination",
    "product_log": "Product combination",
    "product_linear": "Product + linear",
    "product_sqrt": "Product + sqrt",
}


def load_combined_cells(config: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    result = {}
    old_root = Path(config["reference"]["mechanism_result_dir"])
    extension_root = Path(config["output"]["extension_dir"])
    expected = int(config["data"]["expected_records"])
    missing = []
    for dataset in config["data"]["datasets"]:
        for generator in config["data"]["generators"]:
            path = extension_root / f"{dataset}_{generator}_result.json"
            if not path.is_file():
                missing.append(f"{dataset}/{generator}: {path}")
    if missing:
        details = "\n".join(f"  - {item}" for item in missing)
        raise FileNotFoundError(
            "Formula report requires one completed extension result for every "
            f"dataset-generator cell ({len(missing)} missing):\n{details}\n\n"
            "Run the scoring stage first, for example:\n"
            "  python "
            "experiments/formula_ablation/scripts/run.py --stage run "
            "--config experiments/formula_ablation/configs/main.yaml"
        )
    for dataset in config["data"]["datasets"]:
        for generator in config["data"]["generators"]:
            old = load_existing_mechanism_cell(old_root, dataset, generator, expected)
            new = load_new_extension_cell(extension_root, dataset, generator, expected)
            result[(dataset, generator)] = join_reference_and_extension(old, new)
    return result


def _metric_rows(cells: dict[tuple[str, str], list[dict[str, Any]]]) -> pd.DataFrame:
    rows = []
    for (dataset, generator), records in cells.items():
        for variant in UNIQUE_VARIANTS:
            hwt = [item["scores"]["HWT"][variant] for item in records]
            mgt = [item["scores"]["MGT"][variant] for item in records]
            rows.append({"dataset": dataset, "generator": generator, "generator_label": GENERATOR_LABELS.get(generator, generator), "variant": variant, "label": VARIANT_LABELS[variant], "auroc": auroc(hwt, mgt)})
    return pd.DataFrame(rows)


def _make_table(metrics: pd.DataFrame, variants: tuple[str, ...]) -> pd.DataFrame:
    subset = metrics[metrics["variant"].isin(variants)]
    grouped = subset.groupby(["variant", "label", "generator_label"], as_index=False)["auroc"].mean()
    table = grouped.pivot(index=["variant", "label"], columns="generator_label", values="auroc").reset_index()
    for label in ("Claude", "GPT-4o", "Gemini", "Phi-4"):
        if label not in table:
            table[label] = np.nan
    table["Mean"] = table[["Claude", "GPT-4o", "Gemini", "Phi-4"]].mean(axis=1)
    order = {variant: index for index, variant in enumerate(variants)}
    table["_order"] = table["variant"].map(order)
    return table.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def _effect_rows(cells: dict[tuple[str, str], list[dict[str, Any]]], config: dict[str, Any], progress_callback=None) -> pd.DataFrame:
    comparisons = ("sum_log", "max_log", "product_linear", "product_sqrt")
    groups = [("generator", {generator: [key for key in cells if key[1] == generator] for generator in config["data"]["generators"]}), ("overall", {"all": list(cells)})]
    rows = []
    for scope, named_groups in groups:
        for scope_name, keys in named_groups.items():
            p_values = {}
            pending = []
            for index, variant in enumerate(comparisons):
                new_hwt, new_mgt, base_hwt, base_mgt = [], [], [], []
                for key in sorted(keys):
                    for item in cells[key]:
                        new_hwt.append(item["scores"]["HWT"][variant])
                        new_mgt.append(item["scores"]["MGT"][variant])
                        base_hwt.append(item["scores"]["HWT"]["baseline"])
                        base_mgt.append(item["scores"]["MGT"]["baseline"])
                seed = int(config["statistics"]["seed"]) + index
                effect = paired_bootstrap_auroc_delta(new_hwt, new_mgt, base_hwt, base_mgt, repetitions=int(config["statistics"]["bootstrap_repetitions"]), confidence=float(config["statistics"]["confidence_level"]), seed=seed)
                p_value = paired_swap_permutation_auroc(new_hwt, new_mgt, base_hwt, base_mgt, repetitions=int(config["statistics"]["permutation_repetitions"]), seed=seed)
                p_values[variant] = p_value
                pending.append((variant, effect, p_value))
                if progress_callback is not None:
                    progress_callback(f"{scope}/{scope_name}/{variant}")
            adjusted = holm_adjust(p_values)
            for variant, effect, p_value in pending:
                rows.append({"scope": scope, "scope_name": scope_name, "variant": variant, "label": VARIANT_LABELS[variant], **effect, "p_value": p_value, "p_value_holm": adjusted[variant]})
    return pd.DataFrame(rows)


def _write_latex(frame: pd.DataFrame, path: Path) -> None:
    path.write_text(frame.to_latex(index=False, escape=False, float_format="%.4f"), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def generate_report(config: dict[str, Any], *, progress_mode: str = "auto") -> Path:
    report_dir = Path(config["output"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    cells = load_combined_cells(config)
    metrics = _metric_rows(cells)
    metrics.to_csv(report_dir / "combined_metrics_long.csv", index=False)
    combination = _make_table(metrics, COMBINATION_TABLE_VARIANTS)
    transform = _make_table(metrics, TRANSFORM_TABLE_VARIANTS)
    combination.to_csv(report_dir / "combination_table.csv", index=False)
    transform.to_csv(report_dir / "transform_table.csv", index=False)
    _write_latex(combination, report_dir / "combination_table.tex")
    _write_latex(transform, report_dir / "transform_table.tex")
    groups_count = len(config["data"]["generators"]) + 1
    comparisons_count = 4
    progress_mode = resolve_progress_mode(progress_mode)
    with RuntimeProgress(groups_count * comparisons_count, "Formula statistics", "comparison", mode=progress_mode) as progress:
        effects = _effect_rows(cells, config, progress_callback=lambda detail: (progress.set_detail(detail), progress.update()))
    effects.to_csv(report_dir / "paired_effects.csv", index=False)
    effects.to_csv(report_dir / "significance.csv", index=False)

    settings = {
        "experiment": "formula_formula_ablation_extension_v1",
        "reference_conditions": {"source": str(config["reference"]["mechanism_result_dir"]), "variants": ["baseline", "n_only_log", "d_only_log", "product_log"]},
        "new_variants": ["sum_log", "max_log", "product_linear", "product_sqrt"],
        "normalization_mode": "none",
        "aligned_probability_renormalized": False,
        "datasets": config["data"]["datasets"],
        "generators": config["data"]["generators"],
        "expected_records": config["data"]["expected_records"],
    }
    (report_dir / "analysis_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    report = ["# Formula ablation", "", "The four legacy conditions are read-only inputs from mechanism_ablation.", "This report computes the four new formula variants in formula_ablation.", "", f"- Cells: {len(cells)}", f"- Records per cell: {config['data']['expected_records']}", "- Normalization: none", "- New variants: sum_log, max_log, product_linear, product_sqrt", "", "## Combination table", "", _markdown_table(combination), "", "## Transform table", "", _markdown_table(transform)]
    (report_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return report_dir
