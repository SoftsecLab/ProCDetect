"""Report orchestration and portable CSV/Markdown/LaTeX output."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import AnalysisConfig
from .data import load_analysis_data
from .main_significance import run_cell_analysis, run_macro_analysis
from .ood_significance import run_ood_analysis
from .cache import ALGORITHM_VERSION


def _display(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(base: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(base.with_suffix(".csv"), rows, fields)
    if not fields:
        return
    markdown = ["| " + " | ".join(fields) + " |", "|" + "|".join(["---"] * len(fields)) + "|"]
    for row in rows:
        markdown.append("| " + " | ".join(_display(row.get(field)).replace("|", r"\|") for field in fields) + " |")
    base.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    escaped = lambda value: _display(value).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    latex = [
        r"\begin{tabular}{" + "l" * len(fields) + "}",
        r"\toprule",
        " & ".join(escaped(field) for field in fields) + " \\\\",
        r"\midrule",
    ]
    latex.extend(
        " & ".join(escaped(row.get(field)) for field in fields) + " \\\\"
        for row in rows
    )
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    base.with_suffix(".tex").write_text("\n".join(latex) + "\n", encoding="utf-8")


def _config_spec(config: AnalysisConfig) -> dict[str, Any]:
    return {
        "release": config.release,
        "datasets": config.datasets,
        "llms": config.llms,
        "methods": [(item.name, str(item.result_dir), item.positive_class) for item in config.methods],
        "reference_method": config.reference_method,
        "comparators": config.comparators,
        "oracle_baselines": config.oracle_baselines,
        "bootstrap": asdict(config.bootstrap),
        "sample_limit": config.sample_limit,
        "algorithm_version": ALGORITHM_VERSION,
    }


def run_analysis(config: AnalysisConfig, *, overwrite: bool = False, workers: int | None = None, bootstrap_batch_size: int | None = None) -> Path:
    if workers is not None:
        config = replace(config, workers=workers)
    if bootstrap_batch_size is not None:
        config = replace(config, bootstrap=replace(config.bootstrap, batch_size=bootstrap_batch_size))
    config.output_dir.mkdir(parents=True, exist_ok=True)
    issue_path = config.output_dir / "validation_issues.csv"
    data, issues = load_analysis_data(config)
    write_csv(issue_path, issues, ["severity", "path", "message"])
    if data is None:
        raise ValueError(f"input validation failed; see {issue_path}")

    source_root = config.workspace_root / "src" / "significance_analysis"
    input_hashes = {str(path): str(path) for path in data.input_paths}
    spec = _config_spec(config)
    run_settings_key = json.dumps(spec, sort_keys=True, default=str)
    manifest_path = config.output_dir / "report_status.json"
    if manifest_path.is_file() and not overwrite:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("settings_key") != run_settings_key:
            raise ValueError(f"report settings_key mismatch: {manifest_path}; use --overwrite")
    manifest = {"status": "running", "settings_key": run_settings_key, "algorithm_version": ALGORITHM_VERSION, "started_at": datetime.now(timezone.utc).isoformat(), "stages": {}}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cache_root = config.output_dir / ".cache"
    try:
        cell_metrics, paired, oracle = run_cell_analysis(config, data, cache_root, run_settings_key, overwrite=True)
        manifest["stages"]["cell_bootstrap"] = "complete"
        write_tables(config.output_dir / "cell_metrics_ci", cell_metrics)
        write_tables(config.output_dir / "paired_deltas", paired)
        write_tables(config.output_dir / "oracle_best_baseline_deltas", oracle)

        macro_metrics, macro_paired, domain_rows, generator_rows, macro_oracle = run_macro_analysis(config, data, cache_root, run_settings_key, overwrite=True)
        manifest["stages"]["macro_bootstrap"] = "complete"
        write_tables(config.output_dir / "macro_metrics_ci", macro_metrics)
        write_tables(config.output_dir / "macro_paired_deltas", macro_paired)
        write_tables(config.output_dir / "macro_oracle_best_baseline_deltas", macro_oracle)
        write_csv(config.output_dir / "domain_macro_deltas.csv", domain_rows)
        write_csv(config.output_dir / "generator_macro_deltas.csv", generator_rows)

        directed, source_means, source_deltas, ood_macro, ood_macro_deltas, thresholds = run_ood_analysis(config, data, cache_root, run_settings_key, overwrite=True)
        manifest["stages"]["ood_bootstrap"] = "complete"
        ood_dir = config.output_dir / "ood"
        write_tables(ood_dir / "directed_pairs_ci", directed)
        write_tables(ood_dir / "source_mean_f1_ci", source_means)
        write_tables(ood_dir / "source_paired_deltas", source_deltas)
        write_tables(ood_dir / "macro_f1_ci", ood_macro)
        write_tables(ood_dir / "macro_paired_deltas", ood_macro_deltas)
        write_csv(ood_dir / "threshold_stability.csv", thresholds)

        paper_dir = config.output_dir / "summary_tables"
        write_tables(
            paper_dir / "cell_auroc_deltas",
            [row for row in paired if row["metric"] == "auroc"],
        )
        write_tables(
            paper_dir / "macro_auroc_deltas",
            [row for row in macro_paired if row["metric"] == "auroc"],
        )
        write_tables(paper_dir / "ood_macro_f1_deltas", ood_macro_deltas)
    except Exception:
        manifest["status"] = "failed"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        raise

    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return config.output_dir
