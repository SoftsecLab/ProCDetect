from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from efficiency_benchmark.config import BenchmarkConfig, input_path, stable_hash


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def validate_runs(rows: list[dict[str, Any]], config: BenchmarkConfig) -> None:
    """Reject incomplete, mixed-scale, duplicated, or settings-mismatched reports."""
    expected_dataset = f"{config.dataset}_{config.llm}"
    expected_dataset_path = input_path(config.dataset_path)
    expected = {
        (method, repeat)
        for method in config.methods
        for repeat in range(1, config.repeats + 1)
    }
    observed: set[tuple[str, int]] = set()
    for row in rows:
        if row.get("status") != "complete":
            raise ValueError(f"benchmark contains an incomplete result: {row.get('method')}")
        method = str(row.get("method"))
        repeat = int(row.get("repeat", -1))
        key = (method, repeat)
        if key not in expected:
            raise ValueError(f"unexpected benchmark result: method={method} repeat={repeat}")
        if key in observed:
            raise ValueError(f"duplicate benchmark result: method={method} repeat={repeat}")
        observed.add(key)
        if row.get("dataset") != expected_dataset:
            raise ValueError(f"dataset mismatch for {method} repeat={repeat}")
        if int(row.get("records", -1)) != config.text_num or int(row.get("texts", -1)) != config.text_num * 2:
            raise ValueError(f"sample-size mismatch for {method} repeat={repeat}")
        if row.get("dataset_path") != expected_dataset_path:
            raise ValueError(f"dataset path mismatch for {method} repeat={repeat}")
        if int(row.get("schema_version", 1)) >= 2:
            expected_settings = stable_hash(config.methods[method])
            if row.get("method_settings") != expected_settings:
                raise ValueError(f"method settings mismatch for {method} repeat={repeat}")
    missing = sorted(expected - observed)
    if missing:
        raise ValueError(f"missing benchmark results: {missing}")


def mean_ci95(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.mean(values)
    if len(values) < 2:
        return mean, mean, mean
    std = statistics.stdev(values)
    critical = _T95.get(len(values) - 1, 1.96)
    half = critical * std / math.sqrt(len(values))
    return mean, mean - half, mean + half


def summarize_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "complete":
            grouped[str(row["method"])].append(row)
    summary = []
    for method, items in sorted(grouped.items()):
        compute = [float(item["compute_seconds"]) for item in items]
        cold = [float(item["cold_wall_seconds"]) for item in items]
        vram = [float(item.get("peak_gpu_memory_mib") or 0) for item in items]
        rss = [float(item.get("peak_rss_mib") or 0) for item in items]
        texts = int(items[0]["texts"])
        mean, low, high = mean_ci95(compute)
        summary.append(
            {
                "method": method,
                "repeats": len(items),
                "texts": texts,
                "compute_seconds_mean": mean,
                "compute_seconds_ci_low": low,
                "compute_seconds_ci_high": high,
                "seconds_per_text": mean / texts,
                "texts_per_second": texts / mean,
                "cold_wall_seconds_mean": statistics.mean(cold),
                "peak_gpu_memory_mib_max": max(vram),
                "peak_rss_mib_max": max(rss),
                "gpu_hours_per_1000_texts": mean / texts * 1000 / 3600,
            }
        )
    return summary


def write_reports(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_runs(rows)
    csv_path = output_dir / "efficiency_summary.csv"
    fields = list(summary[0]) if summary else ["method"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    md_path = output_dir / "efficiency_summary.md"
    headers = [
        "Method",
        "Compute (s)",
        "95% CI",
        "s/text",
        "texts/s",
        "Cold wall (s)",
        "Peak VRAM (MiB)",
        "GPU h/1K",
    ]
    lines = ["# Zero-shot efficiency benchmark", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for item in summary:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["method"]),
                    f'{item["compute_seconds_mean"]:.3f}',
                    f'[{item["compute_seconds_ci_low"]:.3f}, {item["compute_seconds_ci_high"]:.3f}]',
                    f'{item["seconds_per_text"]:.6f}',
                    f'{item["texts_per_second"]:.3f}',
                    f'{item["cold_wall_seconds_mean"]:.3f}',
                    f'{item["peak_gpu_memory_mib_max"]:.0f}',
                    f'{item["gpu_hours_per_1000_texts"]:.6f}',
                ]
            )
            + " |"
        )
    score = next((x for x in summary if x["method"] == "procdetect_score"), None)
    end = next((x for x in summary if x["method"] == "procdetect_end_to_end"), None)
    if score and end:
        delta = end["compute_seconds_mean"] - score["compute_seconds_mean"]
        lines.extend(
            [
                "",
                "## Integrated prompt overhead",
                "",
                f"End-to-end minus API-prompt scoring: {delta:.3f} seconds "
                f"({delta / int(end['texts']):.6f} seconds/text).",
            ]
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path = output_dir / "efficiency_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return [csv_path, md_path, json_path]
