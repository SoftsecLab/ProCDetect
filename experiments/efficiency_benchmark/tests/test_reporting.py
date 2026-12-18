from __future__ import annotations

import csv
from pathlib import Path

import pytest

from efficiency_benchmark.config import load_config, input_path, stable_hash
from efficiency_benchmark.reporting import mean_ci95, summarize_runs, validate_runs, write_reports


ROOT = Path(__file__).resolve().parents[3]


def _row(method: str, repeat: int, seconds: float):
    return {
        "status": "complete",
        "method": method,
        "repeat": repeat,
        "texts": 2000,
        "compute_seconds": seconds,
        "cold_wall_seconds": seconds + 10,
        "peak_gpu_memory_mib": 1000 + repeat,
        "peak_rss_mib": 500 + repeat,
    }


def test_mean_ci95_uses_t_interval_for_three_repeats():
    mean, low, high = mean_ci95([9.0, 10.0, 11.0])
    assert mean == 10.0
    assert low == pytest.approx(7.51566, abs=1e-5)
    assert high == pytest.approx(12.48434, abs=1e-5)


def test_summary_computes_throughput_and_ignores_failures():
    rows = [_row("method", i, value) for i, value in enumerate([9.0, 10.0, 11.0], 1)]
    rows.append({"status": "failed", "method": "method", "compute_seconds": 1})
    summary = summarize_runs(rows)
    assert len(summary) == 1
    assert summary[0]["compute_seconds_mean"] == 10
    assert summary[0]["texts_per_second"] == 200
    assert summary[0]["peak_gpu_memory_mib_max"] == 1003


def test_reports_include_integrated_prompt_overhead(tmp_path: Path):
    rows = [
        _row("procdetect_score", 1, 10.0),
        _row("procdetect_end_to_end", 1, 14.0),
    ]
    paths = write_reports(rows, tmp_path)
    assert {path.name for path in paths} == {
        "efficiency_summary.csv",
        "efficiency_summary.md",
        "efficiency_summary.json",
    }
    assert "Integrated prompt overhead" in (tmp_path / "efficiency_summary.md").read_text()
    with (tmp_path / "efficiency_summary.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2


def _formal_rows(config):
    rows = []
    dataset_hash = input_path(config.dataset_path)
    for method in config.methods:
        for repeat in range(1, config.repeats + 1):
            row = _row(method, repeat, 10.0)
            row.update(
                {
                    "schema_version": 2,
                    "dataset": "xsum_gpt-4o",
                    "records": 1000,
                    "dataset_path": dataset_hash,
                    "method_settings": stable_hash(config.methods[method]),
                }
            )
            rows.append(row)
    return rows


def test_validate_runs_rejects_smoke_scale_and_missing_repeats():
    config = load_config(
        ROOT / "experiments/efficiency_benchmark/configs/main.yaml", repo_root=ROOT
    )
    rows = _formal_rows(config)
    validate_runs(rows, config)
    rows[0]["records"] = 2
    rows[0]["texts"] = 4
    with pytest.raises(ValueError, match="sample-size mismatch"):
        validate_runs(rows, config)
    rows = _formal_rows(config)[:-1]
    with pytest.raises(ValueError, match="missing benchmark results"):
        validate_runs(rows, config)
