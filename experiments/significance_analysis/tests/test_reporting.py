from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from significance_analysis.config import load_config
from significance_analysis.reporting import run_analysis


def _result(path: Path, llm_index: int, method_index: int, *, positive_class: str):
    rows = []
    for item_id in range(8):
        hwt_score = 0.8 + item_id * 0.01 - method_index * 0.02
        mgt_score = 0.3 + llm_index * 0.05 + item_id * 0.005 + method_index * 0.01
        if positive_class == "MGT":
            hwt_score, mgt_score = -hwt_score, -mgt_score
        rows.append({"id": item_id, "HWT": f"human-{item_id}", "MGT": f"machine-{llm_index}-{item_id}", "HWT_crit": hwt_score, "MGT_crit": mgt_score})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"raw_results": rows, "predictions": {"HWT": [row["HWT_crit"] for row in rows], "MGT": [row["MGT_crit"] for row in rows]}}))


def _workspace(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    workspace = repo / "significance_analysis"
    config_dir = workspace / "configs"
    config_dir.mkdir(parents=True)
    methods = [("Reference", "HWT"), ("Baseline A", "MGT"), ("Baseline B", "HWT")]
    llms = ["g1", "g2", "g3"]
    release_dir = repo / "datasets" / "releases" / "fixture"
    release_dir.mkdir(parents=True)
    for llm_index, llm in enumerate(llms):
        release_rows = [
            {"id": item_id, "HWT": f"human-{item_id}", "MGT": f"machine-{llm_index}-{item_id}"}
            for item_id in range(8)
        ]
        (release_dir / f"domain_{llm}.json").write_text(json.dumps(release_rows))
    experiments = []
    for method_index, (name, positive) in enumerate(methods):
        result_dir = repo / "results" / f"m{method_index}"
        experiments.append({"name": name, "result_dir": str(result_dir), "positive_class": positive})
        for llm_index, llm in enumerate(llms):
            _result(result_dir / f"domain_{llm}_result.json", llm_index, method_index, positive_class=positive)
    source = {"release": "fixture", "datasets": ["domain"], "llms": llms, "experiments": experiments}
    (repo / "source.yaml").write_text(yaml.safe_dump(source))
    analysis = {
        **source,
        "source_report_config": "source.yaml",
        "release_dir": str(release_dir),
        "output_dir": str(tmp_path / "reports"),
        "reference_method": "Reference",
        "comparators": ["Baseline A"],
        "oracle_baselines": ["Baseline A", "Baseline B"],
        "bootstrap": {"repetitions": 30, "confidence_level": 0.95, "seed": 7, "batch_size": 7},
        "workers": 2,
    }
    path = config_dir / "fixture.yaml"
    path.write_text(yaml.safe_dump(analysis))
    return path


def test_end_to_end_report_and_resume(tmp_path):
    config = load_config(_workspace(tmp_path))
    output = run_analysis(config)
    assert (output / "cell_metrics_ci.csv").is_file()
    assert (output / "macro_paired_deltas.tex").is_file()
    assert (output / "ood" / "directed_pairs_ci.csv").is_file()
    assert json.loads((output / "report_status.json").read_text())["status"] == "complete"
    assert (output / "validation_issues.csv").read_text().strip() == "severity,path,message"
    assert run_analysis(config) == output


def test_invalid_positive_class_is_rejected(tmp_path):
    path = _workspace(tmp_path)
    payload = yaml.safe_load(path.read_text())
    payload["experiments"][0]["positive_class"] = "unknown"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="positive_class"):
        load_config(path)

