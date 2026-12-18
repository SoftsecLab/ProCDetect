from __future__ import annotations

from pathlib import Path

from prompt_ablation.conditions import ALL_CONDITIONS
from prompt_ablation.config import ExperimentConfig, ScoringConfig
from prompt_ablation.data import CellData
from prompt_ablation.runner import run_experiment


def test_runner_writes_only_local_condition_tree(tmp_path: Path, monkeypatch) -> None:
    release = tmp_path / "release"
    release.mkdir()
    config = ExperimentConfig(
        "runner-test", release, "api", 1, tmp_path / "results", tmp_path / "logs", True,
        ("arxiv",), ("gpt-4o",), ALL_CONDITIONS,
        ScoringConfig("m1", "m2", "cpu", 1, 1, "cross_entropy_log_abs_difference", "sampled_cross_vocab", "optimized", "per_record_common", {}),
        511,
    )
    record = {"id": 0, "sample_key": "arxiv:0", "HWT": "h", "MGT": "m", "HWT_prompt": "Write human", "MGT_prompt": "Write machine"}
    cell = CellData("arxiv", "gpt-4o", (record,), {"records": 1})
    monkeypatch.setattr("prompt_ablation.runner._audit_all", lambda _: ([cell], {"status": "complete"}))

    class FakeScorer:
        def __init__(self, _): pass

        def score_cell(self, _, settings):
            output = {}
            for condition in ALL_CONDITIONS:
                output[condition] = {
                    "info": {"condition": condition, "dataset": "arxiv_gpt-4o", **settings},
                    "predictions": {"HWT": [1.0], "MGT": [0.0]},
                    "raw_results": [record],
                }
            return output

    paths = run_experiment(config, scorer_factory=FakeScorer)
    assert len(paths) == 7
    assert all(path.is_relative_to(config.result_dir) for path in paths)
    assert (config.result_dir / "run_status.json").exists()
