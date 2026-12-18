import json
from dataclasses import replace

import pytest

from alignment_ablation.conditions import A4, ALL_CONDITIONS
from alignment_ablation.config import load_experiment_config
from alignment_ablation.data import CellData
from alignment_ablation.runner import (
    build_settings,
    _validate_existing_result,
    run_experiment,
)
from alignment_ablation.timing import session_log_path, summarize_session_events


def _result(settings):
    return {
        "info": {"condition": "condition", **settings},
        "predictions": {"HWT": [0.1], "MGT": [0.2]},
        "raw_results": [{"id": "sample-1"}],
    }


def test_existing_result_requires_matching_settings(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(_result({"source_settings_key": "old"})))
    with pytest.raises(RuntimeError, match="settings conflict"):
        _validate_existing_result(
            path,
            "condition",
            {"source_settings_key": "new"},
            expected_records=1,
        )


def test_existing_result_accepts_complete_finite_payload(tmp_path):
    path = tmp_path / "result.json"
    settings = {"source_settings_key": "same"}
    path.write_text(json.dumps(_result(settings)))
    _validate_existing_result(path, "condition", settings, expected_records=1)


def test_settings_follow_configured_inputs():
    config = load_experiment_config("experiments/alignment_ablation/configs/smoke.yaml")
    settings = build_settings(config, 511)
    assert settings["model1"] == config.model1_name
    assert settings["seed"] == 511
    assert "source_hashes" not in settings


def _cell():
    records = tuple({
        "id": index,
        "sample_key": f"arxiv:{index}",
        "HWT": f"human {index}",
        "MGT": f"machine {index}",
        "HWT_prompt": "human prompt",
        "MGT_prompt": "machine prompt",
    } for index in range(2))
    return CellData("arxiv", "gpt-4o", records, {"records": 2})


class _FakeScorer:
    def __init__(self, config, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after
        self.conditions = config.conditions

    def score_side(self, text, _prompt, seed):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("planned failure")
        self.calls += 1
        base = 0.1 if text.startswith("human") else 0.9
        return {
            "scores": {condition: base for condition in self.conditions},
            "diagnostics": {
                "sampling_plan_hash": f"plan-{seed}",
                "timing_seconds": {"joint_score_total": 0.001},
            },
            "position_details": [],
        }


def _runner_config(tmp_path, profile):
    base = load_experiment_config("experiments/alignment_ablation/configs/smoke.yaml")
    return replace(
        base,
        name=profile,
        profile=profile,
        expected_records=2,
        result_dir=tmp_path / "results",
        log_dir=tmp_path / "logs",
    )


def _patch_runner_inputs(monkeypatch):
    monkeypatch.setattr("alignment_ablation.runner.dataset_inventory", lambda _path: {"status": "complete"})
    monkeypatch.setattr("alignment_ablation.runner.load_cell", lambda *_args: _cell())
    monkeypatch.setattr(
        "alignment_ablation.runner.build_settings",
        lambda config, seed: {"profile": config.profile, "seed": seed},
    )


def test_runner_records_fresh_end_to_end_session_and_pair_timing(tmp_path, monkeypatch):
    _patch_runner_inputs(monkeypatch)
    config = _runner_config(tmp_path, "fresh")

    outputs = run_experiment(config, scorer_factory=_FakeScorer)

    assert len(outputs) == 5
    summary = summarize_session_events(
        session_log_path(config.result_dir, config.profile), 2
    )
    assert summary["fresh_full_run_wall_seconds"] is not None
    assert summary["latest_session"]["processed_pairs"] == 2
    manifest = json.loads(
        (config.result_dir / config.profile / "run_status.json").read_text()
    )
    assert manifest["status"] == "complete"
    assert manifest["job_timing"]["resume_count"] == 0


def test_runner_resume_accumulates_sessions_without_claiming_fresh_run(tmp_path, monkeypatch):
    _patch_runner_inputs(monkeypatch)
    config = _runner_config(tmp_path, "resume")

    with pytest.raises(RuntimeError, match="planned failure"):
        run_experiment(
            config,
            scorer_factory=lambda value: _FakeScorer(value, fail_after=2),
        )
    outputs = run_experiment(config, scorer_factory=_FakeScorer)

    assert len(outputs) == 5
    summary = summarize_session_events(
        session_log_path(config.result_dir, config.profile), 2
    )
    assert summary["fresh_full_run_wall_seconds"] is None
    assert summary["resume_count"] == 1
    assert summary["processed_pairs_across_sessions"] == 2


def test_runner_writes_only_the_configured_a4_condition(tmp_path, monkeypatch):
    _patch_runner_inputs(monkeypatch)
    config = replace(
        _runner_config(tmp_path, "a4-only"),
        conditions=(A4,),
    )

    outputs = run_experiment(config, scorer_factory=_FakeScorer)

    assert len(outputs) == 1
    result = json.loads(outputs[0].read_text())
    assert result["info"]["condition"] == A4
    assert set(result["raw_results"][0]["scores"]) == {A4}
