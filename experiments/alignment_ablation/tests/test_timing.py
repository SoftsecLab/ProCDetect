from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import torch

from alignment_ablation.conditions import A0, A1, A2, A3, A4
from alignment_ablation.io import append_jsonl
from alignment_ablation.scorer import AlignmentAblationScorer
from alignment_ablation.timing import (
    condition_equivalent_seconds,
    summarize_session_events,
)


def _phases():
    return {
        "prepare": 1.0,
        "sampling_plan": 2.0,
        "actual_token_logprob": 3.0,
        "a0_alignment": 0.5,
        "a1_first_token": 0.75,
        "a4_cached_first_token": 0.05,
        "sequence_probability_shared": 10.0,
        "a2_raw_reduction": 0.25,
        "a3_normalization": 0.1,
        f"aggregate_{A0}": 0.01,
        f"aggregate_{A1}": 0.02,
        f"aggregate_{A2}": 0.03,
        f"aggregate_{A3}": 0.04,
        f"aggregate_{A4}": 0.06,
    }


def test_condition_equivalent_time_includes_shared_sequence_for_a2_and_a3():
    values = condition_equivalent_seconds(_phases())

    assert values[A0] == pytest.approx(6.51)
    assert values[A1] == pytest.approx(6.77)
    assert values[A2] == pytest.approx(16.28)
    assert values[A3] == pytest.approx(16.14)
    assert values[A4] == pytest.approx(6.11)
    assert values[A3] > _phases()["sequence_probability_shared"]


def test_timed_phase_synchronizes_cuda_at_high_level_boundaries(monkeypatch):
    scorer = AlignmentAblationScorer.__new__(AlignmentAblationScorer)
    scorer.experiment = SimpleNamespace(timing_cuda_synchronize=True)
    scorer.config = SimpleNamespace(device="cuda:0")
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(device))
    timings = {}

    with scorer._timed_phase(timings, "phase"):
        pass

    assert calls == ["cuda:0", "cuda:0"]
    assert timings["phase"] >= 0


def test_fresh_session_reports_direct_full_wall_time(tmp_path):
    path = tmp_path / "sessions.jsonl"
    started = datetime.now(timezone.utc)
    append_jsonl(path, {
        "event": "start", "session_id": "one",
        "started_at": started.isoformat(), "overwrite": False,
    })
    append_jsonl(path, {
        "event": "end", "session_id": "one", "status": "complete",
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(seconds=12)).isoformat(),
        "invocation_wall_seconds": 12.0, "resumed_from_pairs": 0,
        "processed_pairs": 1000, "phases": {"scoring_seconds": 10.0},
    })

    summary = summarize_session_events(path, 1000)
    assert summary["fresh_full_run_wall_seconds"] == 12.0
    assert summary["resume_count"] == 0
    assert summary["phase_totals"]["scoring_seconds"] == 10.0


def test_resumed_and_failed_sessions_are_not_misreported_as_fresh(tmp_path):
    path = tmp_path / "sessions.jsonl"
    started = datetime.now(timezone.utc)
    events = [
        {"event": "start", "session_id": "failed", "started_at": started.isoformat(), "overwrite": False},
        {"event": "end", "session_id": "failed", "status": "failed", "started_at": started.isoformat(), "ended_at": (started + timedelta(seconds=4)).isoformat(), "invocation_wall_seconds": 4.0, "resumed_from_pairs": 0, "processed_pairs": 100, "phases": {}},
        {"event": "start", "session_id": "resume", "started_at": (started + timedelta(seconds=20)).isoformat(), "overwrite": False},
        {"event": "end", "session_id": "resume", "status": "complete", "started_at": (started + timedelta(seconds=20)).isoformat(), "ended_at": (started + timedelta(seconds=30)).isoformat(), "invocation_wall_seconds": 10.0, "resumed_from_pairs": 100, "processed_pairs": 900, "phases": {}},
    ]
    for event in events:
        append_jsonl(path, event)

    summary = summarize_session_events(path, 1000)
    assert summary["fresh_full_run_wall_seconds"] is None
    assert summary["resume_count"] == 1
    assert summary["processed_pairs_across_sessions"] == 1000
    assert summary["cumulative_recorded_invocation_seconds"] == 14.0
    assert summary["calendar_elapsed_seconds"] == 30.0
