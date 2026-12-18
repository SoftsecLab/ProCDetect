"""Timing attribution and resumable job-session summaries."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from .conditions import A0, A1, A2, A3, A4
from .io import load_jsonl

TIMING_ATTRIBUTION = "joint-attributed estimate"


def session_log_path(result_dir: Path, profile: str) -> Path:
    return result_dir / profile / "timing_sessions.jsonl"


def pair_timing_path(result_dir: Path, profile: str, seed: int, dataset: str, llm: str) -> Path:
    return result_dir / profile / str(seed) / "timing" / f"{dataset}_{llm}.jsonl"


def condition_equivalent_seconds(timing: dict[str, float]) -> dict[str, float]:
    common = timing["prepare"] + timing["sampling_plan"] + timing["actual_token_logprob"]
    phases = {
        A0: ("a0_alignment",),
        A1: ("a1_first_token",),
        A2: ("sequence_probability_shared", "a2_raw_reduction"),
        A3: ("sequence_probability_shared", "a3_normalization"),
        A4: ("a4_cached_first_token",),
    }
    return {
        condition: common
        + sum(timing[name] for name in names)
        + timing[f"aggregate_{condition}"]
        for condition, names in phases.items()
        if f"aggregate_{condition}" in timing and all(name in timing for name in names)
    }


def summarize_session_events(path: Path, expected_pairs: int) -> dict[str, Any]:
    events = load_jsonl(path, repair_truncated_tail=False) if path.exists() else []
    reset_indices = [
        index for index, event in enumerate(events)
        if event.get("event") == "start" and event.get("overwrite") is True
    ]
    if reset_indices:
        events = events[reset_indices[-1]:]
    starts = {event["session_id"]: event for event in events if event.get("event") == "start"}
    ends = [event for event in events if event.get("event") == "end"]
    complete = [event for event in ends if event.get("status") == "complete"]
    observed_wall = sum(float(event.get("invocation_wall_seconds", 0.0)) for event in ends)
    processed = sum(int(event.get("processed_pairs", 0)) for event in ends)
    first_started = min((event["started_at"] for event in starts.values()), default=None)
    last_ended = max((event["ended_at"] for event in ends), default=None)
    calendar = None
    if first_started and last_ended:
        calendar = (
            datetime.fromisoformat(last_ended) - datetime.fromisoformat(first_started)
        ).total_seconds()
    fresh = None
    if len(starts) == 1 and len(complete) == 1:
        event = complete[0]
        if int(event.get("resumed_from_pairs", 0)) == 0 and int(event.get("processed_pairs", 0)) == expected_pairs:
            fresh = float(event["invocation_wall_seconds"])
    latest = complete[-1] if complete else (ends[-1] if ends else None)
    phase_totals: dict[str, float] = {}
    for event in ends:
        for name, value in (event.get("phases") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                phase_totals[name] = phase_totals.get(name, 0.0) + float(value)
    return {
        "session_count": len(starts),
        "completed_session_count": len(complete),
        "resume_count": max(0, len(starts) - 1),
        "processed_pairs_across_sessions": processed,
        "cumulative_recorded_invocation_seconds": observed_wall,
        "calendar_elapsed_seconds": calendar,
        "fresh_full_run_wall_seconds": fresh,
        "latest_session": latest,
        "phase_totals": phase_totals,
        "incomplete_session_ids": sorted(set(starts) - {event["session_id"] for event in ends}),
    }
