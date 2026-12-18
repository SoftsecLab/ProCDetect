from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import procdetect.utils.experiments

from efficiency_benchmark.config import load_config
from efficiency_benchmark.worker import _run_baseline, _warmup


ROOT = Path(__file__).resolve().parents[3]


class FakePreferenceScorer:
    def __init__(self):
        self.calls: list[list[str]] = []

    def score_batch(self, texts, *, context):
        self.calls.append(list(texts))
        return [float(len(text)) for text in texts]


def test_preference_divergence_warmup_uses_joint_score_batch():
    smoke_config = load_config(
        ROOT / "experiments/efficiency_benchmark/configs/smoke.yaml", repo_root=ROOT
    )
    scorer = FakePreferenceScorer()
    _warmup("preference_divergence", scorer, smoke_config, SimpleNamespace())
    assert len(scorer.calls) == 1
    assert len(scorer.calls[0]) == 1


def test_preference_divergence_baseline_scores_both_fields(monkeypatch):
    records = [
        {"id": "1", "HWT": "human one", "MGT": "machine one"},
        {"id": "2", "HWT": "human two", "MGT": "machine two"},
    ]
    monkeypatch.setattr(procdetect.utils.experiments, "selected_records", lambda *_: records)
    scorer = FakePreferenceScorer()
    result = _run_baseline(
        "preference_divergence",
        scorer,
        SimpleNamespace(dataset="xsum", llm="gpt-4o"),
        SimpleNamespace(batch_size=1),
    )
    assert len(scorer.calls) == 4
    assert result["score_checksum"] == sum(len(row[field]) for row in records for field in ("HWT", "MGT"))
