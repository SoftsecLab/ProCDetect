"""Smoke tests for the MGT generation and prompt reconstruction modules."""

from __future__ import annotations

import pytest

from procdetect.generation.mgt_generation import (
    build_output_record,
    output_record_matches_source,
)
from procdetect.generation.prompt_reconstruction import build_openai_prompt_generator
from procdetect.generation.quality import QualityPolicy


def _source() -> dict:
    return {
        "id": 0,
        "source_id": "",
        "subset": "",
        "prompt": "Write an abstract",
        "HWT": "human text",
        "fingerprint": "abc",
        "word": None,
        "sentence": None,
        "year": 2021,
    }


def test_build_output_record_fields():
    record = build_output_record(
        _source(),
        mgt="machine text",
        generator_name="gpt-4o",
        generation_mode="api",
    )
    assert record["id"] == 0
    assert record["HWT"] == "human text"
    assert record["MGT"] == "machine text"
    assert record["generator"] == "gpt-4o"
    assert set(record) == {"id", "prompt", "HWT", "MGT", "generator"}


def test_output_record_matches_source():
    record = build_output_record(
        _source(), mgt="m", generator_name="gpt-4o", generation_mode="api"
    )
    assert output_record_matches_source(record, _source())


def test_quality_policy_defaults_valid():
    policy = QualityPolicy()
    assert policy.prompt_min_words >= 1


def test_openai_prompt_generator_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        build_openai_prompt_generator(api_model="gpt-4o")


def test_openai_prompt_generator_uses_client_factory(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    generator = build_openai_prompt_generator(
        api_model="gpt-4o", client_factory=FakeClient
    )
    assert callable(generator)
    assert calls and calls[0]["api_key"] == "test-key"
