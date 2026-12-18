"""Dataset and prompt loading behaviour for the shipped release layout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from procdetect.data import (
    DatasetPromptMismatchError,
    dataset_filename,
    load_dataset,
    load_dataset_with_prompts,
    load_json,
    load_prompt_records,
    prompt_dir_for_source,
    resolve_dataset_file,
    resolve_prompt_file,
    validate_prompt_alignment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "datasets"
DOMAIN = "arxiv"
LLM = "gpt-4o"


def test_dataset_filename_is_json():
    assert dataset_filename(DOMAIN, LLM) == f"{DOMAIN}_{LLM}.json"


def test_resolve_dataset_file_uses_json():
    resolved = resolve_dataset_file(DATA_DIR, DOMAIN, LLM)
    assert resolved == DATA_DIR / f"{DOMAIN}_{LLM}.json"
    assert resolved.is_file()


def test_resolve_prompt_file_uses_json():
    resolved = resolve_prompt_file(DATA_DIR, "api", DOMAIN, LLM)
    assert resolved == DATA_DIR / "prompts" / "api" / f"{DOMAIN}_{LLM}.json"
    assert resolved.is_file()


def test_prompt_dir_for_source():
    assert prompt_dir_for_source(DATA_DIR, "api") == DATA_DIR / "prompts" / "api"
    assert prompt_dir_for_source(DATA_DIR, "local/falcon3-7b-instruct") == (
        DATA_DIR / "prompts" / "local" / "falcon3-7b-instruct"
    )
    with pytest.raises(ValueError):
        prompt_dir_for_source(DATA_DIR, "local")


def test_load_dataset_returns_paired_records():
    rows = load_dataset(DATA_DIR, DOMAIN, LLM)
    assert len(rows) == 1000
    first = rows[0]
    assert {"id", "prompt", "HWT", "MGT", "generator"} <= set(first)
    assert first["generator"] == LLM
    assert first["HWT"].strip() and first["MGT"].strip()


def test_load_prompt_records_aligned_ids():
    rows = load_dataset(DATA_DIR, DOMAIN, LLM)
    prompts = load_prompt_records(DATA_DIR, "api", DOMAIN, LLM)
    assert len(prompts) == len(rows)
    assert [p["id"] for p in prompts] == [r["id"] for r in rows]
    assert {"id", "HWT_prompt", "MGT_prompt"} <= set(prompts[0])


def test_validate_prompt_alignment_rejects_mismatch():
    rows = [{"id": 0, "HWT": "a", "MGT": "b"}]
    prompts = [{"id": 1, "HWT_prompt": "x", "MGT_prompt": "y"}]
    with pytest.raises(DatasetPromptMismatchError):
        validate_prompt_alignment(rows, prompts, dataset=DOMAIN, llm=LLM)


def test_load_dataset_with_prompts_merges_fields():
    rows = load_dataset_with_prompts(DATA_DIR, "api", DOMAIN, LLM)
    assert rows[0]["HWT_prompt"].strip()
    assert rows[0]["MGT_prompt"].strip()


def test_load_json_rejects_non_list(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"a": 1}), encoding="utf-8")
    with pytest.raises(TypeError):
        load_json(path)


def test_load_json_reads_json_array(tmp_path):
    path = tmp_path / "records.json"
    path.write_text('[{"id": 0}, {"id": 1}]')
    assert load_json(path) == [{"id": 0}, {"id": 1}]

