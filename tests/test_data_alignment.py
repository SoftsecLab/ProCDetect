import json
from pathlib import Path

import pytest

from procdetect.data import (
    DatasetPromptMismatchError,
    load_dataset_with_prompts,
    prompt_dir_for_source,
)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_load_dataset_with_prompts_requires_matching_ids(tmp_path):
    data_dir = tmp_path / "datasets"
    write_json(
        data_dir / "arxiv_gpt-4o.json",
        [
            {"id": 0, "prompt": "p0", "HWT": "human", "MGT": "machine"},
            {"id": 1, "prompt": "p1", "HWT": "human 1", "MGT": "machine 1"},
        ],
    )
    write_json(
        data_dir / "prompts" / "api" / "arxiv_gpt-4o.json",
        [
            {"id": 0, "HWT_prompt": "hp0", "MGT_prompt": "mp0"},
            {"id": 2, "HWT_prompt": "hp1", "MGT_prompt": "mp1"},
        ],
    )

    with pytest.raises(DatasetPromptMismatchError, match="not aligned"):
        load_dataset_with_prompts(data_dir, "api", "arxiv", "gpt-4o")


def test_load_dataset_with_prompts_merges_aligned_records(tmp_path):
    data_dir = tmp_path / "datasets"
    write_json(
        data_dir / "xsum_phi-4.json",
        [{"id": 0, "prompt": "title", "HWT": "human", "MGT": "machine"}],
    )
    write_json(
        data_dir / "prompts" / "local" / "falcon3-7b-instruct" / "xsum_phi-4.json",
        [{"id": 0, "HWT_prompt": "human prompt", "MGT_prompt": "machine prompt"}],
    )

    records = load_dataset_with_prompts(
        data_dir, "local/falcon3-7b-instruct", "xsum", "phi-4"
    )

    assert records == [
        {
            "id": 0,
            "prompt": "title",
            "HWT": "human",
            "MGT": "machine",
            "HWT_prompt": "human prompt",
            "MGT_prompt": "machine prompt",
        }
    ]


def test_prompt_dir_for_source_uses_clear_source_names(tmp_path):
    data_dir = tmp_path / "datasets"

    assert prompt_dir_for_source(data_dir, "api") == data_dir / "prompts" / "api"
    assert prompt_dir_for_source(data_dir, "local/falcon3-3b-instruct") == (
        data_dir / "prompts" / "local" / "falcon3-3b-instruct"
    )

    with pytest.raises(ValueError, match="unsupported prompt source"):
        prompt_dir_for_source(data_dir, "local_7")
