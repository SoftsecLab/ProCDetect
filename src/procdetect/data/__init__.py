"""Dataset and reconstructed-prompt loading utilities."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


class DatasetPromptMismatchError(ValueError):
    """Raised when a prompt file is not aligned with its dataset file."""


DatasetRecord = dict[str, Any]


def dataset_filename(dataset: str, llm: str) -> str:
    return f"{dataset}_{llm}.json"



def prompt_dir_for_source(data_dir: str | Path, prompt_source: str) -> Path:
    data_dir = Path(data_dir)
    if prompt_source == "api":
        return data_dir / "prompts" / "api"
    if prompt_source.startswith("local/") and len(prompt_source.split("/")) == 2:
        return data_dir / "prompts" / "local" / prompt_source.split("/", 1)[1]
    raise ValueError(
        "unsupported prompt source. Use 'api' or 'local/<model-name>', "
        f"got {prompt_source!r}"
    )


def read_json_records(path: str | Path) -> list[DatasetRecord]:
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError(f"expected a .json array file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise TypeError(f"expected a JSON list of objects in {path}")
    return data



def load_json(path: str | Path) -> list[DatasetRecord]:
    return read_json_records(path)


def resolve_dataset_file(data_dir: str | Path, dataset: str, llm: str) -> Path:
    return Path(data_dir) / dataset_filename(dataset, llm)



def resolve_prompt_file(data_dir: str | Path, prompt_source: str, dataset: str, llm: str) -> Path:
    return prompt_dir_for_source(data_dir, prompt_source) / dataset_filename(dataset, llm)



def dump_json(path: str | Path, data: Any) -> None:
    """Atomically write JSON without replacing an existing file on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)



def load_dataset(data_dir: str | Path, dataset: str, llm: str) -> list[DatasetRecord]:
    rows = read_json_records(resolve_dataset_file(data_dir, dataset, llm))
    ids = [row.get("id") for row in rows]
    if any(not isinstance(i, int) or isinstance(i, bool) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{dataset}/{llm}: IDs must be unique integers")
    for row in rows:
        for field in ("HWT", "MGT", "prompt"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{dataset}/{llm}/{row['id']}: invalid {field}")
    return rows



def load_prompt_records(
    data_dir: str | Path, prompt_source: str, dataset: str, llm: str
) -> list[DatasetRecord]:
    rows = read_json_records(resolve_prompt_file(data_dir, prompt_source, dataset, llm))
    for row in rows:
        for field in ("HWT_prompt", "MGT_prompt"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{dataset}/{llm}/{row.get('id')}: invalid {field}")
        if row.get("reconstructor", prompt_source) != prompt_source:
            raise ValueError(f"{dataset}/{llm}: reconstructor mismatch")
    return rows


def validate_prompt_alignment(
    dataset_records: list[DatasetRecord],
    prompt_records: list[DatasetRecord],
    *,
    dataset: str,
    llm: str,
) -> None:
    dataset_ids = [record.get("id") for record in dataset_records]
    prompt_ids = [record.get("id") for record in prompt_records]
    if dataset_ids != prompt_ids:
        raise DatasetPromptMismatchError(
            f"prompt ids are not aligned with dataset ids for {dataset}/{llm}"
        )
    if len(set(dataset_ids)) != len(dataset_ids):
        raise DatasetPromptMismatchError(
            f"duplicate dataset ids for {dataset}/{llm}"
        )


def load_dataset_with_prompts(
    data_dir: str | Path,
    prompt_source: str,
    dataset: str,
    llm: str,
    *,
    expected_records: int | None = None,
) -> list[DatasetRecord]:
    dataset_records = load_dataset(data_dir, dataset, llm)
    prompt_records = load_prompt_records(data_dir, prompt_source, dataset, llm)
    validate_prompt_alignment(
        dataset_records, prompt_records, dataset=dataset, llm=llm
    )
    if expected_records is not None and len(dataset_records) < expected_records:
        raise ValueError(
            f"{dataset}/{llm} has fewer than expected_records={expected_records}: "
            f"{len(dataset_records)}"
        )
    merged: list[DatasetRecord] = []
    for record, prompt in zip(dataset_records, prompt_records):
        merged.append({**record, **{k: prompt[k] for k in ("HWT_prompt", "MGT_prompt") if k in prompt}})
    return merged

