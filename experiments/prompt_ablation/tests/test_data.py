from __future__ import annotations

from pathlib import Path

from prompt_ablation.data import load_cell, dataset_inventory, word_count

RELEASE = Path(__file__).resolve().parents[3] / "datasets"
DATASETS = ("arxiv", "writing_prompt", "xsum")
LLMS = (
    "claude-3-5-sonnet-20241022",
    "gpt-4o",
    "gemini-2.5-flash",
    "phi-4",
)


def test_word_count_matches_release_regex() -> None:
    assert word_count("It's a state-of-the-art test.") == 5


def test_all_combination_cells_align_by_id() -> None:
    manifest = dataset_inventory(RELEASE)
    cells = [
        load_cell(
            RELEASE,
            dataset=dataset,
            llm=llm,
            prompt_source="api",
            expected_records=1000,
        )
        for dataset in DATASETS
        for llm in LLMS
    ]
    assert len(cells) == 12
    assert all(len(cell.records) == 1000 for cell in cells)
    fallback = {cell.dataset: cell.audit["fallback_word_count"] for cell in cells}
    assert set(fallback) == {"arxiv", "writing_prompt", "xsum"}
    assert all(count > 0 for count in fallback.values())
    assert all(item["sample_key"].startswith(f"{cell.dataset}:") for cell in cells for item in cell.records)
