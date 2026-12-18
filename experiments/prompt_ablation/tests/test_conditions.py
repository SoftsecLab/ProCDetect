from __future__ import annotations

from prompt_ablation.conditions import (
    C3,
    C4,
    build_generation_prompt,
    derangement,
    mismatch_maps,
    prompts_for_record,
)


def records():
    return [
        {
            "id": index,
            "prompt": f"title {index}",
            "HWT_prompt": f"human {index}",
            "MGT_prompt": f"machine {index}",
            "target_word_count": 100 + index,
        }
        for index in range(5)
    ]


def test_derangement_is_deterministic_fixed_point_free_and_preserves_multiset() -> None:
    first = derangement(list(range(20)), seed=511)
    second = derangement(list(range(20)), seed=511)
    assert first == second
    assert all(key != value for key, value in first.items())
    assert sorted(first) == sorted(first.values())


def test_c3_and_c4_assignments() -> None:
    values = records()
    by_id = {item["id"]: item for item in values}
    mismatch = mismatch_maps(values, seed=511, dataset="arxiv", llm="gpt-4o")
    assigned = prompts_for_record(values[0], records_by_id=by_id, mismatch=mismatch, domain="arxiv")
    assert assigned[C3]["HWT"].source_id != 0
    assert assigned[C3]["MGT"].source_id != 0
    assert assigned[C4]["HWT"] == assigned[C4]["MGT"]
    assert "about 100 words" in assigned[C4]["HWT"].text
    assert build_generation_prompt("arxiv", "A title", 42).endswith("abstract: ")
