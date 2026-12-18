from alignment_ablation.io import append_jsonl, load_jsonl


def test_jsonl_ignores_only_truncated_final_line(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    append_jsonl(path, {"id": 1})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"id":')
    assert load_jsonl(path, repair_truncated_tail=True) == [{"id": 1}]
    append_jsonl(path, {"id": 2})
    assert load_jsonl(path) == [{"id": 1}, {"id": 2}]
