from mechanism_ablation.config import LAB_ROOT, load_config
from mechanism_ablation.data import validate_release


def test_smoke_data_and_prompts_are_strictly_aligned():
    config = load_config(LAB_ROOT / "configs/smoke.yaml")
    cells = validate_release(config.release_dir, config.datasets, config.llms,
                             config.prompt_source, config.expected_records)
    assert len(cells) == 1
    assert len(cells[0].records) == 2
    assert all(r["HWT_prompt"] and r["MGT_prompt"] for r in cells[0].records)

