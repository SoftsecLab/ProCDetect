from __future__ import annotations

from pathlib import Path

import pytest

from efficiency_benchmark.config import load_config, select_repeats, stable_hash


ROOT = Path(__file__).resolve().parents[3]


def test_formal_config_is_fixed_to_one_existing_dataset():
    config = load_config(
        ROOT / "experiments/efficiency_benchmark/configs/main.yaml",
        repo_root=ROOT,
    )
    assert config.dataset == "xsum"
    assert config.llm == "gpt-4o"
    assert config.text_num == 1000
    assert config.dataset_path.is_file()
    assert config.prompt_path.is_file()
    assert set(config.methods) == {
        "procdetect_score",
        "procdetect_end_to_end",
        "token_statistics_shared",
        "perturbation_shared",
        "fast_detect_monte_carlo",
        "binoculars_falcon3_3b",
        "preference_divergence_falcon3_3b",
    }
    assert config.results_dir == ROOT / "experiments/efficiency_benchmark/main"
    preference = config.methods["preference_divergence_falcon3_3b"]
    assert preference["sequential_model_loading"] is False
    assert preference["batch_size"] == 1
    assert preference["max_length"] is None


def test_smoke_results_are_isolated_from_formal_results():
    config = load_config(ROOT / "experiments/efficiency_benchmark/configs/smoke.yaml", repo_root=ROOT)
    assert config.results_dir == ROOT / "experiments/efficiency_benchmark/smoke"


def test_repeat_selection_is_explicit_and_validated():
    config = load_config(ROOT / "experiments/efficiency_benchmark/configs/main.yaml", repo_root=ROOT)
    assert select_repeats(config, None) == [1, 2, 3]
    assert select_repeats(config, [1, 3]) == [1, 3]
    with pytest.raises(ValueError, match="duplicates"):
        select_repeats(config, [1, 1])
    with pytest.raises(ValueError, match="between 1 and 3"):
        select_repeats(config, [4])


def test_config_rejects_unknown_dataset(tmp_path):
    source = (ROOT / "experiments/efficiency_benchmark/configs/smoke.yaml").read_text()
    path = tmp_path / "invalid.yaml"
    path.write_text(source.replace("dataset: arxiv", "dataset: missing"))
    with pytest.raises(ValueError):
        load_config(path, repo_root=ROOT)


def test_stable_hash_ignores_mapping_order():
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
