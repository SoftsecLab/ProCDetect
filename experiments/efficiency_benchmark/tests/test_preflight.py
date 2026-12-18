from pathlib import Path

import pytest

from efficiency_benchmark.config import load_config
from efficiency_benchmark.preflight import run_preflight


ROOT = Path(__file__).resolve().parents[3]


def test_formal_preflight_validates_dataset_prompts_and_models():
    config = load_config(
        ROOT / "experiments/efficiency_benchmark/configs/main.yaml",
        repo_root=ROOT,
    )
    result = run_preflight(config)
    assert result["records_available"] == 1000
    assert result["records_selected"] == 1000
    assert result["texts_selected"] == 2000
    assert result["api_prompts_available"] == 1000
    # Hugging Face identifiers (containing "/") are treated as remote models
    # and are not counted as missing local directories.
    assert result["local_models"] == []


def test_preflight_reports_missing_local_directories():
    config = load_config(
        ROOT / "experiments/efficiency_benchmark/configs/main.yaml",
        repo_root=ROOT,
    )
    # Point one method at an absolute local path with no HF-style slash.
    config.methods["procdetect_score"]["model1_name"] = "/nonexistent_models_Falcon3"
    with pytest.raises(FileNotFoundError, match="missing local model directories"):
        run_preflight(config, ["procdetect_score"])


def test_preflight_accepts_existing_local_directory(tmp_path):
    config = load_config(
        ROOT / "experiments/efficiency_benchmark/configs/main.yaml",
        repo_root=ROOT,
    )
    local_model = tmp_path / "Falcon3-3B-Instruct"
    local_model.mkdir()
    config.methods["procdetect_score"]["model1_name"] = str(local_model)
    result = run_preflight(config, ["procdetect_score"])
    assert str(local_model) in result["local_models"]


def test_preflight_checks_only_selected_methods():
    config = load_config(
        ROOT / "experiments/efficiency_benchmark/configs/main.yaml",
        repo_root=ROOT,
    )
    result = run_preflight(config, ["token_statistics_shared"])
    # Only the selected method's models are inspected.
    assert result["local_models"] == []
    with pytest.raises(ValueError, match="unknown methods"):
        run_preflight(config, ["does_not_exist"])
