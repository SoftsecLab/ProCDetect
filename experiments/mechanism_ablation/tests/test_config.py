from pathlib import Path

import pytest

from mechanism_ablation.config import LAB_ROOT, load_config


def test_full_config_has_six_controlled_pairs():
    config = load_config(LAB_ROOT / "configs/main.yaml")
    assert len(config.pairs) == 6
    assert [p.alignment for p in config.pairs[:2]] == ["cross_vocab", "cross_vocab"]
    assert all(p.alignment == "same_vocab" for p in config.pairs[2:])


def test_output_paths_are_relative_to_release_root():
    from procdetect.utils.paths import REPO_ROOT
    config = load_config(LAB_ROOT / "configs/smoke.yaml")
    assert config.release_dir == REPO_ROOT / "datasets"
    assert config.result_dir == REPO_ROOT / "outputs/experiments/mechanism_ablation/smoke/result"


