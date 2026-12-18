"""Config naming conventions for the public release."""

from pathlib import Path

import yaml


def test_experiment_config_names_are_descriptive():
    root = Path(__file__).resolve().parents[1]
    config_dirs = [root / "configs", root / "configs" / "generation", root / "configs" / "detection"]
    configs = sorted(
        path
        for directory in config_dirs
        if directory.is_dir()
        for path in directory.glob("*.yaml")
    )
    assert configs, "expected experiment configs to exist"

    forbidden_fragments = (
        "v2", "v3", "v4", "v5", "v6", "v7",
        "combination_1000", "legacy_200", "expanded_1000",
    )
    for path in configs:
        assert not any(fragment in path.stem for fragment in forbidden_fragments), (
            f"config filename {path.name} contains a forbidden fragment"
        )
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        name = data.get("name", "")
        if name:
            assert not any(fragment in name for fragment in forbidden_fragments), (
                f"config name {name!r} in {path.name} contains a forbidden fragment"
            )


def test_detection_configs_declare_data_dir():
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "configs" / "detection").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "data_dir" in data, f"{path.name} must declare data_dir"
        assert "output_dir" in data, f"{path.name} must declare output_dir"
        assert not str(data["data_dir"]).startswith("/"), (
            f"{path.name} must use a repo-relative data_dir"
        )


def test_configs_have_no_absolute_machine_paths():
    root = Path(__file__).resolve().parents[1]
    for directory in (root / "configs", root / "configs" / "generation", root / "configs" / "detection"):
        if not directory.is_dir():
            continue
        for path in directory.glob("*.yaml"):
            text = path.read_text(encoding="utf-8")
            assert all(prefix not in text for prefix in ("/home/", "/data/", "/mnt/")), f"{path.name} contains a machine-local path"
