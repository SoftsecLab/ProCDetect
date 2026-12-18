#!/usr/bin/env python
"""Run one baseline detection method from a YAML experiment config.

Bundles the DetectGPT/NPR perturbation detectors, Fast-DetectGPT, Binoculars,
and the Preference Divergence baseline behind a single entry point so the
public quick start does not need to know each method's internal module name.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import yaml

METHODS = {
    "detect_gpt": "perturbation",
    "npr": "perturbation",
    "fast_detect_gpt": "fast_detect",
    "binoculars": "binoculars",
    "preference_divergence": "preference_divergence",
    "token_statistics": "token_statistics",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config")
    parser.add_argument("--subset", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.subset is not None:
        from procdetect.utils.paths import subset_count
        raw["text_num"] = subset_count(args.subset)
        raw["output_dir"] = str(Path(raw["output_dir"]) / "subset" / str(args.subset))
        if "artifact_dir" in raw:
            raw["artifact_dir"] = str(Path(raw["artifact_dir"]) / "subset" / str(args.subset))
    output = REPO_ROOT / raw["output_dir"]
    selected_output = output / args.method if args.method in ("detect_gpt", "npr") else output
    if selected_output.exists() and list(selected_output.rglob("*_result.json")) and not args.overwrite:
        raise SystemExit(f"results already exist in {output}; use --overwrite or a new output directory")
    repo_root = REPO_ROOT

    if args.method in ("detect_gpt", "npr"):
        from procdetect.methods.detect_gpt import (
            perturbation_config_from_mapping,
            run_perturbation_detectors,
        )

        raw["methods"] = [args.method]
        raw["overwrite_artifacts"] = args.overwrite
        config = perturbation_config_from_mapping(raw, repo_root=repo_root)
        outputs = run_perturbation_detectors(config)
    elif args.method == "fast_detect_gpt":
        from procdetect.methods.fast_detect_gpt import (
            fast_detect_config_from_mapping,
            run_fast_detect,
        )

        config = fast_detect_config_from_mapping(raw, repo_root=repo_root)
        outputs = run_fast_detect(config)
    elif args.method == "binoculars":
        from procdetect.methods.binoculars import (
            binoculars_config_from_mapping,
            run_binoculars,
        )

        config = binoculars_config_from_mapping(raw, repo_root=repo_root)
        outputs = run_binoculars(config)
    elif args.method == "preference_divergence":
        from procdetect.methods.preference_divergence import (
            preference_divergence_config_from_mapping,
            run_preference_divergence,
        )

        config = preference_divergence_config_from_mapping(raw, repo_root=repo_root)
        outputs = run_preference_divergence(config)
    else:
        from procdetect.methods.token_statistics import (
            run_token_statistics,
            token_statistics_config_from_mapping,
        )

        config = token_statistics_config_from_mapping(raw, repo_root=repo_root)
        outputs = run_token_statistics(config)

    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
