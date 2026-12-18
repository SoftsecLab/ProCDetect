#!/usr/bin/env python
"""Run ProCDetect Revise scoring from a YAML experiment config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import yaml

from procdetect.utils.experiments import resolve_device
from procdetect.methods.revise import ReviseConfig, run_revise


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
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
    output = REPO_ROOT / raw["output_dir"]
    if output.exists() and list(output.rglob("*_result.json")) and not args.overwrite:
        raise SystemExit(f"results already exist in {output}; use --overwrite or a new output directory")
    repo_root = REPO_ROOT
    config = ReviseConfig(
        data_dir=repo_root / raw.get("data_dir", "datasets"),
        output_dir=repo_root / raw.get("output_dir", "outputs/results/revise"),
        prompt_source=raw["prompt_source"],
        datasets=raw["datasets"],
        llms=raw["llms"],
        model1_name=raw["model1_name"],
        model2_name=raw["model2_name"],
        device=resolve_device(raw.get("device", "cuda:0")),
        text_num=raw.get("text_num", 1000),
        num_samples=raw.get("num_samples", 10),
        time_samples=raw.get("time_samples", 3),
        seed=raw.get("seed", 511),
        denominator_mode=raw.get("denominator_mode", "cross_entropy_log_abs_difference"),
        token_alignment_mode=raw.get("token_alignment_mode", "sampled_cross_vocab"),
        cross_vocab_backend=raw.get("cross_vocab_backend", "legacy"),
        model_paths=raw.get("model_paths"),
    )
    outputs = run_revise(config)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
