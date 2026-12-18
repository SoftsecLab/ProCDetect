from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_KINDS = {
    "procdetect_score",
    "procdetect_end_to_end",
    "token_statistics",
    "perturbation",
    "fast_detect",
    "binoculars",
    "preference_divergence",
}


@dataclass(frozen=True)
class BenchmarkConfig:
    path: Path
    repo_root: Path
    workspace: Path
    results_dir: Path
    data_dir: Path
    prompt_source: str
    dataset: str
    llm: str
    text_num: int
    warmup_pairs: int
    repeats: int
    device: str
    poll_interval_seconds: float
    methods: dict[str, dict[str, Any]]

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / f"{self.dataset}_{self.llm}.json"

    @property
    def prompt_path(self) -> Path:
        parts = self.prompt_source.split("/")
        return self.data_dir / "prompts" / Path(*parts) / f"{self.dataset}_{self.llm}.json"

    def validate(self) -> None:
        if self.dataset not in {"arxiv", "writing_prompt", "xsum"}:
            raise ValueError("formal benchmark is fixed to xsum_gpt-4o")
        if self.data_dir.name not in {"datasets", "main"}:
            raise ValueError("formal benchmark is fixed to the main release")
        if self.text_num < 1 or self.text_num > 1000:
            raise ValueError("text_num must be between 1 and 1000")
        if not 0 <= self.warmup_pairs < self.text_num:
            raise ValueError("warmup_pairs must be non-negative and smaller than text_num")
        if self.repeats < 1 or self.poll_interval_seconds <= 0:
            raise ValueError("repeats and poll_interval_seconds must be positive")
        if not self.dataset_path.is_file():
            raise FileNotFoundError(self.dataset_path)
        if not self.prompt_path.is_file():
            raise FileNotFoundError(self.prompt_path)
        workspace = self.workspace.resolve()
        try:
            workspace.relative_to(self.repo_root.resolve())
        except ValueError as exc:
            raise ValueError("benchmark workspace must stay inside the repository") from exc
        try:
            self.results_dir.resolve().relative_to(workspace)
        except ValueError as exc:
            raise ValueError("benchmark results_dir must stay inside the benchmark workspace") from exc
        unknown = {
            str(raw.get("kind"))
            for raw in self.methods.values()
            if raw.get("kind") not in SUPPORTED_KINDS
        }
        if unknown:
            raise ValueError(f"unsupported benchmark method kinds: {sorted(unknown)}")


def load_config(path: str | Path, *, repo_root: str | Path) -> BenchmarkConfig:
    path = Path(path).resolve()
    root = Path(repo_root).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    benchmark = raw["benchmark"]
    workspace = root / "experiments" / benchmark.get("workspace", "efficiency_benchmark")
    config = BenchmarkConfig(
        path=path,
        repo_root=root,
        workspace=workspace,
        results_dir=workspace / benchmark.get("results_dir", "raw_results"),
        data_dir=root / Path(benchmark.get("data_dir", "datasets")),
        prompt_source=str(benchmark.get("prompt_source", "api")),
        dataset=str(benchmark["dataset"]),
        llm=str(benchmark["llm"]),
        text_num=int(benchmark["text_num"]),
        warmup_pairs=int(benchmark.get("warmup_pairs", 5)),
        repeats=int(benchmark.get("repeats", 3)),
        device=str(benchmark.get("device", "cuda:0")),
        poll_interval_seconds=float(benchmark.get("poll_interval_seconds", 0.25)),
        methods={str(key): dict(value) for key, value in raw["methods"].items()},
    )
    config.validate()
    return config


def select_repeats(config: BenchmarkConfig, requested: list[int] | None) -> list[int]:
    """Resolve an optional repeat selection without permitting duplicates or out-of-range runs."""
    repeats = list(range(1, config.repeats + 1)) if requested is None else list(requested)
    if not repeats:
        raise ValueError("at least one repeat must be selected")
    if len(set(repeats)) != len(repeats):
        raise ValueError("repeat selection must not contain duplicates")
    invalid = [repeat for repeat in repeats if repeat < 1 or repeat > config.repeats]
    if invalid:
        raise ValueError(f"repeats must be between 1 and {config.repeats}: {invalid}")
    return repeats


def input_path(path):
    return str(path)


def stable_hash(value):
    return json.dumps(value, sort_keys=True, default=str)

