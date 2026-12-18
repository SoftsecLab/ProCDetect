"""Configuration loading with strict workspace output isolation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from procdetect.utils.paths import REPO_ROOT

PositiveClass = Literal["HWT", "MGT"]


@dataclass(frozen=True)
class MethodSpec:
    name: str
    result_dir: Path
    positive_class: PositiveClass


@dataclass(frozen=True)
class BootstrapConfig:
    repetitions: int
    confidence_level: float
    seed: int
    batch_size: int


@dataclass(frozen=True)
class AnalysisConfig:
    path: Path
    repo_root: Path
    workspace_root: Path
    release: str
    release_dir: Path
    source_report_config: Path
    output_dir: Path
    datasets: tuple[str, ...]
    llms: tuple[str, ...]
    methods: tuple[MethodSpec, ...]
    reference_method: str
    comparators: tuple[str, ...]
    oracle_baselines: tuple[str, ...]
    bootstrap: BootstrapConfig
    workers: int
    sample_limit: int | None


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def load_config(path: str | Path) -> AnalysisConfig:
    config_path = Path(path).resolve()
    workspace_root = config_path.parents[1]
    repo_root = REPO_ROOT
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("analysis config must be a YAML mapping")

    source_path = config_path
    source = raw
    release = str(source["release"])
    datasets = tuple(str(item) for item in source.get("datasets", ()))
    llms = tuple(str(item) for item in source.get("llms", ()))
    if not datasets or len(llms) < 2:
        raise ValueError("source report requires datasets and at least two generators")

    by_name: dict[str, MethodSpec] = {}
    for item in source.get("experiments", ()): 
        name = str(item["name"])
        positive = str(item["positive_class"])
        if positive not in {"HWT", "MGT"}:
            raise ValueError(f"invalid positive_class for {name}: {positive}")
        by_name[name] = MethodSpec(
            name=name,
            result_dir=_resolve(repo_root, item["result_dir"]),
            positive_class=positive,  # type: ignore[arg-type]
        )

    reference = str(raw["reference_method"])
    comparators = tuple(str(item) for item in raw.get("comparators", ()))
    oracle = tuple(str(item) for item in raw.get("oracle_baselines", ()))
    requested = tuple(dict.fromkeys((reference, *comparators, *oracle)))
    missing = [name for name in requested if name not in by_name]
    if missing:
        raise ValueError(f"methods absent from source report: {', '.join(missing)}")
    if reference in oracle:
        raise ValueError("reference_method must not be an oracle baseline")

    bootstrap_raw = raw.get("bootstrap", {})
    bootstrap = BootstrapConfig(
        repetitions=int(bootstrap_raw.get("repetitions", 10_000)),
        confidence_level=float(bootstrap_raw.get("confidence_level", 0.95)),
        seed=int(bootstrap_raw.get("seed", 511)),
        batch_size=int(bootstrap_raw.get("batch_size", 256)),
    )
    if bootstrap.repetitions < 1 or bootstrap.batch_size < 1:
        raise ValueError("bootstrap repetitions and batch_size must be positive")
    if not 0 < bootstrap.confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")

    output_dir = _resolve(repo_root, raw.get("output_dir", f"reports/{release}"))
    release_dir = _resolve(repo_root, raw.get("release_dir", f"datasets/releases/{release}"))
    workers = int(raw.get("workers", 1))
    if workers < 1:
        raise ValueError("workers must be positive")
    sample_limit_raw = raw.get("sample_limit")
    sample_limit = None if sample_limit_raw is None else int(sample_limit_raw)
    if sample_limit is not None and sample_limit < 2:
        raise ValueError("sample_limit must be at least two")

    return AnalysisConfig(
        path=config_path,
        repo_root=repo_root,
        workspace_root=workspace_root,
        release=release,
        release_dir=release_dir,
        source_report_config=source_path,
        output_dir=output_dir,
        datasets=datasets,
        llms=llms,
        methods=tuple(by_name[name] for name in requested),
        reference_method=reference,
        comparators=comparators,
        oracle_baselines=oracle,
        bootstrap=bootstrap,
        workers=workers,
        sample_limit=sample_limit,
    )

