"""Build an isolated live C2 oracle with the original prompt-ablation scorer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm

from prompt_ablation.core.revise import ReviseConfig as ReferenceConfig
from prompt_ablation.core.revise import ReviseScorer as ReferenceScorer

from .conditions import stable_seed
from .config import ExperimentConfig, LAB_ROOT, load_experiment_config
from .data import load_cell, dataset_inventory
from .io import atomic_json
from .metrics import result_metrics
from .runner import build_settings


def reference_path(
    config: ExperimentConfig, seed: int, dataset: str, llm: str
) -> Path:
    return (
        config.result_dir / config.profile / str(seed) / "references"
        / "live_c2" / f"{dataset}_{llm}_result.json"
    )


def run_references(
    config_or_path: ExperimentConfig | str | Path,
    *,
    overwrite: bool = False,
    cell_filter: tuple[str, str] | None = None,
    seed_filter: int | None = None,
) -> list[Path]:
    config = (
        config_or_path
        if isinstance(config_or_path, ExperimentConfig)
        else load_experiment_config(config_or_path)
    )
    dataset_inventory(config.release_dir)
    cells = [
        load_cell(
            config.release_dir, dataset, llm, config.prompt_source,
            config.expected_records,
        )
        for dataset in config.datasets for llm in config.llms
    ]
    if cell_filter:
        cells = [cell for cell in cells if (cell.dataset, cell.llm) == cell_filter]
        if not cells:
            raise ValueError(f"configured cell not found: {cell_filter}")
    seeds = [seed for seed in config.seeds if seed_filter is None or seed == seed_filter]
    if not seeds:
        raise ValueError(f"configured seed not found: {seed_filter}")

    pending = [
        (seed, cell, reference_path(config, seed, cell.dataset, cell.llm))
        for seed in seeds for cell in cells
    ]
    if not overwrite:
        import json
        for seed, cell, path in pending:
            if path.exists():
                saved = json.loads(path.read_text())
                if any(saved.get("info", {}).get(k) != v for k,v in build_settings(config,seed).items()) or len(saved["raw_results"]) != len(cell.records):
                    raise ValueError("reference settings differ; use --overwrite")
                from procdetect.utils.inputs import validate_scored_inputs
                mapped = [{**r, "HWT_prompt":r.get("HWT_prompt_used"), "MGT_prompt":r.get("MGT_prompt_used")} for r in saved["raw_results"]]
                validate_scored_inputs(mapped,cell.records)
        pending = [item for item in pending if not item[2].exists()]
    if not pending:
        return [
            reference_path(config, seed, cell.dataset, cell.llm)
            for seed in seeds for cell in cells
        ]

    scorer = ReferenceScorer(ReferenceConfig(
        model1_name=config.model1_name,
        model2_name=config.model2_name,
        device=config.device,
        num_samples=config.num_samples,
        time_samples=config.time_samples,
        denominator_mode=config.denominator_mode,
        model_paths=config.model_paths,
    ))
    outputs = []
    with tqdm(
        total=len(pending) * config.expected_records,
        desc=f"Live C2 {config.profile}",
        unit="pair",
        dynamic_ncols=True,
        mininterval=0.5,
        smoothing=0.1,
    ) as progress:
        for seed, cell, output in pending:
            raw = []
            progress.set_postfix(
                seed=seed, cell=f"{cell.dataset}/{cell.llm}",
                cell_done=f"0/{config.expected_records}", refresh=True,
            )
            for record in cell.records:
                values = {"id": record["id"], "sample_key": record["sample_key"]}
                for side in ("HWT", "MGT"):
                    sampling_seed = stable_seed(
                        seed, cell.dataset, cell.llm, record["id"], side, "sampling"
                    )
                    prepared = scorer.prepare_text(record[side])
                    score = scorer.score_prepared_with_prompt(
                        prepared, record[f"{side}_prompt"], sampling_seed
                    )
                    values.update({
                        side: record[side],
                        f"{side}_prompt_used": record[f"{side}_prompt"],
                        f"{side}_crit": score,
                        f"sampling_seed_{side.lower()}": sampling_seed,
                    })
                raw.append(values)
                progress.update(1)
                progress.set_postfix(
                    seed=seed, cell=f"{cell.dataset}/{cell.llm}",
                    cell_done=f"{len(raw)}/{config.expected_records}", refresh=False,
                )
            hwt = [item["HWT_crit"] for item in raw]
            mgt = [item["MGT_crit"] for item in raw]
            settings = build_settings(config, seed)
            result = {
                "name": "alignment_ablation_live_c2_reference",
                "info": {
                    "condition": "c2_reconstructed_prompt",
                    "dataset": f"{cell.dataset}_{cell.llm}",
                    "domain": cell.dataset,
                    "llm": cell.llm,
                    "text_num": len(raw),
                    "reference_type": "live_c2",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    **settings,
                },
                "predictions": {"HWT": hwt, "MGT": mgt},
                "raw_results": raw,
                **result_metrics(hwt, mgt),
            }
            atomic_json(output, result)
            outputs.append(output)
    return outputs
