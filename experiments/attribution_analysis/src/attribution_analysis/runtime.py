"""Score A/B and join a newly generated full-method C2 reference."""
from pathlib import Path
from procdetect.utils.paths import project_path, load_config as read_config
from procdetect.data import dump_json
from prompt_ablation.data import load_cell
from attribution_analysis.data import load_attribution_cell
from attribution_analysis.scorer import PromptConditionedNLLScorer


def load_config(path, *, device=None):
    config = read_config(path)
    for section, keys in (("data", ("release_dir", "full_method_result_dir")), ("output", ("result_dir", "report_dir"))):
        for key in keys:
            config[section][key] = str(project_path(config[section][key]))
    if device:
        config["models"]["device"] = device
    return config


def _load_inputs(config, **kwargs):
    data, models, sampling = config["data"], config["models"], config["sampling"]
    cells = []
    for dataset in data["datasets"]:
        for generator in data["generators"]:
            cells.append(load_attribution_cell(release_dir=Path(data["release_dir"]), full_method_result_dir=Path(data["full_method_result_dir"]), dataset=dataset, generator=generator, prompt_source=data["prompt_source"], expected_records=int(data["expected_records"]), expected_model1=models["model1_name"], expected_model2=models["model2_name"], num_samples=int(sampling["num_samples"]), time_samples=int(sampling["time_samples"]), seed=int(sampling["seed"])))
    return cells


def verify(config, **kwargs):
    cells = _load_inputs(config)
    return {"status": "verified", "cell_count": len(cells)}


def _score_cell(scorer, cell, full_scores, **kwargs):
    rows = []
    for record, full in zip(cell.records, full_scores, strict=True):
        rows.append({"id": record["id"], "sample_key": record["sample_key"], "HWT": record["HWT"], "MGT": record["MGT"], "HWT_prompt":record["HWT_prompt"], "MGT_prompt":record["MGT_prompt"],
            "A": {side: scorer.score("", record[side]) for side in ("HWT", "MGT")},
            "B": {side: scorer.score(record[f"{side}_prompt"], record[side]) for side in ("HWT", "MGT")},
            "D": {side: full[side] for side in ("HWT", "MGT")}})
    return rows


def run(config, *, overwrite=False, scorer_factory=None, **kwargs):
    import json
    cells = _load_inputs(config)
    factory = scorer_factory or PromptConditionedNLLScorer.from_pretrained
    scorer = None
    out = Path(config["output"]["result_dir"])
    settings = {"models": config["models"], "sampling": config["sampling"], "prompt_source": config["data"]["prompt_source"]}
    for cell, full, _ in cells:
        path = out / f"{cell.dataset}_{cell.llm}_result.json"
        if path.exists() and not overwrite:
            old = json.loads(path.read_text())
            expected_ids = [r["id"] for r in cell.records]
            if old.get("info", {}).get("settings") != settings or [r.get("id") for r in old.get("raw_results", [])] != expected_ids:
                raise ValueError(f"result settings/IDs differ; use --overwrite: {path}")
            for row, rec, ref in zip(old["raw_results"], cell.records, full, strict=True):
                if any(row.get(side) != rec[side] or row.get(f"{side}_prompt") != rec[f"{side}_prompt"] or row["D"][side] != ref[side] for side in ("HWT", "MGT")):
                    raise ValueError(f"reference or input differs; use --overwrite: {path}")
            continue
        if scorer is None:
            scorer = factory(config["models"]["model2_name"], device=config["models"].get("device", "cpu"), model_paths=config["models"].get("model_paths"))
        dump_json(path, {"name": "attribution_analysis", "info": {"dataset": cell.dataset, "generator": cell.llm, "positive_class":"HWT", "score_direction":"higher_is_human", "settings": settings}, "raw_results": _score_cell(scorer, cell, full)})
    return out
