# Experiment reproduction

Run commands from the repository root. Each workspace has `src/<experiment>/`, `scripts/`, `configs/`, and `tests/`. All entrypoints accept `--config`; scoring entrypoints require `--stage verify|smoke|run` and accept `--overwrite`. Reports use `scripts/report.py --config ...`.

`verify` checks configuration and all required inputs without loading models or contacting APIs. A missing producer result is an actionable verification failure. `smoke` uses `smoke.yaml` automatically when passed `main.yaml`; other supplied configuration filenames are used as given. Smoke configs select two pairs from one cell, except transfer analyses which need two generators. `run` uses the selected configuration unchanged.

| Workspace | Preserved experiment | Required producer |
|---|---|---|
| `prompt_ablation` | C0–C5, including both C5 prompt directions | included datasets and API prompts |
| `mechanism_ablation` | no correction, ΔN only, ΔD only, ΔN×ΔD | included datasets and prompts |
| `formula_ablation` | four mechanism variants plus sum, max, linear product and square-root product (8 unique variants) | mechanism P1 results, matching models/sampling/inputs |
| `alignment_ablation` | A0–A4 and live C2 comparison | included data; public reference phase below |
| `divergence_analysis` | paired divergence scoring, then semantic similarity/statistical analysis | paired phase before similarity phase |
| `threshold_analysis` | calibration/test threshold sensitivity, generator transfer, length/prompt diagnostics | Revise scores for three prompt sources |
| `attribution_analysis` | A: empty-prompt M2 NLL; B: reconstructed-prompt M2 NLL; D: full method | newly generated prompt-ablation C2 |
| `efficiency_benchmark` | cold/warm time and resource comparisons, including NPR/token statistics | included data/prompts and compatible GPU environment |
| `significance_analysis` | paired comparisons, bootstrap/significance and generator transfer | detector scores listed in its own config |

## Scoring and report sequence

```bash
python experiments/prompt_ablation/scripts/run.py --config experiments/prompt_ablation/configs/smoke.yaml --stage verify
python experiments/prompt_ablation/scripts/run.py --config experiments/prompt_ablation/configs/smoke.yaml --stage smoke
python experiments/prompt_ablation/scripts/report.py --config experiments/prompt_ablation/configs/smoke.yaml
python experiments/attribution_analysis/scripts/run.py --config experiments/attribution_analysis/configs/smoke.yaml --stage verify
python experiments/attribution_analysis/scripts/run.py --config experiments/attribution_analysis/configs/smoke.yaml --stage smoke
python experiments/attribution_analysis/scripts/report.py --config experiments/attribution_analysis/configs/smoke.yaml

python experiments/mechanism_ablation/scripts/run.py --config experiments/mechanism_ablation/configs/smoke.yaml --stage smoke
python experiments/formula_ablation/scripts/run.py --config experiments/formula_ablation/configs/smoke.yaml --stage verify
python experiments/formula_ablation/scripts/run.py --config experiments/formula_ablation/configs/smoke.yaml --stage smoke
python experiments/formula_ablation/scripts/report.py --config experiments/formula_ablation/configs/smoke.yaml
```

For formal experiments replace `smoke.yaml` with `main.yaml` and `--stage smoke` with `--stage run` in both producers and consumers. Prompts, models, IDs, sample counts and scoring settings must match at dependency boundaries. Upstream results can be regenerated; no frozen checkpoint/source/result hashes are required.

## Alignment and divergence phases

```bash
python experiments/alignment_ablation/scripts/run.py --config experiments/alignment_ablation/configs/reference_smoke.yaml --stage smoke
python experiments/alignment_ablation/scripts/run.py --config experiments/alignment_ablation/configs/smoke.yaml --stage smoke
python experiments/alignment_ablation/scripts/report.py --config experiments/alignment_ablation/configs/smoke.yaml
python experiments/divergence_analysis/scripts/run.py --config experiments/divergence_analysis/configs/smoke.yaml --stage smoke
python experiments/divergence_analysis/scripts/run.py --config experiments/divergence_analysis/configs/similarity_smoke.yaml --stage verify
python experiments/divergence_analysis/scripts/run.py --config experiments/divergence_analysis/configs/similarity_smoke.yaml --stage smoke
```

Formal phases use `reference.yaml`, `main.yaml`, and `similarity.yaml`. Alignment reference results use the original prompt-ablation scorer with the matching sampling seeds. Its report records A0/C2 deviations. Divergence's similarity phase additionally downloads the BGE model declared in configuration. Scoring/similarity phases emit their own tables; its report entry locates those reports.

## Threshold and significance prerequisites

Transfer smoke needs ArXiv GPT-4o **and** Phi-4 results, two pairs each. Dedicated detector `*_transfer_smoke.yaml` configurations write separate `transfer_smoke` directories, which both downstream smoke configs reference. Run these producers for threshold analysis:

```bash
python scripts/run_revise.py --config configs/detection/revise_api_transfer_smoke.yaml
python scripts/run_revise.py --config configs/detection/revise_falcon3_3b_transfer_smoke.yaml
python scripts/run_revise.py --config configs/detection/revise_falcon3_7b_transfer_smoke.yaml
python experiments/threshold_analysis/scripts/run.py --config experiments/threshold_analysis/configs/smoke.yaml --stage verify
python experiments/threshold_analysis/scripts/run.py --config experiments/threshold_analysis/configs/smoke.yaml --stage smoke
```

Significance uses the API Revise producer above and the following baseline producers:

```bash
python scripts/run_baseline.py --method fast_detect_gpt --config configs/detection/fast_detect_monte_carlo_transfer_smoke.yaml
python scripts/run_baseline.py --method binoculars --config configs/detection/binoculars_transfer_smoke.yaml
python scripts/run_baseline.py --method token_statistics --config configs/detection/token_statistics_transfer_smoke.yaml
python scripts/run_baseline.py --method detect_gpt --config configs/detection/detect_gpt_transfer_smoke.yaml
python scripts/run_baseline.py --method npr --config configs/detection/detect_gpt_transfer_smoke.yaml
python experiments/significance_analysis/scripts/run.py --config experiments/significance_analysis/configs/smoke.yaml --stage verify
python experiments/significance_analysis/scripts/run.py --config experiments/significance_analysis/configs/smoke.yaml --stage smoke
```

Threshold and significance run stages perform CPU statistics and write reports; their report entries regenerate summaries from supplied scores. Calibration/test splits preserve paired IDs. Oracle comparisons are diagnostics, never deployable thresholds.

## Outputs and limits

Most results are under `outputs/experiments/<experiment>/<main|smoke>/`. Efficiency measurements are inside its workspace's `main/` or `smoke/` directories and are ignored as runtime products. Reports contain metric tables, statistics and text; plotting and historical data maintenance are excluded. Scoring outputs keep experiment-specific condition structures. Resume checks compare actual inputs and scoring settings; use `--overwrite` to replace conflicting results. Cell-level methods recompute an interrupted incomplete cell; checkpoint-capable methods resume scored IDs. Atomic replacement preserves previously completed cells on failure.

Two-pair smoke validates execution and data flow. Some statistical procedures require more samples and are skipped or diagnostic-only at this size. Run the full configuration for meaningful estimates.
