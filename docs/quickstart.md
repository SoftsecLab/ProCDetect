# Quickstart

Run these commands from the repository root after [installation](installation.md). Supplied scoring examples use `cuda:0`; copy and edit the config for CPU/model overrides. Published datasets and reconstructed prompts are already included, so generation is optional.

## Detection and evaluation

```bash
python scripts/run_revise.py --config configs/detection/revise_api_smoke.yaml
python scripts/evaluate.py --results outputs/results/revise/api/smoke
python scripts/run_baseline.py --method token_statistics --config configs/detection/token_statistics_smoke.yaml
python scripts/evaluate.py --results outputs/results/token_statistics/smoke/likelihood
```

Each `_smoke.yaml` selects ArXiv/GPT-4o and two pairs. Formal configs omit `_smoke`, cover all 12 subsets and score 1,000 pairs per subset. `--subset N` limits each selected subset; detector outputs add `subset/N` under the configured output root. This is independent of the dedicated smoke directories. Existing detector results require `--overwrite` before replacement.

Baseline selections:

| `--method` | Configuration |
|---|---|
| `detect_gpt` or `npr` | `configs/detection/detect_gpt.yaml` |
| `fast_detect_gpt` | `configs/detection/fast_detect_analytic.yaml` or `fast_detect_monte_carlo.yaml` |
| `binoculars` | `configs/detection/binoculars.yaml` |
| `preference_divergence` | `configs/detection/preference_divergence.yaml` |
| `token_statistics` | `configs/detection/token_statistics.yaml` |

The perturbation entry runs exactly the selected method. Token statistics computes the methods listed in its configuration. Evaluation reads the saved positive class and score direction; `--positive-class` is an explicit override. Use `--condition CONDITION` to evaluate a particular condition from a multi-condition result.

## Optional generation

```bash
python scripts/generate_mgt.py --config configs/generation/mgt_api_gpt_4o_smoke.yaml --subset 2
python scripts/generate_prompts.py --config configs/generation/prompt_main_api_smoke.yaml --subset 2
```

API calls require exported credentials. MGT generation reads each record's original `prompt` and HWT, deriving its target length from HWT. It writes under `outputs/generated_mgt/`; prompt reconstruction writes under `outputs/generated_prompts/`. To use newly generated assets in detection, prepare a separate data root with the same dataset/prompt layout and point `data_dir` there. No generation command overwrites supplied assets by default.

Generation resumes by ID, rejects mismatching inputs/settings, and merges selected records without truncating others. `--overwrite` regenerates the selection. Writes are atomic; if regeneration fails, the last valid output remains available and failures are reported. A partially generated file may contain pending/failed rows and must be completed before being used as detection input.

## Experiments

```bash
python experiments/prompt_ablation/scripts/run.py --config experiments/prompt_ablation/configs/smoke.yaml --stage verify
python experiments/prompt_ablation/scripts/run.py --config experiments/prompt_ablation/configs/smoke.yaml --stage smoke
python experiments/prompt_ablation/scripts/report.py --config experiments/prompt_ablation/configs/smoke.yaml
```

See [the dependency map](../experiments/README.md) before running downstream analyses. Two-pair smoke reports exercise plumbing and do not reproduce publication statistics.
