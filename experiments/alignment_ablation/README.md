# alignment_ablation

See the [experiment reproduction guide](../README.md) for the experiment definition, prerequisites and phases.

```bash
python experiments/alignment_ablation/scripts/run.py --config experiments/alignment_ablation/configs/smoke.yaml --stage verify
python experiments/alignment_ablation/scripts/run.py --config experiments/alignment_ablation/configs/smoke.yaml --stage smoke
python experiments/alignment_ablation/scripts/report.py --config experiments/alignment_ablation/configs/smoke.yaml
```

Run from the repository root. Formal execution uses `configs/main.yaml --stage run`. Verification requires prerequisite results but does not load models. Source is in `src/alignment_ablation/`, with regression tests in `tests/`. Model identifiers and scoring settings are specified by config; local overrides are merged manually.
