# attribution_analysis

See the [experiment reproduction guide](../README.md) for the experiment definition, prerequisites and phases.

```bash
python experiments/attribution_analysis/scripts/run.py --config experiments/attribution_analysis/configs/smoke.yaml --stage verify
python experiments/attribution_analysis/scripts/run.py --config experiments/attribution_analysis/configs/smoke.yaml --stage smoke
python experiments/attribution_analysis/scripts/report.py --config experiments/attribution_analysis/configs/smoke.yaml
```

Run from the repository root. Formal execution uses `configs/main.yaml --stage run`. Verification requires prerequisite results but does not load models. Source is in `src/attribution_analysis/`, with regression tests in `tests/`. Model identifiers and scoring settings are specified by config; local overrides are merged manually.
