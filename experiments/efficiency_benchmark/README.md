# efficiency_benchmark

See the [experiment reproduction guide](../README.md) for the experiment definition, prerequisites and phases.

```bash
python experiments/efficiency_benchmark/scripts/run.py --config experiments/efficiency_benchmark/configs/smoke.yaml --stage verify
python experiments/efficiency_benchmark/scripts/run.py --config experiments/efficiency_benchmark/configs/smoke.yaml --stage smoke
python experiments/efficiency_benchmark/scripts/report.py --config experiments/efficiency_benchmark/configs/smoke.yaml
```

Run from the repository root. Formal execution uses `configs/main.yaml --stage run`. Verification requires prerequisite results but does not load models. Source is in `src/efficiency_benchmark/`, with regression tests in `tests/`. Model identifiers and scoring settings are specified by config; local overrides are merged manually.
