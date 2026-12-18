"""Common entry point for the nine self-contained experiment workspaces."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from procdetect.data import load_dataset_with_prompts
from procdetect.utils.paths import REPO_ROOT, load_config


def bootstrap():
    sys.path.insert(0, str(REPO_ROOT / 'experiments'))
    for src in (REPO_ROOT / 'experiments').glob('*/src'):
        sys.path.insert(0, str(src))


def check_data(raw):
    data = raw.get('data', raw.get('benchmark', {}))
    datasets = raw.get('datasets', data.get('datasets', [data.get('dataset', 'arxiv')]))
    llms = raw.get('llms', data.get('generators', [data.get('llm', 'gpt-4o')]))
    count = int(data.get('expected_records', data.get('text_num', 1000)))
    release = REPO_ROOT / data.get('release_dir', data.get('data_dir', raw.get('release_dir', 'datasets')))
    source = data.get('prompt_source', 'api')
    for dataset in datasets:
        for llm in llms:
            load_dataset_with_prompts(release, source, dataset, llm, expected_records=count)
    return {'status': 'verified', 'cells': len(datasets) * len(llms), 'records_per_cell': count}


def main(name, *, report=False, argv=None):
    parser = argparse.ArgumentParser(description=f'{name}: reproducible analysis of the shipped evaluation data')
    parser.add_argument('--config', required=True, type=Path)
    if not report:
        parser.add_argument('--stage', choices=['verify', 'smoke', 'run'], required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    bootstrap()
    path = args.config.resolve()
    if not report and args.stage == 'smoke' and path.name == 'main.yaml':
        path = path.with_name('smoke.yaml')
    raw = load_config(path)
    verify = not report and args.stage == 'verify'
    try:
        result = dispatch(name, path, raw, verify=verify, report=report, overwrite=args.overwrite)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f'{name}: {exc}\nCheck the input path and generate prerequisite results using the producer listed in experiments/README.md.\n')
    print(json.dumps(result, default=str) if isinstance(result, (dict, list)) else result)
    return 0


def dispatch(name, path, raw, *, verify=False, report=False, overwrite=False):
    if name in ('prompt_ablation', 'mechanism_ablation', 'alignment_ablation'):
        module = importlib.import_module(f'{name}.config')
        cfg = module.load_config(path) if name == 'mechanism_ablation' else module.load_experiment_config(path)
        if verify:
            return check_data(raw)
        if report:
            # Shared table-only summary retains the paired bootstrap and CV algorithms.
            from procdetect.utils.experiment_reports import summarize_conditions
            return summarize_conditions(name, cfg, raw)
        if name == 'alignment_ablation' and raw.get('analysis', {}).get('phase') == 'reference':
            from alignment_ablation.reference import run_references
            return run_references(cfg, overwrite=overwrite)
        runner = importlib.import_module(f'{name}.runner')
        if name == 'mechanism_ablation':
            return runner.run(cfg, overwrite=overwrite)
        return runner.run_experiment(cfg, overwrite=overwrite)
    if name in ('formula_ablation', 'attribution_analysis', 'threshold_analysis'):
        runtime = importlib.import_module(f'{name}.runtime')
        cfg = runtime.load_config(path)
        if verify:
            return runtime.verify(cfg)
        if report and name != 'threshold_analysis':
            return importlib.import_module(f'{name}.reporting').generate_report(cfg)
        return runtime.run(cfg, overwrite=overwrite) if name != 'threshold_analysis' else runtime.run(cfg)
    if name == 'divergence_analysis':
        runtime = importlib.import_module(f'{name}.runtime')
        if verify:
            summary = check_data(raw)
            if raw['analysis'].get('stage') == 'similarity':
                prior = runtime.output_root(raw) / 'experiment_a/raw_divergence_records.csv'
                if not prior.is_file():
                    raise FileNotFoundError(f'run the paired divergence phase first: {prior}')
                runtime.validate_paired_inputs(raw)
            return summary
        runtime.config_path = lambda: path
        if report:
            # Scoring stages already emit statistical tables and summaries.
            return runtime.output_root(raw)
        stage = raw['analysis'].get('stage', 'paired')
        if stage not in ('paired', 'similarity'):
            raise ValueError('analysis.stage must be paired or similarity')
        return runtime.run_a(False, overwrite=overwrite) if stage == 'paired' else runtime.run_b(False, overwrite=overwrite)
    if name == 'efficiency_benchmark':
        from efficiency_benchmark.config import load_config as load_benchmark
        from efficiency_benchmark.preflight import run_preflight
        cfg = load_benchmark(path, repo_root=REPO_ROOT)
        if verify:
            return run_preflight(cfg)
        if report:
            from procdetect.utils.experiment_reports import summarize_benchmark
            return summarize_benchmark(cfg)
        from efficiency_benchmark.driver import main as run_benchmark
        previous = sys.argv
        sys.argv = [str(path), '--config', str(path)] + (['--overwrite'] if overwrite else [])
        try:
            return run_benchmark()
        finally:
            sys.argv = previous
    if name == 'significance_analysis':
        from significance_analysis.config import load_config as load_significance
        from significance_analysis.data import load_analysis_data
        from significance_analysis.reporting import run_analysis
        cfg = load_significance(path)
        if verify:
            data, issues = load_analysis_data(cfg)
            if data is None:
                raise ValueError(str(issues))
            return {'status': 'verified', 'methods': len(cfg.methods)}
        return run_analysis(cfg, overwrite=True)
    raise ValueError(f'unknown experiment: {name}')
