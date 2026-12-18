"""Table-only reports using the original paired statistical protocols."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from procdetect.data import dump_json
from procdetect.evaluation.results import read_result


def summarize_conditions(name, config, raw_config):
    from prompt_ablation.statistics import absolute_metrics, nested_cv_f1, clustered_macro_bootstrap_delta, auroc_metric
    root = config.result_dir
    from procdetect.utils.paths import project_path
    output = project_path(raw_config['output'].get('report_dir', str(root.parent / 'reports')))
    output.mkdir(parents=True, exist_ok=True)
    records, by_condition, all_ids = [], {}, {}
    seeds = getattr(config, 'seeds', [getattr(config, 'seed', 511)])
    reps = int(raw_config.get('statistics', {}).get('bootstrap_repetitions', raw_config.get('report', {}).get('bootstrap_repetitions', 10000)))
    if int(getattr(config, 'expected_records', 1000)) < 5:
        reps = min(reps, 20)
    stats = raw_config.get('statistics', raw_config.get('report', {}))
    folds = int(stats.get('cv_splits', stats.get('outer_splits', 5)))
    inner = int(stats.get('inner_splits', folds))
    repeats = int(stats.get('cv_repeats', 5))
    confidence = float(stats.get('confidence_level', .95))
    reference = None
    for seed in seeds:
        for dataset in config.datasets:
            for llm in config.llms:
                if name == 'mechanism_ablation':
                    jobs = [(pair.id, root / pair.id / f'{dataset}_{llm}_result.json', True) for pair in config.pairs]
                else:
                    jobs = [(condition, (root / config.profile / str(seed) if name == 'alignment_ablation' else root) / condition / f'{dataset}_{llm}_result.json', False) for condition in config.conditions]
                for label, path, multi in jobs:
                    payload = json.loads(path.read_text())
                    candidates = payload['conditions'] if multi else {label: payload}
                    for condition in candidates:
                        value = read_result(path, condition=condition if multi else None)
                        ids = [r['id'] for r in value['raw_results']]
                        key = (dataset, llm)
                        if key in all_ids and ids != all_ids[key]:
                            raise ValueError(f'condition IDs differ: {path}')
                        all_ids[key] = ids
                        h, m = (np.asarray(value['predictions'][s], dtype=float) for s in ('HWT', 'MGT'))
                        full_label = f'{label}/{condition}' if multi else condition
                        by_condition.setdefault(full_label, {})[key] = (h, m)
                        metrics = absolute_metrics(h, m)
                        cv = nested_cv_f1(h, m, outer_splits=folds, inner_splits=inner, repeats=repeats, seed=seed) if len(h) - int(np.ceil(len(h)/folds)) >= inner else None
                        records.append({'seed': seed, 'dataset': dataset, 'generator': llm, 'condition': full_label, **metrics, 'cv_f1': cv['mean_f1'] if cv else None})
        # Do not pool different sampling seeds as independent records.
        reference = 'c2_reconstructed_prompt' if name == 'prompt_ablation' else ('a0_legacy_first_coupled' if name == 'alignment_ablation' else None)
        groups = {pair.id: f'{pair.id}/no_correction' for pair in config.pairs} if name == 'mechanism_ablation' else {'all': reference}
        deltas = []
        for group, ref in groups.items():
            for condition, cells in by_condition.items():
                if condition == ref or (group != 'all' and not condition.startswith(group + '/')):
                    continue
                if set(cells) != set(by_condition[ref]):
                    raise ValueError('condition cells differ')
                delta = clustered_macro_bootstrap_delta(by_condition[ref], cells, metric=auroc_metric, repetitions=reps, confidence_level=confidence, seed=seed)
                deltas.append({'seed': seed, 'reference': ref, 'condition': condition, **delta})
        dump_json(output / f'paired_deltas_{seed}.json', deltas)
        by_condition = {}
    if name == 'alignment_ablation':
        references = []
        for seed in seeds:
            for dataset in config.datasets:
                for llm in config.llms:
                    refroot = Path(raw_config.get('analysis', {}).get('reference_dir', str(root)))
                    from procdetect.utils.paths import project_path
                    refroot = project_path(refroot)
                    refpath = refroot / config.profile / str(seed) / 'references/live_c2' / f'{dataset}_{llm}_result.json'
                    a0path = root / config.profile / str(seed) / 'a0_legacy_first_coupled' / f'{dataset}_{llm}_result.json'
                    ref, a0 = read_result(refpath), read_result(a0path)
                    if [r['id'] for r in ref['raw_results']] != [r['id'] for r in a0['raw_results']]:
                        raise ValueError('reference and A0 IDs differ')
                    if any(ref['info'].get(k) != a0['info'].get(k) for k in ('model1', 'model2', 'seed', 'num_samples', 'time_samples')):
                        raise ValueError('reference and A0 scoring settings differ')
                    for rr, ar in zip(ref['raw_results'], a0['raw_results'], strict=True):
                        if any(rr.get(side) != ar.get(side) or rr.get(f'{side}_prompt_used') != ar.get(f'{side}_prompt') for side in ('HWT','MGT')):
                            raise ValueError('reference and A0 inputs differ')
                    references.append({'seed': seed, 'dataset': dataset, 'generator': llm,
                        **{f'{side}_max_abs_difference': float(np.max(np.abs(np.asarray(ref['predictions'][side]) - np.asarray(a0['predictions'][side])))) for side in ('HWT', 'MGT')}})
        dump_json(output / 'reference_comparison.json', references)
    pd.DataFrame(records).to_csv(output / 'metrics.csv', index=False)
    dump_json(output / 'metrics.json', records)
    (output / 'report.md').write_text(f'# {name}\n\nMetrics use paired HWT/MGT records. Macro comparisons share domain ID draws across generators.\n\n' + pd.DataFrame(records).to_string(index=False) + '\n')
    return output


def summarize_benchmark(config):
    from efficiency_benchmark.reporting import validate_runs, write_reports
    rows = [json.loads(p.read_text()) for p in config.results_dir.glob('*/repeat_*/run_metrics.json')]
    validate_runs(rows, config)
    return write_reports(rows, config.results_dir / 'reports')
