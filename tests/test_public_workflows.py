"""Regression coverage for public generation and experiment result chains."""
import json
from pathlib import Path
import pytest
from procdetect.data import dump_json, load_json, load_dataset_with_prompts
from procdetect.evaluation.results import read_result
from procdetect.generation.mgt_generation import generate_domain_file
from procdetect.generation.prompt_reconstruction import generate_prompt_file
from procdetect.generation.quality import QualityPolicy
from procdetect.utils.paths import REPO_ROOT
QUALITY = QualityPolicy(mgt_min_word_ratio=0, prompt_min_words=2)

@pytest.fixture
def data(tmp_path):
    root = tmp_path / 'data'
    rows = [{'id': i, 'prompt': f'Instruction {i}', 'HWT': f'Human article {i}', 'MGT': f'Machine article {i}', 'generator': 'gpt-4o'} for i in range(4)]
    prompts = [{'id': i, 'HWT_prompt': f'Write human article {i}', 'MGT_prompt': f'Write machine article {i}', 'reconstructor': 'api'} for i in range(4)]
    dump_json(root / 'arxiv_gpt-4o.json', rows)
    dump_json(root / 'prompts/api/arxiv_gpt-4o.json', prompts)
    return root, rows, prompts

def scores(rows, extra=None):
    raw = [{**r, 'sample_key': f"arxiv:{r['id']}", 'HWT_crit': 3.+r['id']/10, 'MGT_crit': 1.+r['id']/10} for r in rows]
    return {'info': {'dataset': 'arxiv_gpt-4o', 'positive_class': 'HWT', 'score_direction': 'higher_is_human', **(extra or {})}, 'predictions': {s: [r[f'{s}_crit'] for r in raw] for s in ('HWT','MGT')}, 'raw_results': raw}

def test_atomic_write_failure_preserves_existing_file(tmp_path):
    path = tmp_path / 'result.json'
    dump_json(path, {'valid': True})
    with pytest.raises(ValueError): dump_json(path, {'bad': float('nan')})
    assert json.loads(path.read_text()) == {'valid': True}
    assert not list(tmp_path.glob('*.tmp'))

def test_prompt_subset_resume_and_failed_overwrite(data, tmp_path):
    root, _, _ = data
    kw = dict(data_dir=root, output_dir=tmp_path/'prompts', prompt_source='api', dataset='arxiv', llm='gpt-4o', show_progress=False, quality_policy=QUALITY)
    first = generate_prompt_file(text_num=4, generator=lambda _: 'Write a useful article.', **kw)
    saved = load_json(first.output_path)
    resumed = generate_prompt_file(text_num=1, generator=lambda _: pytest.fail('must resume'), **kw)
    assert resumed.skipped == 2 and load_json(first.output_path) == saved
    def fail(_): raise RuntimeError('provider failure')
    failed = generate_prompt_file(text_num=1, overwrite=True, generator=fail, **kw)
    assert failed.failed == 2 and load_json(first.output_path) == saved

def test_mgt_subset_resume_and_failed_overwrite(data, tmp_path):
    root, _, _ = data
    kw = dict(domain='arxiv', source_dir=root, output_dir=tmp_path/'mgt', subsets=[], generator_name='generated-model', generation_mode='local', show_progress=False, quality_policy=QUALITY)
    first = generate_domain_file(text_num=4, generator=lambda _: 'A newly generated article.', **kw)
    saved = load_json(first.output_path)
    resumed = generate_domain_file(text_num=1, generator=lambda _: pytest.fail('must resume'), **kw)
    assert resumed.skipped == 1 and len(load_json(first.output_path)) == 4
    def fail(_): raise RuntimeError('provider failure')
    failed = generate_domain_file(text_num=1, overwrite=True, generator=fail, **kw)
    assert failed.failed == 1 and load_json(first.output_path) == saved

def test_result_reader_conditions_and_direction(data, tmp_path):
    _, rows, _ = data
    payload = scores(rows); path = tmp_path/'result.json'
    dump_json(path, payload)
    assert read_result(path)['positive_class'] == 'HWT'
    payload['conditions'] = {'baseline': {'predictions': payload['predictions']}}
    dump_json(path, payload)
    assert read_result(path, condition='baseline')['predictions'] == payload['predictions']
    payload['info']['score_direction'] = 'higher_is_machine'; dump_json(path, payload)
    with pytest.raises(ValueError, match='incompatible'): read_result(path)

def test_new_c2_results_feed_attribution(data, tmp_path):
    from attribution_analysis.data import load_attribution_cell
    from attribution_analysis.runtime import _score_cell
    root, rows, prompts = data
    settings = dict(condition='c2_reconstructed_prompt', model1='m1', model2='m2', num_samples=10, time_samples=3, denominator_mode='cross_entropy_log_abs_difference', token_alignment_mode='sampled_cross_vocab', cross_vocab_backend='optimized', sampling_seed_mode='per_record_common', seed=511)
    value = scores(rows, settings)
    for row, prompt in zip(value['raw_results'], prompts): row.update(HWT_prompt_used=prompt['HWT_prompt'], MGT_prompt_used=prompt['MGT_prompt'])
    path = tmp_path/'c2/arxiv_gpt-4o_result.json'; dump_json(path, value)
    kw = dict(release_dir=root, full_method_result_dir=path.parent, dataset='arxiv', generator='gpt-4o', prompt_source='api', expected_records=4, expected_model1='m1', expected_model2='m2', num_samples=10, time_samples=3, seed=511)
    cell, joined, _ = load_attribution_cell(**kw)
    class Scorer:
        def score(self, prompt, text): return float(len(prompt))
    result = _score_cell(Scorer(), cell, joined)
    assert [r['id'] for r in result] == [0,1,2,3]
    assert result[0]['D'] == {'HWT': 3., 'MGT': 1.}
    value['info']['num_samples'] = 9; dump_json(path, value)
    with pytest.raises(ValueError, match='mismatch'): load_attribution_cell(**kw)

def test_mechanism_and_formula_results_join(data, tmp_path):
    from formula_ablation.data import load_existing_mechanism_cell, load_new_extension_cell, join_reference_and_extension, OLD_CONDITION_MAP
    _, rows, _ = data
    ref = scores(rows, {'dataset': 'arxiv','llm':'gpt-4o','pair':{'id':'p1_falcon3i_to_llama3i'}})
    ref['conditions'] = {n: {'predictions':ref['predictions']} for n in OLD_CONDITION_MAP.values()}
    dump_json(tmp_path/'mechanism/p1_falcon3i_to_llama3i/arxiv_gpt-4o_result.json', ref)
    new = [{'id':r['id'],'sample_key':r['sample_key'],'scores':{s:{v:1. for v in ('sum_log','max_log','product_linear','product_sqrt')} for s in ('HWT','MGT')}} for r in ref['raw_results']]
    dump_json(tmp_path/'extension/arxiv_gpt-4o_result.json', {'info':{'experiment':'formula_formula_ablation_extension_v1'},'raw_results':new})
    old = load_existing_mechanism_cell(tmp_path/'mechanism','arxiv','gpt-4o',4)
    ext = load_new_extension_cell(tmp_path/'extension','arxiv','gpt-4o',4)
    assert len(join_reference_and_extension(old, ext)[0]['scores']['HWT']) == 8
    with pytest.raises(ValueError, match='sample-key mismatch'): join_reference_and_extension(old, ext[:3])

def test_threshold_and_significance_read_public_result(data, tmp_path):
    from threshold_analysis.data import load_score_cell as threshold_cell
    from significance_analysis.config import MethodSpec
    from significance_analysis.data import load_score_cell as significance_cell
    root, rows, _ = data; path = tmp_path/'arxiv_gpt-4o_result.json'
    dump_json(path, scores(rows))
    kw = dict(prompt_source='api',dataset='arxiv',generator='gpt-4o',expected_records=4)
    threshold = threshold_cell(path,root/'arxiv_gpt-4o.json',**kw)
    sig = significance_cell(path,MethodSpec('revise',path.parent,'HWT'),None)
    assert threshold.hwt_scores.tolist() == sig.hwt.tolist()
    bad = scores(rows); bad['raw_results'][0]['HWT']='Other source'; dump_json(path,bad)
    with pytest.raises(ValueError, match='text mismatch'): threshold_cell(path,root/'arxiv_gpt-4o.json',**kw)

def test_shipped_data_contract():
    assert len(list((REPO_ROOT/'datasets').glob('*.json'))) == 12
    assert len(list((REPO_ROOT/'datasets/prompts').rglob('*.json'))) == 36
    assert not list((REPO_ROOT/'datasets').rglob('*.jsonl'))
    for domain in ('arxiv','writing_prompt','xsum'):
        for model in ('gpt-4o','gemini-2.5-flash','phi-4','claude-3-5-sonnet-20241022'):
            from procdetect.data import load_dataset, load_prompt_records
            assert all(set(row)=={'id','prompt','HWT','MGT','generator'} and row['generator']==model for row in load_dataset(REPO_ROOT/'datasets',domain,model))
            for source in ('api','local/falcon3-7b-instruct','local/falcon3-3b-instruct'):
                assert all(set(row)=={'id','HWT_prompt','MGT_prompt','reconstructor'} and row['reconstructor']==source for row in load_prompt_records(REPO_ROOT/'datasets',source,domain,model))
                assert len(load_dataset_with_prompts(REPO_ROOT/'datasets',source,domain,model)) == 1000

def test_threshold_full_workflow_uses_heldout_pairs(data, tmp_path):
    import yaml
    from threshold_analysis.runtime import verify, run
    root, rows, _ = data
    cfg = yaml.safe_load((REPO_ROOT/'experiments/threshold_analysis/configs/smoke.yaml').read_text())
    cfg['data'].update(release_dir=str(root),expected_records=4,generators=['gpt-4o','phi-4'])
    dirs = {s:tmp_path/s for s in ('api','falcon3_3b','falcon3_7b')}
    cfg['data']['prompt_source_result_dirs'] = {s:str(p) for s,p in dirs.items()}
    cfg['output']['report_dir'] = str(tmp_path/'threshold_report')
    for gen in cfg['data']['generators']:
        records = [{**r,'MGT':r['MGT']+' '+gen,'generator':gen} for r in rows]
        dump_json(root/f'arxiv_{gen}.json',records)
        for p in dirs.values(): dump_json(p/f'arxiv_{gen}_result.json',scores(records))
    assert verify(cfg,progress_mode='off') == 0
    out = run(cfg,progress_mode='off')
    assert (out/'report.md').is_file()
    assert list(out.glob('*.csv'))
    assert not list(out.glob('*.png'))

def test_formula_and_attribution_reports_from_new_results(data, tmp_path):
    import yaml
    from formula_ablation.data import OLD_CONDITION_MAP
    from formula_ablation.reporting import generate_report as formula_report
    from attribution_analysis.reporting import generate_report as attribution_report
    _, rows, _ = data
    ref = scores(rows, {'dataset':'arxiv','llm':'gpt-4o','pair':{'id':'p1_falcon3i_to_llama3i'}})
    ref['conditions'] = {n:{'predictions':ref['predictions']} for n in OLD_CONDITION_MAP.values()}
    dump_json(tmp_path/'mechanism/p1_falcon3i_to_llama3i/arxiv_gpt-4o_result.json',ref)
    extension = [{'id':r['id'],'sample_key':r['sample_key'],'scores':{s:{v:r[f'{s}_crit'] for v in ('sum_log','max_log','product_linear','product_sqrt')} for s in ('HWT','MGT')}} for r in ref['raw_results']]
    dump_json(tmp_path/'extension/arxiv_gpt-4o_result.json',{'info':{'experiment':'formula_formula_ablation_extension_v1'},'raw_results':extension})
    cfg=yaml.safe_load((REPO_ROOT/'experiments/formula_ablation/configs/smoke.yaml').read_text())
    cfg['data']['expected_records']=4
    cfg['reference']['mechanism_result_dir']=str(tmp_path/'mechanism')
    cfg['output'].update(extension_dir=str(tmp_path/'extension'),report_dir=str(tmp_path/'formula_report'))
    cfg['statistics'].update(bootstrap_repetitions=20,permutation_repetitions=20)
    assert (formula_report(cfg,progress_mode='off')/'report.md').exists()
    cfg=yaml.safe_load((REPO_ROOT/'experiments/attribution_analysis/configs/smoke.yaml').read_text())
    cfg['data']['expected_records']=4
    cfg['statistics']['bootstrap_repetitions']=20
    cfg['output'].update(result_dir=str(tmp_path/'attr'),report_dir=str(tmp_path/'attr_report'))
    raw=[{'id':r['id'],'sample_key':r['sample_key'],**{c:{s:r[f'{s}_crit'] for s in ('HWT','MGT')} for c in ('A','B','D')}} for r in ref['raw_results']]
    dump_json(tmp_path/'attr/arxiv_gpt-4o_result.json',{'info':{'dataset':'arxiv','generator':'gpt-4o'},'raw_results':raw})
    assert (attribution_report(cfg)/'report.md').exists()


def test_result_reuse_rejects_changed_inputs_and_generation_settings(data,tmp_path):
    from procdetect.utils.inputs import validate_scored_inputs
    root,rows,_=data
    with pytest.raises(ValueError,match='differs'):
        validate_scored_inputs([{**rows[0],'HWT':'changed'}],rows,prompts=False)
    kw=dict(data_dir=root,output_dir=tmp_path/'prompts',prompt_source='api',dataset='arxiv',llm='gpt-4o',text_num=1,show_progress=False,quality_policy=QUALITY,generator=lambda _: 'Write a useful article.')
    generate_prompt_file(generation_settings={'model':'one'},**kw)
    with pytest.raises(ValueError,match='settings differ'):
        generate_prompt_file(generation_settings={'model':'two'},**kw)


def test_divergence_subset_preserves_arbitrary_ids(data):
    from divergence_analysis.data import load_all_cells
    root,rows,prompts=data
    for i,row in enumerate(rows): row['id']=100+i
    for i,row in enumerate(prompts): row['id']=100+i
    dump_json(root/'arxiv_gpt-4o.json',rows)
    dump_json(root/'prompts/api/arxiv_gpt-4o.json',prompts)
    selected=load_all_cells({'release_dir':root,'datasets':['arxiv'],'generators':['gpt-4o'],'max_samples':2})
    assert [r.record_id for r in selected] == [100,101]


def test_transfer_smoke_producer_directories_match_significance_config(tmp_path):
    import yaml
    from procdetect.utils.experiments import CommonExperimentConfig, write_result
    consumer = yaml.safe_load((REPO_ROOT/'experiments/significance_analysis/configs/smoke.yaml').read_text())
    expected={m['name']:Path(m['result_dir']) for m in consumer['experiments']}
    names={'likelihood':'Likelihood','rank':'Rank','logrank':'LogRank','entropy':'Entropy','lrr':'LRR','detect_gpt':'DetectGPT','npr':'NPR'}
    for filename,methods in [('token_statistics_transfer_smoke.yaml',['likelihood','rank','logrank','entropy','lrr']),('detect_gpt_transfer_smoke.yaml',['detect_gpt','npr'])]:
        raw=yaml.safe_load((REPO_ROOT/'configs/detection'/filename).read_text())
        cfg=CommonExperimentConfig(data_dir=tmp_path,output_dir=tmp_path/raw['output_dir'],datasets=['arxiv'],llms=['gpt-4o'],text_num=2)
        for method in methods:
            path=write_result(cfg,method,'arxiv_gpt-4o',{'example':True})
            assert path.parent.relative_to(tmp_path)==expected[names[method]]
    raw=yaml.safe_load((REPO_ROOT/'configs/detection/binoculars_transfer_smoke.yaml').read_text())
    cfg=CommonExperimentConfig(data_dir=tmp_path,output_dir=tmp_path/raw['output_dir'],datasets=['arxiv'],llms=['gpt-4o'],text_num=2)
    assert write_result(cfg,'','arxiv_gpt-4o',{}).parent.relative_to(tmp_path)==expected['Binoculars (Falcon3-3B)']


def test_divergence_paired_to_similarity_smoke_with_two_pairs(data,tmp_path,monkeypatch):
    import yaml
    import numpy as np
    from divergence_analysis import runtime
    from divergence_analysis.records import DivergenceRecord
    from prompt_ablation import similarity
    root,_,_=data
    cfg=yaml.safe_load((REPO_ROOT/'experiments/divergence_analysis/configs/smoke.yaml').read_text())
    cfg['data']['release_dir']=str(root)
    cfg['output']['result_dir']=str(tmp_path/'divergence')
    cfg['models']['device']='cpu'
    cfg['analysis']['bootstrap_repetitions']=20
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(runtime,'config_path',lambda:path)
    class Scorer:
        def __init__(self,_):pass
        def score(self,row,seed):
            return [DivergenceRecord(row.sample_key,row.dataset,row.generator,c,(float(i*(1+row.record_id/10)),),float(i*(1+row.record_id/10)),0.,1,-1.,-2.,c,'sampling-plan',{'seed':seed}) for i,c in enumerate(('text_only','reference_prompt','reconstructed_prompt'))]
    monkeypatch.setattr(runtime,'DivergenceScorer',Scorer)
    paired=runtime.run_a(False,progress_mode='off')
    assert (paired/'raw_divergence_records.json').exists()
    runtime.validate_paired_inputs(cfg)
    class Encoder:
        def __init__(self,*args,**kwargs):pass
        def encode_missing(self,texts,store,**kwargs):
            for i,(key,_) in enumerate(texts.items()):
                v=np.array([float(i+1),1.]);v/=np.linalg.norm(v)
                store.values[key]=similarity.TextEmbedding(v,v[None,:],1)
            store.save()
    monkeypatch.setattr(similarity,'BGEEncoder',Encoder)
    out=runtime.run_b(False,progress_mode='off')
    result=json.loads((out/'experiment_b_summary.json').read_text())
    assert result['reference']['correlation']['status']=='insufficient_pairs'
    assert runtime.run_b(False,progress_mode='off')==out
    raw=json.loads((paired/'raw_divergence_records.json').read_text());raw[0]['delta_d_mean']+=1
    dump_json(paired/'raw_divergence_records.json',raw)
    with pytest.raises(ValueError,match='settings differ'):runtime.run_b(False,progress_mode='off')


def test_probability_comparisons_reject_mismatched_token_events():
    from procdetect.utils.models import validate_shared_token_ids
    class Tokens:
        def __init__(self,vocab): self.vocab=vocab
        def get_vocab(self): return self.vocab
    validate_shared_token_ids(Tokens({"a":0}),Tokens({"a":0}))
    with pytest.raises(ValueError,match="token-to-ID"):
        validate_shared_token_ids(Tokens({"a":0,"b":1}),Tokens({"a":1,"b":0}))


def test_revise_checks_prompt_ids_before_scoring(data,tmp_path,monkeypatch):
    from procdetect.methods.revise import ReviseScorer,ReviseConfig
    from procdetect.data import DatasetPromptMismatchError
    root,_,prompts=data
    prompts[0]["id"]=99
    dump_json(root/"prompts/api/arxiv_gpt-4o.json",prompts)
    scorer=object.__new__(ReviseScorer)
    scorer.config=ReviseConfig(data_dir=root,output_dir=tmp_path/"scores",prompt_source="api",datasets=["arxiv"],llms=["gpt-4o"],model1_name="m1",model2_name="m2",device="cpu",text_num=2)
    monkeypatch.setattr(scorer,"process_records",lambda *a:pytest.fail("mismatched prompts reached scoring"))
    with pytest.raises(DatasetPromptMismatchError):scorer.run()
