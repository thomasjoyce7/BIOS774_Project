"""No-training tests: synthetic fixtures, model forward/loss checks, mocked SDK only.

Do not run the historical end-to-end suite for this enhancement: it trains models.
"""
from copy import deepcopy
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from Project2.category_grouping import CategoryGrouper
from Project2.preprocessing import MixedPreprocessor
from Project2.schemas import CategoryGrouping, Review, TabularGANSettings, DecisionSummary, PlanEnvelope
from Project2.validation import Budget, MODEL_REGISTRY, validate_plan
from Project2.inspection import inspect_tabular
from Project2.planning import make_plan, image_fallback_plan, fallback_decision_summary
from Project2.evaluation import evaluate, association, nearest_neighbors
from Project2.models.tabular_gan import discriminator_loss, generator_loss, descriptor_score
from Project2.tabular_gan_execution import build_tabular_gan, sample_tabular_gan
from Project2.agent import EXECUTORS, effective_signature, bounded_attempts
from Project2.reviewing import review_payload, flatten_numbers
from Project2.tabular_report_details import metric_tables, planner_tables


@pytest.fixture(autouse=True)
def no_training_or_network(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('This validation phase forbids training, GPU execution, and network requests.')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(torch.optim.Adam, '__init__', forbidden)
    monkeypatch.setattr(torch.optim.AdamW, '__init__', forbidden)
    monkeypatch.setattr(torch.optim.SGD, '__init__', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    import socket
    monkeypatch.setattr(socket.socket, 'connect', forbidden)


@pytest.fixture
def tabular():
    frame=pd.DataFrame({'age_at_admission':np.arange(20,dtype=float)+30,
        'length_of_stay_days':np.arange(20,dtype=float)%5+1,
        'race':['common']*12+['rare-a','rare-b','UNKNOWN','DECLINED TO ANSWER','OTHER','__GROUPED_OTHER__','common','common'],
        'insurance':['Public','Private']*10})
    frame.loc[2,'race']=None; frame.loc[4,'age_at_admission']=np.nan
    types={c:('continuous' if c in ('age_at_admission','length_of_stay_days') else 'categorical') for c in frame}
    metadata={'feature_types':types,'data_quality':{},'limitations':['Synthetic unit fixture only.']}
    summary=inspect_tabular(frame,metadata)
    plan,_,_=make_plan(summary,Budget(n_samples=8,max_epochs=2,max_seconds=5),mode='mock')
    return frame,metadata,summary,plan


def frequency(column='race',**kwargs):
    return dict(column=column,method='frequency',min_count=3,min_proportion=0.,manual_mapping=None,
                rationale='Pool only rare substantive training labels; accept lost detail.',**kwargs)


def gan_plan(base):
    plan=base.model_copy(deep=True)
    plan.model='tabular_gan';plan.preprocessing.category_smoothing=0
    plan.preprocessing.missing_policy='generate_observed_masks'
    plan.gan=TabularGANSettings()
    for c in plan.decision_summary.candidates: c.selected=c.model=='tabular_gan'
    return plan


def test_grouping_train_only_and_unknowns(tabular):
    frame,metadata,_,_=tabular
    grouper=CategoryGrouper(metadata['feature_types'],[frequency()]).fit(frame)
    saved=deepcopy(grouper.to_dict());detail=saved['details']['race'];bucket=detail['other_label']
    assert bucket!='OTHER' and bucket not in frame.race.dropna().tolist()
    assert grouper.transform(frame).race.iloc[12]==bucket
    held=frame.iloc[:4].copy();held['race']=['new value','UNKNOWN',None,'UNABLE TO OBTAIN']
    changed=grouper.transform(held)
    assert changed.race.tolist()[:2]==[bucket,'UNKNOWN']
    assert pd.isna(changed.race.iloc[2]) and changed.race.iloc[3]=='UNABLE TO OBTAIN'
    assert grouper.to_dict()==saved
    assert frame.race.iloc[12]=='rare-a'  # no mutation
    for value in ('UNKNOWN','DECLINED TO ANSWER','OTHER'):
        assert detail['original_to_grouped'][value]==value
    assert detail['combined_original_categories']==3  # two rare labels and existing bucket-like original
    assert '__GROUPED_OTHER__' in detail['changed_categories']


def test_grouping_only_selected_variable_and_roundtrip(tabular):
    frame,metadata,_,_=tabular
    prep=MixedPreprocessor(metadata['feature_types'],category_grouping=[frequency()]).fit(frame)
    assert prep.group_frame(frame).insurance.equals(frame.insurance)
    restored=MixedPreprocessor.from_dict(json.loads(json.dumps(prep.to_dict())))
    assert np.array_equal(restored.transform(frame).inputs,prep.transform(frame).inputs)
    assert restored.grouper.to_dict()==prep.grouper.to_dict()
    # Legacy preprocessing remains loadable with no category-grouping artifact.
    legacy=prep.to_dict();legacy.pop('category_grouping')
    assert MixedPreprocessor.from_dict(legacy).grouper.details=={}


def test_frequency_proportion_and_no_fitted_bucket(tabular):
    frame,metadata,_,_=tabular
    spec=frequency();spec.update(min_count=1,min_proportion=.1)
    fitted=CategoryGrouper(metadata['feature_types'],[spec]).fit(frame)
    assert fitted.details['race']['original_to_grouped']['rare-a']==fitted.details['race']['other_label']
    spec.update(min_proportion=0.)
    prep=MixedPreprocessor(metadata['feature_types'],category_grouping=[spec]).fit(frame)
    held=frame.iloc[:1].copy();held['race']='never seen'
    assert prep.grouper.details['race']['other_label'] is None
    assert prep.transform(held).unknown_counts['race']==1
    assert 'never seen' not in prep.vocabularies['race']


def test_manual_mapping_and_unseen_target_policy(tabular):
    frame,metadata,_,_=tabular
    frame['race']=['HISPANIC/LATINO - PUERTO RICAN']*10+['WHITE']*10
    spec=dict(column='race',method='manual',manual_mapping='mimic_race_broad_v1',rationale='Use documented broad representation with lost origin detail.')
    prep=MixedPreprocessor(metadata['feature_types'],category_grouping=[spec]).fit(frame)
    held=frame.iloc[:2].copy();held['race']=['HISPANIC/LATINO - DOMINICAN','ASIAN - CHINESE']
    mapped=prep.group_frame(held)
    assert mapped.race.iloc[0]=='HISPANIC OR LATINO'
    assert mapped.race.iloc[1]=='ASIAN - CHINESE'  # ASIAN target not trained
    assert prep.transform(held).unknown_counts['race']==1
    assert 'ASIAN' not in prep.vocabularies['race']


@pytest.mark.parametrize('spec', [frequency('age_at_admission'),
    dict(column='insurance',method='manual',manual_mapping='mimic_race_broad_v1',rationale='invalid'),
    dict(column='race',method='manual',manual_mapping=None,rationale='invalid'),
    dict(column='race',method='frequency',min_count=0,rationale='invalid')])
def test_invalid_grouping_rejected(tabular,spec):
    _,metadata,_,_=tabular
    with pytest.raises(ValueError): CategoryGrouper(metadata['feature_types'],[spec])


def test_duplicate_grouping_and_no_grouping(tabular):
    frame,metadata,_,_=tabular
    with pytest.raises(ValueError): CategoryGrouper(metadata['feature_types'],[frequency(),frequency()])
    assert CategoryGrouper(metadata['feature_types']).fit(frame).transform(frame).equals(frame)


def test_both_tabular_choices_validate_and_are_executable(tabular):
    _,_,summary,base=tabular
    budget=Budget(n_samples=8,max_epochs=2,max_seconds=5)
    for plan in (base,gan_plan(base)):
        assert validate_plan(plan,summary,budget).model in EXECUTORS
        assert callable(EXECUTORS[plan.model])
    broken=gan_plan(base);broken.gan=None
    with pytest.raises(ValueError): validate_plan(broken,summary,budget)
    broken=gan_plan(base);broken.preprocessing.category_smoothing=.05
    with pytest.raises(ValueError): validate_plan(broken,summary,budget)
    bad=gan_plan(base);bad.objective='imputation'
    with pytest.raises(ValueError): validate_plan(bad,summary,Budget(objective='imputation',n_samples=8,max_epochs=2,max_seconds=5))
    assert MODEL_REGISTRY['tabular_gan']['objectives']==['synthetic_generation']


def test_imputation_rejects_lossy_grouping(tabular):
    _,_,summary,_=tabular
    budget=Budget(n_samples=8,max_epochs=2,max_seconds=5,objective='imputation')
    plan,_,_=make_plan(summary,budget,mode='mock')
    plan.preprocessing.category_grouping=[CategoryGrouping.model_validate(frequency())]
    with pytest.raises(ValueError,match='generation-only'): validate_plan(plan,summary,budget)


def test_explicit_candidate_comparison_validation(tabular):
    _,_,summary,plan=tabular
    budget=Budget(n_samples=8,max_epochs=2,max_seconds=5)
    plan.decision_summary.candidates=plan.decision_summary.candidates[:1]
    with pytest.raises(ValueError,match='alternative'): validate_plan(plan,summary,budget)


def test_fresh_assembled_requests_allow_gan_without_history(tabular):
    _,_,summary,base=tabular
    summary['calibration_evidence']={'secret_prior_metric':999.9}
    requested=[]
    chosen=gan_plan(base)
    def parse(**kwargs):
        requested.append(kwargs)
        return SimpleNamespace(output_parsed=chosen)
    client=SimpleNamespace(responses=SimpleNamespace(parse=parse))
    for objective in ('Generate fixture patients','Another independent goal'):
        actual,record,payload=make_plan(summary,Budget(n_samples=8,max_epochs=2,max_seconds=5),client=client,user_objective=objective)
        assert record['source']=='openai' and actual.model=='tabular_gan'
        assert payload['user_objective']==objective and payload['historical_evidence'] is None
        assert set(payload['available_models'])=={'tabular_vae','tabular_gan'}
        assert 'mimic_race_broad_v1' in payload['available_manual_mappings']
    for request in requested:
        assert 'secret_prior_metric' not in request['input']
        assert not {'previous_response_id','conversation'} & request.keys()
        assert request['store'] is False


def test_live_missing_summary_fails_without_network(tabular):
    _,_,summary,plan=tabular;plan.decision_summary=None
    client=SimpleNamespace(responses=SimpleNamespace(parse=lambda **kw:SimpleNamespace(output_parsed=plan)))
    _,record,_=make_plan(summary,Budget(n_samples=8,max_epochs=2,max_seconds=5),client=client)
    assert record['source']=='fallback'


def test_gan_forward_loss_checkpoint_smoke_without_training(tabular,tmp_path):
    frame,metadata,_,base=tabular
    prep=MixedPreprocessor(metadata['feature_types'],category_grouping=[frequency()]).fit(frame)
    plan=gan_plan(base)
    torch.manual_seed(7)
    generator,discriminator=build_tabular_gan(prep,plan)
    generator.eval();discriminator.eval()
    before={k:v.detach().clone() for k,v in generator.state_dict().items()}
    real=torch.as_tensor(prep.transform(frame).inputs)
    with torch.no_grad():
        fake,values,categories,masks=generator(torch.zeros((20,plan.architecture.latent_dim)),generator=torch.Generator().manual_seed(4))
        assert fake.shape==real.shape and masks.shape==(20,4)
        assert all(torch.allclose(head.sum(1),torch.ones(20)) for head in categories)
        assert set(masks.unique().tolist()) <= {0.,1.}
        dl=discriminator_loss(discriminator(real),discriminator(fake))
        gl,_,_=generator_loss(discriminator(fake),fake,real,plan.gan.moment_weight)
        assert torch.isfinite(dl) and torch.isfinite(gl)
        assert descriptor_score(fake,fake)==0
        sample,_=sample_tabular_gan(generator,prep,plan,42)
        repeat,_=sample_tabular_gan(generator,prep,plan,42)
    assert sample.equals(repeat)
    for name in prep.categorical: assert set(sample[name].dropna()) <= set(prep.vocabularies[name])
    torch.save({'state_dict':generator.state_dict(),'preprocessing':prep.to_dict()},tmp_path/'untrained_fixture.pt')
    restored,_=build_tabular_gan(prep,plan)
    restored.load_state_dict(torch.load(tmp_path/'untrained_fixture.pt',weights_only=True)['state_dict'])
    assert all(torch.equal(restored.state_dict()[k],v) for k,v in before.items())
    assert all(torch.equal(generator.state_dict()[k],v) for k,v in before.items())


def test_grouped_metrics_and_compact_report_tables_in_memory(tabular):
    frame,metadata,_,plan=tabular
    prep=MixedPreprocessor(metadata['feature_types'],category_grouping=[frequency()]).fit(frame)
    grouped=prep.group_frame(frame)
    metrics=evaluate(grouped,frame,frame,metadata,plan.evaluation,preprocessor=prep,reference_name='validation')
    assert metrics['continuous']['age_at_admission']['real']['mean']==pytest.approx(frame.age_at_admission.mean())
    assert metrics['continuous']['age_at_admission']['real_missing_fraction']==.05
    assert metrics['categorical']['race']['total_variation']==0
    assert sum(metrics['categorical']['race']['real_counts'].values())==19
    assert metrics['categorical']['race']['rare_categories_combined']==3
    assert all(a['absolute_difference']==0 for a in metrics['associations'] if a['real'] is not None)
    assert metrics['association_summary']['mean_absolute_discrepancy']==0
    assert metrics['nearest_neighbors']['reference_partition']=='validation'
    assert metrics['nearest_neighbors']['exact_match_fraction']==1
    assert metrics['plausibility']['invalid_category_counts']['race']==0
    text='\n'.join(metric_tables({'validation':metrics})+planner_tables(plan.model_dump(),prep.grouper.to_dict()))
    assert all(word in text for word in ('Mean R / S','SD R / S','Median R / S','IQR R / S','Absolute gap','Close threshold'))
    assert 'tabular_gan' in text and 'Combined' in text
    assert '```json' not in text and 'metrics.validation.' not in text
    json.dumps(metrics,allow_nan=False)


def test_known_associations_and_degenerate_missing_data():
    frame=pd.DataFrame({'a':[1.,2.,3.,4.],'b':[2.,4.,6.,8.], 'c':['x','x','y','y'],'d':['u','u','v','v']})
    types={'a':'continuous','b':'continuous','c':'categorical','d':'categorical'}
    assert association(frame,'a','b',types)==pytest.approx(1.)
    assert association(frame,'c','d',types)==pytest.approx(1.)
    assert association(frame,'a','c',types)==pytest.approx(np.sqrt(.8))
    frame['a']=None
    assert association(frame,'a','b',types) is None
    missing=pd.DataFrame({'x':[np.nan,np.nan]})
    result=nearest_neighbors(missing,missing,missing,{'x':'continuous'})
    assert result['unscorable']==2 and result['close_match_threshold'] is None


def test_review_payload_supports_pairwise_citations_and_no_test(tabular):
    frame,metadata,_,plan=tabular
    measured=evaluate(frame,frame,frame,metadata,plan.evaluation)
    payload=review_payload(plan,{'warnings':[],'best_validation_loss':1.},
        {'train':measured,'validation':measured,'test':{'secret':998}},Budget(),0)
    assert 'test' not in payload['metrics']
    assert any(k.startswith('metrics.validation.associations.0.') for k in payload['evidence'])
    assert flatten_numbers({'items':[{'value':1.},None]})=={'items.0.value':1.}


def test_image_and_legacy_schema_compatibility():
    summary={'dataset':'bloodmnist','modality':'rgb_image','n_samples':16,'image_shape':[28,28,3],'device':'cpu'}
    budget=Budget(max_epochs=2,max_seconds=5,n_samples=8)
    for family in ('conv_vae','gan'):
        constrained=Budget(max_epochs=2,max_seconds=5,n_samples=8,image_model=family)
        plan=image_fallback_plan(summary,constrained)
        # Old saved plans without a summary remain valid outside new live planning.
        assert validate_plan(plan,summary,constrained).model==family
        plan.decision_summary=DecisionSummary.model_validate(fallback_decision_summary(plan,summary))
        fake=SimpleNamespace(responses=SimpleNamespace(parse=lambda **kwargs:SimpleNamespace(output_parsed=PlanEnvelope(plan=plan))))
        actual,record,_=make_plan(summary,constrained,client=fake)
        assert record['source']=='openai' and actual.model==family


def test_narrative_summary_alone_does_not_retrain(tabular):
    _,_,_,plan=tabular
    modified=plan.model_copy(deep=True)
    modified.rationale='Different explicit wording.'
    modified.decision_summary.dataset_evidence='A different explanation of the same data.'
    assert effective_signature(modified)==effective_signature(plan)


def test_reviewer_model_switch_and_grouping_are_bounded_without_training(tabular,tmp_path,monkeypatch):
    frame,metadata,summary,plan=tabular
    revised=gan_plan(plan)
    revised.preprocessing.category_grouping=[CategoryGrouping.model_validate(frequency('insurance'))]
    seen=[]
    def fake_execute(current,directory):
        seen.append(current)
        return frame.copy(),None,{'warnings':[],'best_validation_loss':.4}, {'validation':{'limitations':[],'score':.4}}
    reviews=[Review(decision='revise',rationale='Fixture validation indicates actionable dependence loss; try the alternative within caps.',
        identified_issue='Fixture dependence mismatch.',evidence=['metrics.validation.score'],revised_plan=revised),
        Review(decision='accept',rationale='Fixture final acceptance with limitations.',identified_issue='',evidence=['metrics.validation.score'],revised_plan=None)]
    monkeypatch.setattr('Project2.agent.review_results',lambda *a,**k:(reviews.pop(0),'mock',[]))
    attempts=[];records=[];warnings=[]
    index,results=bounded_attempts(plan,tmp_path,summary,Budget(n_samples=8,max_epochs=2,max_seconds=5),fake_execute,
        llm_mode='mock',reviewer_model='fixture',client=None,attempts=attempts,reviews=records,warnings=warnings)
    assert index==1 and len(attempts)==2 and len(records)==2
    assert [p.model for p in seen]==['tabular_vae','tabular_gan']
    assert seen[1].preprocessing.category_grouping[0].column=='insurance'
    assert records[0]['revision_status']=='validated_and_scheduled'
    assert not list(tmp_path.glob('*.md')) and not list(tmp_path.glob('*.pdf'))


def test_gumbel_gradients_without_parameter_updates(tabular):
    frame,metadata,_,base=tabular
    prep=MixedPreprocessor(metadata['feature_types']).fit(frame)
    plan=gan_plan(base)
    generator,discriminator=build_tabular_gan(prep,plan)
    generator.eval();discriminator.eval()
    before={k:v.detach().clone() for k,v in generator.state_dict().items()}
    real=torch.as_tensor(prep.transform(frame).inputs)
    fake=generator(torch.randn((20,plan.architecture.latent_dim)),generator=torch.Generator().manual_seed(3))[0]
    loss,_,_=generator_loss(discriminator(fake),fake,real,plan.gan.moment_weight)
    parameters=list(generator.parameters())
    gradients=torch.autograd.grad(loss,parameters)
    assert all(torch.isfinite(g).all() for g in gradients)
    assert any(p is generator.categories[0].weight for p in parameters)
    assert all(torch.equal(generator.state_dict()[k],v) for k,v in before.items())


def test_example_configs_and_finite_json(tabular):
    from pathlib import Path
    _,_,summary,_=tabular
    for path in (Path(__file__).resolve().parents[1]/'configs/examples').glob('tabular_*_grouping.json'):
        data=json.loads(path.read_text())
        result=validate_plan(data,summary,Budget(max_epochs=50,max_seconds=120.,n_samples=100,profile='full'))
        assert result.model in ('tabular_vae','tabular_gan')
        json.dumps(result.model_dump(),allow_nan=False)


def test_sdk_schema_assembly_without_requests():
    from openai.lib._pydantic import to_strict_json_schema
    from Project2.schemas import Plan
    for model in (Plan,PlanEnvelope,Review):
        schema=to_strict_json_schema(model)
        def check(value):
            if isinstance(value,dict):
                assert 'default' not in value
                if value.get('type')=='object':
                    assert value.get('additionalProperties') is False
                    assert set(value['required'])==set(value['properties'])
                for child in value.values(): check(child)
            elif isinstance(value,list):
                for child in value: check(child)
        check(schema)


def test_grouping_explanations_and_unused_gan_kl_do_not_trigger_training(tabular):
    _,_,_,base=tabular
    first=gan_plan(base)
    first.preprocessing.category_grouping=[CategoryGrouping.model_validate(frequency())]
    second=first.model_copy(deep=True)
    second.preprocessing.category_grouping[0].rationale='A different explanation, with identical grouping.'
    second.training.kl_weight=.7
    assert effective_signature(first)==effective_signature(second)


def test_large_category_metrics_do_not_expand_api_citation_schema(tabular):
    _,_,_,plan=tabular
    result={'limitations':[], 'categorical':{'race':{'total_variation':.2,
        'real_counts':{f'category_{i}':1 for i in range(1500)}}}}
    payload=review_payload(plan,{'warnings':[],'best_validation_loss':1.},
        {'train':result,'validation':result,'test':{'forbidden':22}},Budget(),0)
    assert len(payload['evidence'])<=384
    assert 'training.best_validation_loss' in payload['evidence']
    assert 'metrics.validation.categorical.race.total_variation' in payload['evidence']
    assert len(payload['metrics']['validation']['categorical']['race']['real_counts'])==1500
    assert 'test' not in payload['metrics']
