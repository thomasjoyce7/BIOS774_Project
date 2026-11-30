"""Deterministic role contexts. Counts are local character estimates, never billed tokens."""
import json
from copy import deepcopy
from pydantic import create_model, Field
from typing import Literal, Union
from .contracts import AnalysisPlan, TaskSpec, TaskParameters, ScientificReview, ModuleDecision, MethodDecision, ReviewFinding


def size(value):
    return len(json.dumps(value,ensure_ascii=False,separators=(',',':')))


def profile_context(profile):
    p=deepcopy(profile)
    for m in p.get('modalities',[]):
        for key in ('feature_names','training_all_missing_features','categorical_columns'):
            values=m.pop(key,[])
            if values:m[key+'_summary']={'count':len(values),'examples':values[:8]}
    ann=p.get('annotation_summary',{})
    if 'label_counts' in ann:
        counts=ann.pop('label_counts');ann['class_count']=len(counts);ann['largest_classes']=dict(sorted(counts.items(),key=lambda x:-x[1])[:8])
    return p


def capability_context(c):
    return {k:c[k] for k in ('module_id','methods','target_types','assumptions','limitations','input_contract','output_contract','requires_compute') if k in c}


def plan_context(plan):
    if not plan:return plan
    p=deepcopy(plan)
    for t in p.get('tasks',[]):
        params=TaskParameters.model_validate(t['parameters'])
        t['parameters']=params.model_dump(exclude_defaults=True)
    return p


def planning_context(payload, hierarchical=False):
    p=deepcopy(payload)
    p['dataset_profile']=profile_context(p['dataset_profile'])
    p['module_catalog']=[{k:c[k] for k in ('module_id','tasks','methods','currently_compatible','limitations') if k in c} for c in p.get('module_catalog',[])]
    p['capabilities']=[capability_context(c) for c in p['capabilities']]
    if hierarchical:
        for c in p['capabilities']:
            if c['module_id'].startswith(('project1_','project2_','project3_')):
                c.pop('assumptions',None) # detailed interfaces are sent to its planner
    old=p.get('previous_analysis')
    if old:
        p['previous_analysis']={'retained_plan':plan_context(old['plans'][-1]),
            'last_review':{k:old['reviews'][-1].get(k) for k in ('decision','objective_coverage','deficiencies')},
            'current_evidence':review_context(old['current_evidence']),
            'available_artifacts':[{'kind':a['kind'],'split':a['split']} for a in old.get('available_current_run_artifacts',[])]}
    if old:
        p['previous_analysis']['current_evidence']['previous_reviews']=[]
        p['previous_analysis']['current_evidence']['evidence'].pop('plan',None)
        p['previous_analysis']['current_evidence']['evidence'].pop('dataset',None)
        p['previous_analysis']['last_review']['deficiencies']=[{k:f[k] for k in ('description','severity','recommended_revision') if k in f} for f in p['previous_analysis']['last_review'].get('deficiencies',[])]
        for task in p['previous_analysis']['retained_plan']['tasks']:
            for k in ('rationale','expected_outputs','evaluation_criteria','preprocessing_requirements'):task.pop(k,None)
        p['previous_analysis']['retained_plan']={k:v for k,v in p['previous_analysis']['retained_plan'].items() if k not in ('module_decisions','method_decisions')}
    return p


def review_context(package):
    p=deepcopy(package);e=p['evidence'];omitted=[]
    e['dataset']=profile_context(e['dataset'])
    # Factual dataset provenance/overlap notes remain scientific evidence.
    plan=e['plan']
    e['plan']={k:plan[k] for k in ('objective_interpretation','method_justification','selection_metric','evaluation_strategy','limitations') if k in plan}
    e['plan']['tasks']=[{k:t[k] for k in ('task_id','module_id','depends_on','input_modalities','rationale') if k in t} | {'parameters':TaskParameters.model_validate(t['parameters']).model_dump(exclude_defaults=True)} for t in plan.get('tasks',[])]
    pooled_tasks={k.split(':')[1] for k,v in e.items() if k.startswith('metric:') and v.get('name','').startswith('pooled_imputation/')}
    for key in list(e):
        item=e[key]
        if key.startswith('artifact:'):
            if item.get('kind')!='visualization':
                omitted.append({'ref':key,'reason':'artifact metadata; quantitative results remain independently addressable'});del e[key]
            else:e[key]={k:v for k,v in item.items() if k!='sha256'}
        if key.startswith('task:'):
            prov=item.get('provenance',{})
            item['provenance']={k:v for k,v in prov.items() if k in ('mode','fit_split','evaluation_split','seed')}
        if key.startswith('metric:'):
            name=item['name']
            # Repeated per-mask/cluster-allocation values and raw frequency diagnostics
            # remain in the complete evidence artifact. Keep every macro result,
            # named primary, uncertainty, class support, undefined diagnostic,
            # and exact-cell R@1/5/10 plus ranks and learning/collapse summaries.
            tabular=any(t.get('module_id','').startswith('project2_') for t in plan.get('tasks',[]))
            redundant=(name.startswith('cluster_') and name.endswith('/fraction'))
            if tabular:
                redundant=redundant or (key.split(':')[1] in pooled_tasks and name.startswith('repeated_masks/')) or any('/'+v+'/' in name for v in ('real','synthetic','real_frequencies','synthetic_frequencies')) or name.endswith(('/n_reference','/n_synthetic','/n_comparable_pairs'))

            if redundant and name!=(plan.get('selection_metric') or {}).get('metric_name'):
                omitted.append({'ref':key,'reason':'redundant secondary diagnostic; full value in complete evidence'});del e[key]
            else:
                e[key]={k:v for k,v in item.items() if k in ('name','value','n','split','undefined_reason') and v is not None}
    e['protocol']['metric_definitions']='All metrics preserve recorded names, populations and values. Recall@k is exact paired-identity retrieval; annotation_probe metrics are supervised reference-label concordance; silhouette is training-space geometry. See complete evidence for full definitions.'
    # Compact omission receipt avoids retransmitting the long omitted catalog.
    p['context_omissions']={'count':len(omitted),'reasons':dict((reason,sum(x['reason']==reason for x in omitted)) for reason in set(x['reason'] for x in omitted)), 'full_packet_retained':True}
    p['previous_reviews']=[{k:r.get(k) for k in ('decision','deficiencies','interpretation')} for r in p.get('previous_reviews',[])[-1:]]
    return p


# Only operative method parameters are requested. Unused compatibility defaults
# are restored by TaskParameters, rather than generated repeatedly by the LLM.
PARAMS={
 'median_standard':'add_indicators filter_features normalization reduction n_components',
 'mixed_standard':'add_indicators filter_features normalization reduction n_components',
 'sparse_counts':'count_transforms',
 'logistic_regression':'class_weight', 'random_forest':'n_estimators class_weight',
 'linear':'', 'ridge':'alpha', 'mean_baseline':'',
 'kmeans':'n_clusters stability_seeds sensitivity_cluster_counts input_artifact',
 'agglomerative':'n_clusters input_artifact', 'dbscan':'eps min_samples input_artifact',
 'regularized_cca':'n_components cca_regularization',
 'annotation_probe':'input_artifact min_support', 'annotation_agreement':'min_support',
 'cluster_characterization':'marker_genes count_sources',
 'prediction_bootstrap':'bootstrap_replicates bootstrap_metrics',
 'subgroup_evaluation':'bootstrap_replicates bootstrap_metrics subgroup_variable',
 'prediction_comparison':'bootstrap_replicates',
 'pretrained_contrastive':'n_components n_clusters objective hidden_dim epochs batch_size fitting_seconds learning_rate weight_decay patience encoder_tuning',
 'empirical_marginal':'n_samples category_grouping','bootstrap_records':'n_samples category_grouping','synthetic_fidelity':'',
 'semantic_characterization':'input_artifact annotation_source min_support',
 'descriptive':'', 'correlation':'variable comparison_variable correlation',
 'group_comparison':'variable comparison_variable test bootstrap_replicates',
}
for method in ('pca','svd','sparse_pca','tsne','umap','mds','lle','laplacian','diffusion'):
    PARAMS[method]='pipeline n_components n_neighbors perplexity max_iter alpha input_artifact objective'
for method in ('supervised_fusion','contrastive','cross_prediction','ecg_cnn'):
    PARAMS[method]='n_components n_clusters objective hidden_dim epochs batch_size fitting_seconds learning_rate weight_decay patience'
for method in ('tabular_vae','tabular_gan','conv_vae','gan'):
    PARAMS[method]='epochs batch_size hidden_dim latent_dim fitting_seconds n_samples mask_rate mask_repeats mask_mechanism imputation_reference variable_bounds category_grouping'


def parameter_schema(methods):
    variants=[]
    for method in sorted(set(methods)-{'native_auto'}):
        fields={'method':(Literal[method],...)}
        for name in PARAMS.get(method,'').split():
            f=TaskParameters.model_fields[name]
            fields[name]=(f.annotation,deepcopy(f))
        if method in ('supervised_fusion','contrastive','cross_prediction','ecg_cnn','pretrained_contrastive'):
            fields['n_components']=(int,Field(default=8,ge=8,le=50))
            fields['n_clusters']=(int,Field(default=3,ge=2,le=12))
        if method=='pretrained_contrastive':
            fields['epochs']=(int,Field(default=2,ge=1,le=30))
            fields['batch_size']=(int,Field(default=32,ge=4,le=64))
        variants.append(create_model('Parameters_'+method,__config__=TaskParameters.model_config,**fields))
    return Union[tuple(variants)] if len(variants)>1 else variants[0]


def compact_plan_schema(payload):
    methods=[m for c in payload['capabilities'] for m in c['methods']]
    parameters=parameter_schema(methods)
    task=create_model('CompactTask',__base__=TaskSpec,parameters=(parameters,...),rationale=(str,Field(min_length=5,max_length=400)))
    module=create_model('CompactModuleDecision',__base__=ModuleDecision,justification=(str,Field(min_length=5,max_length=320)))
    method=create_model('CompactMethodDecision',__base__=MethodDecision,justification=(str,Field(min_length=5,max_length=240)))
    return create_model('CompactAnalysisPlan',__base__=AnalysisPlan,
        tasks=(list[task],Field(min_length=1,max_length=8)),module_decisions=(list[module],Field(max_length=30)),
        method_decisions=(list[method],Field(max_length=24)),
        objective_interpretation=(str,Field(min_length=5,max_length=500)),
        method_justification=(str,Field(min_length=5,max_length=800)),
        objective_coverage=(str,Field(min_length=5,max_length=500)),
        evaluation_strategy=(str,Field(max_length=1200)),revision_rationale=(str|None,Field(default=None,max_length=600)))


def compact_review_schema(require_sections=False):
    names=['decision','objective_coverage','strengths','evidence_refs','deficiencies','quantitative_claims','interpretation','remaining_limitations','figure_evidence_refs','direct_observations','scientific_interpretations','hypotheses']
    if require_sections:names+=['execution_validity','scientific_adequacy','workflow_assessment','preprocessing_evaluation','learning_evidence','baseline_assessment','biological_relevance','revision_justification']
    fields={n:(ScientificReview.model_fields[n].annotation,deepcopy(ScientificReview.model_fields[n])) for n in names}
    for n in ('objective_coverage','interpretation'):
        fields[n]=(str,Field(max_length=900))
    finding=create_model('CompactReviewFinding',__base__=ReviewFinding,description=(str,Field(max_length=450)),recommended_revision=(str,Field(max_length=350)),expected_benefit=(str,Field(max_length=180)))
    fields['deficiencies']=(list[finding],Field(max_length=6))
    return create_model('CompactScientificReview',__config__=ScientificReview.model_config,**fields)
