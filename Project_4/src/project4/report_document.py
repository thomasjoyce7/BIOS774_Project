"""Workflow-adaptive scientific report additions from saved evidence only."""
import json
import os
import re
import subprocess
import textwrap
from pathlib import Path
from .io import file_hash,save_json
from .report_narrative import complete_sentences


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def origin(module):
    return next((f'Project {i}' for i in (1,2,3) if module.startswith(f'project{i}_')),'Project 4')


def table(headers,rows):
    from .reporting import plain
    display=lambda v:plain(f'{v:.5g}' if isinstance(v,float) else v).replace('_',' ')
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(display(v) for v in row)+' |' for row in rows],''] if rows else ['Not recorded.','']


def diagram(directory,plan,results,state):
    if not plan:return []
    from .reporting import plain
    statuses={r.task_id:r.status for r in results};dot=['digraph workflow {','rankdir=TB; graph [fontname="DejaVu Sans", nodesep=.22, ranksep=.3];','node [shape=box, style="rounded,filled", fillcolor="#e8eef5", fontname="DejaVu Sans", fontsize=10];',
        'inspection [label="Dataset inspection"]; planner [label="Central Planner"]; review [label="Central Reviewer"]; selected [label="Final workflow / model retention"]; inspection -> planner;']
    hierarchy=read(directory/f"hierarchy_round_{state.get('selected_round',state.get('revision_count',0)):02d}.json",{})
    delegated={r['task_id']:r['planner'] for r in (hierarchy or {}).get('specialists',[])}
    for specialist in sorted(set(delegated.values())):
        node='specialist:'+specialist
        dot.append(json.dumps(node)+' [label='+json.dumps(specialist+' compatibility Planner')+'];')
        dot.append('planner -> '+json.dumps(node)+' [style=dashed];')
    for t in plan.tasks:
        # JSON quoting prevents DOT injection through returned text.
        label=textwrap.fill(t.task_id.replace('_',' '),width=24)+'\n'+origin(t.module_id)+': '+textwrap.fill(t.parameters.method,width=24)+'\n'+statuses.get(t.task_id,'not executed')
        color='#e0f0e3' if statuses.get(t.task_id)=='succeeded' else '#fbe2df' if statuses.get(t.task_id)=='failed' else '#fff1ce'
        node='task:'+t.task_id
        dot.append(json.dumps(node)+' [label='+json.dumps(label)+',fillcolor='+json.dumps(color)+'];')
        for p in t.depends_on:dot.append(json.dumps('task:'+p)+' -> '+json.dumps(node)+';')
        if t.task_id in delegated:dot.append(json.dumps('specialist:'+delegated[t.task_id])+' -> '+json.dumps(node)+' [style=dashed];')
        elif not t.depends_on:dot.append('planner -> '+json.dumps(node)+';')
    leaves=set(t.task_id for t in plan.tasks)-{p for t in plan.tasks for p in t.depends_on}
    for name in leaves:dot.append(json.dumps('task:'+name)+' -> review;')
    if state.get('revision_count',0):dot+=['revision [label="One scientific revision recorded"]; review -> revision [style=dashed]; revision -> selected;']
    else:dot+=['review -> selected;']
    dot.append('}');(directory/'workflow.dot').write_text('\n'.join(dot))
    try:
        subprocess.run(['dot','-Tpng','-Gdpi=140','workflow.dot','-o','workflow.png'],cwd=directory,check=True,capture_output=True,timeout=30)
        return ['![Executed workflow: actual dependencies and task status; capability origin labels identify Projects 1–4. The revision node records history rather than an additional fit.](workflow.png){width=90%}','']
    except (OSError,subprocess.SubprocessError):return ['Workflow graph rendering unavailable; dependencies remain in the plan.','']


def returned_plan(plan):
    from .reporting import plain
    if not plan:return ['No validated plan.','']
    out=['### Returned Planner fields','',
        'The following fields are model-returned content when the planning source is live; fixture/replay sources retain their recorded attribution. Missing historical fields are not reconstructed.','',
        '**Objective interpretation:** '+plain(plan.objective_interpretation),'',
        '**Strategy:** '+plain(plan.method_justification),'',
        '**Objective coverage:** '+plain(plan.objective_coverage),'',
        '#### Module alternatives','']
    out+=table(['Module','Applicability / feasibility','Decision','Returned justification'],[(d.module_id,d.applicability+' / '+d.feasibility,d.disposition,d.justification) for d in plan.module_decisions])
    out+=['#### Method and representation alternatives','']+table(['Module / category','Candidate','Decision / feasibility','Returned justification'],[(d.module_id+' / '+d.category,d.candidate,d.disposition+' / '+d.feasibility,d.justification) for d in plan.method_decisions])
    if plan.revision_rationale:out+=['**Returned revision rationale:** '+plain(plan.revision_rationale),'']
    return out


def training_facts(plan,results):
    rows=[]
    for r in results:
        t=next((t for t in plan.tasks if t.task_id==r.task_id),None) if plan else None
        for a in r.artifacts:
            if Path(a.path).name!='training.json' or not Path(a.path).is_file() or file_hash(a.path)!=a.sha256:continue
            facts=read(Path(a.path),{})
            rows.append((r.task_id,t.parameters.epochs if t else 'not recorded',facts.get('epochs_completed',facts.get('epochs_ran','not recorded')),facts.get('best_epoch','not recorded'),facts.get('training_seconds','not recorded'),facts.get('stopping_reason','not recorded')))
    return ['### Recorded fitting and checkpoint selection','']+table(['Task','Planned epochs','Completed','Best epoch','Fit seconds','Stopping reason'],rows) if rows else []


def requested_settings(task):
    """Describe applicable parameters, not unused typed defaults as real choices."""
    p=task.parameters;module=task.module_id
    if module.startswith('project3_') and p.method=='pretrained_contrastive':return f'Native pretrained ResNet18 / DistilBERT, tuning {p.encoder_tuning}; {p.n_components} dimensions',f'epochs {p.epochs}, batch {p.batch_size}, fitting ceiling {p.fitting_seconds:g} seconds; cached frozen features or original paired inputs'
    if module.startswith('project3_'):return f'{p.n_components} embedding dimensions, hidden {p.hidden_dim}',f'epochs {p.epochs}, batch {p.batch_size}, learning rate {p.learning_rate:g}'
    if module=='project2_generation' and p.method in ('empirical_marginal','bootstrap_records'):return f'{p.n_samples} reference records', 'Training observations only; independent marginals' if p.method=='empirical_marginal' else 'Training row bootstrap; reproduces original records'
    if module=='project2_imputation':return f'Conditional VAE, latent {p.latent_dim}, hidden {p.hidden_dim}',f'{p.mask_repeats} MCAR masks at rate {p.mask_rate:g}; training {p.imputation_reference.replace("_","/")} reference; epochs {p.epochs}, fitting ceiling {p.fitting_seconds:g} seconds'
    if module.startswith('project2_'):return ('Native image adapter architecture' if module=='project2_images' else f'latent {p.latent_dim}, hidden {p.hidden_dim}'),f'epoch ceiling {p.epochs}, fitting ceiling {p.fitting_seconds:g} seconds; native configuration retained'
    if module=='multimodal_integration':return f'{p.n_components} CCA coordinates per view',f'ridge {p.cca_regularization:g}, training pairs only'
    if module=='clustering':return ('K='+str(p.n_clusters) if p.method!='dbscan' else f'eps {p.eps}, minimum samples {p.min_samples}'),'training fit; frozen validation assignment for KMeans'
    if module=='project1_eda':return f'{p.n_components} exploratory coordinates',p.method+'; training exploration'
    if module=='preprocessing':
        if p.method=='sparse_counts':return 'Separately bounded assay branches','; '.join(o.modality+': '+o.normalization+', '+o.feature_selection+', '+o.reduction for o in p.count_transforms)
        return 'No reduction' if p.reduction=='none' else f'{p.n_components} {p.reduction} coordinates',f'normalization {p.normalization}, feature filter {p.filter_features}'
    if module=='classification':return 'Target probabilities; multilabel threshold 0.5',('C=1' if p.method=='logistic_regression' else f'{p.n_estimators} trees, depth ceiling8')+f', class weighting {p.class_weight}'
    if module=='statistics':return 'Validation comparisons' if task.depends_on else 'Descriptive/associational summaries',f'{p.bootstrap_replicates} patient replicates' if p.method=='prediction_bootstrap' else p.method
    if module=='representation_evaluation':return 'Evaluation metadata / descriptive profiles',f'minimum support {p.min_support}' if p.method!='cluster_characterization' else 'Sparse training-cluster profiles'
    return 'See typed task specification','See plan.json'


def comparisons(results,directory):
    rows=[];labels=set();lookup={}
    for r in results:
        lookup[r.task_id]={m.name.removeprefix('joint_probe/'):m for m in r.metrics}
        labels.update(k for k in lookup[r.task_id] if k in ('macro_auroc','macro_auprc','macro_f1','bidirectional_recall_at_1','silhouette','annotation_ari','annotation_nmi','seed_stability_mean_ari'))
    if not labels:return []
    out=['### Comparisons on the recorded populations','', 'Populations and metric definitions are retained per cell. A shared table does not imply that different input spaces or evaluation populations are interchangeable.','']
    families=[['macro_auroc','macro_auprc','macro_f1'],['bidirectional_recall_at_1'],['silhouette','davies_bouldin','largest_cluster_fraction'],['annotation_ari','annotation_nmi','seed_stability_mean_ari'],['annotation_probe_accuracy','annotation_probe_balanced_accuracy','annotation_probe_macro_f1']]
    for names in families:
        names=[n for n in names if any(n in v for v in lookup.values())]
        if not names:continue
        rows=[]
        for r in results:
            if not any(n in lookup[r.task_id] for n in names):continue
            row=[r.task_id]
            for name in names:
                m=lookup[r.task_id].get(name)
                row.append(f'{m.value:.4g} ({m.split}, n={m.n})' if m and m.value is not None else 'undefined' if m else '—')
            rows.append(row)
        out+=table(['Task']+[n.replace('_',' ') for n in names],rows)
    retrieval=[]
    for r in results:
        values={m.name:m for m in r.metrics}
        rows=[]
        for prefix in ('','untrained_baseline/'):
            for direction in ('first_to_second','second_to_first'):
                key=prefix+'strict/'+direction+'/'
                chosen=[values.get(key+name) for name in ('recall_at_1','recall_at_5','recall_at_10','mean_reciprocal_rank','median_rank')]
                if not any(chosen):continue
                rows.append([('Trained ' if not prefix else 'Untrained ')+direction]+['undefined' if m is None or m.value is None else f'{m.value:.4g}' for m in chosen]+[next(m.n for m in chosen if m)])
        if rows:retrieval+=['#### '+r.task_id.replace('_',' '),'','Strict identity-matched validation retrieval; first and second follow the plan input order. Group-equivalent variants remain in report_values.json.','']+table(['Reference / direction','R@1','R@5','R@10','MRR','Median rank','N'],rows)
    if retrieval:out+=['### Directional cross-modal retrieval','',*retrieval]
    for r in results:
        for a in r.artifacts:
            if a.kind!='prediction_evaluation' or not Path(a.path).is_file() or file_hash(a.path)!=a.sha256:continue
            detail=read(Path(a.path),{});intervals=[x for x in detail.get('rows',[]) if 'ci_lower' in x]
            if not intervals:continue
            source='first_minus_second' if any(x['source']=='first_minus_second' for x in intervals) else 'model_1'
            selected=[x for x in intervals if x['source']==source]
            out+=['### Patient-cluster uncertainty: '+r.task_id.replace('_',' '),'',
                'Reported source: '+source.replace('_',' ')+'. Dependency order: '+', '.join(detail.get('sources',[]))+'. '+str(detail.get('replicates','not recorded'))+' bootstrap replicates; seed '+str(detail.get('seed','not recorded'))+'. '+str(detail.get('patients','not recorded'))+' patients / '+str(detail.get('recordings','not recorded'))+' validation recordings. Percentile95% intervals; identical patient draws preserve model pairing. A contrast interval containing zero is not equivalence.','']
            out+=table(['Metric','Estimate','95% lower','95% upper','Valid draws'],[(x['metric'],x['estimate'] if x['estimate'] is not None else 'undefined',x['ci_lower'] if x['ci_lower'] is not None else 'undefined',x['ci_upper'] if x['ci_upper'] is not None else 'undefined',x['valid_replicates']) for x in selected])
    # Common performance figure uses exactly the tabulated quantities.
    performance=[(r.task_id,lookup[r.task_id].get('macro_auprc')) for r in results]
    performance=[(n,m) for n,m in performance if m and m.value is not None]
    if len(performance)>1:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,3));ax.barh([n for n,m in performance],[m.value for n,m in performance]);ax.set(xlim=(0,1),xlabel='Validation macro average precision',title='Predictive comparisons (recorded populations)');fig.tight_layout();fig.savefig(directory/'model_comparison.png',dpi=150);plt.close(fig)
        out+=['![Aggregate model performance from saved validation metrics. This descriptive figure does not establish incremental benefit; paired uncertainty requires the bootstrap analysis.](model_comparison.png){width=85%}','']
    return out


def review_fields(directory,history):
    from .reporting import plain
    out=[]
    for entry in history:
        review=entry['review'];number=entry['round']
        out+=[f'### Returned Reviewer fields: iteration {number+1} ({plain(entry["source"])})','',f'**Decision:** {plain(review["decision"])}. **Objective coverage:** '+plain(review['objective_coverage']),'']
        fields=['execution_validity','scientific_adequacy','workflow_assessment','preprocessing_evaluation','learning_evidence','baseline_assessment','biological_relevance','revision_justification']
        present=[(f.replace('_',' ').capitalize(),review.get(f)) for f in fields if review.get(f)]
        if present:out+=table(['Returned assessment','Content'],present)
        else:out+=['Expanded assessment fields: not recorded in this historical response.','']
        for f in ['direct_observations','scientific_interpretations','hypotheses']:
            if review.get(f):out+=['**'+f.replace('_',' ').capitalize()+':**','',*['- '+plain(x) for x in review[f]],'']
        packet=read(directory/'history'/f'round_{number:02d}'/'evidence.json',{})
        protocol=packet.get('evidence',{}).get('protocol',{})
        refs=protocol.get('image_evidence_refs',[])
        out+=['**Figure access:** '+('Plot pixels supplied for '+plain(', '.join(refs))+'. Per-attempt receipts identify transport and validation outcomes.' if protocol.get('plot_pixels_supplied') else 'No plot pixels were supplied; review used structured summaries and artifact references.'),'']
    return out


def compose(directory,request,profile,plan,results,history,state,old_lines):
    from .reporting import plain
    sections={};current='preamble'
    for line in old_lines:
        if line.startswith('## '):current=line[3:];sections[current]=[]
        else:sections.setdefault(current,[]).append(line)
    def take(names):
        out=[]
        for name in names:
            if name in sections:out+=['### '+name,'',*[line for line in sections[name] if not line.startswith('![')]]
        return out
    title=(profile.dataset_id if profile else request.dataset.dataset_id).replace('_',' ').replace('-',' ')
    out=['# '+plain(title)+': '+('multilabel prediction and model comparison' if request.dataset.target.kind=='multilabel' else 'representation learning and exploratory analysis'),'',*sections.get('preamble',[])[2:]]
    example=read(directory/'example_provenance.json')
    if example:out+=['**Historical report example — no new full-scale experiment.** '+plain(example.get('description','Saved historical evidence rendered with Phase 5 reporting.')),'']
    # Long executor guidance is preserved in request.json, not repeated as the
    # scientific dataset narrative. Keep actual profiles and bounded context.
    dataset_lines=sections.get('Dataset description',[])
    if profile and profile.preparation_notes:
        notes=[plain(n) for n in profile.preparation_notes]
        dataset_lines=[line for line in dataset_lines if not (line.startswith('- ') and line[2:] in notes[4:])]
        sections['Dataset description']=dataset_lines
    sections['Scientific objective']=[line for line in sections.get('Scientific objective',[]) if not line.startswith('Agent interpretation:')]
    out+=['## 1. User request and dataset','']+take(['Scientific objective','Dataset description','Identified analytical challenges'])
    if profile and profile.annotation_summary:
        ann=profile.annotation_summary
        out+=['### Evaluation annotation provenance','',plain(ann.get('provenance','Not recorded'))+'. Matched: '+str(ann.get('matched','not recorded'))+'; unmatched: '+str(ann.get('unmatched','not recorded'))+'.', '', 'RNA-derived reference-transfer annotations are provisional and circular for evaluating RNA or joint features. Labels are evaluation metadata and are excluded from unsupervised fitting.','']
    initial=next((h.get('plan') for h in history if h['round']==0 and h.get('plan')),None)
    if initial and len(history)>1:
        from .contracts import AnalysisPlan
        out+=['## 2. Central Planner decisions and module selection','','### Initial Planner record','']+returned_plan(AnalysisPlan.model_validate(initial))
        out+=['The diagram shows the selected executed workflow; the revision record below separately identifies changes from this initial plan.','']
    else:out+=['## 2. Central Planner decisions and module selection','']+returned_plan(plan)
    out+=diagram(directory,plan,results,state)
    out+=['## 3. Preprocessing, methods and model training','']
    if (directory/'input_representation_choices.json').exists():
        choices=read(directory/'input_representation_choices.json')
        out+=['### Input representation decisions','','Final-plan choices below are not observed live Planner decisions when the source is an offline fixture. Full histories, dimensions and count transforms remain in input_representation_choices.json.','']
        for choice in choices['choices']:
            names=', '.join(v['name'] for v in choice['inputs'])
            out+=['- **'+plain(choice['task_id'])+'** ('+choice['execution_status']+'): '+names+'. '+plain(complete_sentences(choice['justification'],1))]
            for opt in choice['count_transforms']:out+=['  Count workflow: '+opt['modality']+', normalization '+opt['normalization']+', feature selection '+opt['feature_selection']+', reduction '+opt['reduction']+'.']
        out+=['']
    out+=take(['Methods and evaluation'])
    if plan:
        out+=table(['Task / origin','Method / inputs','Dependencies'],[(t.task_id+' / '+origin(t.module_id),t.parameters.method+' / '+', '.join(t.input_modalities),', '.join(t.depends_on) or 'source') for t in plan.tasks])
        out+=['### Planned configuration and resources','']+table(['Task','Requested output setting','Applicable parameters','Resource ceiling'],[(t.task_id,*requested_settings(t),f'{t.resources.cpus} CPU / {t.resources.gpu_count} GPU / {t.resources.memory_mb} MB / {t.resources.wall_seconds:g} s') for t in plan.tasks])
    out+=training_facts(plan,results)
    common=comparisons(results,directory)
    if common:
        actual=sections.get('Results from the final analysis',[])
        prefix=actual[:next((i for i,line in enumerate(actual) if line.startswith('### ')),len(actual))]
        # Grouped comparisons replace redundant per-task metric dumps. All values,
        # exact definitions and undefined reasons remain in report_values.json.
        prefix=[line for line in prefix if not line.startswith('![')]
        out+=['## 4. Experimental results','',*prefix,*common,*take(['Per-label validation performance'])]
        for r in results:
            if r.error_code:out+=['**Failed task '+plain(r.task_id)+':** '+plain(r.error_code)+'. '+plain(r.error_message),'']
        out+=['All computed metrics, sample sizes, exact definitions and undefined reasons are in report_values.json. AP denotes average precision; F1 uses threshold0.5. Retrieval recall uses identity-matched paired observations. Silhouette is a sampled training-space diagnostic, not a cell-type validation statistic.','']
    else:out+=['## 4. Experimental results','']+take(['Results from the final analysis','Per-label validation performance'])
    out+=['## 5. Scientific diagnostics and interpretation','']
    # Only unique, hash-verified figures; source-task population and provenance retained.
    images=[];seen=set()
    for r in results:
        from .diagnostics import loss_figures
        loss=[] if any('loss_curves' in a.path for a in r.artifacts) else loss_figures(r.artifacts,directory,prefix=r.task_id+'_')
        for a in r.artifacts+loss:
            if a.kind=='visualization' and a.sha256 not in seen and Path(a.path).is_file() and file_hash(a.path)==a.sha256:
                seen.add(a.sha256);images.append((r,a))
    def priority(pair):
        name=Path(pair[1].path).name
        return (0 if 'bootstrap' in name else 1 if 'loss' in name else 2 if any(x in name for x in ('performance','contingency','marker','curves')) else 3 if 'cluster' in name else 4)
    images=sorted(images,key=priority)[:4]
    existing='\n'.join(out)
    for r,a in images:
        rel=os.path.relpath(a.path,directory)
        if ']('+rel+')' in existing:continue
        creation='Rendered for this report from saved task history' if Path(a.path).parent==directory else 'Saved executed-task figure'
        out+=['!['+plain(r.task_id)+': '+plain(Path(a.path).stem.replace('_',' '))+'; '+plain(a.split)+' population. '+creation+'; interpretation remains subject to scientific review.]('+rel+'){width=75%}','']
    out+=take(['Interpretation'])
    review_section=take(['Scientific review and revisions'])
    review_section=[line for line in review_section if not line.startswith('Round ') and not line.startswith('Per-iteration figure access')]
    out+=['## 6. Central Reviewer decisions and scientific revisions','']+review_fields(directory,history)+review_section
    # Show actual returned revision plans, including changed modules/methods.
    for entry in history:
        if entry['round']==0 or not entry.get('plan'):continue
        from .contracts import AnalysisPlan
        revised=AnalysisPlan.model_validate(entry['plan'])
        out+=['### Revision Planner record','']+returned_plan(revised)
        initial=next((x['plan'] for x in history if x['round']==0),{})
        previous={t.task_id:t.model_dump() for t in AnalysisPlan.model_validate(initial).tasks} if initial else {}
        out+=table(['Revision task','Change relative to initial plan','Method'],[(t.task_id,'unchanged specification' if previous.get(t.task_id)==t.model_dump() else 'added' if t.task_id not in previous else 'modified specification',t.parameters.method) for t in revised.tasks])
    selection=read(directory/'final_selection.json',{})
    out+=['## 7. Final assessment of the autonomous workflow','',
        '**Execution status:** '+plain(state.get('status','not recorded'))+'. **Selected workflow round:** '+str(selection.get('selected_workflow_round',selection.get('selected_round','not recorded')))+'. **Retained model round:** '+str(selection.get('selected_model_round','not separately recorded'))+'.', '',
        '**Scientific review acceptance:** '+str(selection.get('review_accepted',selection.get('scientifically_accepted','not recorded')))+'. **Execution complete:** '+str(selection.get('execution_complete','not separately recorded'))+'. An accepted review with a failed supplementary task remains a partial workflow.','']
    supplement=read(directory/'supplementary_evidence.json',{})
    if supplement:out+=['### Retained supplementary evidence','']+table(['Round','Task','Status','Hash-valid evidence','Relation'],[(v['round'],v['task_id'],v['status'],v['valid_artifacts'],v['relation'].replace('_',' ')) for v in supplement['evidence']])
    extra=[]
    for v in supplement.get('evidence',[]):
        if not v['valid_artifacts'] or v['relation']=='selected_workflow':continue
        for m in v['metrics']:
            if m['name'] in ('silhouette','davies_bouldin','bidirectional_recall_at_1','macro_auprc'):extra.append((v['round'],v['task_id'],m['name'],m['value'],m['split']))
    if extra:out+=['#### Supplementary comparison values','', 'Round-tagged historical comparisons are retained separately; they are not automatically evidence about a changed final model.','']+table(['Round','Task','Metric','Value','Population'],extra)
    out+=['## 8. Limitations and reproducibility','',
        'Validation-guided revision and annotation-informed selection are adaptive development evidence. Cell-level associations are not causal effects or independent donor replication. No new independent-test claim is supported.','']
    latest=next((h['review'] for h in history if h['round']==state.get('selected_round',state.get('revision_count',0))),None)
    limitations=list(profile.unmeasured if profile else [])+list(latest.get('remaining_limitations',[]) if latest else [])
    if not latest and plan:limitations+=list(plan.limitations)
    limitations+=[w for r in results for w in r.warnings if any(k in w.lower() for k in ('undefined','failed','insufficient'))]
    out+=[*['- '+plain(x) for x in dict.fromkeys(limitations)],'']+take(['Reproducibility'])
    exposure=(example or {}).get('test_exposure_note') or next((note.removeprefix('Test exposure: ') for note in request.dataset.analysis_notes if note.startswith('Test exposure: ')),None)
    if exposure:out+=['**Dataset test-exposure disclosure:** '+plain(exposure),'']
    ledger=read(directory/'api_calls.json',{'attempts':[]})
    if ledger['attempts']:
        attempts=ledger['attempts']
        models=lambda field:', '.join(dict.fromkeys(str(x.get(field,'not recorded')) for x in attempts))
        tokens={key:sum(x['usage'][key] for x in attempts if x.get('usage') and x['usage'].get(key) is not None) if any(x.get('usage') and x['usage'].get(key) is not None for x in attempts) else 'not recorded' for key in ('input_tokens','output_tokens')}
        out+=['**Recorded API provenance:** requested model(s) '+plain(models('requested_model'))+'; returned '+plain(models('returned_model'))+'. Effort: '+plain(models('reasoning_effort'))+'. Recorded input/output tokens: '+str(tokens['input_tokens'])+'/'+str(tokens['output_tokens'])+'. Per-attempt status, retries, timing, image access and original available response fields remain in api_calls.json and response artifacts.','']
    save_json(directory/'report_figure_sources.json',[{'task_id':r.task_id,**a.model_dump()} for r,a in images])
    return out
