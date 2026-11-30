"""Scientific narrative and Project2-style PDFs from recorded decisions, without API calls."""
import json,re
from pathlib import Path
from .io_utils import save_json
from .training_status import training_facts,reviewer_contradictions
from .review_evidence import comparison_context
from .report_figures import figures


def read(path,default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def fmt(v):
    if v is None:return 'Not recorded'
    if isinstance(v,bool):return 'Yes' if v else 'No'
    if isinstance(v,float):return f'{v:.4f}' if abs(v)>=.001 or v==0 else f'{v:.2e}'
    return str(v)


def excerpt(text,limit=550):
    text=re.sub(r'\battempt\s+(\d+)\b',lambda m:'Attempt '+str(int(m.group(1))+1),str(text),flags=re.I)
    sentences=re.split(r'(?<=[.!?])\s+',text)
    selected=[]
    for sentence in sentences:
        if selected and len(' '.join(selected+[sentence]))>limit:break
        selected.append(sentence)
    return ' '.join(selected)


def table(headers,rows):
    def cell(v):return fmt(v).replace('|','/').replace('\n',' ')
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(cell(v) for v in row)+' |' for row in rows]


def comparisons(metrics):
    return [(n,m) for n,m in [('Joint linear probe',metrics),('Fusion direct head',metrics.get('trained_fusion_head',{})),
        ('ECG-only direct head',metrics.get('ecg_only_neural_baseline',{})),
        ('ECG-only linear probe',metrics.get('ecg_only_neural_baseline',{}).get('linear_probe',{})),
        ('Demographics-only',metrics.get('demographics_only_baseline',{}))] if m.get('macro_auroc') is not None]


def metric_tables(metrics,objective,labels,include_strict=True):
    if objective=='classification':
        models=comparisons(metrics)
        return table(['Model / protocol','Macro AUROC','Macro F1','Subset accuracy'],[[n]+[m.get(k) for k in ['macro_auroc','macro_f1','accuracy']] for n,m in models])+['']+table(['Model / protocol','Micro AUROC','Micro F1'],[[n,m.get('micro_auroc'),m.get('micro_f1')] for n,m in models])+['']+table(['Model']+labels,[[n]+m.get('auroc_per_label',[None]*len(labels)) for n,m in models])
    if objective=='retrieval':
        lines=[]
        for title,key,baseline_key in [('Strict-pair retrieval','strict','random_baseline'),
                ('Repeated-caption-aware retrieval','equivalent_caption_or_patient','equivalent_random_baseline')]:
            directions=metrics.get(key,{})
            if not directions:continue
            lines += [title+':','']
            rows=[];ranks=[]
            for name,direction in [('Image to text','first_to_second'),('Text to image','second_to_first')]:
                m=directions[direction]
                rows.append([name]+[m.get(f'recall_at_{k}') for k in [1,5,10,50,100]])
                ranks.append([name]+[m.get(k) for k in ['mean_reciprocal_rank','mean_rank','median_rank']])
            average=metrics.get('equivalent_bidirectional',{}) if key!='strict' else {k:metrics.get('bidirectional_'+k) for k in ['mean_reciprocal_rank','mean_rank','median_rank']}
            ranks.append(['Mean across directions']+[average.get(k) for k in ['mean_reciprocal_rank','mean_rank','median_rank']])
            baseline=metrics.get(baseline_key,{})
            if baseline:
                rows.append(['Uniform random']+[baseline.get(f'recall_at_{k}') for k in [1,5,10,50,100]])
                ranks.append(['Uniform random']+[baseline.get(k) for k in ['mean_reciprocal_rank','mean_rank','median_rank']])
            lines+=table(['Direction / baseline','R@1','R@5','R@10','R@50','R@100'],rows)+['']
            lines+=table(['Direction / baseline','MRR','Mean rank','Median rank'],ranks)+['']
            d=directions['first_to_second']
            lines += [f"Each direction uses {d.get('query_count')} queries and {d.get('candidate_count')} candidates. Random median rank describes the first-positive rank distribution; it is not the expected sample median.",'']
        bidirectional=metrics.get('equivalent_bidirectional',{})
        rows=[['Strict pairs']+[metrics.get('bidirectional_'+k) for k in ['recall_at_1','recall_at_5','recall_at_10','recall_at_50','recall_at_100']],
              ['Caption-aware']+[bidirectional.get(k) for k in ['recall_at_1','recall_at_5','recall_at_10','recall_at_50','recall_at_100']]]
        lines+=table(['Bidirectional mean','R@1','R@5','R@10','R@50','R@100'],rows)
        return lines
    return table(['Metric','Value'],[[k,metrics.get(k)] for k in ['silhouette','adjusted_rand_index','occupied_clusters']])


def planner_capability_rows(source,attempts,initial_input):
    """Display only capability facts actually sent in saved planning payloads."""
    payloads=[('Initial Planner',initial_input)]
    for a in attempts:
        payload=read(Path(source)/a['directory']/'revision_planner_input.json',{})
        if payload:payloads.append((f"Revision Planner after Attempt {a['index']+1}",payload))
    rows=[]
    for label,payload in payloads:
        status=payload.get('execution_constraints',{}).get('pretrained_runtime_verification')
        if status is not None:rows.append([label,status.get('status'),', '.join(status.get('verified_policies',[])) or 'None recorded'])
    return rows


def write_scientific_report(directory,request,summary,attempts,selected,final_metrics,reviews,status='complete',error=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    source=Path(read(directory/'report_source.json',{}).get('source_run',str(directory)))
    manifest=read(directory/'run.json',read(source/'run.json',{}));linkage=read(source/'continuation.json',{});context={} if linkage.get('autonomous') else linkage
    chosen=next((a for a in attempts if a['index']==selected),None)
    plan=chosen['plan'] if chosen else {};metrics=chosen.get('validation',{}) if chosen else {}
    diag=chosen.get('diagnostics',{}) if chosen else {}
    attempt=source/chosen['directory'] if chosen else source/'missing'
    history=read(attempt/'history.json',[])
    facts=training_facts(diag,plan,history) if chosen else {}
    save_json(directory/'training_facts.json',facts)
    initial=context.get('original_plan') or (attempts[0]['plan'] if attempts else {})
    initial_input=read(source/'initial_plan_input.json',{})
    if linkage.get('autonomous'):
        initial_input=read(Path(linkage['source_run'])/'initial_plan_input.json',initial_input)
    planner_source='linked live revision; original initial live decision preserved' if linkage.get('autonomous') else 'recovered saved live plan' if initial_input.get('source')=='recovered_live_plan' else 'provided controlled plan; developer-assisted revision' if context else 'provided plan' if initial_input.get('source')=='provided' else 'live LLM' if request.llm_mode=='live' else 'deterministic mock'
    scale='Full official partitions' if chosen and all(diag.get(k)==summary.get('usable_split_counts',{}).get(s) for k,s in [('train_observations','train'),('validation_observations','validation')]) else 'Intermediate/subset experiment'
    title='PTB-XL multimodal cardiovascular classification' if request.dataset=='ptbxl' else 'ROCOv2 bidirectional image-text retrieval'
    name='generated_report_1' if request.dataset=='ptbxl' else 'generated_report_2'
    lines=['# '+title,'',f'Status: **{human_status(status)}**. Retained attempt: **{selected+1 if selected is not None else chr(8212)}**.','',
        '## 1. User request and dataset','',f'Objective: {request.objective}. Modalities: '+', '.join(summary.get('modalities',[]))+'.',
        f'{scale}. Decision mode: {request.llm_mode}; execution policy: {request.execution_policy}; initial Planner source: {planner_source}.','']
    # Long operational instructions remain in request.json rather than dominating the narrative.
    if request.instructions:lines+=['**Scientific user request:** '+request.instructions,'']
    if request.evaluation_mode=='validation' and request.resource_notes.startswith('Additional development verification run'):
        lines+=['**Additional development verification run.** Prior held-out results were already observed in a separate experiment. This run uses training and validation only, supplies no prior test outcomes to the Planner or Reviewer, and is not a new independent held-out confirmation.','']
    capability_rows=planner_capability_rows(source,attempts,initial_input)
    if capability_rows:
        lines+=['Pretrained execution capability metadata actually supplied to planning:','']+table(['Planning stage','Verification status','Verified tuning policies'],capability_rows)+['',
            'Verified pretrained ResNet18 and DistilBERT options are available subject to their registered preprocessing/cache constraints. Availability does not prescribe their selection.','']

    lines+=['Execution constraints (separate from the scientific request):','']+table(['Constraint','Value'],[
        ['Execution policy',request.execution_policy],['Maximum revisions',0 if request.execution_policy=='controlled' else request.max_revisions],
        ['Epoch ceiling / minimum planned',str(request.epochs_cap or 'tier limit')+' / '+str(request.minimum_epochs)],
        ['Per-attempt fitting cap / total run allowance',str(request.attempt_seconds or 'tier limit')+' / '+str(request.training_seconds or 'tier limit')+' seconds'],
        ['Dataset access','Official eligible training/validation pools; no test predictions in development'],
        ['Cache policy',request.cache_policy],['Resources',request.resource_notes or 'See run metadata']])+['']
    if manifest.get('workflow_state'):
        lines+=[f"Terminal workflow state: **{human_status(manifest['workflow_state'])}**. Retained model accepted by Reviewer: **{manifest.get('reviewer_accepted_retained',False)}**.",'']

    counts=summary.get('usable_split_counts',{})
    actual={'train':diag.get('train_observations'),'validation':diag.get('validation_observations'),'test':final_metrics.get('observations') if final_metrics else 0}
    if final_metrics and request.objective=='retrieval':actual['test']=final_metrics.get('strict',{}).get('first_to_second',{}).get('query_count')
    lines+=table(['Partition','Eligible observations','Actually evaluated / fitted'],[[s,counts.get(s),actual[s]] for s in ['train','validation','test']])
    lines+=['',f'Total eligible observations: {sum(counts.values()) if counts else "not recorded"}. Available observations and the actual experimental subsets are distinct.',
        'Validation-only development: no test outcomes were evaluated.' if final_metrics is None else 'Held-out test evaluation followed locked configuration and validation-based selection; these outcomes were not supplied to planning or review.',
        '', '## 2. Planner decision','']
    if chosen:
        lines+=['Initial recorded rationale: '+excerpt(initial.get('rationale','Not recorded.'),450),'']
        rows=[]
        for key,label in [('supervised_fusion','Supervised fusion'),('contrastive','Contrastive learning'),('cross_prediction','Cross-modal prediction')]:
            reasons=[r for r in initial.get('rejected_alternatives',[]) if key.replace('_',' ') in r.lower().replace('_',' ') or key=='supervised_fusion' and 'supervised' in r.lower()]
            structured=initial.get('decision_reasoning') or {}
            alternative=next((r for r in structured.get('alternatives',[]) if r['strategy']==key),None)
            reason=structured.get('strategy',initial.get('rationale')) if initial.get('strategy')==key else alternative['reason'] if alternative else '; '.join(reasons) or 'No strategy-specific reason recorded; no rationale inferred.'
            choice='Selected initially' if initial.get('strategy')==key else ('Feasible alternative' if alternative['feasible'] else 'Technically infeasible') if alternative else 'Not selected initially'
            rows.append([label,choice,excerpt(reason,280)])
        lines+=table(['Candidate strategy','Planner choice','Explicit recorded reason'],rows)+['']
        reasoning=plan.get('decision_reasoning')
        if reasoning:
            lines+=['Retained plan recorded decision details:','']+table(['Decision','Recorded reason'],[[k.replace('_',' '),excerpt(reasoning[k],450)] for k in ['strategy','encoders','fusion_or_alignment','resources','evaluation_and_baselines']])+['']
        if context:lines+=['The final pretrained configuration was supplied through a developer-assisted controlled revision justified by a recovered live Reviewer decision. It was not a new autonomous Planner choice. The earlier lightweight revision proposal was preserved but not executed.','']
        lines+=table(['Configuration','Retained setting'],[
            ['Strategy / loss',plan['strategy']+' / '+plan['loss']],
            ['Encoders','; '.join(e['modality']+': '+e['architecture']+' ('+e['initialization']+', '+e['tuning']+')' for e in plan['encoders'])],
            ['Fusion / alignment',plan['fusion']],['Modality / joint dimension',str(plan['embedding_dim'])+' / '+str(metrics.get('representation',{}).get('dimensions','not recorded'))],
            ['Batch size / learning rate',f"{plan['training']['batch_size']} / {plan['training']['learning_rate']:g}"],
            ['Epoch budget / patience',f"{plan['training']['epochs']} / {plan['training']['patience']}"],
            ['Configured fitting cap',f"{plan['training']['max_seconds']:g} seconds"],
            ['Primary validation metric',plan['evaluation']['primary']]])+['']
    else:lines+=['No complete model was retained. Scientific results remain unavailable.','']
    if chosen:
        lines+=['Selection rules implemented by the executor: within each training attempt, checkpoint selection and early stopping minimize validation objective loss. Across completed attempts, retention maximizes '+('training-fitted joint linear-probe validation macro AUROC' if request.objective=='classification' else 'full-pool strict-pair bidirectional validation Recall@1')+'. Earlier attempts win ties. Planner prose that describes AUROC or Recall@1 as the within-attempt checkpoint criterion does not match execution; the saved training histories and checkpoints follow validation loss.','']
    lines+=['## 3. Preprocessing and dataset inspection','']
    if request.dataset=='ptbxl':
        missing=summary.get('training_statistics',{}).get('missing',{})
        lines+=['Twelve-lead, 100 Hz ECGs use training-fitted per-lead standardization when selected. Demographics use training-fitted median imputation, scaling and missingness indicators; sex is encoded categorically and deidentified ages are flagged. Diagnostic superclasses are five independent binary labels; unassigned-label recordings are excluded.','',
            'Official patient-separated partitions are preserved. Recorded overlap: '+('; '.join(f'{k}: {v}' for k,v in summary.get('split_overlap',{}).items()) or 'not recorded')+'.',
            'Training-partition missingness counts: '+(', '.join(f'{k}: {v}' for k,v in missing.items()) or 'not recorded')+'.',
            'Binary classification uses the fixed 0.5 threshold for F1 and subset accuracy. AUROC uses continuous scores and equally weights defined labels; a class without both outcomes has undefined AUROC. No threshold tuning used test outcomes.','']
    else:
        prep=read(attempt/'preprocessing.json',{});state=prep.get('state',{})
        pretrained=any(e.get('initialization')=='pretrained' for e in plan.get('encoders',[]))
        lines+=[('ImageNet-pretrained ResNet18 uses RGB conversion, bilinear resize of the short edge to 256, center crop 224, and ImageNet mean/std. DistilBERT uses its pinned pretrained WordPiece tokenizer and attention-mask mean pooling, excluding padding and including special tokens.' if pretrained else 'Images are converted to RGB and resized to the recorded resolution. The lightweight text vocabulary is fitted on training captions only; masks exclude padding from mean pooling.'),
            f"Image and text share a {metrics.get('shared_embedding_dim',plan.get('embedding_dim'))}-dimensional retrieval space. The concatenated joint diagnostic representation has {metrics.get('representation',{}).get('dimensions')} dimensions; retrieval compares modality projections directly. L2 normalization precedes cosine similarity. Repeated training captions are multiple positive matches.",
            'Official partitions and image-caption identifiers are preserved. Publication overlap and semantic false negatives limit independence and interpretation. Captions are the only text input; article IDs and concepts are metadata.','']
        if state.get('text_revision'):lines+=['Text model revision: `'+state['text_revision']+'`.','']
        caching=read(attempt/'feature_cache.json',{})
        cache_policy=read(attempt/'cache_decision.json',{})
        if cache_policy:lines+=['Executor cache decision: '+cache_policy.get('reason','not recorded')+'.','']
        lines+=['Frozen-feature caching: '+('enabled; deterministic backbone outputs only, with ID/model/preprocessing identity checks. Trainable projections remain outside the cache.' if caching else 'not used in this saved experiment.') ,'']
        warnings=summary.get('warnings',[])
        if warnings:lines+=['Inspection limitations: '+' '.join(warnings),'']
    lines+=['## 4. Training and evaluation','']
    if chosen:
        lines+=table(['Training fact','Measured / recorded value'],[
            ['Planned / fully completed epochs',f"{facts['planned_epochs']} / {facts['epochs_completed']}"],
            ['Epochs evaluated / best epoch',f"{facts['epochs_evaluated']} / {facts['best_epoch']}"],
            ['Stopping reason',facts['stopping_reason']],['Successful fitting termination',facts['training_completed_successfully']],
            ['Effective fitting cap / actual seconds',f"{facts['fitting_time_limit_seconds']:g} / {facts['training_seconds']:.2f}"],
            ['Time limit reached / exceeded',f"{facts['time_limit_reached']} / {facts['time_limit_exceeded']}"],
            ['Peak GPU allocated / reserved GiB',f"{diag.get('peak_gpu_allocated_bytes',0)/1024**3:.3f} / {diag.get('peak_gpu_reserved_bytes',0)/1024**3:.3f}" if diag.get('peak_gpu_allocated_bytes') else 'Not recorded']])+['',
            'Checkpoint selection minimizes validation loss. Fitting limits are checked before training batches; a started batch, full validation pass and checkpoint write may overrun the nominal cap. Successful time-budget termination does not mean all planned epochs completed.','']
        if facts['facts_source']!='recorded':lines+=['Training facts were reconstructed deterministically from the saved plan, history and diagnostics; original artifacts were not changed.','']
        costs=[['Feature extraction (cache misses)',diag.get('feature_extraction_seconds')],['Cache-call overhead (includes identity/I/O)',diag.get('cache_call_seconds')],['Fitting including per-epoch validation',diag.get('training_seconds')],['Pretrained backbone fine-tuning',diag.get('backbone_fine_tuning_seconds')],['Projection-only fitting',diag.get('projection_fitting_seconds')],['Embedding export / inference',diag.get('embedding_export_seconds')],['Final validation metrics',diag.get('evaluation_seconds')],['Selected-attempt Reviewer',diag.get('reviewer_seconds')],['Initial live planning',manifest.get('timings',{}).get('initial_planner_seconds')],['Elapsed through review, before report',manifest.get('elapsed_seconds')]]
        lines+=['Computational accounting (seconds; fitting/validation components are not additive independent kernels):','']+table(['Component','Seconds'],costs)+['','Final end-to-end and report-generation runtime are recorded in run.json after this report is rendered. Cached projection fitting alone is not the end-to-end cost.','']
        context_values=comparison_context(None,metrics)
        pairs=context_values['matched_comparisons']
        if pairs:
            lines+=['Deterministic matched comparisons; point estimates do not establish causal utility:','']+table(['Protocol / baseline','Observed','Reference','Difference'],[[k,v['observed'],v['reference'],v['difference']] for k,v in pairs.items()])+['']
        lines+=metric_tables(metrics,request.objective,summary.get('label_names',[]),include_strict=not bool(context))+['']
        if request.objective=='classification':
            head=metrics.get('trained_fusion_head',{}).get('macro_auroc');baseline=metrics.get('ecg_only_neural_baseline',{}).get('macro_auroc')
            if head is not None and baseline is not None:lines+=[f'Fusion-minus-ECG direct-head macro AUROC: {head-baseline:+.6f}. This small single-seed difference does not establish incremental utility of demographics. Head-to-head and probe-to-probe comparisons remain separate.','']
        else:
            rows=[]
            for label,m in [('Uniform random',metrics.get('random_baseline',{})),('Original lightweight',context.get('original_validation',{})),('Pretrained, initial projections' if pretrained else 'Random encoders, before training',metrics.get('untrained_baseline',{})),('Pretrained, trained projections' if pretrained else 'Random encoders, trained',metrics)]:
                if not m:continue
                r1=m.get('bidirectional_recall_at_1',m.get('recall_at_1'))
                rows.append([label,r1])
            lines+=table(['Same-pool comparison','Bidirectional R@1'],rows)+['']
            if context.get('original_validation'):
                rows=[]
                for label,m in [('Attempt 1',context['original_validation']),('Attempt 2',metrics)]:
                    for direction,key in [('Image to text','first_to_second'),('Text to image','second_to_first')]:
                        d=m['strict'][key];rows.append([label,direction]+[d[f'recall_at_{k}'] for k in [1,5,10]]+[d['mean_rank'],d['median_rank']])
                lines+=table(['Attempt','Direction','R@1','R@5','R@10','Mean rank','Median rank'],rows)+['']
            lines+=['Retrieval uses all candidates in the designated pool, even when similarity computation is chunked. A larger candidate pool changes task difficulty and random recall. Projection learning is assessed for the selected encoders; this comparison does not isolate the effect of pretraining.','']
            sensitivity=metrics.get('publication_sensitivity',{})
            if sensitivity:lines+=[f"Publication-disjoint sensitivity: {sensitivity.get('status')}; R@1 {fmt(sensitivity.get('bidirectional_recall_at_1'))}. It excludes train/test publications using metadata only and retains one validation image per article. Candidate counts change; this analysis is excluded from model selection and review.",'']
        rows=[]
        for modality,d in metrics.get('modality_representations',{}).items():rows.append([modality,d.get('mean_norm'),d.get('mean_axis_variance'),d.get('near_constant_axes'),d.get('nonfinite')])
        if rows:lines+=table(['Embedding','Mean norm','Mean axis variance','Near-constant axes','Nonfinite values'],rows)+['']
    heldout=read(directory/'held_out_status.json',{})
    if heldout.get('status')=='blocked':lines+=['### Final held-out evaluation','', 'Blocked: '+heldout['reason']+'. No held-out outcomes were evaluated.','']
    if final_metrics is not None:
        if request.evaluation_mode!='final':raise ValueError('Test metrics cannot appear in a validation-only report')
        lines+=['### Final held-out evaluation','']+metric_tables(final_metrics,request.objective,summary.get('label_names',[]))+['']
        final_audit=read(directory/'final_evaluation.json',{})
        if final_audit:lines+=['Held-out inference and evaluation runtime before report rendering: '+fmt(final_audit.get('elapsed_seconds'))+' seconds. Full final-stage and PDF-generation timing is preserved in the final evaluation audit.','']
        test_count=final_metrics.get('observations',final_metrics.get('strict',{}).get('first_to_second',{}).get('candidate_count'))
        lines += [f'Full eligible official held-out test observations: {test_count}. No held-out outcomes were supplied to development decisions.','']
        primary='macro_auroc' if request.objective=='classification' else 'bidirectional_recall_at_1'
        lines+=table(['Primary metric','Validation','Held-out test'],[[primary,metrics.get(primary),final_metrics.get(primary)]])+['',
            'Held-out results are a separate reporting stage after configuration, checkpoints, training-fitted probes, thresholds and protocols were locked. They cannot trigger another model revision.','']
        if request.objective=='retrieval':lines+=['A matched separate trained test baseline is unavailable; no validation baseline is substituted. Same-pool random expectations are reported above.','']
    lines+=['## 5. Figures and diagnostics','']
    figure_records=figures(directory,source,chosen,summary,context,request) if chosen else []
    if linkage.get('autonomous'):
        import shutil
        original=Path(linkage['source_run'])
        for filename,caption in [('validation_recall_curve.png','Original frozen-pretrained model: full-pool validation Recall@K.'),
                ('qualitative_retrieval.png','Original frozen-pretrained model: representative validation image-caption retrieval examples.')]:
            if (original/filename).is_file():
                copied='original_'+filename;shutil.copy2(original/filename,directory/copied)
                figure_records.append((copied,caption))
    if final_metrics and request.objective=='retrieval':
        from .report_figures import recall_curve_figure
        figure_records+=recall_curve_figure(directory,final_metrics,'test')
    if not figure_records:lines+=['Figures unavailable for this incomplete run or missing saved artifacts.','']
    for number,(file,caption) in enumerate(figure_records,1):lines+=[f'![Figure {number}. {caption}]({file})','']
    lines+=['## 6. Reviewer decision and revision history','']
    timeline=[['Dataset inspection','Deterministic executor','Training metadata inspected; official partitions preserved'],
        ['Initial planning','Live LLM' if request.llm_mode=='live' else 'Mock policy',initial.get('strategy','No recorded plan')]]
    if context:
        timeline += [['Attempt 1','Executor','Original lightweight model trained and validated'],
            ['Reviewer recovery','Developer-assisted recovery','Malformed evidence normalized against saved numeric evidence without retraining'],
            ['Revision requested','Recovered live Reviewer',context['review']['decision']],
            ['Controlled revision','Developer-assisted','Frozen ResNet18/DistilBERT supplied as an explicit plan']]
        lines+=['Original recovered Reviewer rationale (excerpts): '+' '.join(excerpt(r,230) for r in context['review'].get('reasons',[])[:2]),'']
    stop=manifest.get('stop_reason')
    handling={'unchanged_revision_rejected':'The proposed revision repeated an existing executable configuration and was rejected; no redundant retraining was performed.',
        'revision_requested_but_budget_or_revision_limit_exhausted':'The Reviewer requested revision, but the configured revision/time allowance was exhausted; the completed checkpoint was retained without claiming Reviewer acceptance.',
        'revision_pending':'A justified revision remains pending; no unexecuted proposal is presented as completed.',
        'controlled_no_revision_permitted':'Controlled benchmark: the recorded Reviewer recommendation is preserved, but the configuration remains fixed and no revision was permitted.',
        'unchanged_revision_rejected':'The next validated executable proposal repeated an already completed configuration, so it was not trained. This duplicate stop does not prove that all supported alternatives were infeasible.',
        'revision_budget_exhausted':'The autonomous revision limit was reached; the best completed validation model is retained without implying scientific acceptance.',
        'runtime_budget_exhausted':'The remaining run allowance was insufficient for another attempt while preserving evaluation/report time.',
        'revision_infeasible':'No executable revised proposal passed the bounded correction; the previous completed model was retained. See revision_pending.json for structured validation feedback.',
        'revision_blocked':'An unresolved execution/API/planning failure blocked further revision; previous completed artifacts remain valid.',
        'review_unresolved':'Review remains unresolved; completed training and validation artifacts were preserved.'}
    if stop:lines+=['Revision handling: '+handling.get(stop,str(stop).replace('_',' '))+ '\n','']
    focused=read(directory/'focused_review.json',{})
    for paragraph in focused.get('report_notes',[]):lines += [paragraph,'']
    planning_failure=manifest.get('recovery',{}).get('revision_planning_error')
    if planning_failure:
        errors=planning_failure.get('feedback',{}).get('errors',[planning_failure.get('message','No executable plan passed validation.')])
        lines+=['**Revision planning stopped after bounded correction:** '+'; '.join(errors)+' No additional training was executed. The retained completed model remains available; this is not evidence that every supported alternative is infeasible.','']
    issues=[]
    selection_name='Training-fitted joint linear-probe macro AUROC' if request.objective=='classification' else 'Full-pool strict-pair bidirectional Recall@1'
    lines += ['Attempt comparison. Selection metric: **'+selection_name+'**; identical validation pool; earlier wins ties.','']
    rows=[]
    for a in attempts:
        encoders='; '.join(e['modality']+': '+e['architecture']+' ('+e['initialization']+', '+e['tuning']+')' for e in a['plan']['encoders'])
        outcome=next((r['assessment']['decision'] for r in reversed(reviews) if r['attempt']==a['index']),'Reviewer assessment unresolved')
        rows.append([a['index']+1,a['plan']['strategy'].replace('_',' ')+'; '+encoders,
            f"Dimension {a['plan']['embedding_dim']}; batch {a['plan']['training']['batch_size']}; learning rate {a['plan']['training']['learning_rate']:g}; epochs {a['plan']['training']['epochs']}",
            a.get('selection_score'),outcome,a['index']==selected])
    lines+=table(['Attempt','Strategy / encoders','Key settings','Selection score','Reviewer','Retained'],rows)+['']
    if linkage.get('autonomous'):
        proposal=read(Path(linkage['recovery'])/'proposed_revision.json',{})
        lines+=['Saved autonomous revision Planner rationale: '+proposal.get('rationale','Not recorded.'),'',
            'The revision is a fresh fit from pretrained weights. It combines partial backbone tuning with a projection learning-rate change; this comparison cannot isolate the effect of tuning alone. Backbone outputs change, so frozen-feature caching is disabled.','']
        for a in attempts:
            folder=source/a['directory'];p=a['plan'];d=a.get('diagnostics',{});h=read(folder/'history.json',[])
            lines+=[f"Attempt {a['index']+1} configuration and computational accounting:",'']
            lines+=table(['Setting','Value'],[
                ['Encoder tuning','; '.join(e['architecture']+': '+e['tuning'] for e in p['encoders'])],
                ['Projection / backbone learning rate',f"{p['training']['learning_rate']:g} / {p['training'].get('backbone_learning_rate')}"],
                ['Embedding dimension / batch',f"{p['embedding_dim']} / {p['training']['batch_size']}"],
                ['Epoch ceiling / patience',f"{p['training']['epochs']} / {p['training']['patience']}"],
                ['Configured fit ceiling (seconds)',p['training']['max_seconds']],
                ['Completed epochs / best epoch',f"{d.get('epochs_completed')} / {d.get('best_epoch')}"],
                ['Stopping reason',human_status(d.get('stopping_reason','not recorded'))],
                ['Fitting / feature extraction (seconds)',f"{fmt(d.get('training_seconds'))} / {fmt(d.get('feature_extraction_seconds'))}"]])+['']
            if h:
                lines+=table(['Epoch','Training loss','Validation loss','Complete epoch'],
                    [[r['epoch'],r.get('train_loss'),r.get('validation_loss'),r.get('epoch_complete')] for r in h])+['']
            if a.get('status')=='complete':
                lines+=[f"Attempt {a['index']+1} matched full-pool validation:",'']+metric_tables(a['validation'],request.objective,summary.get('label_names',[]))+['']
        lines += [f"Global revisions consumed: {manifest.get('revisions_consumed')}; remaining: {manifest.get('revisions_remaining')}. A further revise decision preserves the remaining budget and requires a user decision before another fit.",'']
    from .review_packet import interpretation_warnings
    for a in attempts:
        item=next((r for r in reversed(reviews) if r['attempt']==a['index']),None)
        failure=read(source/a['directory']/'review_failure.json',{})
        if item is None:
            lines += [f"Attempt {a['index']+1}: **Reviewer assessment unresolved**. Completed training and validation are preserved; bounded response validation did not succeed.",'']
            continue
        review=item['assessment'];local_facts=training_facts(a.get('diagnostics',{}),a['plan'],read(source/a['directory']/'history.json',[]))
        warnings=interpretation_warnings(review)+item.get('review_audit',{}).get('warnings',[])
        if any(e['architecture']=='resnet18' and e['initialization']=='pretrained' for e in a['plan']['encoders']):
            for index,claim in enumerate(review.get('interpretations',[])):
                if claim['kind']=='proposed_experiment' and re.search(r'augment',claim['statement'],re.I) and not re.search(r'unsupported|unavailable|without augmentation|cnn2d|alternative.*encoder',claim['statement'],re.I):
                    warnings.append({'field':f'interpretations.{index}','action':'omit_from_scientific_summary','reason':'Augmentation is not implemented for the selected pretrained adapter.'})
        found=reviewer_contradictions(review,local_facts)
        recovered=item.get('mode')=='live_recovered'
        lines += [f"Attempt {a['index']+1} Reviewer decision: **{review['decision']}**. "+('Recovered from saved validation evidence without retraining.' if recovered else 'Original live assessment; raw response preserved.'),'']
        if failure:lines+=['The preceding review failed bounded evidence validation. This recovered event is recorded separately; the failed responses remain unchanged.','']
        # Original reports contained a false F1 improvement statement. Do not re-publish it as fact.
        def safe_text(text):
            if reviewer_contradictions({'explanation':text},local_facts):return False
            if 'training error' in text.lower() and local_facts.get('training_completed_successfully'):return False
            if re.search(r'(?:improv\w*|surpass\w*|outperform\w*).*(?:F1|F.?score)|(?:F1|F.?score).*(?:improv|surpass|outperform)',text,re.I):
                pairs=comparison_context(None,a.get('validation',{}))['matched_comparisons']
                if any(k.endswith('_f1') and v['difference']<0 for k,v in pairs.items()):return False
            return True
        for key in ['execution_validity','useful_learning','incremental_multimodal_benefit','experimental_adequacy']:
            if review.get(key):
                text=review[key]['explanation']
                if safe_text(text):lines += ['- '+key.replace('_',' ').capitalize()+': **'+review[key]['verdict']+'**. '+text]
                else:issues.append({'attempt':a['index'],'field':key,'action':'omitted materially inaccurate original statement'})
        lines+=['']
        safe=[text for text in review.get('reasons',[]) if safe_text(text)]
        lines+=['AI interpretation: '+' '.join(excerpt(text,350) for text in safe[:2]),'']
        if review.get('interpretations'):
            excluded={int(w['field'].split('.')[-1]) for w in warnings if w['field'].startswith('interpretations.')}
            claims=[[c['kind'].replace('_',' '),excerpt(c['statement'],350)] for i,c in enumerate(review['interpretations']) if i not in excluded and safe_text(c['statement'])]
            if claims:lines+=table(['Claim type','Recorded interpretation'],claims)+['']
        if warnings:lines+=['Interpretation/feasibility warning: unsupported statements or inapplicable recommendations are omitted from the scientific summary; the original response remains in the audit.','']
        if review.get('recommendations'):
            excluded_recs={int(w['field'].split('.')[-1]) for w in warnings if w['field'].startswith('recommendations.')}
            lines+=['Recommendations (not completed actions): '+'; '.join(excerpt(r,260) for i,r in enumerate(review['recommendations']) if i not in excluded_recs) ,'']
        if review.get('limitations'):
            limitations=[]
            for statement in review['limitations']:
                missing_label_claim=re.search(r'(?:does not provide|not supplied|unavailable|missing).*(?:label-wise|per-label).*AUROC',statement,re.I)
                if missing_label_claim and a.get('validation',{}).get('auroc_per_label'):
                    issues.append({'attempt':a['index'],'field':'limitations','action':'qualified an input-packet coverage limitation; label-wise AUROC exists in saved metrics'})
                    limitations.append('The compact Reviewer packet omits label-wise AUROC; the saved metrics and verified report table contain these values. This is an input-coverage limitation, not a missing experiment.')
                else:limitations.append(excerpt(statement,1000))
            lines+=['Limitations: '+'; '.join(limitations),'']
    if issues:lines+=['Factual correction: inaccurate statements in original reviews were omitted. Verified matched AUROC and F1 comparisons above take precedence; original responses and decisions remain in the audit.','']
    timeline=recorded_timeline(source,directory,attempts,reviews,selected,manifest)
    lines+=table(['Event','Actor / source','Recorded outcome'],timeline)+['']
    save_json(directory/'decision_timeline.json',timeline);save_json(directory/'review_consistency_audit.json',issues)
    lines+=['## 7. Downstream Use Recommendations','',
        'The following is a deterministic, task-specific evidence summary, not a new Reviewer assessment. Untested uses are not inferred.','']
    if request.objective=='classification':
        rows=[['Exploratory analysis','Limited','Learned embeddings and diagnostic comparisons are available; PCA is descriptive.'],
            ['Diagnostic classification research','Limited','Validation discrimination is measured; external generalization and incremental demographic utility remain unestablished.'],
            ['Cross-modal retrieval','Not evaluated','No retrieval experiment supports this application.']]
    elif request.objective=='retrieval':
        rows=[['Exploratory analysis','Limited','Validation image-text alignment and failure cases can be inspected.'],
            ['Cross-modal retrieval research','Limited','Retrieval metrics are measured on this candidate pool; low absolute recall, publication overlap and semantic false negatives limit use.'],
            ['Diagnostic classification','Not evaluated','Retrieval training does not establish diagnostic prediction performance.']]
    else:rows=[['Exploratory clustering','Limited','Clustering diagnostics are available; no application validity is established.']]
    rows.append(['Clinical deployment','Not established','No clinical validation, prospective assessment or external deployment evaluation.'])
    lines+=table(['Downstream use','Suitability','Supporting evidence'],rows)+['','## 8. Final assessment and reproducibility','']
    if metrics.get('bidirectional_recall_at_1') is not None:lines+=[f"Strict validation bidirectional R@1 is {fmt(metrics['bidirectional_recall_at_1'])}. Relative improvement over a weak baseline does not establish strong semantic or clinical alignment.",'']
    if request.objective=='classification' and chosen:
        lines += [f"The retained {plan['strategy'].replace('_',' ')} representation achieved validation joint linear-probe macro AUROC {fmt(metrics.get('macro_auroc'))}. Validation demographics-only macro AUROC was {fmt(metrics.get('demographics_only_baseline',{}).get('macro_auroc'))}. Single-seed discrimination differences do not establish incremental demographic utility.",'']
        for split,values in [('Validation',metrics),('Held-out test',final_metrics)]:
            if values is None:continue
            head=values.get('trained_fusion_head',{});ecg=values.get('ecg_only_neural_baseline',{})
            probe=ecg.get('linear_probe',{})
            entries=[]
            for label,left,right in [('direct heads',head.get('macro_f1'),ecg.get('macro_f1')),
                                      ('linear probes',values.get('macro_f1'),probe.get('macro_f1'))]:
                if left is not None and right is not None:
                    entries.append(f'{label}: multimodal {left:.6f} versus ECG-only {right:.6f} (difference {left-right:+.6f})')
            if entries:lines += [split+' macro F1 at the fixed 0.5 threshold — '+'; '.join(entries)+'. These are matched point comparisons; the small probe difference is not evidence of a reliable benefit.','']
        later=[a for a in attempts if a['index']>selected and a.get('selection_score') is not None]
        if later:lines+=['The later completed revision did not improve the common validation-selection metric; the earlier stronger attempt was retained.','']
    if request.objective=='retrieval' and chosen:
        lines += [f"The retained {plan['strategy'].replace('_',' ')} image-text model exceeded uniform random R@1 ({fmt(metrics.get('random_baseline',{}).get('recall_at_1'))}) and initialized neural R@1 ({fmt(metrics.get('untrained_baseline',{}).get('bidirectional_recall_at_1'))}), while absolute retrieval remains limited. Full-pool strict and caption-equivalent metrics are preserved; publication overlap and semantic false negatives limit interpretation.",'']
        if len(attempts)==1:lines+=['No completed training revision is available for comparison.','']
    if manifest.get('workflow_state')=='revision_pending':lines+=['A scientifically requested revision is pending; this report describes current saved evidence and does not present the workflow as finished.','']
    lines+=['Technical execution, representation usefulness, experimental adequacy and clinical validity are separate claims. A single seed, bounded training, and the available validation population limit generalization. Additional tuning must remain independent of held-out test outcomes.','',
        f"Random seed: {request.seed}. "+('Model selection and all development Planner/Reviewer decisions used training and validation evidence only. After development terminated, the retained configuration, checkpoints, baseline protocol, training-fitted preprocessing and classification thresholds were locked. The full held-out test partition was then evaluated once in a separate stage. Test results are reported here but did not guide model selection or revision.' if final_metrics is not None else 'Validation-only model selection; no held-out outcomes evaluated.'),
        'Software versions: '+('; '.join(f'{k} {v}' for k,v in manifest.get('packages',{}).items() if v) or 'not recorded')+'.',
        'Full provenance, plans, preprocessing, raw Reviewer responses, histories, embeddings and metrics are preserved separately in the source run. Regeneration provenance and scientific facts are recorded alongside this report; long paths and machine-readable dictionaries are omitted from the narrative.','']
    if context:lines+=['Recovery and subsequent training are distinct audited events; original artifacts were not overwritten.','']
    from .llm_config import recorded_calls
    llm_rows=[]
    llm_origins=([(source,'Original experiment')] if source!=directory else [])+[(directory,'Current assessment')]
    if linkage.get('autonomous'):
        llm_origins=[(Path(linkage['source_run']),'Original experiment'),(Path(linkage['recovery']),'Recovered assessment and revision planning')]+llm_origins
    for origin,label in llm_origins:
        for call in recorded_calls(origin/'api_calls.jsonl'):
            if not call.get('parsed'):continue
            row=[label,call.get('stage') or call['role'],call.get('returned_model') or 'Not reported',call.get('returned_reasoning_effort') or call.get('reasoning_effort') or 'Not requested / not recorded']
            if row not in llm_rows:llm_rows.append(row)
    if llm_rows:lines+=['Actual LLM execution (from API receipts; original decisions are not relabeled):','']+table(['Evidence source','Module / stage','Returned model','Reasoning effort'],llm_rows)+['']
    if error:lines+=['Failure category: '+error+'. Completed artifacts are preserved.','']
    save_json(directory/'report_values.json',{'source_run':str(source),'selected_attempt':selected,'facts':facts,
        'validation_metrics':metrics,'final_metrics':final_metrics,'figures':[n for n,c in figure_records],
        'test_metrics_supplied_to_report':final_metrics is not None})
    markdown=directory/(name+'.md');markdown.write_text('\n'.join(lines)+'\n')
    from .pdf_layout import export_pdf
    export_pdf(markdown)
    return name


def human_status(value):
    return {'review_unresolved':'Reviewer assessment unresolved','revision_pending':'Model revision pending',
        'completed_with_limitations':'Development assessment completed with limitations','retained_model_accepted':'Retained model accepted by Reviewer',
        'revision_budget_exhausted':'Revision budget exhausted','runtime_budget_exhausted':'Execution budget exhausted',
        'revision_infeasible':'No feasible revision after bounded correction','no_distinct_feasible_revision':'Repeated executable proposal; revision not run',
        'complete':'Workflow completed','partial':'Workflow partially completed','early_stopping':'Early stopping',
        'time_budget':'Fitting time budget reached'}.get(value,str(value).replace('_',' ').capitalize())


def recorded_timeline(source,directory,attempts,reviews,selected,manifest):
    """Recorded API timestamps and artifact completion times; no invented start times."""
    from datetime import datetime
    events=[]
    def artifact(path,event,actor,outcome):
        if path.is_file():events.append((path.stat().st_mtime,event,actor,outcome))
    artifact(source/'dataset_summary.json','Dataset inspection','Executor','Official partitions inspected')
    for a in attempts:
        folder=source/a['directory'];number=a['index']+1
        artifact(folder/'training.json',f'Attempt {number} training','Executor','Saved training metadata; '+human_status(a.get('diagnostics',{}).get('stopping_reason','recorded')))
        artifact(folder/'validation_metrics.json',f'Attempt {number} validation','Evaluator','Saved validation metrics')
        artifact(folder/'review_failure.json',f'Attempt {number} review failure','Validator','Bounded Reviewer validation unresolved; model preserved')
        artifact(folder/'review.json',f'Attempt {number} review validation','Validator (saved Reviewer decision)',next((r['assessment']['decision'] for r in reviews if r['attempt']==a['index']),'Assessment artifact recorded'))
    linkage=read(source/'continuation.json',{})
    origins=([Path(linkage['source_run']),Path(linkage['recovery'])] if linkage.get('autonomous') else [])+[source,directory]
    for origin in dict.fromkeys(origins):
        path=origin/'api_calls.jsonl'
        if not path.exists():continue
        calls=[json.loads(line) for line in path.read_text().splitlines()]
        counters={}
        for index,call in enumerate(calls):
            stamp=datetime.fromisoformat(call['time_utc']).timestamp()
            role=call.get('role','API');stage=call.get('stage') or role
            payload=read(origin/call.get('input_artifact','missing'),{})
            correction=bool(payload.get('validation_feedback')) if role=='planner' else bool(payload.get('correction'))
            key=(role,stage)
            if not correction:counters[key]=counters.get(key,0)+1
            number=counters.get(key,1)
            if role=='planner':
                label='Initial Planner' if stage=='initial_planner' else f'Revision Planner proposal {number}'
                event=label+(' API correction' if correction else ' API response')
            else:event=f'Review {number} API '+('correction' if correction else 'response')
            outcome='Structured correction returned; validation recorded separately' if correction else 'Structured response; validation recorded separately'
            if not call.get('parsed'):outcome='API/structured-response failure; not an accepted decision'
            if index+1<len(calls) and calls[index+1].get('role')==role:
                next_payload=read(origin/calls[index+1].get('input_artifact','missing'),{})
                feedback=next_payload.get('validation_feedback') if role=='planner' else next_payload.get('correction')
                if feedback:outcome='Response failed '+('structured-output' if not call.get('parsed') else 'plan' if role=='planner' else 'evidence/scientific')+' validation; one bounded correction requested'
            if origin!=source:event='Recovered '+event
            events.append((stamp,event,'Live '+role,outcome))
    recovery=read(directory/'recovery.json',{})
    if recovery.get('stages',{}).get('review')=='complete':
        artifact(directory/'review.json','Recovered assessment','Live Reviewer',recovery.get('decision','Recorded'))
    events.sort(key=lambda event:event[0])
    rows=[[event,actor,outcome] for _,event,actor,outcome in events]
    focused=read(directory/'focused_review.json',{})
    if focused.get('duplicate_attempt') is not None:
        rows.append(['Revision proposal duplicate check','Deterministic validator',f"Repeated Attempt {focused['duplicate_attempt']+1}; no further training or acceptance. One training revision remained unused."])
    rows += [['Model retention','Deterministic selection',f'Attempt {selected+1}; common validation metric'],['Workflow state','Orchestrator',human_status(manifest.get('workflow_state',manifest.get('status','recorded')))]]
    return rows
