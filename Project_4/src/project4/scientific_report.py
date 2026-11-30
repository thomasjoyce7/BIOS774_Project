"""Concise scientific presentation; all numbers come from saved typed results."""
import json,os,re
from pathlib import Path
from .io import file_hash,save_json
from .report_document import table,diagram,origin,requested_settings,training_facts


from .report_narrative import complete_sentences, human_name, ReportTables, ResponseExcerpts, markdown_text, scientific_workflow


def narrative(value,sentences=None):
    return markdown_text(complete_sentences(value,sentences))


def task_label(value):
    return human_name(value)


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def verified(a):
    return Path(a.path).is_file() and file_hash(a.path)==a.sha256


def failed_planning_report(directory,request,profile,state,lines,table,quotes):
    """Render actual pre-execution failure evidence without invented analyses."""
    from .reporting import plain
    lines=[s.replace('All predictive preprocessing and fitting use training rows; test outcomes are excluded.',
                     'The configured protocol requires training-only fitting; no analytical fitting was executed.') for s in lines]
    lines+=['**Experiment failed before analytical execution. No scientific results were produced.**','',
            '# 2. Planning failure and stopping reason','',
            '**Recorded error:** '+plain(state.get('error_code','not recorded'))+'. No validated workflow is available.','']
    calls=read(directory/'api_calls.json',{'attempts':[]})['attempts']
    if calls:
        lines+=table(['Attempt','Role','Provider status / stopping reason','Output ceiling','Provider total tokens'],[
            [c.get('attempt'),c.get('role'),str(c.get('response_status') or c.get('error_code') or c.get('status'))+
             ('; '+c['incomplete_reason'] if c.get('incomplete_reason') else ''),c.get('max_output_tokens'),
             (c.get('usage') or {}).get('total_tokens')] for c in calls],caption='Actual API attempts and stopping evidence')
    else:
        lines+=['No API attempt was recorded.','']
    inputs=sum((c.get('usage') or {}).get('input_tokens',0) for c in calls)
    outputs=sum((c.get('usage') or {}).get('output_tokens',0) for c in calls)
    lines+=[f'Known provider usage: {inputs:,} input and {outputs:,} output tokens. Reasoning is included in output, not added again. Unknown usage is not represented as zero-cost transport.','',
            '# 3. Scientific evidence available','',
            'No analytical method or input representation was validated for execution. No preprocessing, model fitting, clustering, retrieval, annotation probe, scientific review or scientific revision was completed. No scientific performance, workflow diagram or biological conclusion can be reported for this failed experiment.','']
    if profile and profile.annotation_summary:
        a=profile.annotation_summary
        lines+=[f"Provisional evaluation annotations were available for {a.get('matched','unrecorded')} matched cells. Label availability does not establish that annotation evaluation was performed. There are no cell-type precision, recall or F1 results from this experiment.",'',
                'RNA-derived reference-transfer labels are not independent biological ground truth and can favor RNA-associated representations. Any future annotation-based selection would be adaptive development validation, not independent confirmation.','']
        lines += [narrative(n) for n in request.dataset.analysis_notes if 'donor' in n.lower()]+['']
    lines+=['# 4. Reproducibility and next action','',
            'The request, inspection when available, original visible API responses, attempt/usage receipts and final-selection record remain in the run directory. Failed or incomplete structured output is not a valid analytical plan. This deterministic failure report makes no API calls and fits no model.','',
            'The affected experiment stopped. A new full experiment requires separate authorization; no automatic restart or substitution of historical scientific results is performed.','']
    quotes.save()
    save_json(directory/'report_tables.json',table.records)
    save_json(directory/'report_figure_sources.json',[])
    save_json(directory/'scientific_report_supplement.json',{'plan':None,'history':[],'state':state,'failure_report':True,'api_attempts':calls})
    return lines


def scientific_compose(directory,request,profile,plan,results,history,state,old_lines):
    if plan is not None and read(Path(directory)/'report_presentation.json',{}).get('publication_style'):
        from .publication_report import compose
        return compose(directory,request,profile,plan,results,history,state)
    from .reporting import plain
    table=ReportTables();quotes=ResponseExcerpts(directory,state)
    selection=read(directory/'final_selection.json',{})
    selected=state.get('selected_round',state.get('revision_count',0))
    latest=next((h['review'] for h in history if h['round']==selected),None)
    title=(profile.dataset_id if profile else request.dataset.dataset_id).replace('_',' ')
    lines=['# 1. Scientific objective and dataset','', '**'+plain(title)+'**','',
        '**Execution:** '+plain(state.get('status','not recorded'))+'. **Scientific decision:** '+plain(latest['decision'] if latest else 'not reviewed')+'.','',plain(request.scientific_objective),'']
    presentation=read(directory/'report_presentation.json',{})
    has_annotation_probes=bool(plan and any(t.parameters.method=='annotation_probe' for t in plan.tasks))
    report_title=presentation.get('title') or request.report_title or 'Scientific Analysis'
    display=request.dataset.display_name or request.dataset.dataset_id.replace('_',' ')
    if display.casefold() not in report_title.casefold():report_title=display+': '+report_title
    if report_title:
        lines=['---','title: '+json.dumps(report_title,ensure_ascii=False),'date: ""','---','']+lines[:2]+lines[4:]
    if presentation.get('execution_notice'):
        lines+=['**Offline execution verification:** '+plain(presentation['execution_notice']),'']
    if profile:
        lines+=table(['Partition','Observations'],list(profile.split_counts.items()))
        lines+=table(['Modality','Input dimensions','Format'],[(m.name,m.feature_count,m.format) for m in profile.modalities])
        lines+=['**Outcomes:** '+plain(profile.target_type)+'; '+plain(', '.join(profile.target_names) or 'no supervised target')+'.','',
            ('Group-disjoint partitions were verified.' if profile.grouping.get('measured') else 'No measured grouping variable was supplied.')+' All predictive preprocessing and fitting use training rows; test outcomes are excluded.','']
        if profile.annotation_summary:
            a=profile.annotation_summary
            lines+=['**Evaluation annotation provenance:** '+plain(a.get('provenance','Not recorded'))+f". Matched: {a.get('matched','not recorded')}; unmatched: {a.get('unmatched','not recorded')}.",
                'RNA-derived reference labels are provisional evaluation metadata, excluded from unsupervised fitting; agreement is not independent biological validation.','']
    if plan is None and state.get('status')=='failed':
        return failed_planning_report(directory,request,profile,state,lines,table,quotes)
    if profile and profile.annotation_summary:
        lines += [('Predictive transforms use training data. Annotation probes fit a separate classifier on frozen features; they do not supervise the encoder. Clustering geometry and annotation-probe performance answer different questions.' if has_annotation_probes else
                   'Unsupervised fitting excludes annotation labels. Any recorded cluster–annotation agreement evaluates geometric partitions against provisional reference labels; it is not cell-type classification performance.'),'']
    else:
        lines+=['Predictive transforms and models use training data; model comparisons use the recorded validation population. Checkpoint selection can make validation an adaptive development estimate.','']
    if any('checkpoint selection uses validation' in w.lower() for r in results for w in r.warnings):lines+=['Actual evaluation: validation informed checkpoint selection. These metrics are adaptive development evidence.','']
    if profile and profile.auxiliary_annotation_summary:
        lines+=['**Auxiliary annotations (evaluation only):** '+plain(profile.auxiliary_annotation_summary.get('provenance',''))+'. Multilabel concepts are excluded from encoder features and targets.','']
    challenges=list(dict.fromkeys((profile.challenges if profile else [])+(plan.analytical_challenges if plan else [])))
    lines+=['**Major analytical challenges:**','',*['- '+narrative(x,1) for x in challenges[:6]],'']
    lines+=['# 2. Agent planning and integrated workflow','']
    if plan:
        lines+=['**Planning source:** '+plain(state.get('planner_source','not recorded'))+'. **Mode:** '+request.orchestration.mode+'.','',

            ('**Objective coverage (selected complete Planner sentences):** ' if presentation.get('objective_coverage_sentences') else '**Objective coverage:** ')+narrative(plan.objective_coverage,presentation.get('objective_coverage_sentences')),'']
        initial=next((h.get('plan') for h in history if h['round']==0 and h.get('plan')),None)
        lines+=['**Initial Planner record:**',''] if initial else []
        lines+=quotes.emit('Central Planner',0 if initial else selected,('method_justification',),initial['method_justification'] if initial else plan.method_justification,sentences=2)
        rows=[]
        for number in (1,2,3,4):
            decisions=[d for d in plan.module_decisions if origin(d.module_id)==f'Project {number}']
            used=[t for t in plan.tasks if origin(t.module_id)==f'Project {number}']
            capability={1:'Dimension reduction / EDA',2:'Generation / imputation',3:'Multimodal learning',4:'General analytical methods'}[number]
            explanation=' '.join(human_name(d.module_id)+': '+complete_sentences(d.justification,1) for d in decisions if d.disposition=='selected')
            if not explanation:explanation=' '.join(complete_sentences(d.justification,1) for d in decisions[:2]) or 'No recorded module decision.'
            rows.append((f'Project {number}: {capability}',', '.join(dict.fromkeys(human_name(t.parameters.method) for t in used)) or ', '.join(dict.fromkeys(d.disposition for d in decisions)) or 'not recorded',explanation))
        lines+=table(['Capability origin','Selected methods / disposition','Recorded scientific rationale'],rows)
        hierarchy=read(directory/f'hierarchy_round_{selected:02d}.json',{})
        if hierarchy:
            lines+=['**Delegated decisions:** central strategy sets dependencies and evaluation; compatibility specialist planners select executable parameters.','']
            lines+=table(['Specialist','Task','Selected method','Decision reused'],[(r['planner'],r['task_id'].replace('_',' '),r['response']['parameters']['method'],r['reused']) for r in hierarchy['specialists']])
        else:lines+=['No module-specific live planning was recorded for this experiment.','']
        for record in (hierarchy or {}).get('specialists',[]):
            response=record.get('response',{})
            fixture=(hierarchy or {}).get('source')!='live'
            lines+=['**Delegated task:** '+narrative(record.get('delegation',{}).get('objective','Not recorded.')),'']
            lines+=quotes.emit(record['planner']+' compatibility Planner',selected,('rationale',),response.get('rationale',''),receipt=record.get('receipt') or {},fixture=fixture)
            if response.get('alternatives'):lines+=['**Recorded alternatives:** '+narrative(' '.join(response['alternatives'])),'']
            if response.get('limitations'):lines+=['**Recorded specialist limitations:** '+narrative(' '.join(response['limitations'])),'']
    lines+=['# 3. Executed workflow','', 'The graph shows actual task dependencies, project origins and execution statuses. Revision records distinguish initial and retained analyses.','']
    lines+=scientific_workflow(directory,plan,results,state,read(directory/f"hierarchy_round_{selected:02d}.json",{}))
    lines+=['# 4. Analytical methods and evaluation','']
    if plan:
        lines+=['Planned evaluation (planner intent; actual evidence takes precedence): '+narrative(plan.evaluation_strategy),'']
        lines+=table(['Analysis','Method and inputs','Scientific settings'],[(task_label(t.task_id),human_name(t.parameters.method)+'; '+', '.join(t.input_modalities),'; '.join(requested_settings(t))) for t in plan.tasks])
        if any(t.parameters.count_transforms for t in plan.tasks):lines+=['**Input representation decisions:** typed count transformations below describe the selected workflow.'+(' Offline choices are not observed live Planner decisions.' if state.get('planner_source') not in ('live_openai','recorded_live_openai_replay') else ''),'']
        for t in plan.tasks:
            for p in t.parameters.count_transforms:
                lines+=['- **'+plain(p.modality)+':** '+p.normalization+' normalization; '+p.feature_selection+f' selection (up to {p.n_features} features); reduction '+p.reduction+f' ({p.n_components} requested coordinates); '+p.feature_scaling+' feature scaling; depth policy '+p.depth_policy+'.']
        from .report_document import read as read_fact
        fit_rows=[]
        for result in results:
            task=next((t for t in plan.tasks if t.task_id==result.task_id),None)
            for a in result.artifacts:
                if Path(a.path).name=='training.json' and verified(a):
                    fact=read_fact(Path(a.path),{})
                    fit_rows.append((task_label(result.task_id),task.parameters.epochs if task else 'not recorded',fact.get('epochs_completed',fact.get('epochs_ran','not recorded')),fact.get('best_epoch','not recorded'),fact.get('training_seconds','not recorded'),fact.get('stopping_reason','not recorded')))
        if fit_rows:lines+=table(['Analysis','Planned epochs','Completed','Best epoch','Fit seconds','Stopping reason'],fit_rows)
    lines+=['','# 5. Main quantitative results','']
    lookup={}
    for r in results:
        values={m.name:m for m in r.metrics}
        for m in r.metrics:
            if m.name.startswith('joint_probe/'):
                values.setdefault(m.name.removeprefix('joint_probe/'),m)
        lookup[r.task_id]=values
    families=[['macro_auroc','macro_auprc','macro_f1'],['bidirectional_recall_at_1','bidirectional_recall_at_5','bidirectional_recall_at_10'],['silhouette','seed_stability_mean_ari','largest_cluster_fraction'],['annotation_probe_accuracy','annotation_probe_balanced_accuracy','annotation_probe_macro_f1']]
    shown_tasks=set()
    families.append(['explained_variance_ratio_sum','trustworthiness','continuity'])
    for names in families:
        names=[n for n in names if any(n in v for v in lookup.values())]
        if not names:continue
        rows=[]
        for r in results:
            v=lookup[r.task_id]
            if not any(n in v for n in names):continue
            shown_tasks.add(r.task_id)
            populations={(v[n].split,v[n].n) for n in names if n in v}
            varied=len(populations)>1
            cells=[(f'{v[n].value:.4f}' if v[n].value is not None else 'undefined')+(f' (N={v[n].n})' if varied else '') if n in v else 'not recorded' for n in names]
            population=', '.join(sorted({split for split,n in populations}))+'; N per metric' if varied else next(f'{v[n].split}, N={v[n].n}' for n in names if n in v)
            rows.append([task_label(r.task_id)+(' (joint probe)' if any(v[n].name.startswith('joint_probe/') for n in names if n in v) else '')]+cells+[population])
        lines+=table(['Analysis']+[n.replace('annotation_probe_','').replace('bidirectional_','').replace('_',' ') for n in names]+['Population'],rows)
    duplicate_fidelity={t.task_id for t in plan.tasks if t.module_id=='statistics' and t.parameters.method=='synthetic_fidelity' and t.depends_on and next((r.status for r in results if r.task_id==t.task_id),None)=='succeeded'} if plan else set()
    for r in results:
        if r.task_id not in duplicate_fidelity and r.task_id not in set(presentation.get('omit_main_metric_tasks',[])) and not (presentation.get('compact_generation_tables',True) and r.module_id.startswith('project2_')) and r.task_id not in shown_tasks and r.metrics and not any(a.kind=='prediction_evaluation' for a in r.artifacts) and r.module_id!='preprocessing':
            lines+=[' '.join(dict.fromkeys(plain(m.definition) for m in r.metrics[:12])),'']
            lines+=['**'+plain(r.task_id).replace('_',' ')+'**','']+table(['Metric','Value','Population','N'],[(m.name,m.value if m.value is not None else 'undefined',m.split,m.n) for m in r.metrics[:12]])
    for r in results:
        if r.task_id not in duplicate_fidelity and r.task_id not in set(presentation.get('omit_main_metric_tasks',[])) and (r.module_id.startswith('project2_') or any(a.kind=='synthetic_fidelity' for a in r.artifacts)):
            pooled=any(m.name.startswith('pooled_imputation/') for m in r.metrics)
            if pooled:
                prefix='pooled_imputation/per_variable/'
                by_variable={}
                for m in r.metrics:
                    if m.name.startswith(prefix):
                        variable,endpoint=m.name[len(prefix):].rsplit('/',1);by_variable.setdefault(variable,{})[endpoint]=m.value
                numeric=[];categorical=[]
                for variable,v in by_variable.items():
                    base=[variable.split(':')[-1].replace('_',' '),v.get('n_evaluated'),v.get('unique_patients')]
                    if 'vae_mae' in v:numeric.append(base+[v.get(k) for k in ('vae_mae','baseline_mae','vae_rmse','baseline_rmse')])
                    else:categorical.append(base+[v.get(k) for k in ('vae_accuracy','baseline_accuracy','paired_difference')])
                lines+=['**'+plain(task_label(r.task_id))+': pooled masked-entry comparisons**','']
                if numeric:lines+=table(['Variable','Masked entries','Unique patients','VAE MAE','Reference MAE','VAE RMSE','Reference RMSE'],numeric)
                if categorical:lines+=table(['Variable','Masked entries','Unique patients','VAE accuracy','Reference accuracy','Paired difference'],categorical)
                lines+=['Entries pool repeated masks on the same patients. Numerical errors use original variable units. Normalized RMSE, balanced accuracy, macro F1, paired mask ranges and zero-support repetitions are retained in the structured supplement.','']
            selected=[m for m in r.metrics if ((m.name.startswith('pooled_imputation/per_variable/') if pooled else m.name.startswith('per_variable/')) and any(m.name.endswith('/'+k) for k in ('vae_mae','baseline_mae','vae_rmse','baseline_rmse','vae_accuracy','baseline_accuracy'))) or any(m.name.endswith('/'+k) for k in ('wasserstein_distance','total_variation','mean_absolute_discrepancy','exact_match_fraction','age_outside_0_120','negative_length_of_stay'))]
            if selected and not pooled:
                lines+=['**'+plain(task_label(r.task_id))+': feature-specific fidelity / imputation**','']
                lines+=table(['Measure','Value','Reference population','N'],[(m.name,m.value if m.value is not None else 'undefined',m.split,m.n) for m in selected])
            if r.module_id=='project2_imputation':lines+=['Numerical errors retain feature-specific units; mixed-unit pooled errors are descriptive only. Categorical accuracy uses the same artificial masks as the selected training mean/mode or median/mode reference. Naturally missing values are excluded from ground-truth scoring. Repeated masks reuse patients and do not establish independent confirmation.','']
    if any('bidirectional_recall_at_1' in v for v in lookup.values()):
        lines+=['**Retrieval definition:** Recall@k counts whether the exact paired observation is among the top k candidates in the other modality, averaged across directions. It measures paired retrieval rather than clinical semantic relevance or classification recall.','']
        rows=[]
        for r in results:
            v={m.name:m for m in r.metrics}
            for prefix,label in [('', 'trained'),('untrained_baseline/','untrained')]:
                for direction in ('first_to_second','second_to_first'):
                    metrics=[v.get(prefix+'strict/'+direction+'/'+k) for k in ('recall_at_1','recall_at_5','recall_at_10','median_rank')]
                    if any(metrics):rows.append([(('CCA' if r.module_id=='multimodal_integration' else 'Learned')+' / '+label+' / '+('first → second' if direction=='first_to_second' else 'second → first'))]+[f'{m.value:.4f}' if m and m.value is not None else 'undefined' for m in metrics])
        lines+=table(['Model / direction','R@1','R@5','R@10','Median rank'],rows)
    for r in results:
        if r.status!='succeeded':lines+=['**Failed or missing evidence:** '+plain(r.task_id)+'; '+r.status+'; '+plain(r.error_code)+'.','']
    lines+=['Complete metric definitions, exact values, populations and undefined reasons are preserved in the quantitative supplement. Table values are rounded only for display.','']
    if request.dataset.paired_image_text_root:
        rows=[]
        for r in results:
            v=lookup[r.task_id]
            if 'equivalent_bidirectional/recall_at_1' not in v:continue
            keys=['bidirectional_recall_at_1','equivalent_bidirectional/recall_at_1','bidirectional_recall_at_10','equivalent_bidirectional/recall_at_10']
            rows.append([task_label(r.task_id)]+[v[k].value for k in keys]+[v[keys[0]].n])
        if rows:
            lines+=['**Normalized-caption equivalence (original saved metrics):** repeated normalized captions count as equivalent positives. This is broader than exact pair identity and is not clinical semantic validation.','']
            lines+=table(['Analysis','Exact R@1','Caption R@1','Exact R@10','Caption R@10','Validation N'],rows,caption='Exact-pair versus normalized-caption-equivalence retrieval, averaged across directions')
    lines+=['# 6. Scientific comparisons and diagnostics','']
    for note in presentation.get('verification_notes',[]):
        lines+=['**Offline verification note (not an API review):** '+plain(note),'']
    # Hash-checked patient bootstrap intervals, excluding repeated per-label details.
    for r in results:
        for a in r.artifacts:
            if a.kind=='prediction_evaluation' and verified(a):
                d=read(Path(a.path),{});rows=[v for v in d.get('rows',[]) if 'ci_lower' in v and v.get('source')=='first_minus_second' and v['metric'] in ('macro_auroc','macro_auprc','macro_f1')]
                if rows:
                    lines+=['**Patient-cluster uncertainty:** '+task_label(r.task_id)+'. Sources (first minus second): '+', '.join(task_label(s) for s in d.get('sources',[]))+f". {d.get('replicates','unrecorded')} bootstrap draws.",'']
                    lines+=table(['Metric','Difference','95% lower','95% upper'],[(v['metric'],v['estimate'],v['ci_lower'],v['ci_upper']) for v in rows])
    if any(a.kind=='prediction_evaluation' for r in results for a in r.artifacts):lines+=['A contrast interval containing zero is not equivalence.','']
    if any('annotation_probe_accuracy' in v for v in lookup.values()):lines+=['The annotation probe accuracy, balanced accuracy and macro F1 quantify reference-label prediction on supported classes.','']
    # The executed grid is an observation, independent of what prose promised.
    grids=[]
    for r in results:
        for a in r.artifacts:
            if Path(a.path).name=='cluster_summary.json' and verified(a):
                d=read(Path(a.path),{});grids.append((task_label(r.task_id),', '.join(str(v['seed']) for v in d.get('stability',[])) or 'none recorded',', '.join(str(v['n_clusters']) for v in d.get('resolution_sensitivity',[])) or 'none recorded'))
    if grids:lines+=['**Executed clustering diagnostics:**','']+table(['Analysis','Stability seeds','Resolution counts'],grids)
    figures=[];seen=set()
    for r in results:
        for a in r.artifacts:
            if a.kind=='visualization' and Path(a.path).name not in presentation.get('omit_main_figure_names',[]) and verified(a) and a.sha256 not in seen:
                seen.add(a.sha256);figures.append((r,a))
    if plan:
        from .application_figures import combined_projections
        combined=combined_projections(directory,plan,results)
        if combined:
            figures=[(r,a) for r,a in figures if r.module_id!='project1_eda'];figures.append(combined)
    def rank(pair):
        name=Path(pair[1].path).name
        return 0 if 'bootstrap' in name else 1 if 'loss' in name else 2 if 'cluster_sizes' in name else 3
    extended=bool(request.dataset.paired_image_text_root or any(r.module_id.startswith('project2_') for r in results))
    def extended_rank(pair):
        name=Path(pair[1].path).name
        return 0 if 'qualitative_retrieval' in name else 1 if any(k in name for k in ('recall_curve','retrieval_comparisons','imputation_summary','population_allocations','scientific_distributions','semantic_annotations','association_heatmap','representation_comparison')) else 2 if 'common_projection' in name else 3 if 'loss' in name else 4
    diagnostic=sorted([v for v in figures if not any(k in Path(v[1].path).name for k in ('annotation','composition','per_class'))],key=extended_rank if extended else rank)[:6 if extended else 2]
    distinct=[];seen_purposes=set()
    for pair in sorted(figures,key=extended_rank if extended else rank):
        purpose=Path(pair[1].path).name
        if purpose in seen_purposes:continue
        if any(k in purpose for k in ('annotation','composition','per_class')) and 'semantic' not in purpose:continue
        seen_purposes.add(purpose);distinct.append(pair)
    if extended:diagnostic=distinct[:6]
    for r,a in diagnostic:
        name=Path(a.path).name
        caption=('Patient-cluster bootstrap percentile confidence intervals quantify paired validation differences; a confidence interval spanning zero does not establish equivalence.' if 'bootstrap' in name else 'Training and development-validation optimization diagnostics for '+task_label(r.task_id)+'. These curves describe fitting rather than independent biological or clinical validation.' if 'loss' in name else 'Cluster allocation or diagnostic projection describes geometric heterogeneity; cluster numbers do not establish validated clinical or biological subtypes.' if 'cluster' in name else 'Saved scientific diagnostic for '+task_label(r.task_id)+', '+a.split+' population; assess alongside the quantitative comparisons.')
        metadata=next((item for item in r.artifacts if Path(item.path).name=='figure_captions.json' and verified(item)),None)
        if metadata:caption=read(Path(metadata.path),{}).get(name,caption)
        if name=='semantic_annotations.png':caption='Evaluation-only concepts color the supplied coordinates: orange present, grey absent. Concepts were selected by training frequency; a constant validation concept has undefined geometric association. These are descriptive annotations, not clinical outcomes; caption-derived concepts can be circular for text/joint representations.'
        if name=='common_projection.png':caption='Common projection fitted on real training records; the same frozen preprocessing and projection transform validation and synthetic records when present. Coordinates are comparable within this panel; no population-specific refitting.'
        if name=='population_allocations.png':caption='Population allocations to fixed real-training KMeans centers. Validation and synthetic records are assigned without refitting; fractions and within-cluster feature distributions are descriptive, not validated patient phenotypes.'
        if name=='representation_comparison.png':caption='Matched observations in saved representation projections. Coordinates were fitted independently and axes are not interchangeable; plots are exploratory, not clinical validation.'
        lines+=['!['+caption+']('+os.path.relpath(a.path,directory)+'){width=85%}','']
    for item in presentation.get('offline_figures',[]):
        path=(directory/item['path']).resolve()
        if directory.resolve() not in path.parents or file_hash(path)!=item['sha256']:raise ValueError('Offline figure provenance mismatch')
        lines+=['![Offline verification figure, not inspected by the original API Reviewer. '+plain(item['caption'])+']('+os.path.relpath(path,directory)+'){width=85%}','']
    lines+=['# 7. '+('Annotation-based biological evaluation' if profile and profile.annotation_summary else 'Application-specific evaluation' if request.dataset.target.kind=='none' else 'Outcome-specific evaluation'),'']
    if profile and profile.annotation_summary:
        a=profile.annotation_summary
        lines+=['**Available labels:** '+str(a.get('labeled_non_test',a.get('matched','unrecorded')))+' cells; '+str(len(a.get('label_counts',{})))+' represented classes. '+plain(a.get('uncertainty','')),'',
            ('Matched annotation probes compare joint and individual branches on supported validation classes. Precision and recall here refer to predicted cell types; exact-cell retrieval in Section 5 uses a different definition.' if has_annotation_probes else
             'No cell-type classification probe was executed in the retained workflow. Any recorded annotation ARI/NMI measures cluster–reference partition agreement, not classification precision, recall or F1. Exact-cell retrieval uses a different definition.'),'']
        extra=read(directory/'phase7_annotation_supplements.json',{})
        if extra:lines+=['Additional label diagnostics below were computed deterministically from saved predictions and coordinates after the original experiment. They were **not inspected by its original Reviewer**; no new model fitting or API call occurred.','']
        annotation_images=[v for v in figures if any(k in Path(v[1].path).name for k in ('annotation_and','per_class','composition'))]
        for x in extra.get('figures',[]):
            if Path(x['path']).is_file() and file_hash(x['path'])==x['sha256']:
                annotation_images.append((None,type('Figure',(),x)()))
        for _,a in annotation_images[:1]:
            caption=('Provisional RNA-reference annotation diagnostic from saved populations. Class-level prediction and cluster composition remain exploratory; identical coordinates are used where panels compare clusters with labels.' if has_annotation_probes else
                     'Clusters and provisional RNA-reference labels on identical saved training coordinates. Colors show partitions or reference labels; this is a descriptive cluster-composition diagnostic, not a cell-type prediction experiment.')
            lines+=['!['+caption+']('+os.path.relpath(a.path,directory)+'){width=95%}','']
        class_tables=[v for v in extra.get('artifacts',[]) if v['kind']=='annotation_class_metrics']
        if class_tables:
            a=class_tables[0]
            if Path(a['path']).is_file() and file_hash(a['path'])==a['sha256']:
                import pandas as pd
                df=pd.read_csv(a['path']).sort_values('support',ascending=False).head(6)
                lines+=['**'+plain(task_label(a['task_id']))+': six largest supported validation classes** (complete class tables and plots are supplementary).','']
                lines+=table(['Provisional cell type','Support','Precision','Recall','F1'],[(r.cell_type,int(r.support),r.precision if pd.notna(r.precision) else 'undefined',r.recall if pd.notna(r.recall) else 'undefined',r.f1 if pd.notna(r.f1) else 'undefined') for r in df.itertuples()])
        if not annotation_images:lines+=['Cell-type-colored coordinates and per-class figures were not recorded in these execution artifacts. Label availability alone does not establish that these plots were generated.','']
        lines+=['Fine-grained reference labels can be uncertain and imbalanced. RNA-derived labels may favor RNA-associated representations; agreement cannot establish complementary ATAC biology. '+('Complete per-class support, precision, recall, F1 and confusion counts are supplementary CSVs when saved predictions permit them.' if has_annotation_probes else
                  'Recorded cluster composition and annotation coverage remain supplementary diagnostics. No classification precision, recall or F1 table is implied by annotation availability.'),'']
    elif request.dataset.target.kind in ('binary','multilabel'):
        rows=[]
        for r in results:
            v=lookup[r.task_id]
            for label in request.dataset.target.columns:
                if label+'/auroc' in v:
                    rows.append([task_label(r.task_id),label]+[f'{v[label+"/"+k].value:.4f}' if label+'/'+k in v and v[label+'/'+k].value is not None else 'undefined' for k in ('auroc','auprc','f1','prevalence')])
        lines+=table(['Model','Outcome','AUROC','AP','F1','Positive fraction'],rows)
        lines+=['Average precision is interpreted relative to the observed positive fraction. F1 uses the recorded fixed threshold of 0.5. Patient-level paired comparisons are required to assess incremental multimodal benefit. These are development estimates, not clinical deployment evidence.','']
    if request.dataset.target.kind=='none' and not (profile and profile.annotation_summary):
        lines+=[plain(presentation.get('application_evaluation_note','No supervised outcome model was fitted. Representation geometry, synthetic fidelity and masked-value recovery answer their recorded application-specific questions; they do not establish independent clinical validity.')),'']
    lines+=['# 8. Autonomous review and revision','']
    if not history:lines+=['No validated scientific review is available. Execution success alone does not establish scientific adequacy.','']
    for entry in history:
        r=entry['review'];iteration=entry['round']
        lines+=[f"## Iteration {iteration+1}: "+r['decision'].replace('_',' '),'',
            '**Objective coverage:** '+narrative(r['objective_coverage']),'']
        criterion=next((c for c in selection.get('candidates',[]) if c['round']==iteration),None)
        if criterion:
            value='undefined' if criterion['value'] is None else f"{criterion['value']:.4f}"
            lines+=['**Recorded primary evidence:** '+human_name(criterion['criterion']['metric_name'])+' = '+value+'; '+criterion['criterion']['split']+f", N={criterion['n']}.",'']
        if iteration!=selected:
            lines+=quotes.emit('Central Reviewer',iteration,('interpretation',),r['interpretation'],sentences=2)
        else:
            lines+=quotes.emit('Central Reviewer',iteration,('revision_justification',),r.get('revision_justification') or '',sentences=2) if r.get('revision_justification') else quotes.emit('Central Reviewer',iteration,('interpretation',),r['interpretation'],sentences=2)
        packet=read(quotes.source/'history'/f"round_{iteration:02d}"/'evidence.json',{})
        protocol=packet.get('evidence',{}).get('protocol',{})
        access=('Plot pixels supplied for '+str(len(protocol.get('image_evidence_refs',[])))+' recorded figures.' if protocol.get('plot_pixels_supplied') else 'No plot pixels were supplied.' if protocol or entry.get('source') in ('fixture','injected') else 'Figure access not recorded in this report input.')
        lines+=['**Reviewer figure access:** '+access,'']
        if r['strengths']:lines+=['**Selected recorded strengths:**','',*['- '+narrative(x) for x in r['strengths'][:2]],'']
        ranked=sorted(enumerate(r['deficiencies']),key=lambda pair:{'critical':0,'major':1,'minor':2}[pair[1]['severity']])
        for index,f in ranked[:(2 if iteration==0 and len(history)>1 else 3)]:
            lines+=quotes.emit('Central Reviewer',iteration,('deficiencies',index,'description'),f['description'],label=f['severity'].capitalize()+' deficiency — selected Reviewer field')
            lines+=['**Requested change:** '+narrative(f['recommended_revision']),'']
        if len(ranked)>(2 if iteration==0 and len(history)>1 else 3):lines+=['Additional complete review findings remain in the structured supplement.','']
        if iteration>0 and entry.get('plan'):
            previous=next((h.get('plan') for h in history if h['round']==iteration-1),None)
            current=entry['plan']

            if current.get('revision_rationale'):
                lines+=quotes.emit('Revision Planner',iteration,('revision_rationale',),current['revision_rationale'],sentences=2)
            else:lines+=quotes.emit('Revision Planner',iteration,('method_justification',),current['method_justification'],sentences=2)
            if previous:
                old={t['task_id']:t for t in previous['tasks']};new={t['task_id']:t for t in current['tasks']}
                rows=[]
                executed={r['task_id']:r['status'] for r in read(quotes.source/'history'/f'round_{iteration:02d}'/'results.json',[])}
                for name,t in new.items():
                    changed='added' if name not in old else 'unchanged operative specification' if old[name]['parameters']==t['parameters'] and old[name]['depends_on']==t['depends_on'] and old[name]['input_modalities']==t['input_modalities'] else 'modified'
                    if changed!='unchanged operative specification':rows.append((task_label(name),changed,human_name(t['parameters']['method']),executed.get(name,'not recorded')))
                for name in sorted(old.keys()-new.keys()):rows.append((task_label(name),'not in revised workflow',human_name(old[name]['parameters']['method']),'not scheduled'))
                lines+=table(['Analysis','Recorded workflow change','Method','Execution'],rows,caption='Changes actually specified in the revised workflow; execution is reported separately')
            lines+=['A changed workflow or a higher primary metric does not by itself establish that the requested scientific deficiencies were resolved. The final recorded review decision takes precedence.','']
    selection=read(directory/'final_selection.json',{})
    if selection.get('candidates'):
        lines+=table(['Iteration','Primary criterion','Value','Decision','Retained'],[(c['round']+1,c['criterion']['metric_name'],c['value'],c['review_decision'],c['round']==selection.get('selected_round')) for c in selection['candidates']])
    candidates=selection.get('candidates',[])
    if len(candidates)>1:
        first,last=candidates[0],candidates[-1]
        if first['value'] is not None and last['value'] is not None and first['n']==last['n'] and all(first['criterion'][k]==last['criterion'][k] for k in ('metric_name','split','direction')):
            delta=last['value']-first['value']
            lines+=[f"The prespecified primary metric changed from {first['value']:.4f} to {last['value']:.4f} (difference {delta:+.4f}) on the same recorded {last['criterion']['split']} population (N={last['n']}). The final review decision was {last['review_decision'].replace('_',' ')}; metric improvement alone is not scientific acceptance.",'']
    if len(history)==1 and not state.get('revision_count',0):lines+=['One scientific iteration was reviewed. The recorded decision and its limitations were retained without an additional scientific revision.','']
    if selection.get('selected_round') is not None:lines+=['**Retained iteration:** '+str(selection['selected_round']+1)+'.','']
    retention=['**Retention:** '+narrative(selection.get('reason','No independently validated retention record.')),'',
        '**Scientific review acceptance:** '+str(selection.get('review_accepted',False))+'. **Execution complete:** '+str(selection.get('execution_complete','not recorded'))+'.','']
    rejected=presentation.get('rejected_planning_excerpt')
    if rejected:
        lines+=['**Rejected revision planning:** the following returned plan was rejected before execution. No tasks or scientific acceptance are implied.','']
        lines+=quotes.emit('Central Planner',1,tuple(rejected['field']),rejected['value'],receipt=rejected['receipt'],sentences=2,label='Rejected revision plan — Original API Response Excerpt')
    lines+=['# 9. Conclusions, limitations and reproducibility','']+retention
    if latest:lines+=['**Recorded scientific conclusion (selected Reviewer field):** '+narrative(latest['interpretation']),'']
    limitations=list(dict.fromkeys((latest.get('remaining_limitations',[]) if latest else plan.limitations if plan else [])+([] if latest else profile.unmeasured if profile else [])))
    lines+=['**Limitations and future analyses (recorded at review time):**','',*['- '+narrative(x) for x in limitations],'']
    if state.get('unresolved_deficiencies'):lines+=[plain(state['unresolved_deficiencies']),'']
    for note in request.dataset.analysis_notes:
        if note.startswith('Test exposure: '):lines+=['**Dataset test-exposure disclosure:** '+plain(note.removeprefix('Test exposure: ')),'']
    supplement=read(directory/'retained_evidence_summary.json',read(directory/'supplementary_evidence.json',{}))
    records=[v for v in (supplement or {}).get('evidence',[]) if v.get('relation')!='selected_workflow']
    if records:
        lines+=['**Earlier evidence:** retained with its original round and model scope; changed-model results are historical comparisons, not automatically final-model evidence.','']
        lines+=table(['Iteration','Analysis','Evidence relation'],[(v['round']+1,v['task_id'].replace('_',' '),('Compatible supplement' if v['relation']=='retained_supplementary' else 'Historical comparison')) for v in records[:5]])
    calls=read(directory/'api_calls.json',{'attempts':[]})['attempts']
    inputs=sum((c.get('usage') or {}).get('input_tokens',0) for c in calls);outputs=sum((c.get('usage') or {}).get('output_tokens',0) for c in calls)
    usage=(f'{inputs:,} input / {outputs:,} output (known provider totals)' if any(c.get('usage') for c in calls) else 'not recorded/not recorded')
    models=', '.join(dict.fromkeys(c.get('requested_model','not recorded') for c in calls)) or 'not recorded'
    lines+=['**Reproducibility:** mode '+request.orchestration.mode+'; planning source '+state.get('planner_source','not recorded')+'; model '+models+f"; {len(history)} reviewed scientific iterations; {len(calls)} API attempts; tokens {usage}; elapsed analysis {state.get('elapsed_seconds',0):.1f} seconds; seed {request.seed}.",'',
        'These usage and runtime values describe the original experiment. Deterministic report regeneration made no API calls or model fits. Complete original responses and round records are in the accompanying supplements; source and excerpt manifests identify their provenance. No measured Phase 7 token savings are claimed.','']
    quotes.save()
    save_json(directory/'report_tables.json',table.records)
    save_json(directory/'report_figure_sources.json',[{'task_id':r.task_id,**a.model_dump()} for r,a in diagnostic])
    save_json(directory/'scientific_report_supplement.json',{'plan':plan.model_dump() if plan else None,'history':history,'state':state,'omission_policy':'Main report excerpts narratives; full fields and all numeric values remain in supplements. No new scientific interpretation generated.'})
    return lines
