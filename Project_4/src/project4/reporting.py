"""Deterministic quantitative report; scientific interpretation is attributed to its reviewer."""
import json
import os
import shutil
import subprocess
import re
from pathlib import Path
from .io import save_json, file_hash


def plain(value):
    text=str(value).replace('\n', ' ').replace('|', '/').replace('`', '').replace('<', '&lt;').replace('>', '&gt;').replace('[', '(').replace(']', ')')
    # Unbroken SHA256 provenance digests otherwise overflow PDF list margins.
    # Group display only; structured evidence/artifact hashes remain exact.
    return re.sub(r'\b[0-9a-fA-F]{64}\b',lambda m:' '.join(m[0][i:i+16] for i in range(0,64,16)),text)


def input_choices(request,profile,plan,results,planner_source):
    """Final-plan representation choices; never infer an unobserved live choice."""
    modalities={m.name:m for m in request.dataset.modalities}
    if not any(m.representation_group for m in modalities.values()):return None
    shapes={m.name:m.original_shape for m in profile.modalities} if profile else {}
    statuses={r.task_id:r.status for r in results}
    choices=[]
    for task in plan.tasks if plan else []:
        if task.depends_on:continue
        choices.append({'task_id':task.task_id,'execution_status':statuses.get(task.task_id,'not_executed'),
            'justification':task.rationale,'inputs':[{'name':n,'group':modalities[n].representation_group,
                'format':modalities[n].format,'shape':shapes.get(n),'preprocessing_history':modalities[n].preprocessing_history} for n in task.input_modalities],
            'count_transforms':[o.model_dump() for o in task.parameters.count_transforms]})
    return {'planner_source':planner_source,'scope':'Final validated plan; offline fixtures are software tests, not live autonomous decisions.',
            'choices':choices,'workflow':[t.model_dump() for t in plan.tasks] if plan else []}


def write_report(directory, request, profile, plan, results, planner_source, failure=None, *, history=None, state=None):
    directory = Path(directory)
    history, state = history or [], dict(state or {})
    state.setdefault('planner_source',planner_source)
    selected_round=state.get('selected_round',state.get('revision_count',0))
    latest = next((entry['review'] for entry in reversed(history) if entry['round']==selected_round),None)
    status = state.get('status', 'partial' if failure else 'completed')
    lines = ['# Biomedical analysis report', '', f'**Analysis status:** {plain(status)}. '
             f'**Scientific decision:** {plain(latest["decision"].replace("_", " ") if latest else "not reviewed")}.', '',
             '## Scientific objective', '', plain(request.scientific_objective), '']
    if plan:
        lines += ['Agent interpretation: ' + plain(plan.objective_interpretation), '']
    lines += [f'Planning source: {plain(planner_source)}. Offline and injected decisions are software demonstrations.', '',
              '## Dataset description', '']
    if profile:
        if profile.preparation_notes:
            lines += ['Data preparation and evaluation context:', '', *['- '+plain(note) for note in profile.preparation_notes], '']
        lines += [f'Population: {plain(", ".join(str(n)+" "+split for split,n in profile.split_counts.items()))}. Pairing verified by unique sample IDs.', '',
                  '| Modality | Features | Training missing cells | Profile exact |', '| --- | ---: | ---: | --- |']
        for m in profile.modalities:
            lines.append(f'| {plain(m.name)} ({plain(m.kind)}) | {m.feature_count} | {m.training_missing_values} | {m.inspection_exact} |')
        lines += ['', f'Target: {plain(profile.target_type)}; {plain(", ".join(profile.target_names) or "none")}. '
                  + ('Group-disjoint partitions were verified. ' if profile.grouping.get('measured') else 'Grouping metadata were not supplied. ')
                  + (f"Recorded training batches: {profile.batch.get('training_levels', 'unknown')}; batch effects have not been established." if profile.batch.get('measured') else 'Batch metadata were not supplied.'), '',
                  'Large-data profiles may inspect a bounded training subset; feature dimensions describe the input.', '']
    else:
        lines += ['Inspection unavailable; no dataset findings can be established.', '']
    selection=input_choices(request,profile,plan,results,planner_source)
    if selection is not None:
        save_json(directory/'input_representation_choices.json',selection)
        lines+=['## Input representation decisions','',
                'Final-plan input choices are listed below with their stated justifications. Execution status distinguishes a selection from a successfully completed transformation. '
                'Offline choices are supplied software fixtures, not observed live Planner decisions. Full typed preprocessing and workflow parameters are in input_representation_choices.json.','']
        for choice in selection['choices']:
            lines += [f'**{plain(choice["task_id"])}** ({choice["execution_status"]}): '+plain(choice['justification']),'']
            for value in choice['inputs']:
                lines += ['- '+plain(value['name'])+' / '+plain(value['group'])+': '+plain(value['format'])+', shape '+plain(value['shape'])+'. '+plain(value['preprocessing_history'])]
            for option in choice['count_transforms']:
                lines += ['- Count workflow '+plain(option['modality'])+': normalization '+option['normalization']+', feature selection '+option['feature_selection']
                    +' (at most '+str(option['n_features'])+' features when ranking is used; min cells '+str(option['min_cells'])+', min fraction '+str(option['min_fraction'])
                    +'), reduction '+option['reduction']+(' (selected features exported without dimensionality reduction)' if option['reduction']=='none' else ' (requested coordinates '+str(option['n_components'])+')')+', feature scaling '+option['feature_scaling']
                    +', output scaling '+option['output_scaling']+', depth policy '+option['depth_policy']+'.']
            lines.append('')
    if profile or plan:
        lines += ['## Identified analytical challenges', '']
        for item in dict.fromkeys((profile.challenges if profile else []) + (plan.analytical_challenges if plan else [])):
            lines.append('- ' + plain(item))
        lines.append('')
    if plan:
        lines += ['## Selected analytical strategy', '', plain(plan.method_justification), '',
                  'Proposed objective coverage: ' + plain(plan.objective_coverage), '']
        for task in plan.tasks:
            lines += [f'- **{plain(task.task_id)}:** {plain(task.module_id)}/{plain(task.parameters.method)}, '
                      f'inputs {plain(task.input_modalities)}, dependencies {plain(task.depends_on)}. '
                      f'Decision owner: {task.decision_owner}. {plain(task.rationale)}']
        lines += ['', '## Methods and evaluation', '',
                  'Planned evaluation (planner intent; execution evidence and the final review take precedence): '
                  + plain(plan.evaluation_strategy), '',
                  'Predictive transformations and fits use training rows; predictive metrics use validation rows. '
                  'Exploratory representations retain their exploratory scope and cannot feed prediction. '
                  'Test outcomes are excluded. Group disjointness is checked when group metadata are supplied. '
                  'Uncertainty is available only when an executed task computes it. Native automatic specialist policies are explicitly offline.', '']
        if any('checkpoint selection uses validation' in w.lower() for r in results for w in r.warnings):
            lines += ['Actual evaluation: validation informed checkpoint selection. Reported validation metrics are '
                      'development estimates; this population was not an untouched independent evaluation.', '']
    lines += ['## Results from the final analysis', '',
              '| Task | Status | Seconds |', '| --- | --- | ---: |']
    for result in results:
        lines.append(f'| {plain(result.task_id).replace("_", " ")} | {result.status} | {result.elapsed_seconds:.2f} |')
    lines += ['', 'Reused task times refer to their original execution; round histories identify reuse.', '']
    values, definitions, figures = [], [], []
    for result in results:
        if result.metrics:
            lines += ['', '### ' + plain(result.task_id).replace('_', ' '), '', '| Metric | Value | Population | N |', '| --- | ---: | --- | ---: |']
        # Keep the main PDF concise; all metrics remain in report_values.json.
        priorities = ('macro', 'recall', 'r@', 'rank', 'accuracy', 'rmse', 'r2', 'silhouette', 'mse')
        def rank(pair):
            name=pair[1].name.lower()
            primary={'macro_auroc','macro_auprc','macro_f1','joint_probe/macro_auprc',
                     'bidirectional_recall_at_1','untrained_baseline/bidirectional_recall_at_1','random_baseline/recall_at_1','rmse','r2','silhouette','accuracy'}
            score=0 if name in primary else 1 if name.endswith('recall_at_1') or 'macro' in name or 'reciprocal_rank' in name or 'median_rank' in name else 2 if any(k in name for k in priorities) else 3
            return score,pair[0]
        ranked = sorted(enumerate(result.metrics), key=rank)
        selected = {i for i, _ in ranked[:min(12,max(4, 24//max(1,len(results)))) ]}
        for metric_index, metric in enumerate(result.metrics):
            value = f'{metric.value:.6g}' if metric.value is not None else 'undefined'
            if metric_index in selected:
                lines.append(f'| {plain(metric.name).replace("_", " ").replace("/", " / ")} | {value} | {metric.split} | {metric.n} |')
            values.append({'task_id': result.task_id, **metric.model_dump()})
            if metric_index in selected:
                definitions.append(f'{plain(metric.definition)}'
                               + (f' Undefined: {plain(metric.undefined_reason)}.' if metric.value is None else ''))
        if result.error_code:
            definitions.append(f'- {plain(result.task_id)} failed: {plain(result.error_code)}. {plain(result.error_message)}')
        for artifact in result.artifacts:
            if artifact.kind == 'visualization' and Path(artifact.path).is_file():
                figures.append((result.task_id, artifact))
    lines += ['', 'The main table selects a bounded set of metrics by name and original order, prioritizing performance and alignment summaries. All values and definitions remain in report_values.json.', '', 'Metric definitions (full metric-to-definition mapping is in report_values.json):', '', *['- '+d for d in dict.fromkeys(definitions)], '']
    if request.dataset.target.kind=='multilabel':
        rows=[]
        for result in results:
            by_name={m.name.removeprefix('joint_probe/'):m for m in result.metrics}
            for label in request.dataset.target.columns:
                if label+'/auroc' not in by_name:continue
                def display(key):
                    m=by_name.get(label+'/'+key)
                    return f'{m.value:.4g}' if m and m.value is not None else 'undefined'
                rows.append('| '+plain(result.task_id)+' | '+plain(label)+' | '+str(by_name[label+'/auroc'].n)+' | '+' | '.join(display(k) for k in ('auroc','auprc','f1','prevalence'))+' |')
        if rows:lines+=['## Per-label validation performance','','Average precision is contextualized by the observed positive fraction. F1 uses threshold 0.5; thresholds were not fitted on test outcomes.','',
            '| Task | Label | N | AUROC | AP | F1 | Positive fraction |','| --- | --- | ---: | ---: | ---: | ---: | ---: |',*rows,'']
    for index, (task_id, artifact) in enumerate(figures[:3], 1):
        path = os.path.relpath(artifact.path, directory)
        scope = 'Exploratory training diagnostic' if artifact.fit_scope == 'exploratory' or artifact.split == 'train' else 'Validation diagnostic' if artifact.split == 'validation' else 'Specialist diagnostic (population documented in task manifest)'
        lines += [f'![{plain(task_id).replace("_", " ")}: {scope.lower()}; generated by the executed task. No clinical or causal validity is implied.]({path})' + '{width=75%}', '']
    lines += ['## Scientific review and revisions', '']
    if (directory/'final_selection.json').exists():
        selection_record=json.loads((directory/'final_selection.json').read_text())
        lines += ['Final selection: '+plain(selection_record.get('selected_round','not locked'))+'. '+plain(selection_record.get('reason','')),
                  'Held-out test evaluation: deferred. No test outcomes or test metrics informed planning, review or final selection.','']
        if selection_record.get('candidates'):
            lines += ['Prespecified criterion comparison (scientific adequacy takes precedence over score alone):','',
                      '| Iteration | Criterion | Population | N | Value | Scientific review | Selected |',
                      '| --- | --- | --- | ---: | ---: | --- | --- |']
            for c in selection_record['candidates']:
                value=f'{c["value"]:.6g}' if c['value'] is not None else 'undefined'
                lines.append('| '+str(c['round']+1)+' | '+plain(c['criterion']['metric_name'])+' | '+c['criterion']['split']+' | '+str(c['n'])+' | '+value+' | '+c['review_decision']+' | '+('yes' if c['round']==selection_record['selected_round'] else 'no')+' |')
            lines.append('')
    if history:
        for entry in history:
            review = entry['review']
            lines += [f'Round {entry["round"]}: **{review["decision"]}** ({plain(entry["source"])}). '
                      + plain(review['objective_coverage']), '']
            for finding in review['deficiencies']:
                lines += [f'- {finding["severity"]}: {plain(finding["description"])} '
                          f'Supporting evidence: {len(finding["evidence_refs"])} recorded references in the round review manifest. Recommended: {plain(finding["recommended_revision"])} '
                          f'Expected benefit: {plain(finding["expected_benefit"])}']
            lines.append('')
        lines += ['Per-iteration figure access is recorded below. Earlier rounds remain in history; final-plan and supplementary evidence are distinguished.', '']
    else:
        lines += ['No validated scientific review is available. Execution success alone does not establish objective coverage.', '']
    if state.get('unresolved_deficiencies'):
        lines += [plain(state['unresolved_deficiencies']), '']
    lines += ['## Interpretation', '']
    if latest:
        lines += ['Reviewer interpretation (model-authored): ' + plain(latest['interpretation']), '']
        lines += ['Scientific strengths identified by reviewer:', '', *['- ' + plain(s) for s in latest['strengths']], '']
    else:
        lines += ['Computed metrics describe the stated evaluation populations. Scientific adequacy remains unreviewed; '
                  'the software does not infer biological significance from task completion.', '']
    lines += ['## Limitations and recommendations', '',
              'These are development analyses. Validation-guided revisions use the same validation population '
              'and do not provide independent confirmation. Associations are not causal effects. '
              'Synthetic verification does not establish biomedical generalizability.', '']
    limitations = list(profile.unmeasured if profile else [])
    if not latest and plan:
        limitations += ['Anticipated limitation (planner, before execution): ' + item for item in plan.limitations]
    limitations += [w for r in results for w in r.warnings]
    if latest:
        limitations += latest['remaining_limitations']
    for item in dict.fromkeys(limitations):
        lines.append('- ' + plain(item))
    if failure:
        lines += ['', 'Workflow stopped: ' + plain(failure)]
    ledger = directory / 'api_calls.json'
    calls = json.loads(ledger.read_text()).get('attempts', []) if ledger.exists() else []
    lines += ['', '## Reproducibility', '',
              f'Seed: {request.seed}. Central revisions: {state.get("revision_count", 0)} of {request.max_revisions}. '
              f'API attempts: {len(calls)} of {request.max_api_calls}. '
              f'Elapsed analysis time: {state.get("elapsed_seconds", 0):.2f} seconds.', '',
              f'Resource ceilings: {request.resources.cpus} CPUs, {request.resources.memory_mb} MB RAM, '
              f'{request.resources.gpu_count} GPUs, {request.resources.wall_seconds:g} seconds.', '',
              'The accompanying request, runtime, provenance, split IDs, structured results, API receipts and '
              'round histories preserve configurations, source/input hashes, versions, review evidence, seeds '
              'and current-run artifact lineage. No historical checkpoint is loaded. Extensive details belong '
              'to those manifests rather than this report.', '']
    from .report_document import compose
    if request.report_style=='scientific':
        from .scientific_report import scientific_compose
        lines=scientific_compose(directory,request,profile,plan,results,history,state,lines)
    else:
        lines=compose(directory,request,profile,plan,results,history,state,lines)
    content = '\n'.join(lines)
    (directory / f'{request.report_stem}.md').write_text(content)
    save_json(directory / 'report_values.json', values)
    save_json(directory / 'artifact_index.json', [{'task_id': r.task_id, **a.model_dump()} for r in results for a in r.artifacts])
    pdf = {'requested': request.render_pdf, 'status': 'not_requested'}
    if request.render_pdf:
        try:
            if not shutil.which('pandoc') or not shutil.which('xelatex'):
                raise RuntimeError('PDFDependenciesUnavailable')
            (directory/'report_layout.tex').write_text('\\usepackage{float}\n\\floatplacement{figure}{H}\n\\AtBeginDocument{\\fontsize{9}{10.8}\\selectfont}\n')
            if request.report_style=='scientific':
                (directory/'report_layout.tex').write_text(r"""\usepackage{float}
\usepackage{caption}
\floatplacement{figure}{H}
\captionsetup[table]{labelformat=empty,font=small,skip=5pt}
\captionsetup[figure]{font=small,skip=5pt}
\setlength{\emergencystretch}{3em}
\setlength{\tabcolsep}{4pt}
\makeatletter
\renewcommand{\maketitle}{\begin{flushleft}\fontsize{15}{18}\selectfont\bfseries\@title\end{flushleft}\vspace{0.3em}}
\newcommand{\reportneedspace}[1]{\par\begingroup\dimen@=#1\relax
\vskip\z@\@plus\dimen@\penalty-100\vskip\z@\@plus-\dimen@
\vskip\dimen@\penalty9999\vskip-\dimen@\vskip\z@skip\endgroup}
\makeatother
""")
                presentation_path=directory/'report_presentation.json'
                presentation=json.loads(presentation_path.read_text()) if presentation_path.exists() else {}
                publication=presentation.get('publication_style',False)
                flowing=publication and presentation.get('flowing_layout',False)
                layout='publication_layout.lua' if publication else 'scientific_layout.lua'
                if flowing:
                    layout='publication_flow.lua'
                    with (directory/'report_layout.tex').open('a') as header:
                        header.write(r"""
\setlength{\LTpre}{5pt}
\setlength{\LTpost}{5pt}
\setlength{\parskip}{3pt plus 1pt minus 1pt}
\newcommand{\reportkeep}[1]{\par\begingroup
\dimen0=#1\relax\dimen2=\pagegoal\advance\dimen2 by-\pagetotal
\ifdim\dimen0>\dimen2\newpage\fi\endgroup}
\raggedbottom
""")
                shutil.copyfile(Path(__file__).with_name(layout),directory/'scientific_pages.lua')
            # Disable raw TeX/HTML from untrusted text. Pandoc invokes no shell escape.
            completed = subprocess.run(['pandoc', f'{request.report_stem}.md', '--from=markdown-raw_tex-raw_html',
                *(['--lua-filter=scientific_pages.lua'] if request.report_style=='scientific' else []),
                '--pdf-engine=xelatex', '-V', 'geometry:margin=0.7in', '-V', 'fontsize='+(('11pt' if publication else '10pt') if request.report_style=='scientific' else '9pt'),
                '-V', 'mainfont=DejaVu Sans', '-V', 'colorlinks=true',
                '-V', 'linestretch='+('1.02' if request.report_style=='scientific' else '1.04'), '-V', 'figurePlacement='+('htbp' if request.report_style=='scientific' and flowing else 'H'), '-H', 'report_layout.tex',
                '-o', f'{request.report_stem}.pdf'], cwd=directory, capture_output=True, timeout=90)
            (directory / 'pdf_render.log').write_bytes(completed.stderr)
            if completed.returncode:
                raise RuntimeError('PDFRenderFailed')
            pdf['status'] = 'succeeded'
        except Exception as exc:
            pdf.update(status='failed', error_code=type(exc).__name__)
    save_json(directory / 'report_render.json', pdf)
    save_json(directory / 'report_provenance.json', {'renderer_source_sha256': file_hash(__file__),
        'scientific_source_sha256':file_hash(Path(__file__).with_name('scientific_report.py')),
        'document_source_sha256':file_hash(Path(__file__).with_name('report_document.py')),
        'markdown_sha256': file_hash(directory/f'{request.report_stem}.md'),
        'values_sha256': file_hash(directory/'report_values.json')})
