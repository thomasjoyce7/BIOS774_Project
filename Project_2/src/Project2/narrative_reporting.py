"""Readable reports from explicit decisions and measured results, without LLM rewriting."""
import json
from pathlib import Path
import pandas as pd
from .io_utils import save_json


def fmt(value):
    return 'NA' if value is None else f'{value:.4g}' if isinstance(value, (float, int)) else str(value)


def cell(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + [
        '| ' + ' | '.join(cell(fmt(x)) for x in row) + ' |' for row in rows]


def decision_trace(directory, attempts, reviews, planning, retained):
    """Record only observable events; an unexecuted proposal is never a revision."""
    initial = (planning.get('proposed_plan') if planning['source'] in ('openai', 'provided') else None) or attempts[0]['plan']
    events = [{'step': 'Dataset inspection', 'actor': 'deterministic executor',
               'text': 'Training-only dataset characteristics recorded for planning.', 'artifact': 'planner_input.json'},
              {'step': 'Planning', 'actor': planning['source'],
               'text': initial['rationale'], 'artifact': 'plan.json'}]
    for attempt in attempts:
        index = attempt['index']
        events.append({'step': f'Execution attempt {index}', 'actor': 'deterministic executor',
            'text': f"{attempt['plan']['model']}: {attempt['status']}. {attempt.get('note', '')}",
            'artifact': attempt['directory'] + '/training_diagnostics.json'})
        metric_path = Path(directory)/attempt['directory']/'metrics.json'
        if metric_path.exists():
            events.append({'step': f'Validation attempt {index}', 'actor': 'deterministic evaluator',
                'text': 'Training/validation evidence saved before review; test metrics withheld.',
                'artifact': attempt['directory'] + '/metrics.json'})
        for record in [r for r in reviews if r['attempt'] == index]:
            review = record.get('review')
            events.append({'step': f'Review {record["round"]}', 'actor': record['source'],
                'text': (f"{review['decision']}: {review['rationale']}" if review else
                         'Review unavailable; retained completed artifacts without LLM acceptance.') +
                        (' Revision status: '+record['revision_status'] if 'revision_status' in record else ''),
                'artifact': attempt['directory']+'/review.json'})
    events.append({'step': 'Final retention', 'actor': 'deterministic orchestrator',
        'text': f'Retained completed attempt {retained}; each model checkpoint was selected on validation only. '
                'Retention follows the bounded workflow, not a cross-model test ranking.', 'artifact': 'attempts.json'})
    return events


def write_narrative_report(directory, plan, metrics, diagnostics, attempts, reviews,
                           planning, warnings, report_name, mode, files, overview,
                           summary=None, split_counts=None, retained=None):
    directory = Path(directory)
    manifest = json.loads((directory/'run.json').read_text()) if (directory/'run.json').exists() else {}
    if retained is None:
        retained = max(a['index'] for a in attempts if a['status'] == 'complete')
    initial = (planning.get('proposed_plan') if planning['source'] in ('openai', 'provided') else None) or attempts[0]['plan']
    source = planning['source']
    trace = decision_trace(directory, attempts, reviews, planning, retained)
    save_json(directory/'decision_trace.json', trace)
    title = 'MIMIC-IV conditional imputation' if plan.objective == 'imputation' else 'BloodMNIST synthetic image generation' if plan.dataset == 'bloodmnist' else 'MIMIC-IV synthetic patient generation'
    lines = [f'# {title}', '', f'Execution mode: **{mode}**. Planner source: **{source}**. Retained attempt: **{retained}**.', '',
             '## Dataset and objective', '', overview, '']
    inspection = summary
    if inspection is None and (directory/'inspection.json').exists():
        inspection = json.loads((directory/'inspection.json').read_text())
    if inspection:
        lines += [f"Available inspected samples: {inspection.get('n_samples', 'NA')}. Objective: {plan.objective}.", '']
    split_path = directory/'splits.json'
    if split_counts is None and split_path.exists():
        record = json.loads(split_path.read_text())
        split_counts = {k: len(v) for k,v in record.get('row_indices', record.get('archive_indices', {})).items()}
    if inspection and inspection.get('features'):
        kinds = [v['type'] for v in inspection['features'].values()]
        lines += [f"Features: {kinds.count('continuous')} continuous and {kinds.count('categorical')} categorical; "
                  f"{inspection.get('missing_cells', 'NA')} naturally missing cells. Missingness and rare categories constrain fitting and evaluation.", '']
    elif inspection and inspection.get('image_shape'):
        lines += [f"Image shape: {inspection['image_shape']}; training class counts: {inspection.get('train_class_counts', 'see inspection.json')}. "
                  'The unconditional models do not explicitly control cell class.', '']
    if split_counts:
        lines += ['Split/subset counts: '+', '.join(f'{k} {v}' for k,v in split_counts.items())+'.', '']
    if 'test' in metrics:
        lines += ['Test evaluation follows final attempt selection. Test metrics were not available to the Planner or Reviewer.', '']
    else:
        lines += ['Validation-only run: test metrics and plots are withheld; no test metrics were computed.', '']
    lines += ['## Agent planning decisions', '', f'Initial Planner output ({source}):', '', initial['rationale'], '',
              'The following choices are from the initial validated plan. The rationale above is the explicit recorded explanation; '
              'individual field reasons are not invented.', '']
    rows = [('Model', initial['model']), ('Preprocessing', ', '.join(f'{k}: {v}' for k,v in initial['preprocessing'].items())),
            ('Architecture', ', '.join(f'{k}: {v}' for k,v in initial['architecture'].items())),
            ('Training cap', f"{initial['training']['max_epochs']} epochs / {initial['training']['max_seconds']:g} seconds per attempt"),
            ('Batch / learning rate', f"{initial['training']['batch_size']} / {initial['training']['learning_rate']}"),
            ('Evaluation', ', '.join(f'{k}: {v}' for k,v in initial['evaluation'].items()))]
    lines += table(['Component', 'Agent decision'], rows)
    lines += ['', 'Deterministic constraints enforce supported tools, parameter bounds, train-only transforms, '
              'validation checkpointing, at most two reviews and at most one validated retraining. '
              'These constraints are imposed by the program. They are separate from the LLM decisions.', '',
              '## Agent decision trace', '', 'This trace summarizes observable actions and explicit outputs; it is not hidden chain-of-thought.', '']
    for i,event in enumerate(trace,1):
        text = event['text']
        if event['step'] == 'Planning':
            text = f"Selected {initial['model']} within the validated budget; explicit rationale is above."
        elif event['step'].startswith('Review '):
            record = next(r for r in reviews if event['step'] == f"Review {r['round']}")
            review = record.get('review')
            if review:
                text = f"Decision: {review['decision']}. Full rationale and cited evidence are below."
                if record.get('revision_status'):
                    text += ' Revision status: '+record['revision_status']+'.'
        lines += [f"{i}. **{event['step']} ({event['actor']}):** {text} See `{event['artifact']}`."]
    lines += ['', '## Training and generation results', '']
    lines += table(['Selected model', 'Completed epochs', 'Best epoch', 'Best validation criterion', 'Stop', 'Training seconds'],
                   [(plan.model, diagnostics['epochs_completed'], diagnostics['best_epoch'], diagnostics['best_validation_loss'], diagnostics['stop_reason'], diagnostics['training_seconds'])])
    lines += ['', f"Checkpoint criterion: {diagnostics.get('checkpoint_metric', 'Balanced reconstruction plus weighted KL')}. "
              'Training and validation may use different latent estimators; raw adversarial and VAE losses are not comparable.', '']
    history_path = directory/'training_history.csv'
    if history_path.exists():
        history = pd.read_csv(history_path)
        if 'validation_total' in history and len(history):
            first,last = history.validation_total.iloc[0],history.validation_total.iloc[-1]
            lines += [f'Validation objective: first {fmt(first)}, retained best {fmt(diagnostics["best_validation_loss"])}, last {fmt(last)}. '
                      'A late increase or plateau can reflect noise or overfitting; these curves alone do not establish either.', '']
    if plan.objective == 'imputation':
        lines += imputation_results(directory, metrics)
    elif plan.dataset == 'bloodmnist':
        lines += image_results(metrics, diagnostics)
    else:
        lines += tabular_results(metrics)
    lines += ['', '## Reviewer assessment and revisions', '',
              'Reviewers receive numerical training/validation evidence and artifact references. Images are not sent to the LLM; '
              'visual quality requires human inspection of the grids. Test results are withheld.', '']
    lines += table(['Attempt', 'Model', 'Execution', 'Outcome'], [(a['index'], a['plan']['model'],a['status'], a.get('note','')) for a in attempts])
    for record in reviews:
        review = record.get('review')
        lines += ['', f"Review {record['round']} of attempt {record['attempt']} — source **{record['source']}**.", '']
        if review is None:
            lines += ['No valid Reviewer assessment was returned; completion is not LLM acceptance.']
            continue
        lines += [f"Decision: **{review['decision']}**. {review['rationale']}", '',
                  f"Identified issue: {review['identified_issue'] or 'None stated.'}", '',
                  'Evidence cited: '+', '.join('`'+v+'`' for v in review['evidence'])+'.']
        if record.get('revision_status'):
            lines += ['', 'Revision handling: '+record['revision_status']+'.']
        if review['decision']=='revise' and review.get('revised_plan'):
            old=attempts[record['attempt']]['plan']; new=review['revised_plan']
            changed=[(section,key,old.get(section,{}).get(key),value) for section in ['preprocessing','architecture','training','generation','evaluation']
                     for key,value in new.get(section,{}).items() if value!=old.get(section,{}).get(key)]
            if old['model']!=new['model']: changed.insert(0,('model','choice',old['model'],new['model']))
            lines += ['']+table(['Section','Field','Before','Proposed'], changed)
    completed = [a for a in attempts if a['status']=='complete']
    if len(completed)<2:
        lines += ['', 'No completed retraining comparison is available; no improvement from revision is claimed.']
    else:
        rows=[]
        for a in completed:
            d=json.loads((directory/a['directory']/'training_diagnostics.json').read_text())
            rows.append((a['index'],a['plan']['model'],d['best_validation_loss'],d.get('checkpoint_metric','Balanced reconstruction plus weighted KL')))
        lines += ['']+table(['Attempt','Model','Best validation criterion','Definition'],rows)
        lines += ['', 'Scores can be compared only when definitions match. Retaining a revised attempt does not itself prove improvement.']
    lines += ['', '## Proposed downstream use', '', plan.downstream_use, '',
              'This is the retained plan’s proposed use. No downstream predictive or clinical utility experiment was performed.', '',
              '## Final assessment and limitations', '',
              'Successful execution demonstrates the modeling workflow. Descriptive fidelity, plausible samples or near-unit diversity '
              'do not establish biological validity, generalizability or a privacy guarantee.', '']
    limitations=list(warnings)+diagnostics.get('warnings',[])
    for result in metrics.values(): limitations+=result.get('limitations',[])
    if mode=='mock': limitations+=['Mock decisions verify integration, not autonomous live LLM judgment.']
    if source=='fallback': limitations+=['The Planner fell back; this run does not demonstrate a successful live planning decision.']
    lines += ['- '+v for v in dict.fromkeys(limitations)]
    lines += ['', '## Figures', '', 'Representative grids and learning curves are diagnostic evidence; visual interpretations are not inferred by the numerical Reviewer.', '']
    # Keep main report short; fixed-noise intermediates remain linked as supplements.
    primary=[f for f in files if 'prior_epoch_' not in f]
    lines += [f'![{name}](figures/{name})\n' for name in primary]
    snapshots=[f for f in files if 'prior_epoch_' in f]
    if snapshots: lines += ['Fixed-noise snapshots: '+', '.join(f'[{Path(f).stem}](figures/{f})' for f in snapshots)+'.', '']
    lines += ['', '## Reproducibility', '',
              f"Run ID: `{manifest.get('preview_source_run', directory.name)}`. Seed: `{manifest.get('seed', 'see run.json')}`. Retained attempt: `{retained}`. "
              f"Planner model: `{manifest.get('planner_model', 'see run.json')}`; Reviewer model: `{manifest.get('reviewer_model', 'see run.json')}`.", '',
              'Selected checkpoint: `model_checkpoint.pt`; selected configuration: `validated_plan.json`; initial plan: `plan.json`; '
              'all attempts and reviews: `attempts.json`, `reviewer_decisions.json`; readable event source: `decision_trace.json`. '
              'Complete metrics, diagnostics, software versions, source/data hashes, split assignments, preprocessing and masks '
              'remain in their JSON/NPZ artifacts. API response IDs, model identifiers, usage and status are in `api_calls.jsonl` '
              'when live calls were attempted. No API calls are made to render this report.']
    (directory/f'{report_name}.md').write_text('\n'.join(lines)+'\n')


def imputation_results(directory, metrics):
    rows=[];lines=['### Masked-value evaluation','','Only artificially hidden originally observed values are scored; natural missing entries have no known ground truth.','']
    for split,result in metrics.items():
        for name,item in result['per_variable'].items(): rows.append({'split':split,'variable':name,**item})
    pd.DataFrame(rows).to_csv(directory/'imputation_comparison.csv',index=False)
    keys=['vae_mae','baseline_mae','vae_rmse','baseline_rmse','vae_accuracy','baseline_accuracy']
    lines+=table(['Split','Variable','N','VAE MAE','Baseline MAE','VAE RMSE','Baseline RMSE','VAE accuracy','Baseline accuracy'],
                 [(r['split'],r['variable'],r['n_evaluated'],*[r.get(k) for k in keys]) for r in rows])
    for split,result in metrics.items():
        wins,ties,losses=[],[],[]
        for name,item in result['per_variable'].items():
            if not item['n_evaluated']: continue
            delta=item['baseline_mae']-item['vae_mae'] if item['type']=='continuous' else item['vae_accuracy']-item['baseline_accuracy']
            (wins if delta>1e-12 else losses if delta< -1e-12 else ties).append(name)
        lines+=['',f"{split}: lower MAE / higher accuracy than baseline: {', '.join(wins) or 'none'}; ties: {', '.join(ties) or 'none'}; worse: {', '.join(losses) or 'none'}."]
    lines+=['','Small per-variable counts prevent reliable superiority claims. Do not pool errors measured in years and days. '
            'The baseline is fit on training patients only. Observed patient values are preserved; posterior-mean decoding fills missing entries. '
            'This is point imputation, not calibrated multiple imputation. MCAR masking does not establish effectiveness under MAR/MNAR missingness.']
    return lines


def image_results(metrics, diagnostics):
    lines=['### Image fidelity and diversity','','Pooled 7×7 RGB features are handcrafted diagnostics, not FID or biological/perceptual validation. '
           'A diversity ratio near 1 does not establish realistic images.','']
    lines+=table(['Reference','N real','N generated','Mean RMSE','SD RMSE','Nearest RMSE','Diversity ratio','Exact pixel matches'],
                 [(split,r['n_reference'],r['n_generated'],r['features']['mean_rmse'],r['features']['std_rmse'],r['features']['symmetric_nearest_rmse'],r['features']['diversity_ratio'],r['nearest_neighbors']['exact_pixel_matches']) for split,r in metrics.items()])
    lines+=['']+table(['Reference','Channel','Histogram TV'],[(split,c,v['histogram_total_variation']) for split,r in metrics.items() for c,v in r['per_channel_pixels'].items()])
    if diagnostics.get('posterior'):
        p=diagnostics['posterior'];lines+=['',f"Latent diagnostics: mean KL {fmt(p['mean_kl'])}; active axes {p['active_axes_variance_gt_0_01']}; possible-collapse heuristic {p['possible_posterior_collapse']}. This flag alone is not a diagnosis."]
    lines+=['','Nearest-neighbor checks use a bounded training reference subset, not the complete training set. '
            'They neither rule out memorization nor provide a privacy guarantee. ConvVAE can blur; GAN can show checkerboard artifacts or collapse. '
            'Inspect representative grids and fixed-noise snapshots before making visual-quality claims.']
    return lines


def tabular_results(metrics):
    lines=['### Distribution fidelity','','KS is unitless; Wasserstein is in original units; categorical TV ranges from 0 to 1. These are descriptive comparisons.','']
    lines+=table(['Reference','Continuous feature','KS','Wasserstein'],[(s,c,v.get('ks_statistic'),v.get('wasserstein_distance')) for s,r in metrics.items() for c,v in r['continuous'].items()])
    lines+=['']+table(['Reference','Categorical feature','TV','Absent real categories'],[(s,c,v['total_variation'],', '.join(v['reference_categories_absent_from_synthetic']) or 'None') for s,r in metrics.items() for c,v in r['categorical'].items()])
    rows=[]
    for split,result in metrics.items():
        diffs=[a['absolute_difference'] for a in result['associations'] if a['absolute_difference'] is not None]
        nn=result['nearest_neighbors'];rows.append((split,sum(diffs)/len(diffs) if diffs else None,nn['minimum'],nn['close_matches'],nn['exact_matches']))
    lines+=['','### Associations, plausibility and nearest neighbors','']+table(['Reference','Mean association discrepancy','Min Gower','Close matches','Exact matches'],rows)
    for split,result in metrics.items():
        lines+=['',split+' plausibility: '+ '; '.join(f'{k}: {v}' for k,v in result['plausibility'].items())+'.']
    lines+=['','The 100-patient demo supports a limited software proof of concept. Rare labels, tiny held-out splits and noisy association '
            'estimates constrain interpretation. Generated age/LOS are nonnegative by clipping, which can create boundary spikes. '
            'Prior samples are new records, not training-row reconstructions. Detailed associations and category frequencies are saved separately.']
    return lines
