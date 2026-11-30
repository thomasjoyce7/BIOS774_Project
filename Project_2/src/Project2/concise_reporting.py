"""Artifact-only scientific summaries. No training, evaluation, or API dependencies."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import re
import shutil
import subprocess
from .io_utils import file_hash, save_json
from .report_presentation import table, fmt, downstream_table, budget_table


def read(directory, name, default=None):
    path = directory/name
    return json.loads(path.read_text()) if path.exists() else default


def excerpt(text, limit=145):
    """Extract complete recorded sentences, without inventing rationale."""
    result = []
    for sentence in re.split(r'(?<=[.!?])\s+', text.strip()):
        if result and len((' '.join(result+[sentence])).split()) > limit:
            break
        result.append(sentence)
    return ' '.join(result)


def planning_label(directory):
    payload = read(directory, 'planner_input.json', {})
    manifest = read(directory, 'run.json', {})
    if payload.get('historical_evidence') or payload.get('inspection', {}).get('calibration_evidence'):
        return 'experience-informed (historical calibration supplied)'
    return manifest.get('planning_mode', payload.get('planning_mode', 'not recorded; no historical context in saved input'))


def figure_caption(name, plan, metrics):
    if name=='training.png':
        return 'Training curves and validation checkpoint diagnostics. Test measurements were excluded from checkpoint selection.'
    if name=='diagnostics/real_generated.png':
        return 'Real validation images and independent synthetic prior samples. Corresponding positions are not reconstructions or class-matched pairs. Images were not supplied to the API Reviewer.'
    if name=='nearest_training.png':
        return 'Synthetic samples with their nearest saved training-reference images in pixel RMSE. Positions show similarity screening, not proof of privacy or originality; the API Reviewer received numeric diagnostics only.'
    if name=='real_training.png':
        return 'Representative real RGB images from the saved training reference.'
    if name=='generated.png':
        return 'Samples from the retained image model; visual variation alone does not establish biological realism.'
    feature=Path(name).stem.replace('_',' ')
    if name in ('age_at_admission.png','length_of_stay_days.png'):
        units='years' if name=='age_at_admission.png' else 'days'
        return f'Real-reference and synthetic {feature} distributions ({units}).'+(' Test curves were produced after final selection.' if 'test' in metrics else ' No test partition was evaluated.')
    return f'Observed-category proportions for {feature}: real references versus generated records. Selected grouping, if any, was applied consistently.'


def section(directory, *, include_dataset=True):
    manifest = read(directory, 'run.json', {})
    plan = read(directory, 'validated_plan.json')
    planning = read(directory, 'plan.json', {})
    initial = read(directory, 'attempts.json')[0]['plan']
    diagnostics = read(directory, 'training_diagnostics.json')
    metrics = read(directory, 'metrics.json')
    reviews = read(directory, 'reviewer_decisions.json', [])
    attempts = read(directory, 'attempts.json', [])
    payload = read(directory, 'planner_input.json', {})
    split = read(directory, 'splits.json', {})
    counts = {k: len(v) for k,v in split.get('row_indices', split.get('archive_indices', {})).items()}
    task = plan['objective']
    objective = payload.get('user_objective') or manifest.get('user_objective') or 'No separate natural-language objective recorded.'
    lines = ['## User request and dataset', '', objective, ''] if include_dataset else ['## Conditional imputation', '', objective, '']
    if include_dataset:
        description = ('Small mixed-type patient cohort with natural missingness.' if plan['dataset']=='mimic' else
                       'Unconditional generation of 28 × 28 RGB blood-cell images; official partitions preserved.')
        lines += [description, '']
    lines += table(['Item', 'Recorded setting'], [('Task',task), ('Planning mode',planning_label(directory)),
        ('Execution / Planner source', f"{manifest.get('mode', 'unknown')} / {planning.get('source', 'unknown')}"),
        ('Sample size', sum(counts.values()) if counts else read(directory, 'inspection.json', {}).get('n_samples', 'not recorded')),
        ('Partition sizes', ', '.join(f'{k}: {v}' for k,v in counts.items()))])
    if plan['dataset']=='bloodmnist':
        from .image_report_details import dataset_tables
        lines += ['']+dataset_tables(read(directory,'inspection.json',{}), split)
    lines += ['', '## Planner decision', '', excerpt(initial['rationale']), '']
    from .tabular_report_details import candidate_tables, grouping_tables
    lines += candidate_tables(initial)
    summary=initial.get('decision_summary') or {}
    if plan['dataset']=='bloodmnist':
        from .image_report_details import planner_details, configuration_tables
        lines += planner_details(initial)
        lines += ['', '## Preprocessing and hyperparameters', '']
        if summary.get('preprocessing_rationale'):
            lines += ['Initial Planner preprocessing rationale: '+summary['preprocessing_rationale'], '']
        if summary.get('hyperparameter_rationale'):
            lines += ['Initial Planner hyperparameter rationale: '+summary['hyperparameter_rationale'], '']
        lines += configuration_tables(plan)
    else:
        lines += table(['Choice', 'Initial validated plan'], [('Model',initial['model']),
            ('Latent dimension',initial['architecture']['latent_dim']),
            ('Capacity', initial['architecture'].get('hidden_dims', initial['architecture'].get('base_channels'))),
            ('Epoch / time cap',f"{initial['training']['max_epochs']} / {initial['training']['max_seconds']} s"),
            ('Batch / learning rate',f"{initial['training']['batch_size']} / {initial['training']['learning_rate']}"),
            ('Evaluation', ', '.join(str(v) for v in initial['evaluation'].values()).replace('_',' '))])
        summary=initial.get('decision_summary') or {}
        if summary.get('hyperparameter_rationale'):
            lines += ['', excerpt(summary['hyperparameter_rationale'],70), '']
        lines += ['', '## Preprocessing and category grouping', '']
        if summary.get('preprocessing_rationale'):
            lines += [excerpt(summary['preprocessing_rationale'],70), '']
        preprocessing=plan['preprocessing']
        if plan['dataset']=='mimic':
            lines += ['Continuous variables used training-only standard scaling; the LOS transform was '+preprocessing['los_transform']+'.', '']
            if summary.get('missingness_handling'):
                lines += [excerpt(summary['missingness_handling'],60), '']
            lines += grouping_tables(read(directory, 'category_grouping.json',read(directory, 'preprocessing.json',{}).get('category_grouping',{})))
        else:
            lines += ['Image normalization in the retained plan: '+preprocessing['normalization'].replace('_',' ')+'.', '']
    lines += budget_table(manifest,plan)
    lines += ['## Training and evaluation', '',
        'Planning used training summaries; validation supported checkpoint selection and review. Held-out test evaluation followed final model selection.', '']
    if summary.get('primary_evaluation'):
        lines += ['Planned primary criteria: '+summary['primary_evaluation']+' Secondary diagnostics: '+summary['secondary_diagnostics'], '']
    lines += table(['Status', 'Epochs', 'Best epoch', 'Best validation objective', 'Training seconds'],
        [(manifest.get('status','unknown'), diagnostics['epochs_completed'],diagnostics['best_epoch'],diagnostics['best_validation_loss'],diagnostics['training_seconds'])])
    if diagnostics.get('checkpoint_metric'):
        lines += ['', 'Checkpoint criterion: '+diagnostics['checkpoint_metric'], '']
    if plan['dataset']=='bloodmnist':
        lines += ['', 'Fidelity uses handcrafted pooled 7 × 7 RGB features; images were not supplied to the API Reviewer.', '']
    if 'test' not in metrics:
        lines += ['', 'Validation-only run: test metrics and plots are withheld.', '']
    if task == 'imputation':
        lines += ['', 'Artificially masked observed targets; baseline is training mean/mode. Improvement means lower MAE / higher accuracy than baseline. MAE uses original units; categorical scores are accuracy.', '']
        lines += table(['Split','Variable','N','VAE','Baseline'], [(s,n,r['n_evaluated'],r.get('vae_mae',r.get('vae_accuracy')),r.get('baseline_mae',r.get('baseline_accuracy')))
            for s,result in metrics.items() if s in ('validation','test') for n,r in result['per_variable'].items()])
    elif plan['dataset']=='bloodmnist':
        from .image_report_details import metric_tables as image_metric_tables
        lines += ['']+image_metric_tables(metrics)
    else:
        from .tabular_report_details import metric_tables
        lines += metric_tables(metrics)
    lines += ['', '## Figures and diagnostics', '']
    names = ['training.png']
    if plan['dataset']=='bloodmnist':
        names += (['diagnostics/real_generated.png'] if (directory/'figures/diagnostics/real_generated.png').exists() else ['real_training.png', 'generated.png'])
        names += ['nearest_training.png']
    elif task != 'imputation':
        names += ['age_at_admission.png', 'length_of_stay_days.png',
                  'gender.png', 'insurance.png', 'race.png', 'admission_type.png']
    for name in names:
        if (directory/'figures'/name).exists():
            caption=figure_caption(name,plan,metrics)
            lines += ['',f'![{caption}](assets/{directory.name}/figures/{name}){{width=95%}}']
    lines += ['', '## Reviewer decision', '']
    invalid=[r for r in reviews if not r.get('review')]
    if invalid:
        lines += [f'{len(invalid)} review response(s) were unavailable or failed validation; details remain in technical logs.', '']
    for record in reviews:
        review = record.get('review')
        if review:
            rationale=review['rationale']
            text=rationale if all(label in rationale for label in ('Technical success','Generative quality','Retraining decision')) else excerpt(rationale)
            lines += ['::: {.reviewer-rationale}',f"**{review['decision']} — source: {record['source']}.** {text}",':::', '']
            if record.get('revision_status'):
                lines += ['Revision handling: '+record['revision_status']+'.', '']
    if not any(r.get('review') for r in reviews):
        lines += ['No valid Reviewer assessment is available. Artifact retention does not constitute LLM acceptance.', '']
    completed=[a for a in attempts if a['status']=='complete']
    lines += [f"Retraining: {'no' if len(attempts)==1 else 'attempted; '+str(len(completed))+' completed attempts'}. Retained attempt: {manifest.get('retained_attempt','see source artifacts')}.", '']
    for record in reviews:
        review = record.get('review')
        if review and review.get('revised_plan'):
            old = next(a['plan'] for a in attempts if a['index']==record['attempt'])
            new = review['revised_plan']
            changes = [(group, key, old.get(group,{}).get(key), value) for group in ('architecture','preprocessing','training','generation','evaluation') for key,value in new[group].items() if old.get(group,{}).get(key)!=value]
            if old['model']!=new['model']: changes.insert(0,('model','choice',old['model'],new['model']))
            lines += table(['Component','Parameter','Before','Requested'],changes)+['']
    if len(completed)>1:
        rows=[]
        for a in completed:
            d=read(directory/a['directory'],'training_diagnostics.json',{})
            rows.append((a['index'],a['plan']['model'],d.get('best_validation_loss'),d.get('checkpoint_metric','not recorded')))
        lines += table(['Attempt','Model','Best validation criterion','Definition'],rows)
        lines += ['', 'Compare only matching criterion definitions and feature representations. Model, grouping, LOS-transform or loss-weight changes can alter the objective; retention alone does not establish improvement.', '']
    timeline = ['Dataset inspected',f"Planner selected {initial['model']}",'Model trained and evaluated']
    timeline += [f"Reviewer {'accepted' if r['review']['decision']=='accept' else 'requested a revision'} ({r['source']})" for r in reviews if r.get('review')]
    if len(attempts)>1: timeline += ['Revision attempted; outcome recorded above']
    timeline += ['Final checkpoint retained']
    lines += ['**Decision timeline:** '+ ' → '.join(timeline), '', '## Downstream Use Recommendations', '']
    lines += downstream_table(reviews,manifest.get('retained_attempt',attempts[-1]['index']))
    lines += ['## Final assessment and reproducibility', '',
        'Technical completion did not establish statistical adequacy or downstream utility. The Planner proposed potential uses before training; application-level recommendations, when recorded, came from the Reviewer above.', '']
    if task=='imputation':
        caveat='Sparse per-variable counts cannot establish superiority. Observed values are preserved; point imputation supplies no calibrated multiple-imputation uncertainty. MCAR masking does not establish MAR/MNAR performance.'
    elif plan['dataset']=='mimic':
        caveat='The 100-patient demo yields unstable associations and rare-category estimates; missingness and boundary clipping further constrain interpretation. Nearest-neighbor checks do not establish privacy.'
    else:
        caveat='Handcrafted pooled RGB fidelity/diversity and bounded training-neighbor checks do not establish biological realism, class coverage, clinical utility, or privacy.'
    lines += [caveat, '']
    if manifest.get('mode')=='mock' or planning.get('source') in ('fallback','provided'):
        lines += ['Mock, fallback, or supplied planning demonstrates integration rather than independent live LLM judgment.', '']
    visual=read(directory,'report_time_assessment.json')
    if visual: lines += ['Report-time visual assessment (separate from the API Reviewer): '+visual['assessment'], '']
    lines += [f"Reproducibility: run `{directory.name}`, seed {manifest.get('seed','not recorded')}. Full plans, reviews, metrics, checkpoint, histories and provenance remain in the source run.", '']
    return lines


def render_saved_run(source, destination, stem, *, allow_run_output=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not allow_run_output and (destination==source or destination.is_relative_to(source)):
        raise ValueError('Reports must be separate from source evidence.')
    destination.mkdir(parents=True, exist_ok=True)
    if not allow_run_output and (destination/(stem+'.md')).exists():
        raise FileExistsError('Refuse overwriting an existing report.')
    if (source/'figures').exists():
        shutil.copytree(source/'figures',destination/'assets'/source.name/'figures',dirs_exist_ok=True)
    plan = read(source, 'validated_plan.json')
    title='MIMIC-IV conditional imputation' if plan['objective']=='imputation' else 'MIMIC-IV synthetic patient generation' if plan['dataset']=='mimic' else 'BloodMNIST synthetic image generation'
    lines=['# '+title, '']+section(source)
    if allow_run_output:
        original=destination/(stem+'.md')
        if original.exists(): original.rename(destination/(stem+'.detailed.md'))
    (destination/(stem+'.md')).write_text('\n'.join(lines)+'\n')


def export_pdf(markdown):
    """Keep TeX caches writable without changing the user's home configuration."""
    markdown = Path(markdown).resolve()
    with tempfile.TemporaryDirectory(prefix='bios774-tex-') as cache:
        env = dict(os.environ, TEXMFVAR=cache+'/var', TEXMFCONFIG=cache+'/config', TEXMFCACHE=cache+'/cache', XDG_CACHE_HOME=cache+'/xdg')
        from .report_presentation import prepare_pdf_ast, PDF_HEADER
        parsed=subprocess.run(['pandoc',markdown.name,'-t','json'],cwd=markdown.parent,env=env,capture_output=True,text=True)
        if parsed.returncode:
            raise RuntimeError('Markdown parsing failed: '+parsed.stderr[-1000:])
        document=prepare_pdf_ast(json.loads(parsed.stdout))
        header=Path(cache)/'report-header.tex';header.write_text(PDF_HEADER)
        result = subprocess.run(['pandoc','-f','json','-o',markdown.with_suffix('.pdf').name,
            '--pdf-engine=xelatex','--include-in-header',str(header),'-V','geometry:margin=0.7in','-V','fontsize=10pt',
            '-V','mainfont:DejaVu Sans',
            '-V','monofont:DejaVu Sans Mono'],
            cwd=markdown.parent,env=env,capture_output=True,text=True,input=json.dumps(document))
        markdown.with_suffix('.pdf.log').write_text(result.stderr)
        if result.returncode:
            raise RuntimeError('PDF rendering failed: '+result.stderr[-2000:])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mimic-generation',type=Path,required=True)
    parser.add_argument('--mimic-imputation',type=Path,required=True)
    parser.add_argument('--bloodmnist',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--pdf',action='store_true')
    args=parser.parse_args(argv)
    dest=args.output_dir.resolve()
    sources=[args.mimic_generation.resolve(),args.mimic_imputation.resolve(),args.bloodmnist.resolve()]
    if any(dest==p or dest.is_relative_to(p) or p.is_relative_to(dest) for p in sources):
        parser.error('Output must be separate from all source evidence.')
    dest.mkdir(parents=True,exist_ok=False)
    before={str(p):{str(f.relative_to(p)):file_hash(f) for f in p.rglob('*') if f.is_file()} for p in sources}
    for p in sources:
        shutil.copytree(p/'figures',dest/'assets'/p.name/'figures')
    first=['# MIMIC-IV: generation and conditional imputation','']+section(sources[0])+section(sources[1],include_dataset=False)
    second=['# BloodMNIST: synthetic image generation','']+section(sources[2])
    for name,lines in [('generated_report_1',first),('generated_report_2',second)]:
        (dest/(name+'.md')).write_text('\n'.join(lines)+'\n')
        if args.pdf:
            export_pdf(dest/(name+'.md'))
        print(dest/(name+'.md'))
    after={str(p):{str(f.relative_to(p)):file_hash(f) for f in p.rglob('*') if f.is_file()} for p in sources}
    if before!=after: raise RuntimeError('Source evidence changed during rendering.')
    save_json(dest/'render_provenance.json',{'source_files_sha256':before,'source_evidence_unchanged':True,'new_training':False,'new_api_calls':False,'new_evaluation':False,
        'renderer_sha256':file_hash(Path(__file__)),
        'reports_sha256':{p.name:file_hash(p) for p in dest.iterdir() if p.suffix in ('.md','.pdf')}})
    return 0


if __name__=='__main__':
    raise SystemExit(main())
