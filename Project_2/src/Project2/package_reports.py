"""Package final dataset reports and figures without refitting or making API calls."""
import argparse
import json
from pathlib import Path
import re
import shutil
from .io_utils import file_hash, save_json


def load_final_run(path, dataset, objective):
    path=Path(path).resolve()
    manifest=json.loads((path/'run.json').read_text())
    plan=json.loads((path/'validated_plan.json').read_text())
    if (manifest['status']!='complete' or manifest['evaluation_mode']!='final' or
        manifest['planner_source']!='openai' or not manifest.get('reviewer_sources') or
        (any(source!='openai' for source in manifest['reviewer_sources']) and
         not (manifest.get('review_recovery', {}).get('completed') and manifest['reviewer_sources'][-1]=='openai'))):
        raise ValueError('Packaging requires a completed final run with valid live Planner/Reviewer decisions.')
    if plan['dataset']!=dataset or plan['objective']!=objective:
        raise ValueError('Run does not match the requested report objective.')
    metrics=json.loads((path/'metrics.json').read_text())
    if 'test' not in metrics:
        raise ValueError('Final test evaluation is missing.')
    return path,manifest


def copy_report(run, manifest, destination):
    asset=destination/'assets'/run.name
    asset.mkdir(parents=True,exist_ok=True)
    if (run/'figures').exists():
        shutil.copytree(run/'figures',asset/'figures',dirs_exist_ok=True)
    text=(run/manifest['report']).read_text()
    def link(match):
        target=match.group(1)
        if target.startswith('figures/'):
            if not (run/target).is_file(): raise ValueError('Missing report figure: '+target)
            return ']('+f'assets/{run.name}/'+target+')'
        return match.group(0)
    text=re.sub(r'\]\(([^)]+)\)',link,text)
    assessment=run/'report_time_assessment.json'
    if assessment.exists():
        observation=json.loads(assessment.read_text())
        text+='\n## Report-time inspection\n\n'+observation['scope']+'\n\n'+observation['assessment']+'\n'
    return text


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mimic-generation',type=Path)
    parser.add_argument('--mimic-imputation',type=Path)
    parser.add_argument('--bloodmnist',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv)
    if bool(args.mimic_generation)!=bool(args.mimic_imputation):
        parser.error('Provide both MIMIC objectives together.')
    if not args.mimic_generation and not args.bloodmnist:
        parser.error('Provide MIMIC runs and/or a BloodMNIST run.')
    dest=args.output_dir.resolve();dest.mkdir(parents=True,exist_ok=True)
    metadata_path=dest/'reports.json'
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    selections={}
    if args.mimic_generation:
        generation=load_final_run(args.mimic_generation,'mimic','synthetic_generation')
        imputation=load_final_run(args.mimic_imputation,'mimic','imputation')
        if generation[1]['seed'] != imputation[1]['seed'] or json.loads((generation[0]/'splits.json').read_text())['row_indices'] != json.loads((imputation[0]/'splits.json').read_text())['row_indices']:
            raise ValueError('MIMIC objectives must use the same seeded patient split.')
        sections=['# MIMIC-IV: synthetic generation and conditional imputation', '',
            'This dataset report contains two separate objectives. Each section preserves the actual live '
            'Planner/Reviewer decisions, measured results and limitations from its source run. '
            'The same seeded patient split is used; test evaluation occurs after selection in each workflow. '
            'This generated analysis report is separate from the student’s written course report.', '',
            '**Interpretation of the recorded Planner text:** the Planner receives only training inspection. '
            'Its statements that held-out patients are unavailable describe its restricted input, not the actual study split. '
            'The executor uses 70 training, 15 validation and 15 test patients; validation supports selection and test follows retention. '
            'The original LLM rationale is preserved verbatim below, including this imprecise wording.', '']
        for run,manifest in [generation,imputation]:
            body=copy_report(run,manifest,dest)
            sections += [f'Source run: `{run.name}`; complete artifacts: [{manifest["report"]}]({run.as_posix()}/{manifest["report"]}).', '',
                         re.sub(r'^(#+) ',r'#\1 ',body,flags=re.MULTILINE), '']
        (dest/'generated_report_1.md').write_text('\n'.join(sections))
        selections['generated_report_1.md']=[generation[0],imputation[0]]
    if args.bloodmnist:
        run,manifest=load_final_run(args.bloodmnist,'bloodmnist','synthetic_generation')
        body=copy_report(run,manifest,dest)
        lines=body.splitlines()
        lines[1:1]=['',f'Source run: `{run.name}`; complete artifacts: [{manifest["report"]}]({run.as_posix()}/{manifest["report"]}).']
        (dest/'generated_report_2.md').write_text('\n'.join(lines)+'\n')
        selections['generated_report_2.md']=[run]
    for report,runs in selections.items():
        metadata[report]={'source_runs':[str(run) for run in runs],
            'source_manifest_sha256':{run.name:file_hash(run/'run.json') for run in runs},
            'report_sha256':file_hash(dest/report),'new_api_calls':False,'new_training':False}
        print(dest/report)
    save_json(metadata_path,metadata)


if __name__=='__main__':
    main()
