"""Re-render an existing run into a separate preview directory without fitting or APIs."""
import argparse
import json
from pathlib import Path
import shutil
from .schemas import Plan, ImagePlan
from .narrative_reporting import write_narrative_report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--concise',action='store_true',help='Render the current concise report from saved artifacts only.')
    parser.add_argument('--pdf',action='store_true',help='Also export the rendered Markdown to PDF.')
    args=parser.parse_args(argv)
    source=args.source.resolve();target=args.output_dir.resolve()
    if target==source or target.is_relative_to(source):
        parser.error('Preview must be separate from the original run.')
    if args.concise:
        from .concise_reporting import render_saved_run, export_pdf
        from .io_utils import file_hash, save_json
        hashes=lambda:{str(p.relative_to(source)):file_hash(p) for p in source.rglob('*') if p.is_file()}
        before=hashes()
        target.mkdir(parents=True,exist_ok=False)
        render_saved_run(source,target,'preview')
        if args.pdf:
            export_pdf(target/'preview.md')
        if hashes()!=before:
            raise RuntimeError('Source evidence changed during rendering.')
        save_json(target/'preview_provenance.json',{'source_directory':str(source),'source_files_sha256':before,
            'source_evidence_unchanged':True,'new_training':False,'new_api_calls':False,'new_evaluation':False})
        print(target/('preview.pdf' if args.pdf else 'preview.md'))
        return 0
    shutil.copytree(source,target)  # Refuse overwriting; preserve original provenance and artifacts.
    read=lambda name: json.loads((target/name).read_text())
    data=read('validated_plan.json');plan=(ImagePlan if data['dataset']=='bloodmnist' else Plan).model_validate(data)
    manifest=read('run.json')
    manifest['preview_source_run']=source.name
    (target/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')
    from .io_utils import file_hash, save_json
    save_json(target/'preview_provenance.json', {'source_directory':str(source), 'kind':'Stage 4A format preview only',
        'renderer_sha256':file_hash(Path(__file__).with_name('narrative_reporting.py')), 'new_training':False, 'new_api_calls':False})
    files=[p.relative_to(target/'figures').as_posix() for p in sorted((target/'figures').rglob('*.png'))]
    write_narrative_report(target,plan,read('metrics.json'),read('training_diagnostics.json'),
        read('attempts.json'),read('reviewer_decisions.json'),read('plan.json'),manifest.get('warnings',[]),
        'preview',manifest['mode'],files,
        f'Stage 4A report-format preview from historical run `{source.name}`. No new experiment or API call; '
        'all source/mode labels describe the original run.',retained=manifest['retained_attempt'])
    # Synthetic-generation CSV supplements were created by its original report writer.
    if args.pdf:
        from .concise_reporting import export_pdf
        export_pdf(target/'preview.md')
    print(target/('preview.pdf' if args.pdf else 'preview.md'))


if __name__=='__main__':
    main()
