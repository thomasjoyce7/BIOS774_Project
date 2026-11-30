"""Explicit, one-way final-test control. Never imported by development orchestration.

Run `python -m project4.final_evaluation --help`. Only trusted current-run model
bundles are deserialized. No planner, reviewer, optimizer, fit or revision occurs.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .io import file_hash,save_json
from .contracts import AnalysisRequest,AnalysisPlan,ExecutionResult


def freeze(directory,task_ids,exposure_note,label_source=None,label_id_column='ecg_id'):
    directory=Path(directory).resolve();path=directory/'final_test_lock.json'
    if path.exists():raise ValueError('Final test lock already exists')
    selection=json.loads((directory/'final_selection.json').read_text())
    if not selection.get('locked') or not selection.get('scientifically_accepted'):raise ValueError('Complete scientifically accepted development selection required')
    if not exposure_note.strip():raise ValueError('Previous test exposure must be disclosed')
    plan=AnalysisPlan.model_validate_json((directory/'plan.json').read_text())
    results={r.task_id:r for r in [ExecutionResult.model_validate(x) for x in json.loads((directory/'results.json').read_text())]}
    tasks={t.task_id:t for t in plan.tasks};chosen=[];files={}
    if not task_ids or len(set(task_ids))!=len(task_ids):raise ValueError('Prespecify unique final model/comparator IDs')
    for name in task_ids:
        task=tasks[name];result=results[name]
        if result.status!='succeeded':raise ValueError('Cannot freeze failed model')
        kinds={a.kind for a in result.artifacts}
        if task.module_id=='classification' and 'frozen_classifier' in kinds:
            if len(task.depends_on)!=1 or tasks[task.depends_on[0]].module_id!='preprocessing' or tasks[task.depends_on[0]].depends_on:raise ValueError('Final classifier requires one direct portable preprocessing task')
            parent=tasks[task.depends_on[0]]
            request=AnalysisRequest.model_validate_json((directory/'request.json').read_text())
            if any(m.kind not in ('tabular','numerical','representation') or m.format=='tenx_counts' for m in request.dataset.modalities if m.name in parent.input_modalities):raise ValueError('Unsupported portable preprocessing input')
            if not any(a.kind=='frozen_preprocessing' for a in results[parent.task_id].artifacts):raise ValueError('Frozen preprocessing is unavailable')
            chosen.append({'task_id':name,'adapter':'classifier','preprocessing_task':parent.task_id})
        elif task.module_id=='project3_representation' and task.parameters.method in ('ecg_cnn','supervised_fusion'):
            native=Path(next(a.path for a in result.artifacts if Path(a.path).name=='input_preprocessing.json')).parent
            prep=json.loads((native/'input_preprocessing.json').read_text())
            if 'waveform_mean' not in prep:raise ValueError('Only raw waveform supervised checkpoints supported')
            chosen.append({'task_id':name,'adapter':'waveform','native':str(native)})
        else:raise ValueError('Final-test adapter unavailable for this fitted model; no implicit retraining')
        for r in [result]+[results[p] for p in task.depends_on]:
            for a in r.artifacts:
                if not Path(a.path).is_file() or file_hash(a.path)!=a.sha256:raise ValueError('Model/evidence hash mismatch')
                files[str(Path(a.path).resolve())]=a.sha256
            files.update(r.provenance.source_hashes);files.update(r.provenance.input_hashes)
    for name in ('request.json','plan.json','results.json','review_history.json','final_selection.json'):
        files[str(directory/name)]=file_hash(directory/name)
    if label_source:
        label_source=str(Path(label_source).resolve());files[label_source]=file_hash(label_source)
        request=AnalysisRequest.model_validate_json((directory/'request.json').read_text())
        manifest=Path(request.dataset.preparation_manifest_path) if request.dataset.preparation_manifest_path else None
        if manifest and manifest.is_file():
            provenance=json.loads(manifest.read_text())
            if provenance.get('cohort_preparation_manifest'):provenance=json.loads(Path(provenance['cohort_preparation_manifest']).read_text())
            if files[label_source]!=provenance.get('source_hashes',{}).get(label_source):raise ValueError('Final labels must match the verified preparation source hash')
    record={'schema_version':'1.0','development_directory':str(directory),'models':chosen,'files':files,
        'label_source':label_source,'label_id_column':label_id_column,
        'test_exposure':exposure_note,'protocol':'One retained model/comparator set, training-fitted transforms, threshold0.5, no fitting/tuning/review/revision. Test metrics remain separate from development artifacts.'}
    # Exclusive creation prevents an accidental overwrite of the prespecification.
    with path.open('x') as stream:json.dump(record,stream,indent=2)
    return path


def verify_lock(path,authorized):
    if not authorized:raise PermissionError('Explicit --authorize-test is required before accessing test outcomes')
    record=json.loads(Path(path).read_text())
    for name,digest in record['files'].items():
        if not Path(name).is_file() or file_hash(name)!=digest:raise ValueError('Locked development source/input/model changed: '+Path(name).name)
    return record


def transform(frame,state):
    if list(frame.columns)!=state['columns']:raise ValueError('Frozen feature order changed')
    pieces=[]
    if state.get('numeric'):
        a=state['imputer'].transform(frame[state['numeric']].to_numpy(dtype=float))
        if state['normalization']=='standard':a=state['scaler'].transform(a)
        pieces.append(a)
    if state.get('categorical'):
        a=frame[state['categorical']].astype(object).where(frame[state['categorical']].notna(),np.nan)
        pieces.append(state['encode'].transform(state['fill'].transform(a).astype(str)))
    x=np.concatenate(pieces,axis=1)
    for name in ('normalizer','selector','reducer'):
        if name in state:x=state[name].transform(x)
    return x


def waveform_predict(task,native,data,ids):
    import sys,torch
    from .runtime import RuntimeConfig
    sys.path.insert(0,str(Path(RuntimeConfig().project3_root)/'src'))
    from project3.schemas import Plan
    from project3.models import Encoder,ECGOnlyModel,MultimodalModel
    checkpoint=torch.load(native/'checkpoint.pt',map_location='cpu',weights_only=False)
    plan=Plan.model_validate(checkpoint['plan']);prep=checkpoint['preprocessing']
    other=prep['demographics'];context=SimpleNamespace(state={'tabular_dim':len(other.get('median',[]))},config={})
    model=(ECGOnlyModel(Encoder(plan.encoders[0],plan.hidden_dim,plan.embedding_dim,context),plan.embedding_dim,len(data.targets.columns)) if task.parameters.method=='ecg_cnn' else MultimodalModel(plan,context,len(data.targets.columns)))
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    raw=next(n for n in task.input_modalities if n in data.waveforms);reference=data.waveforms[raw]
    other_name=next((n for n in task.input_modalities if n!=raw),None);output=[]
    torch.set_num_threads(task.resources.cpus)
    with torch.no_grad():
        for start in range(0,len(ids),plan.training.batch_size):
            subset=ids[start:start+plan.training.batch_size]
            x=(reference.read(subset)-np.asarray(prep['waveform_mean'],dtype=np.float32))/np.asarray(prep['waveform_scale'],dtype=np.float32)
            batch={'ecg':torch.tensor(x.transpose(0,2,1).copy(),dtype=torch.float32)}
            if other_name:
                tab=data.features[other_name].loc[subset].to_numpy(dtype=float)
                tab=np.where(np.isnan(tab),other['median'],tab)
                batch['tabular']=torch.tensor((tab-np.array(other['mean']))/np.array(other['scale']),dtype=torch.float32)
            output.append(model(batch)['logits'].sigmoid().numpy())
    return np.concatenate(output)


def evaluate(path,output,authorized=False):
    # Gate and immutable provenance verification precede loading metadata/outcomes.
    record=verify_lock(path,authorized);directory=Path(record['development_directory']);output=Path(output).resolve()
    from .runtime import RuntimeConfig
    output=RuntimeConfig().output_path(output)
    if output==directory or directory in output.parents:raise ValueError('Test output must be separate from development run')
    output.mkdir(parents=True,exist_ok=False)
    request=AnalysisRequest.model_validate_json((directory/'request.json').read_text())
    spec=request.dataset.model_copy(deep=True)
    if not spec.split_column or not spec.group_column or spec.target.kind not in ('binary','multilabel'):raise ValueError('Final test requires explicit patient-disjoint classification partitions')
    meta=pd.read_csv(spec.metadata_path,dtype={spec.id_column:str})
    if not meta[spec.split_column].eq('test').any():raise ValueError('No registered official test partition')
    if meta.groupby(spec.group_column)[spec.split_column].nunique().max()>1:raise ValueError('Patients cross partitions')
    if record.get('label_source'):
        # The Phase 4 development metadata deliberately blanks test outcomes.
        # A separately prespecified verified label table is read only after gating.
        column=record['label_id_column'];labels=pd.read_csv(record['label_source'],dtype={column:str}).set_index(column)
        if labels.index.duplicated().any():raise ValueError('Duplicate final-test label identifiers')
        aligned=labels.reindex(meta[spec.id_column])[spec.target.columns]
        if aligned.isna().any().any() or not aligned.isin([0,1]).all().all():raise ValueError('Missing/invalid verified final-test labels')
        train=meta[spec.split_column].eq('train').to_numpy()
        if not np.array_equal(meta.loc[train,spec.target.columns].to_numpy(),aligned.to_numpy()[train]):raise ValueError('Final label source differs from development label definition')
        meta.loc[:,spec.target.columns]=aligned.to_numpy()
    if meta.loc[meta[spec.split_column].eq('test'),spec.target.columns].isna().any().any():raise ValueError('Test outcomes blank: prespecify a verified label source in the final lock')
    # Keep the full ID manifest for loaders that enforce exact modality identity.
    # The copied evaluation-only manifest makes official test readable as the
    # evaluation population; development validation becomes protected/excluded.
    official_test=meta[spec.split_column].eq('test')
    meta.loc[meta[spec.split_column].eq('validation'),spec.split_column]='test'
    meta.loc[official_test,spec.split_column]='validation'
    meta.to_csv(output/'evaluation_metadata.csv',index=False);spec.metadata_path=str(output/'evaluation_metadata.csv')
    spec.evaluation_annotations=None;spec.evaluation_metadata_path=None;spec.evaluation_group_columns=[]
    from .loading import LoaderRegistry
    data=LoaderRegistry().load(spec,request.seed)
    ids=np.asarray(data.splits.index[data.splits.eq('validation')],dtype=str);truth=data.targets.loc[ids].to_numpy(dtype=int)
    plan=AnalysisPlan.model_validate_json((directory/'plan.json').read_text());tasks={t.task_id:t for t in plan.tasks}
    results={r['task_id']:r for r in json.loads((directory/'results.json').read_text())};summaries=[]
    import joblib
    for item in record['models']:
        name=item['task_id'];task=tasks[name]
        if item['adapter']=='classifier':
            parent=item['preprocessing_task'];parent_task=tasks[parent]
            bundle=joblib.load(next(a['path'] for a in results[parent]['artifacts'] if a['kind']=='frozen_preprocessing'))
            frame=pd.concat([data.features[n].loc[ids].add_prefix(n+':') for n in parent_task.input_modalities],axis=1)
            x=transform(frame,bundle);classifier=joblib.load(next(a['path'] for a in results[name]['artifacts'] if a['kind']=='frozen_classifier'))
            if classifier['labels']!=list(data.targets.columns):raise ValueError('Locked label order changed')
            probabilities=np.stack([np.full(len(x),model) if isinstance(model,float) else model.predict_proba(x)[:,1] for model in classifier['models']],axis=1)
        else:probabilities=waveform_predict(task,Path(item['native']),data,ids)
        if probabilities.shape!=truth.shape or not np.isfinite(probabilities).all():raise ValueError('Invalid final prediction output')
        np.savez_compressed(output/(name+'_test_predictions.npz'),ids=ids,targets=truth,probabilities=probabilities)
        from .modules.classification import metric_values
        # Intentionally plain JSON, never a development ExecutionResult.
        summaries.extend([{'task_id':name,**m.model_dump(),'split':'test'} for m in metric_values(truth,probabilities,list(data.targets.columns))])
    save_json(output/'test_metrics.json',summaries)
    save_json(output/'test_provenance.json',{'lock_sha256':file_hash(path),'protocol':record,'recordings':len(ids),'patients':int(data.metadata.loc[ids,spec.group_column].nunique()),'output_hashes':{p.name:file_hash(p) for p in output.glob('*.npz')},'development_mutated':False,'planner_reviewer_calls':0})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    lock=sub.add_parser('lock');lock.add_argument('--run',required=True,type=Path);lock.add_argument('--models',required=True,nargs='+');lock.add_argument('--test-exposure-note',required=True)
    lock.add_argument('--label-source',type=Path,help='Separately verified existing PTB-XL superclass table; hash locked without reading labels')
    lock.add_argument('--label-id-column',default='ecg_id')
    test=sub.add_parser('evaluate');test.add_argument('--lock',required=True,type=Path);test.add_argument('--output',required=True,type=Path);test.add_argument('--authorize-test',action='store_true')
    args=parser.parse_args()
    print(freeze(args.run,args.models,args.test_exposure_note,args.label_source,args.label_id_column) if args.action=='lock' else evaluate(args.lock,args.output,args.authorize_test))


if __name__=='__main__':main()
