"""Fresh representation learning through Project 3's reusable numerical interface."""
from pathlib import Path
import sys
import numpy as np
from ..io import artifact,save_json
from ..modules.common import save_features
from ..modules.preprocessing import modality_frames
from .project2 import native_metrics,collect_native


def prediction_metrics(path, expected_ids, expected_targets, label_names):
    """Label-named AUROC/AP/F1 for the actual saved joint-probe predictions."""
    from ..modules.classification import metric_values
    with np.load(path,allow_pickle=False) as saved:
        if not np.array_equal(saved['ids'].astype(str),np.asarray(expected_ids,dtype=str)) or not np.array_equal(saved['targets'],expected_targets):
            raise ValueError('Joint-probe prediction populations or targets differ')
        metrics=metric_values(saved['targets'],saved['probabilities'],label_names)
    for metric in metrics:metric.name='joint_probe/'+metric.name
    return metrics


def execute_native(task,data,directory,parents,runtime,seed):
    sys.path.insert(0,str(Path(runtime.project3_root)/'src'))
    if task.parameters.method=='pretrained_contrastive':
        from .image_text import execute_native as image_text
        return image_text(task,data,directory,parents,runtime,seed)
    if any(n in (data.waveforms or {}) for n in task.input_modalities):
        from .waveform import execute_waveform
        return execute_waveform(task,data,directory,seed)
    from project3.integration import plan_numeric,run_numeric
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    names=task.input_modalities
    train={};valid={};states={}
    for name in names:
        if parents:
            from ..modules.common import features
            selected=task.model_copy(deep=True);selected.parameters.input_artifact=name
            a,b=features(selected,data,parents)
            state={'fit_split':'train','source':'current-run sparse_counts branch','branch':name}
        else:a,b,state=modality_frames(data,name)
        # Mixed numeric/tabular branches are encoded by the common preprocessing module first.
        if any(not __import__('pandas').api.types.is_numeric_dtype(dtype) for dtype in a.dtypes):
            raise ValueError('Project 3 paired numerical fitting requires numeric branches; encode mixed tables first')
        fill=SimpleImputer(strategy='median').fit(a)
        if np.isnan(fill.statistics_).any(): raise ValueError('All-missing training representation feature')
        scaler=StandardScaler().fit(fill.transform(a))
        train[name]=scaler.transform(fill.transform(a)).astype('float32');valid[name]=scaler.transform(fill.transform(b)).astype('float32')
        states[name]={'median':fill.statistics_.tolist(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),**state}
    ids={s:np.asarray(data.splits.index[data.splits.eq(s)],dtype=str) for s in ['train','validation']}
    groups={s:data.metadata.loc[ids[s],data.spec.group_column].astype(str).to_numpy() if data.spec.group_column else ids[s] for s in ids}
    targets={s:data.targets.loc[ids[s]].to_numpy(dtype='float32') if data.spec.target.kind in ('binary','multilabel') else np.empty((len(ids[s]),0),dtype='float32') for s in ids}
    objective=task.parameters.objective or ('classification' if data.spec.target.kind in ('binary','multilabel') else 'retrieval')
    options=dict(epochs=task.parameters.epochs,seconds=task.parameters.fitting_seconds,dimension=task.parameters.n_components,hidden_dim=task.parameters.hidden_dim)
    native=directory/'native';native.mkdir()
    def selected_plan(strategy=None):
        plan=plan_numeric(names,objective,strategy=strategy,**options)
        plan.training=plan.training.model_copy(update={'batch_size':task.parameters.batch_size,'learning_rate':task.parameters.learning_rate,
            'weight_decay':task.parameters.weight_decay,'patience':task.parameters.patience})
        return plan
    kwargs={'plan':selected_plan(task.parameters.method)} if task.decision_owner=='central' else {'planner':lambda summary:selected_plan()}
    output=run_numeric(train,valid,ids,groups,targets,native,objective=objective,seed=seed,device='cuda' if task.resources.gpu_count else 'cpu',**kwargs)
    save_json(native/'input_preprocessing.json',states)
    values=output['values']
    branches={}
    for split in ['train','validation']:
        for name,value in values[split]['modalities'].items(): branches[split+'_'+name]=value
    processed=save_features(directory,values['train']['joint'],values['validation']['joint'],ids['train'],ids['validation'],**branches)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=values['train']['joint'];fig,ax=plt.subplots();ax.scatter(x[:,0],x[:,1],s=10);ax.set(title='New Project 3 training representation',xlabel='Learned axis 1',ylabel='Learned axis 2')
    plot=native/'representation.png';fig.savefig(plot);plt.close(fig)
    artifacts=collect_native(native)+[processed]
    for item in artifacts:
        if item.path.endswith('validation_predictions.npz'): item.kind='predictions';item.split='validation'
    measured=native_metrics(output['metrics'],len(ids['validation']))
    from .waveform import training_metrics
    measured+=training_metrics(output['diagnostics'])
    if (native/'validation_predictions.npz').exists():
        measured += prediction_metrics(native/'validation_predictions.npz',ids['validation'],targets['validation'],list(data.targets.columns))
        existing={m.name for m in measured}
        measured += [m.model_copy(update={'name':m.name.removeprefix('joint_probe/')}) for m in list(measured)
                     if m.name in ('joint_probe/macro_auprc','joint_probe/micro_auprc') and m.name.removeprefix('joint_probe/') not in existing]
        from ..modules.classification import performance_plot
        with np.load(native/'validation_predictions.npz',allow_pickle=False) as predictions:
            performance_plot(predictions['targets'],predictions['probabilities'],list(data.targets.columns),native/'classification_performance.png')
        artifacts=collect_native(native)+[processed]
        for item in artifacts:
            if item.path.endswith('validation_predictions.npz'):item.kind='predictions';item.split='validation'
    return measured,artifacts,[
        'Fresh random MLP encoders on train-fitted numerical modality views; not a pretrained foundation model.',
        'Joint branch probes are not independently trained unimodal neural baselines; raw-modality logistic probes are separate fits.',
        'Checkpoint selection uses validation; these metrics are development evaluations, not independent confirmation.',
        'Native offline planning/injected plan is not live LLM autonomy; zero specialist revisions.']


class Project3Adapter:
    def execute(self,task,**kwargs):
        from ..execution import execute_task
        return execute_task(task,**kwargs)
