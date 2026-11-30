"""Streaming raw ECG integration using Project 3's existing CNN and training engine.

No specialist LLM, downloads, historical weights, test access, or new encoder family.
"""
from pathlib import Path
from types import SimpleNamespace
import os
import platform
import numpy as np
from ..io import save_json
from ..modules.common import save_features
from ..modules.classification import metric_values
from ..contracts import Metric
from .project2 import collect_native, native_metrics


def fit_lead_normalization(reference, train_ids, chunk_size=64):
    """Population lead means/scales over training recordings/timepoints only."""
    total=np.zeros(12,dtype=np.float64);squares=np.zeros(12,dtype=np.float64);count=0
    for start in range(0,len(train_ids),chunk_size):
        x=reference.read(train_ids[start:start+chunk_size]).astype(np.float64)
        if not np.isfinite(x).all():raise ValueError('Nonfinite training waveform samples')
        total+=x.sum(axis=(0,1));squares+=np.square(x).sum(axis=(0,1));count+=len(x)*1000
    if not count:raise ValueError('No waveform training samples')
    mean=total/count;scale=np.sqrt(np.maximum(squares/count-mean**2,0))
    scale[scale<1e-8]=1.
    return mean.astype(np.float32),scale.astype(np.float32)


def validate_waveforms(reference, ids, chunk_size=64):
    for start in range(0,len(ids),chunk_size):
        if not np.isfinite(reference.read(ids[start:start+chunk_size])).all():
            raise ValueError('Nonfinite validation waveform samples')


def training_metrics(diagnostics):
    """Addressable evidence: the Reviewer must see achieved, not only planned, fitting."""
    fields={'epochs_completed':('count','Fully completed training epochs; partial epochs are excluded'),
            'epochs_started':('count','Training epochs started, including partial epochs'),
            'best_epoch':('count','Validation-selected checkpoint epoch; validation is development data'),
            'training_seconds':('seconds','Actual native fitting duration including validation/checkpoint work'),
            'train_observations':('count','Training recording count; patient IDs define independent groups'),
            'time_limit_reached':('indicator','One if the fitting time ceiling was reached, else zero')}
    return [Metric(name='training/'+key,value=float(diagnostics[key]),split='train',n=diagnostics['train_observations'],
                   unit=unit,definition=definition) for key,(unit,definition) in fields.items()]


def make_plan(task, objective):
    from project3.schemas import Plan
    strategy=task.parameters.method
    if strategy=='native_auto':strategy='supervised_fusion' if objective=='classification' else 'contrastive'
    if strategy=='ecg_cnn':strategy='supervised_fusion'
    return Plan.model_validate(dict(strategy=strategy,
        encoders=[dict(modality='ecg',architecture='cnn1d',initialization='random',tuning='full'),
                  dict(modality='tabular',architecture='mlp',initialization='random',tuning='full')],
        preprocessing=dict(ecg_normalization='train_lead_standard',tabular_scaling='train_standard',age_policy='flag_and_missing',
                           image_size=32,image_normalization='unit_centered',image_augmentation='none',max_tokens=8,vocabulary_size=128),
        fusion='concat_mlp' if strategy=='supervised_fusion' else 'shared_space',
        loss={'supervised_fusion':'bce_logits','contrastive':'symmetric_infonce','cross_prediction':'cross_prediction_with_alignment'}[strategy],
        embedding_dim=task.parameters.n_components,hidden_dim=task.parameters.hidden_dim,
        training=dict(epochs=task.parameters.epochs,patience=task.parameters.patience,batch_size=task.parameters.batch_size,learning_rate=task.parameters.learning_rate,
                      weight_decay=task.parameters.weight_decay,temperature=.1,alignment_weight=.1,max_seconds=task.parameters.fitting_seconds),
        evaluation=dict(primary={'classification':'macro_auroc','retrieval':'bidirectional_recall_at_1','clustering':'silhouette'}[objective],
                        linear_probe=True,clusters=task.parameters.n_clusters),
        rationale='Explicit Project 4 task using the existing raw twelve-lead ECG encoder and native training protocol.',
        rejected_alternatives=['No pretrained weights or historical embeddings; numerical descriptor tasks remain separately selectable.']))


def execute_waveform(task,data,directory,seed):
    if 'login' in platform.node().lower() and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Neural specialist fitting requires a compute allocation')
    # Process-local CUDA reproducibility setting, before CUDA is initialized.
    # The first GPU smoke exposed CuBLAS warnings without this configuration.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from torch.utils.data import Dataset
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from project3.models import Encoder, MultimodalModel, ECGOnlyModel
    from project3.training import seed_all,fit_model,embeddings,export_embeddings
    from project3.evaluation import LinearProbe,representation_diagnostics,retrieval_metrics

    raw=[n for n in task.input_modalities if n in (data.waveforms or {})]
    independent=task.parameters.method=='ecg_cnn'
    if len(raw)!=1 or len(task.input_modalities)!=(1 if independent else 2):
        raise ValueError('Select one waveform alone for ecg_cnn, or waveform plus a numerical demographic view')
    raw_name=raw[0];reference=data.waveforms[raw_name]
    other=next((n for n in task.input_modalities if n!=raw_name),None)
    ids={s:np.asarray(data.splits.index[data.splits.eq(s)],dtype=str) for s in ('train','validation')}
    groups={s:data.metadata.loc[ids[s],data.spec.group_column].astype(str).to_numpy() if data.spec.group_column else ids[s] for s in ids}
    if set(groups['train'])&set(groups['validation']):raise ValueError('Groups cross waveform train/validation partitions')
    targets={s:data.targets.loc[ids[s]].to_numpy(dtype=np.float32) if data.spec.target.kind in ('binary','multilabel') else np.empty((len(ids[s]),0),dtype=np.float32) for s in ids}
    objective=task.parameters.objective or ('classification' if targets['train'].shape[1] else 'retrieval')
    plan=make_plan(task,objective)
    if (independent or plan.strategy=='supervised_fusion' or objective=='classification') and not targets['train'].shape[1]:
        raise ValueError('Supervised waveform classification requires binary/multilabel targets')
    if plan.strategy=='supervised_fusion' and objective!='classification':
        raise ValueError('Supervised waveform fusion requires a classification objective')
    mean,scale=fit_lead_normalization(reference,ids['train']);validate_waveforms(reference,ids['validation'])
    tabular={};tab_state={}
    if other:
        from ..modules.preprocessing import modality_frames
        a,b,state=modality_frames(data,other)
        if not all(__import__('pandas').api.types.is_numeric_dtype(dtype) for dtype in a.dtypes):
            raise ValueError('Waveform fusion demographic inputs must be numerical')
        if np.isinf(a.to_numpy(dtype=float)).any() or np.isinf(b.to_numpy(dtype=float)).any():raise ValueError('Infinite demographic inputs')
        fill=SimpleImputer(strategy='median').fit(a)
        if np.isnan(fill.statistics_).any():raise ValueError('All-missing demographic training feature')
        scaler=StandardScaler().fit(fill.transform(a))
        tabular={s:scaler.transform(fill.transform(x)).astype(np.float32) for s,x in [('train',a),('validation',b)]}
        tab_state={'median':fill.statistics_.tolist(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),**state}
    native=directory/'native';native.mkdir()
    preparation={'fit_split':'train','training_ids':ids['train'].tolist(),'validation_ids':ids['validation'].tolist(),
                 'waveform_mean':mean.tolist(),'waveform_scale':scale.tolist(),'waveform_source_layout':'N,time,lead',
                 'cnn_layout':'N,lead,time','lead_order':next(m.lead_names for m in data.spec.modalities if m.name==raw_name),
                 'sampling_frequency_hz':100,'demographics':tab_state,'source_modalities':task.input_modalities,
                 'waveform_storage':'read-only memory map; bounded batch copies; test rows never read'}
    save_json(native/'input_preprocessing.json',preparation)

    class PairedWaveform(Dataset):
        def __init__(self,split):self.split=split
        def __len__(self):return len(ids[self.split])
        def __getitem__(self,i):
            x=reference.read(ids[self.split][i:i+1])[0]
            x=((x-mean)/scale).T.copy()
            result={'ecg':torch.from_numpy(x),'id':str(ids[self.split][i]),'group':str(groups[self.split][i]),
                    'target':torch.from_numpy(targets[self.split][i])}
            if other:result['tabular']=torch.from_numpy(tabular[self.split][i])
            return result

    torch.set_num_threads(task.resources.cpus);seed_all(seed)
    device=torch.device('cuda' if task.resources.gpu_count else 'cpu')
    prep=SimpleNamespace(state={'tabular_dim':tabular['train'].shape[1] if other else 0},config={})
    # Both paths construct ECG first immediately after the same seed: identical
    # initial ECG encoder parameters under matched hidden/embedding dimensions.
    model=(ECGOnlyModel(Encoder(plan.encoders[0],plan.hidden_dim,plan.embedding_dim,prep),plan.embedding_dim,targets['train'].shape[1])
           if independent else MultimodalModel(plan,prep,targets['train'].shape[1])).to(device)
    import hashlib
    ecg_encoder=model.encoder if independent else model.encoders['ecg']
    initialization=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in ecg_encoder.state_dict().values())).hexdigest()
    save_json(native/'specialist_decision.json',{'source':'central_plan' if task.decision_owner=='central' else 'native_offline_policy',
        'revisions':0,'initialization':'fresh_random','initial_ecg_encoder_sha256':initialization,
        'independent_ecg_only':independent,'prediction_protocol':'direct_supervised_head' if plan.strategy=='supervised_fusion' else 'train_fitted_joint_linear_probe',
        'plan':plan.model_dump()})
    datasets={s:PairedWaveform(s) for s in ids}
    initialized=embeddings(model,datasets['validation'],device,plan.training.batch_size) if objective=='retrieval' else None
    if initialized is not None:export_embeddings(native/'validation_untrained_embeddings.npz',initialized,plan)
    diagnostics=fit_model(model,datasets['train'],datasets['validation'],plan,device,native,seed,plan.training.max_seconds,preparation)
    values={s:embeddings(model,datasets[s],device,plan.training.batch_size) for s in ids}
    for s in ids:export_embeddings(native/f'{s}_embeddings.npz',values[s],plan)
    measured=[];evaluation={'representation':representation_diagnostics(values['validation']['joint']),
                            'prediction_protocol':'direct_supervised_head' if plan.strategy=='supervised_fusion' else 'train_fitted_joint_linear_probe',
                            'training':diagnostics,'independent_ecg_only':independent}
    if objective=='classification':
        if plan.strategy=='supervised_fusion':probabilities=values['validation']['head_probabilities']
        else:probabilities=LinearProbe().fit(values['train']['joint'],targets['train']).predict(values['validation']['joint'])
        measured=metric_values(targets['validation'],probabilities,list(data.targets.columns))
        np.savez_compressed(native/'validation_predictions.npz',ids=ids['validation'],targets=targets['validation'],probabilities=probabilities,
                            predictions=(probabilities>=.5).astype(np.int8))
        evaluation['classification']=[m.model_dump() for m in measured]
        from ..modules.classification import performance_plot
        performance_plot(targets['validation'],probabilities,list(data.targets.columns),native/'classification_performance.png')
    elif objective=='retrieval':
        evaluation['retrieval']=retrieval_metrics(values['validation']['modalities']['ecg'],values['validation']['modalities']['tabular'],groups['validation'])
        evaluation['untrained_baseline']=retrieval_metrics(initialized['modalities']['ecg'],initialized['modalities']['tabular'],groups['validation'])
        measured+=native_metrics({'retrieval':evaluation['retrieval'],'untrained_baseline':evaluation['untrained_baseline']},len(ids['validation']))
    else:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        k=min(task.parameters.n_clusters,len(ids['train'])-1)
        cluster=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(values['train']['joint'])
        assignments=cluster.predict(values['validation']['joint'])
        evaluation['silhouette']=float(silhouette_score(values['validation']['joint'],assignments)) if 1<len(set(assignments))<len(assignments) else None
        measured+=native_metrics({'silhouette':evaluation['silhouette']},len(ids['validation']))
    measured+=native_metrics({'representation':evaluation['representation']},len(ids['validation']))
    measured+=training_metrics(diagnostics)
    save_json(native/'evaluation.json',evaluation)
    mapping={'ecg':raw_name,**({'tabular':other} if other else {})}
    branches={s+'_'+mapping[n]:z for s in ids for n,z in values[s]['modalities'].items()}
    processed=save_features(directory,values['train']['joint'],values['validation']['joint'],ids['train'],ids['validation'],**branches)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=values['train']['joint'];fig,ax=plt.subplots();ax.scatter(x[:,0],x[:,1],s=8)
    ax.set(title='Fresh 12-lead CNN training representation',xlabel='Learned axis 1',ylabel='Learned axis 2')
    fig.savefig(native/'representation.png');plt.close(fig)
    artifacts=collect_native(native)+[processed]
    for a in artifacts:
        if Path(a.path).name=='validation_predictions.npz':a.kind='predictions';a.split='validation'
    return measured,artifacts,[
        'Fresh existing Project 3 CNN models all twelve raw ECG leads at 100 Hz; no waveform flattening or historical weights.',
        'Independent ECG-only CNN has no demographic access.' if independent else 'The joint network uses raw ECG CNN plus numerical demographic MLP; branch embeddings are not independent baselines.',
        'Prediction protocol: '+evaluation['prediction_protocol']+'. Do not conflate supervised-head metrics with linear-probe metrics.',
        'Initial ECG encoder SHA256: '+initialization+'; matched size and seed produce the same starting ECG encoder for independent/fusion fits.',
        'Lead normalization fits training recordings/timepoints only; protected test waveforms and outcomes are excluded.',
        'Validation selects the checkpoint; achieved epochs/partial epochs and time budgets are recorded. No clinical or independent-test claim.',
        'Native selection is offline or centrally supplied; zero specialist LLM calls and revisions.']
