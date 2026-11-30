"""Fresh generic Project 2 fitting; no datasets/downloads/historical models."""
from pathlib import Path
import sys
import numpy as np
from ..contracts import Metric
from ..io import artifact,save_json
from ..modules.common import features


def native_metrics(values,n,prefix=''):
    result=[]
    if isinstance(values,dict):
        population=int(values.get('n_evaluated',values.get('n',n)))
        for key,value in values.items():
            name=(prefix+'/'+key).strip('/')
            if isinstance(value,dict): result.extend(native_metrics(value,population,name))
            elif (isinstance(value,(float,int)) and not isinstance(value,bool)) or value is None:
                result.append(Metric(name=name,value=float(value) if value is not None and np.isfinite(value) else None,split='validation',n=population,
                    unit='native metric units',definition='Original specialist evaluation; n is a supplied scorable count or otherwise validation reference rows; see native evaluation.json for all population counts/definitions',
                    undefined_reason='No scorable observations/undefined native metric' if value is None or not np.isfinite(value) else None))
    return result


def collect_native(directory):
    result=[]
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.suffix in ('.json','.npy','.npz','.csv','.pt','.png'):
            kind='checkpoint' if path.suffix=='.pt' else 'visualization' if path.suffix=='.png' else 'native_output'
            if path.name=='category_grouping.json':kind='category_mapping'
            if path.name=='completed_train.csv': kind='imputed_train'
            if path.name=='completed_validation.csv': kind='imputed_validation'
            if path.name in ('synthetic_images.npy','synthetic_data.csv'): kind='synthetic_samples'
            result.append(artifact(path,kind,'train' if path.name=='completed_train.csv' else 'validation' if path.name=='completed_validation.csv' else 'native_documented'))
    return result


def execute_native(task,data,directory,parents,runtime,seed):
    sys.path.insert(0,str(Path(runtime.project2_root)/'src'))
    if task.module_id=='project2_images': return execute_images(task,data,directory,runtime,seed)
    from Project2.integration import plan_table,run_table
    train,valid=features(task,data,parents)
    feature_types={c:'continuous' if __import__('pandas').api.types.is_numeric_dtype(train[c]) else 'categorical' for c in train}
    for modality in data.spec.modalities:
        for name,kind in modality.feature_types.items():
            key=modality.name+':'+name
            if key in feature_types: feature_types[key]=kind
    objective='imputation' if task.module_id=='project2_imputation' else 'synthetic_generation'
    settings=dict(epochs=task.parameters.epochs,seconds=task.parameters.fitting_seconds,samples=task.parameters.n_samples,
        bounds={b.column:[b.lower,b.upper] for b in task.parameters.variable_bounds},mask_rate=task.parameters.mask_rate,
        hidden_dim=task.parameters.hidden_dim,latent_dim=task.parameters.latent_dim)
    native_dir=directory/'native';native_dir.mkdir()
    if task.parameters.method in ('empirical_marginal','bootstrap_records'):
        from .mixed_table import reference_generation
        output=reference_generation(task,train,valid,feature_types,native_dir,seed)
    elif task.decision_owner=='central':
        plan=plan_table(feature_types,objective,method=task.parameters.method,**settings)
        plan.preprocessing.category_grouping=[__import__('Project2.schemas',fromlist=['CategoryGrouping']).CategoryGrouping.model_validate(v.model_dump()) for v in task.parameters.category_grouping]
        plan.training.batch_size=task.parameters.batch_size
        output=run_table(train,valid,feature_types,native_dir,plan=plan,objective=objective,seed=seed,device='cuda' if task.resources.gpu_count else 'cpu')
    else:
        output=run_table(train,valid,feature_types,native_dir,planner=lambda summary:plan_table(feature_types,objective,**settings),objective=objective,seed=seed,device='cuda' if task.resources.gpu_count else 'cpu')
    if objective=='synthetic_generation':
        grouper=output.get('grouper') or output['preprocessor'].grouper
        train,valid=[grouper.transform(f) for f in [train,valid]]
        from .mixed_table import clinical_diagnostics
        output['metrics']['clinical_range_diagnostics']=clinical_diagnostics(output['generated'])
        save_json(native_dir/'evaluation.json',output['metrics'])
    if objective=='imputation':
        from .mixed_table import imputation_diagnostics
        imputation_diagnostics(task,train,valid,feature_types,native_dir,output,seed,'cuda' if task.resources.gpu_count else 'cpu')
    save_json(directory/'sample_ids.json',{'train':list(train.index),'validation':list(valid.index),
        'synthetic':[f'generated-{i:06d}' for i in range(len(output['generated']))] if objective=='synthetic_generation' else [],
        'synthetic_rows':'new observations without original outcome labels'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns=list(train.columns)
    fig,axes=plt.subplots((len(columns)+1)//2,2,figsize=(10,max(3,2.8*((len(columns)+1)//2))),squeeze=False)
    for ax,name in zip(axes.flat,columns):
        if feature_types[name]=='continuous':
            for label,frame in [('Real train',train),('Real validation',valid),('Generated/completed',output['generated'])]:
                ax.hist(frame[name].dropna(),bins=12,density=True,histtype='step',label=label)
        else:
            frames=[train,valid,output['generated']]
            levels=sorted(set().union(*(set(f[name].dropna().astype(str)) for f in frames)))
            for offset,(label,frame) in enumerate(zip(['Real train','Real validation','Generated/completed'],frames)):
                frequencies=frame[name].value_counts(normalize=True)
                ax.bar(np.arange(len(levels))+(offset-1)*.25,[frequencies.get(k,0) for k in levels],width=.25,label=label)
            ax.set_xticks(np.arange(len(levels)),levels,rotation=65,ha='right',fontsize=6)
        ax.set_title(str(name),fontsize=8);ax.tick_params(labelsize=6)
    axes.flat[0].legend(fontsize=6)
    for ax in list(axes.flat)[len(columns):]:ax.set_visible(False)
    fig.tight_layout();fig.savefig(native_dir/'distribution.png');plt.close(fig)
    from ..application_figures import tabular_figures
    tabular_figures(native_dir,train,valid,output['generated'],feature_types,output['metrics'])
    artifacts=collect_native(native_dir)
    if objective=='synthetic_generation':
        from .mixed_table import synthetic_features
        artifacts.append(synthetic_features(train,valid,output['generated'],directory))
    for item in artifacts:
        if item.kind in ('imputed_train','imputed_validation','synthetic_samples'):
            item.sample_ids_path=str(directory/'sample_ids.json');item.fit_scope='train_only'
    return native_metrics(output['metrics'],len(valid)),artifacts,[
        'Fresh native Project 2 fitting; zero specialist revisions; no API call or download.',
        'Imputation accuracy uses artificial masks on observed validation values only; natural missingness has no ground truth.',
        'No formal privacy guarantee, causal validity, or established clinical utility.']


def execute_images(task,data,directory,runtime,seed):
    import os,platform
    if 'login' in platform.node().lower() and not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('Image neural fitting requires a compute allocation')
    from Project2.schemas import ImagePlan
    from Project2.image_execution import execute_image_attempt
    from Project2.image_evaluation import evaluate_images
    spec=next(m for m in data.spec.modalities if m.name==task.input_modalities[0])
    frame=data.features[spec.name]
    def load(split):
        selected=frame.loc[data.splits.eq(split)]
        if spec.format=='image_manifest':
            from PIL import Image
            values=[]
            for path in selected.iloc[:,0]:
                with Image.open(path) as image:
                    if image.size!=(28,28) or image.mode!='RGB': raise ValueError('Project 2 image models require original 28x28 RGB inputs')
                    values.append(np.asarray(image))
            return np.asarray(values)
        shape=data.source_shapes[spec.name]
        if shape[1:]!=[28,28,3]: raise ValueError('Project 2 image models require NHWC 28x28 RGB')
        values=selected.to_numpy().reshape(len(selected),28,28,3)
        if values.dtype!=np.uint8 and not (values.dtype.kind=='f' and np.isfinite(values).all() and values.min()>=0 and values.max()<=1):
            raise ValueError('Image arrays must be uint8 [0,255] or finite floating point [0,1]')
        return values
    method=task.parameters.method if task.decision_owner=='central' else 'conv_vae'
    # Schema is dataset-specific, but numerical execution consumes only the provided arrays.
    plan=ImagePlan.model_validate({'dataset':'generic_image','objective':'synthetic_generation','model':method,
        'rationale':'Fresh compatible 28x28 RGB generation; native dataset label is a legacy schema identifier only.',
        'preprocessing':{'normalization':'unit_interval' if method=='conv_vae' else 'minus_one_one'},
        'architecture':{'latent_dim':4,'base_channels':4},
        'training':{'learning_rate':.001,'batch_size':8,'max_epochs':task.parameters.epochs,'kl_weight':.01,'weight_decay':0.,'patience':2,
                    'max_seconds':task.parameters.fitting_seconds,'discriminator_learning_rate':.001,'beta1':.5,'label_smoothing':0.},
        'generation':{'n_samples':task.parameters.n_samples,'latent_scale':1.},
        'evaluation':{'feature_space':'pooled_7x7_rgb','diversity_pairs':32,'nearest_neighbors':'pixel_and_pooled'},
        'downstream_use':'Exploratory image generation, no clinical/privacy claims.'})
    native=directory/'native';native.mkdir()
    save_json(native/'specialist_decision.json',{'owner':task.decision_owner,'source':'central_plan' if task.decision_owner=='central' else 'native_offline_policy','live_llm':False,'revisions':0,'plan':plan.model_dump()})
    train,valid=load('train'),load('validation')
    generated,model,diagnostics=execute_image_attempt(train,valid,{},plan,native,seed=seed,device='cuda' if task.resources.gpu_count else 'cpu')
    measured=evaluate_images(generated,valid,train,seed=seed)
    save_json(native/'evaluation.json',measured)
    ids=directory/'sample_ids.json'
    save_json(ids,{'train':data.splits.index[data.splits.eq('train')].tolist(),'validation':data.splits.index[data.splits.eq('validation')].tolist(),
        'synthetic':[f'generated-{i:06d}' for i in range(len(generated))]})
    artifacts=collect_native(native)
    for item in artifacts:
        if item.kind=='synthetic_samples':item.sample_ids_path=str(ids)
    return native_metrics(measured,len(valid)),artifacts,['Fixed 28x28 RGB image models; no automatic resizing or download.']


class Project2Adapter:
    def execute(self,task,**kwargs):
        from ..execution import execute_task
        return execute_task(task,**kwargs)
