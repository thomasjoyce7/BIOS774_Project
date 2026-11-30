"""Native Project 1 planning or central methods, isolated from the orchestrator."""
from pathlib import Path
import inspect
import sys
import numpy as np
from ..contracts import Metric
from ..io import artifact,save_json
from ..modules.common import checked,features


def execute_native(task,data,directory,parents,runtime,seed):
    sys.path.insert(0,str(Path(runtime.project1_root).resolve()))
    from src.loading import Dataset
    from src.inspection import inspect_dataset
    from src.planning import validate_plan,make_plan
    from src.preprocessing import preprocess
    import src.reduction as reduction
    from src.evaluation import evaluate
    from src.reporting import plot_embedding
    synthetic=[a for p in parents for a in p.artifacts if a.kind=='synthetic_features']
    exploratory=[a for p in parents for a in p.artifacts if a.kind=='representation']
    comparison=None;valid=None
    if synthetic:
        if len(synthetic)!=1 or task.parameters.method not in ('pca','svd','sparse_pca') or task.parameters.pipeline not in ([],[task.parameters.method]):
            raise ValueError('Synthetic comparisons require one producer and one common linear projection')
        with np.load(checked(synthetic[0]),allow_pickle=False) as archive:
            x=archive['train_X'];ids=archive['train_ids'].astype(str)
            comparison={k:archive[k] for k in ['validation_X','synthetic_X','validation_ids','synthetic_ids']}
        expected=data.splits.index[data.splits.eq('train')].to_numpy(dtype=str)
        if not np.array_equal(ids,expected):raise ValueError('Synthetic common-projection training identities differ')
        external=[a for p in parents for a in p.artifacts if a.kind=='frozen_preprocessing']
        if external:
            import joblib,pandas as pd
            from ..populations import frozen_transform
            records=[a for p in parents for a in p.artifacts if a.kind=='synthetic_samples' and a.path.endswith('.csv')]
            if len(external)!=1 or len(records)!=1:raise ValueError('Select one preprocessing state and one synthetic table')
            state=joblib.load(checked(external[0]));real=data.matrix(task.input_modalities,'train');held=data.matrix(task.input_modalities,'validation');generated=pd.read_csv(checked(records[0]),keep_default_na=False,na_values=[''])
            x=frozen_transform(state,real);comparison['validation_X']=frozen_transform(state,held);comparison['synthetic_X']=frozen_transform(state,generated)
    elif exploratory:
        x=np.empty((0,0));ids=np.array([],dtype=str)
    else:
        train,valid=features(task,data,parents,predictive=False)
        ids=np.asarray(train.index,dtype=str);x=train.to_numpy(dtype=float)
    exploratory=[a for p in parents for a in p.artifacts if a.kind=='representation']
    if exploratory:
        chosen=[a for a in exploratory if task.parameters.input_artifact is None or a.artifact_id==task.parameters.input_artifact]
        if len(chosen)!=1: raise ValueError('Select one exploratory representation artifact')
        with np.load(checked(chosen[0]),allow_pickle=False) as archive: x,ids=archive['X'],archive['ids'].astype(str)
    dataset=Dataset(x,name=data.spec.dataset_id)
    summary=inspect_dataset(dataset,seed=seed)
    if task.decision_owner=='specialist':
        native_plan,source,notices=make_plan(summary,mode='offline',memory_limit_mb=task.resources.memory_mb,
            analysis_objective=task.parameters.objective if task.parameters.objective in ('auto','visualization','interpretability','distance_preservation','manifold_structure') else 'auto')
    else:
        methods=task.parameters.pipeline or [task.parameters.method]
        stages=[]
        for i,method in enumerate(methods):
            previous=methods[i-1] if i else None
            stages.append({'method':method,'n_components':task.parameters.n_components,'n_neighbors':task.parameters.n_neighbors,
                'perplexity':task.parameters.perplexity,'max_iter':task.parameters.max_iter,'alpha':task.parameters.alpha,
                'input':'previous' if previous in ('pca','svd','sparse_pca') and method not in ('pca','svd','sparse_pca') else 'preprocessed',
                'objective':task.parameters.objective or 'Explore training feature structure','rationale':task.rationale})
        native_plan=validate_plan({'imputation':'median' if summary['missing_values'] else 'none',
            'scaling':'none' if parents else 'standard','normalize_counts':False,'max_features':min(x.shape[1],10000),
            'feature_selection':'none','evaluation':'neighborhood','rationale':task.rationale,'pipeline':stages},summary)
        source='central_plan';notices=[]
    save_json(directory/'native_plan.json',native_plan.model_dump())
    save_json(directory/'specialist_decision.json',{'owner':task.decision_owner,'source':source,'live_llm':False,'revisions':0})
    processed,audit=preprocess(dataset,native_plan,memory_limit_mb=task.resources.memory_mb)
    save_json(directory/'native_preprocessing.json',audit)
    # Project 1's git metadata is read-only in this checkout. Local API translation
    # preserves its source and algorithms while supporting the installed sklearn.
    if 'max_iter' not in inspect.signature(reduction.TSNE).parameters and not getattr(reduction.TSNE,'_project4_compatible',False):
        original=reduction.TSNE
        def compatible_tsne(**kwargs):
            kwargs['n_iter']=kwargs.pop('max_iter')
            return original(**kwargs)
        compatible_tsne._project4_compatible=True
        reduction.TSNE=compatible_tsne
        notices.append('Worker-local sklearn TSNE max_iter -> n_iter compatibility translation.')
    outputs=reduction.reduce_dimensions(processed,native_plan,seed=seed,max_nonlinear_samples=3000,memory_limit_mb=task.resources.memory_mb)
    metrics=[];artifacts=[]
    for index,result in enumerate(outputs):
        measured=evaluate(processed,result,labels=None,neighborhoods=True,seed=seed)
        single=len(outputs)==1
        metric_path=directory/('native_metrics.json' if single else result.name+'_metrics.json');save_json(metric_path,measured)
        path=directory/('representation.npz' if single else result.name+'.npz')
        mapped_ids=ids[result.row_indices];np.savez_compressed(path,X=result.embedding,row_indices=result.row_indices,ids=mapped_ids)
        ids_path=directory/('sample_ids.json' if single else result.name+'_ids.json')
        save_json(ids_path,{'train':mapped_ids.tolist(),'input_ids':ids.tolist(),'row_indices':result.row_indices.tolist()})
        figure=directory/('common_projection.png' if comparison is not None else 'embedding.png' if single else result.name+'.png');plot_embedding(result,dataset,figure)
        for key in ['explained_variance_ratio_sum','reconstruction_mse_sample','trustworthiness','continuity','stress','local_reconstruction_error','loading_sparsity']:
            if key in measured:
                n=len(measured['evaluation_row_indices']) if key in ('reconstruction_mse_sample','trustworthiness','continuity') else len(mapped_ids)
                metrics.append(Metric(name=key if single else result.name+'/'+key,value=measured[key],split='train',n=n,unit='native metric units',
                    definition='Original Project 1 exploratory metric in native_metrics; no predictive validation claim'))
        out=artifact(path,'representation','train',ids_path);out.fit_scope='exploratory'
        if single and result.name in ('pca','svd','sparse_pca') and parents and not exploratory:
            if comparison is None and valid is not None:
                comparison={'validation_X':valid.to_numpy(dtype=float),'validation_ids':np.asarray(valid.index,dtype=str)}
            if comparison is not None:
                if not np.allclose(processed,x):raise ValueError('Common projection requires unchanged train-fitted encoded inputs')
                from ..populations import save_projection
                artifacts.extend(save_projection(directory,result.model,x,ids,comparison))
                import matplotlib.pyplot as plt
                fig,ax=plt.subplots(figsize=(7,3.8))
                for label,values in [('Real training',x),('Real validation',comparison['validation_X'])]+([('Synthetic',comparison['synthetic_X'])] if 'synthetic_X' in comparison else []):
                    z=result.model.transform(values);ax.scatter(z[:,0],z[:,1],s=12,alpha=.5,label=label)
                ax.legend();ax.set_title('Common projection fitted on real training records');fig.tight_layout();fig.savefig(figure);plt.close(fig)
                if synthetic:
                    import pandas as pd
                    records=[a for p in parents for a in p.artifacts if a.kind=='synthetic_samples' and a.path.endswith('.csv')]
                    if records:
                        frames=[data.matrix(task.input_modalities,'train'),data.matrix(task.input_modalities,'validation'),pd.read_csv(checked(records[0]),keep_default_na=False,na_values=[''])]
                        mappings=[a for p in parents for a in p.artifacts if a.kind=='category_mapping']
                        if mappings:
                            sys.path.insert(0,str(Path(runtime.project2_root)/'src'))
                            from Project2.category_grouping import CategoryGrouper
                            from .mixed_table import types_for
                            grouper=CategoryGrouper.from_dict(__import__('json').loads(Path(checked(mappings[0])).read_text()),types_for(data,frames[0]))
                            frames=[grouper.transform(frame) for frame in frames]
                        tables=[]
                        for population,frame,identities in zip(['train','validation','synthetic'],frames,[ids,comparison['validation_ids'],comparison['synthetic_ids']]):
                            frame=frame.reset_index(drop=True);frame.insert(0,'analysis_id',identities);frame.insert(0,'population',population);tables.append(frame)
                        pd.concat(tables,ignore_index=True).to_csv(directory/'population_records.csv',index=False)
                        artifacts.append(artifact(directory/'population_records.csv','population_records','train_validation_synthetic'))
        artifacts.extend([out,artifact(figure,'visualization','train',ids_path),artifact(metric_path,'native_metrics','train',ids_path)])
        notices.extend(result.warnings)
    artifacts.append(artifact(directory/'native_plan.json','native_plan','train'))
    return metrics,artifacts,['Exploratory training representation; forbidden as unbiased predictive features.',
        'Native offline planning or central method selection; no live LLM call or unbounded review.']+notices


class Project1Adapter:
    def execute(self,task,**kwargs):
        from ..execution import execute_task
        return execute_task(task,**kwargs)
