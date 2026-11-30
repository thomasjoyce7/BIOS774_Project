"""Objective-specific evaluation. Probes and PCA fit train only; retrieval ranks are chunked."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, multilabel_confusion_matrix, silhouette_score, adjusted_rand_score
from sklearn.cluster import KMeans


def classification_metrics(y,probabilities):
    prediction=(probabilities>=.5).astype(int)
    auc=[float(roc_auc_score(y[:,i],probabilities[:,i])) if len(np.unique(y[:,i]))==2 else None for i in range(y.shape[1])]
    available=[a for a in auc if a is not None]
    return {'macro_auroc':float(np.mean(available)) if available else None,'auroc_per_label':auc,
        'auroc_defined_labels':len(available),'macro_f1':float(f1_score(y,prediction,average='macro',zero_division=0)),
        'micro_auroc':float(roc_auc_score(y.ravel(),probabilities.ravel())) if len(np.unique(y))==2 else None,
        'micro_f1':float(f1_score(y,prediction,average='micro',zero_division=0)),
        'accuracy':float(accuracy_score(y,prediction)),
        'accuracy_definition':'subset accuracy: every label must match for an observation',
        'confusion_matrices':multilabel_confusion_matrix(y,prediction).tolist(),
        'threshold':.5,'observations':len(y)}

class LinearProbe:
    def fit(self,x,y):
        self.scaler=StandardScaler().fit(x)
        x=self.scaler.transform(x)
        self.models=[]
        for i in range(y.shape[1]):
            values=np.unique(y[:,i])
            if len(values)<2: self.models.append(float(values[0]))
            else: self.models.append(LogisticRegression(C=1.,max_iter=300,random_state=0).fit(x,y[:,i]))
        return self
    def predict(self,x):
        x=self.scaler.transform(x)
        return np.stack([np.full(len(x),model) if isinstance(model,float) else model.predict_proba(x)[:,1]
                         for model in self.models],axis=1)


RECALL_K=(1,5,10,50,100)


def rank_summary(ranks,n):
    ranks=np.asarray(ranks)
    curve=np.cumsum(np.bincount(ranks,minlength=n+1))[1:]/len(ranks)
    return {**{f'recall_at_{k}':float(curve[min(k,n)-1]) for k in RECALL_K},
        'mean_reciprocal_rank':float(np.mean(1./ranks)),
        'median_rank':float(np.median(ranks)),'mean_rank':float(np.mean(ranks)),
        'candidate_count':n,'query_count':len(ranks),
        'recall_curve':{'k':list(range(1,501)), 'recall':[float(curve[min(k,n)-1]) for k in range(1,501)]}}


def random_retrieval_baseline(n,positive_counts):
    """Exact minimum-positive rank distribution under sampling without replacement."""
    counts,weights=np.unique(positive_counts,return_counts=True)
    pmf=np.zeros(n)
    for m,w in zip(counts,weights):
        m=int(m);prob=np.zeros(n);prob[0]=m/n
        if n>1:
            r=np.arange(1,n)
            prob[1:]=prob[0]*np.cumprod(np.maximum(n-r-m+1,0)/(n-r))
        pmf+=prob*w/sum(weights)
    cdf=np.cumsum(pmf);ranks=np.arange(1,n+1)
    return {**{f'recall_at_{k}':float(cdf[min(k,n)-1]) for k in RECALL_K},
        'mean_reciprocal_rank':float(np.sum(pmf/ranks)),
        'mean_rank':float(np.sum(pmf*ranks)),
        'median_rank':int(np.searchsorted(cdf,.5)+1),
        'median_definition':'Median of the random first-positive rank distribution, not an expected sample median',
        'candidate_count':n,'query_count':len(positive_counts),
        'recall_curve':{'k':list(range(1,501)), 'recall':[float(cdf[min(k,n)-1]) for k in range(1,501)]},
        'protocol':'Uniform random ranking without replacement; first eligible positive'}


def retrieval_metrics(first,second,groups=None,chunk_size=128):
    if len(first)!=len(second) or len(first)<1: raise ValueError('Retrieval requires aligned, nonempty candidates')
    if groups is not None and len(groups)!=len(first):raise ValueError('Groups must align with candidates')
    first=first/np.maximum(np.linalg.norm(first,axis=1,keepdims=True),1e-8)
    second=second/np.maximum(np.linalg.norm(second,axis=1,keepdims=True),1e-8)
    n=len(first);positive_map={}
    if groups is not None:
        for i,g in enumerate(groups):positive_map.setdefault(g,[]).append(i)
    def rank(source,target):
        strict=[];equivalent=[]
        for start in range(0,n,chunk_size):
            scores=source[start:start+chunk_size]@target.T
            for offset,row in enumerate(scores):
                index=start+offset
                order=np.lexsort((np.arange(n),-row))
                positions=np.empty(n,dtype=int); positions[order]=np.arange(1,n+1)
                strict.append(int(positions[index]))
                if groups is not None:equivalent.append(int(positions[positive_map[groups[index]]].min()))
        return rank_summary(strict,n),rank_summary(equivalent,n) if groups is not None else None
    forward,forward_eq=rank(first,second);backward,backward_eq=rank(second,first)
    strict={'first_to_second':forward,'second_to_first':backward}
    result={'strict':strict,'random_baseline':random_retrieval_baseline(n,np.ones(n,dtype=int)),
        'candidate_policy':'Entire supplied paired pool; chunked similarity; stable candidate-index tie-breaking'}
    def bidirectional(directions):
        return {key:float(np.mean([d[key] for d in directions.values()]))
            for key in [*[f'recall_at_{k}' for k in RECALL_K],'mean_reciprocal_rank','mean_rank','median_rank']}
    result.update({'bidirectional_'+k:v for k,v in bidirectional(strict).items()})
    if groups is not None:
        equivalent={'first_to_second':forward_eq,'second_to_first':backward_eq}
        result['equivalent_caption_or_patient']=equivalent
        result['equivalent_bidirectional']=bidirectional(equivalent)
        result['equivalent_random_baseline']=random_retrieval_baseline(n,[len(positive_map[g]) for g in groups])
    return result


def representation_diagnostics(x):
    variance=np.var(x,axis=0)
    return {'mean_norm':float(np.linalg.norm(x,axis=1).mean()),'mean_axis_variance':float(variance.mean()),
        'near_constant_axes':int((variance<1e-8).sum()),'dimensions':x.shape[1],'nonfinite':int((~np.isfinite(x)).sum())}

class Evaluator:
    def __init__(self,plan,objective,train):
        self.plan=plan; self.objective=objective
        self.train=train
        self.probe=None; self.baseline=None; self.clustering=None
        if objective=='classification':
            self.probe=LinearProbe().fit(train['joint'],train['targets'])
            # Separate demographic-only model; no ECG inputs, no jointly trained encoder.
            self.baseline=LinearProbe().fit(train['raw_tabular'],train['targets'])
            self.ecg_probe=LinearProbe().fit(train['ecg_baseline']['joint'],train['targets']) if 'ecg_baseline' in train else None
        if objective=='clustering':
            k=min(plan.evaluation.clusters,len(train['joint'])-1)
            self.clustering=KMeans(n_clusters=k,n_init=10,random_state=0).fit(train['joint'])

    def evaluate(self,values):
        result={'representation':representation_diagnostics(values['joint']),
            'modality_representations':{m:representation_diagnostics(z) for m,z in values.get('modalities',{}).items()}}
        result['representation']['definition']='Learned fused embedding' if getattr(self.plan,'strategy',None)=='supervised_fusion' else 'Concatenation of two normalized modality embeddings; retrieval uses each modality separately'
        result['shared_embedding_dim']=getattr(self.plan,'embedding_dim',values['joint'].shape[1]//2)
        if self.objective=='classification':
            result.update(classification_metrics(values['targets'],self.probe.predict(values['joint'])))
            result['demographics_only_baseline']=classification_metrics(values['targets'],self.baseline.predict(values['raw_tabular']))
            if 'ecg_baseline' in values and self.ecg_probe is not None:
                baseline=values['ecg_baseline']
                result['ecg_only_neural_baseline']=classification_metrics(values['targets'],baseline['head_probabilities'])
                result['ecg_only_neural_baseline']['linear_probe']=classification_metrics(values['targets'],self.ecg_probe.predict(baseline['joint']))
            result['probe_protocol']='Fixed C=1 logistic models; scaler and probes fitted on training embeddings only.'
            if 'head_probabilities' in values:
                result['trained_fusion_head']=classification_metrics(values['targets'],values['head_probabilities'])
        elif self.objective=='retrieval':
            modalities=list(values['modalities'])
            result.update(retrieval_metrics(values['modalities'][modalities[0]],values['modalities'][modalities[1]],values['groups']))
            result['directions']={ 'first':modalities[0], 'second':modalities[1] }
            if 'untrained_baseline' in values: result['untrained_baseline']=values['untrained_baseline']
        else:
            assignments=self.clustering.predict(values['joint'])
            unique=len(np.unique(assignments))
            result['silhouette']=float(silhouette_score(values['joint'],assignments,sample_size=min(512,len(assignments)),random_state=0)) if 1<unique<len(assignments) else None
            if values['targets'].shape[1]:
                signatures=(values['targets']*(2**np.arange(values['targets'].shape[1]))).sum(axis=1)
                result['adjusted_rand_index']=float(adjusted_rand_score(signatures,assignments))
                result['external_label_definition']='Exact diagnostic-label combinations, not one arbitrarily selected superclass.'
            result['occupied_clusters']=unique
        return result

    def score(self,metrics):
        value=metrics.get(self.plan.evaluation.primary)
        if value is None and self.objective=='classification':
            # Explicit, consistently applied fallback when a subset has no definable AUROC.
            return float(metrics['macro_f1']), 'macro_f1 (AUROC undefined)'
        return (float(value),self.plan.evaluation.primary) if value is not None else (-1e9,'undefined primary metric')


def publication_sensitivity(values,positions):
    """Secondary validation-only ranks, never a model-selection criterion."""
    count=len(positions)
    if count<2: return {'status':'insufficient_publication_disjoint_candidates','candidate_count':count,'used_for_selection':False}
    modalities=list(values['modalities'])
    result=retrieval_metrics(values['modalities'][modalities[0]][positions],
                             values['modalities'][modalities[1]][positions],values['groups'][positions])
    result.update(status='complete',used_for_selection=False,
        interpretation='Different candidate count changes random recall; compare models within this same secondary pool only.')
    return result
