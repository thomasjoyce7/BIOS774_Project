"""Presentation helpers over saved evidence; no fitting or evaluation entry points."""
import json
import textwrap
import math
from pathlib import Path
import numpy as np
from .io import file_hash, save_json

COLORS = {'training':'#777777', 'validation':'#0072B2', 'synthetic':'#D55E00',
          'vae':'#009E73', 'reference':'#E69F00', 'image':'#0072B2', 'text':'#D55E00', 'joint':'#009E73'}
DIAGNOSES = {'NORM':'Normal ECG', 'MI':'Myocardial infarction', 'STTC':'ST/T change',
             'CD':'Conduction disturbance', 'HYP':'Hypertrophy'}
VARIABLES = {'age_at_admission':'Age at admission', 'gender':'Gender', 'admission_type':'Admission type',
             'insurance':'Insurance', 'race':'Race', 'marital_status':'Marital status',
             'discharge_location':'Discharge location', 'length_of_stay_days':'Length of stay'}
METRICS = {'macro_auroc':'Macro AUROC', 'macro_auprc':'Macro AUPRC', 'macro_f1':'Macro F1',
           'auroc':'AUROC', 'auprc':'AUPRC', 'f1':'F1'}


def readable(value):
    value=str(value)
    key=value.split(':')[-1].replace(' ','_')
    return VARIABLES.get(key, METRICS.get(value, value.replace('_',' ')))


def task_name(task, tasks):
    """Name a computation by its method and typed inputs, never its arbitrary ID."""
    method=task.parameters.method
    branch=task.parameters.input_artifact or ''
    if method=='ecg_cnn':return 'ECG-only CNN'
    if method=='supervised_fusion':return 'ECG + demographics'
    if method=='pretrained_contrastive':return 'Image–text contrastive learning'
    if method=='logistic_regression':
        return ('Demographics-only logistic' if any('demograph' in v for v in task.input_modalities)
                else 'ECG-descriptor logistic')
    if method=='median_standard':
        return 'Demographic preprocessing' if any('demograph' in v for v in task.input_modalities) else 'ECG-descriptor preprocessing'
    if method=='prediction_bootstrap':
        parents=[tasks[p] for p in task.depends_on]
        reference=next((p for p in parents if p.parameters.method!='supervised_fusion'),None)
        return 'Paired comparison: fusion vs '+(task_name(reference,tasks).replace(' logistic','') if reference else 'reference')
    if method=='tabular_vae':return 'Conditional VAE imputation' if task.module_id=='project2_imputation' else 'VAE synthetic generation'
    if method=='empirical_marginal':return 'Empirical-marginal generation'
    if method=='synthetic_fidelity':
        producer=tasks[task.depends_on[0]]
        return 'VAE fidelity evaluation' if producer.parameters.method=='tabular_vae' else 'Marginal-generator fidelity'
    if method=='descriptive':return 'Training-cohort characterization'
    if method=='pca':return 'Common training-fitted PCA' if any(tasks[p].module_id=='project2_generation' for p in task.depends_on) else 'PCA'
    if method=='kmeans':return (branch.capitalize()+'-embedding KMeans') if branch in ('image','text','joint') else 'Fixed-center KMeans'
    if method=='semantic_characterization':return branch.capitalize()+'-embedding concept associations' if branch else 'Cluster–concept characterization'
    return readable(method).capitalize()


class SavedEvidence:
    """Hash-check original artifacts and retain exact plot data/source receipts."""
    def __init__(self, directory, plan, results):
        self.directory=Path(directory);self.plan=plan;self.results=results
        self.tasks={t.task_id:t for t in plan.tasks};self.by_id={r.task_id:r for r in results}
        self.expected={str(Path(a.path).resolve()):a.sha256 for r in results for a in r.artifacts}
        self.sources={};self.figures=[]

    def check(self,path):
        path=Path(path).resolve();actual=file_hash(path)
        if str(path) in self.expected and actual!=self.expected[str(path)]:raise ValueError('Saved figure evidence hash mismatch: '+str(path))
        self.sources[str(path)]=actual;return path

    def json(self,path):return json.loads(self.check(path).read_text())

    def arrays(self,path):
        with np.load(self.check(path),allow_pickle=False) as z:return {k:z[k] for k in z.files}

    def artifact(self,result,kind=None,name=None):
        items=[a for a in result.artifacts if (kind is None or a.kind==kind) and (name is None or Path(a.path).name==name)]
        if not items:raise ValueError('Required saved evidence unavailable: '+str((result.task_id,kind,name)))
        self.check(items[0].path);return items[0]

    def result(self,method,module=None):
        matches=[self.by_id[t.task_id] for t in self.plan.tasks if t.parameters.method==method and (module is None or t.module_id==module)]
        if not matches:raise ValueError('No retained task for '+method)
        return matches[0]

    def metric(self,result,name):
        return next(m for m in result.metrics if m.name==name)

    def save_figure(self,name,fig,caption,data):
        import matplotlib.pyplot as plt
        folder=self.directory/'figures';folder.mkdir(exist_ok=True)
        png=folder/(name+'.png');vector=folder/(name+'.pdf')
        fig.savefig(png,dpi=260,bbox_inches='tight',facecolor='white')
        fig.savefig(vector,bbox_inches='tight',facecolor='white');plt.close(fig)
        # Vector PDFs are used in the report; PNGs support visual QA and preview.
        record={'name':name,'path':str(vector),'png':str(png),'sha256':file_hash(vector),
                'caption':caption,'data':data,'source_files':dict(self.sources)}
        self.figures.append(record);return record

    def save(self):
        save_json(self.directory/'publication_figures.json',json_safe(self.figures))
        save_json(self.directory/'publication_sources.json',self.sources)


def json_safe(value):
    """Represent originally undefined plot values as JSON null, never a score."""
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,np.ndarray):return json_safe(value.tolist())
    if isinstance(value,np.generic):return json_safe(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def plot_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
                         'axes.labelsize':11,'legend.fontsize':10,'xtick.labelsize':10,
                         'ytick.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    return plt


def wrapped(value,width=18):return textwrap.fill(str(value),width)
