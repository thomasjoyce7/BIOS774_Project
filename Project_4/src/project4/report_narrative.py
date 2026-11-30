"""Complete-sentence selection and verifiable, visible structured-response excerpts.

Only message/output_text fields are read from saved API bodies. Reasoning items,
transport instructions, credentials and patient records never enter a report.
"""
import json
import re
from pathlib import Path
from .io import file_hash, save_json


def complete_sentences(value, count=None):
    """Return an unchanged prefix ending at a sentence/paragraph boundary.

    No character budget: a single long sentence is retained in full. Decimal
    points and common scientific abbreviations do not create false boundaries.
    """
    text=str(value or '').strip()
    if not text or count is None:return text
    protected=text
    for abbreviation in ('e.g.','i.e.','et al.','Dr.','Mr.','Ms.','vs.'):
        protected=protected.replace(abbreviation,abbreviation.replace('.', '\uff0e'))
    ends=list(re.finditer(r'[.!?](?:["”\')])?(?=\s+[A-Z0-9“"]|\s*$)|\n\s*\n',protected))
    if len(ends)<count:return text
    end=ends[count-1].end()
    # Removing only separator whitespace preserves the selected original words.
    return text[:end].rstrip()


def markdown_text(value):
    text=str(value or '')
    return re.sub(r'([\\`*\[\]<>#|_{}])',r'\\\1',text)


def human_name(value):
    methods={'pca':'PCA','svd':'Truncated SVD','sparse_pca':'Sparse PCA','tsne':'t-SNE','umap':'UMAP',
        'regularized_cca':'Regularized CCA','ecg_cnn':'ECG-only CNN','supervised_fusion':'Supervised multimodal fusion',
        'contrastive':'Contrastive learning','cross_prediction':'Cross-prediction','logistic_regression':'Logistic regression',
        'random_forest':'Random forest','kmeans':'KMeans','sparse_counts':'Sparse-count preprocessing',
        'annotation_probe':'Annotation probe','prediction_bootstrap':'Patient-cluster bootstrap'}
    text=str(value)
    if text in methods:return methods[text]
    text=re.sub(r'([a-z])([A-Z])',r'\1 \2',text.replace('_',' '))
    text=re.sub(r'\b(rna|atac|ecg|cca|cnn|pca|svd|ari|nmi|f1|auroc|auprc)\b',lambda m:m[0].upper(),text,flags=re.I)
    return re.sub(r'\s+',' ',text).strip()


class ReportTables:
    """Numbered, captioned pipe tables; Pandoc longtables repeat their headers."""
    def __init__(self):self.records=[]

    def __call__(self,headers,rows,caption=None,widths=None):
        if not rows:return ['Not recorded.','']
        number=len(self.records)+1
        if caption is None:
            key=' '.join(headers).lower()
            caption=('Project-level capability selection and recorded scientific rationale' if 'capability origin' in key else
                'Dataset population by partition' if headers[0]=='Partition' else
                'Available measurement modalities and input dimensions' if headers[0]=='Modality' else
                'Selected analytical methods, inputs and operative settings' if 'scientific settings' in key else
                'Recorded fitting and checkpoint selection' if 'planned epochs' in key.lower() else
                'Validation annotation-probe precision, recall, F1 and support' if 'provisional cell type' in key else
                'Per-outcome validation performance and prevalence' if 'positive fraction' in key else
                'Paired validation differences and patient-bootstrap confidence intervals' if '95% lower' in key else
                'Executed clustering seed and resolution diagnostics' if 'stability seeds' in key else
                'Scientific iteration comparison and retained analysis' if 'primary criterion' in key else
                'Earlier evidence and its relationship to the retained workflow' if 'evidence relation' in key else
                'Directional exact-pair retrieval on the validation population' if 'r@1' in key else
                'Quantitative results on the recorded evaluation populations')
        self.records.append({'number':number,'caption':caption,'headers':headers,'rows':rows,'widths':widths})
        def display(value):
            if value is None:value='undefined'
            elif isinstance(value,float):value=f'{value:.4f}'
            return markdown_text(human_name(value).replace('\n',' '))
        return ['', 'Table: Table '+str(number)+'. '+caption,'',
            '| '+' | '.join(display(x) for x in headers)+' |',
            '| '+' | '.join('---' for _ in headers)+' |',
            *['| '+' | '.join(display(v) for v in row)+' |' for row in rows],'']


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def visible_response(path):
    body=read(path,{})
    response=body.get('response',body)
    for item in response.get('output',[]):
        if item.get('type')!='message':continue
        for content in item.get('content',[]):
            if content.get('type')!='output_text':continue
            try:
                parsed=json.loads(content['text'])
                if isinstance(parsed,dict):return response.get('id'),parsed
            except (ValueError,KeyError):continue
    return None,None


def field_at(value,path):
    for part in path:value=value[part]
    return value


class ResponseExcerpts:
    def __init__(self,directory,state):
        self.directory=Path(directory);self.state=state;self.records=[]
        source=read(self.directory/'source_run.json',{})
        self.source=Path(source['path']) if source.get('path') else self.directory

    def emit(self,role,iteration,field,value,*,sentences=None,receipt=None,label=None,fixture=False):
        text=complete_sentences(value,sentences)
        if not text:return ['Recorded explanation unavailable.','']
        if receipt is None:
            receipt=read(self.source/'history'/f'round_{iteration:02d}'/('reviewer_receipt.json' if role=='Central Reviewer' else 'planner_receipt.json'),{})
        attempt=receipt.get('attempt_id');response_id=receipt.get('response_id')
        path=self.source/f'llm_response_{attempt:02d}.json' if isinstance(attempt,int) else None
        original=None;matched=False
        if path and path.is_file():
            observed,parsed=visible_response(path)
            if observed==response_id and parsed is not None:
                try:original=field_at(parsed,field);matched=original==value
                except (KeyError,IndexError,TypeError):pass
        live=matched and not fixture and self.state.get('planner_source') in ('live_openai','recorded_live_openai_replay')
        heading=label or role+' — '+('Original API Response Excerpt' if live else 'Recorded Response Excerpt')
        if role=='Central Reviewer' and label is None:heading=role+f' — Iteration {iteration+1} '+('API Response Excerpt' if live else 'Recorded Response Excerpt')
        if fixture:heading+=' (offline fixture; not a live experiment)'
        number=len(self.records)+1
        self.records.append({'number':number,'role':role,'iteration':iteration+1,'field_path':list(field),
            'original_field':value,'selected_text':text,'selection':'complete field' if text==str(value).strip() else 'complete leading sentences',
            'response_id':response_id if matched else None,'attempt_id':attempt,'raw_response_path':str(path) if path else None,
            'raw_response_sha256':file_hash(path) if matched else None,'verified_against_original_api':matched,
            'live_experiment':live,'fixture':fixture,'omitted_remainder':text!=str(value).strip()})
        provenance=f'Iteration {iteration+1}; field '+'.'.join(str(x) for x in field)+'. '
        provenance+=('Verified saved API response; source entry E'+str(number)+' in the excerpt manifest.' if live else 'Recorded structured field; original live API provenance is not asserted.')
        return ['::: {.api-excerpt}', '', '**'+heading+'**','',*['> '+markdown_text(p) for p in text.splitlines()], '',
            '*Selected explicit scientific explanation; '+markdown_text(provenance)+'*','', ':::','']

    def save(self):
        save_json(self.directory/'api_response_excerpts.json',{'policy':'Visible structured scientific explanations only, never hidden reasoning. Complete selected original wording; no generated paraphrases.','excerpts':self.records})


def scientific_workflow(directory,plan,results,state,hierarchy=None):
    """Actual dependency graph; invisible leaf ordering is presentation only."""
    import subprocess,textwrap
    if plan is None:return ['No validated workflow is available.','']
    directory=Path(directory);hierarchy=hierarchy or {};q=json.dumps
    status={r.task_id:r.status for r in results}
    delegated={r['task_id']:r['planner'] for r in hierarchy.get('specialists',[])}
    dot=['digraph workflow {','graph [rankdir=TB, nodesep=.24, ranksep=.30, fontname="DejaVu Sans"];',
        'node [shape=box, style="rounded,filled",fillcolor="#e8eef5",fontname="DejaVu Sans",fontsize=12,margin=".10,.07"];',
        'edge [arrowsize=.7];','inspection [label="Dataset inspection"]; planner [label="Central Planner"];',
        'review [label='+q('Central Reviewer\n'+human_name(state.get('scientific_review','review status not recorded')))+'];',
        'retention [label="Final workflow / model retention"]; inspection -> planner [style=dashed];']
    for name in sorted(set(delegated.values())):
        node='specialist:'+name;dot+= [q(node)+' [label='+q(name+'\ncompatibility Planner')+'];','planner -> '+q(node)+' [style=dashed];']
    for t in plan.tasks:
        owner=next(('Project '+str(i) for i in (1,2,3) if t.module_id.startswith(f'project{i}_')),'Project 4')
        method=' → '.join(human_name(m) for m in t.parameters.pipeline) if t.parameters.pipeline else human_name(t.parameters.method)
        label='\n'.join((textwrap.fill(human_name(t.task_id),25),owner+': '+textwrap.fill(method,25),status.get(t.task_id,'not executed')))
        color='#e0f0e3' if status.get(t.task_id)=='succeeded' else '#fbe2df' if status.get(t.task_id)=='failed' else '#fff1ce'
        node='task:'+t.task_id;dot.append(q(node)+' [label='+q(label)+',fillcolor='+q(color)+'];')
        for parent in t.depends_on:dot.append(q('task:'+parent)+' -> '+q(node)+';')
        if t.task_id in delegated:dot.append(q('specialist:'+delegated[t.task_id])+' -> '+q(node)+' [style=dashed,constraint=false];')
        elif not t.depends_on:dot.append('planner -> '+q(node)+' [style=dashed];')
    parents={p for t in plan.tasks for p in t.depends_on}
    leaves=[t.task_id for t in plan.tasks if t.task_id not in parents]
    if len(leaves)>4:
        groups=[leaves[i:i+3] for i in range(0,len(leaves),3)]
        for group in groups:dot.append('{rank=same; '+'; '.join(q('task:'+name) for name in group)+';}')
        for left,right in zip(groups,groups[1:]):dot.append(q('task:'+left[0])+' -> '+q('task:'+right[0])+' [style=invis,weight=20];')
    for name in leaves:dot.append(q('task:'+name)+' -> review;')
    if state.get('revision_count',0):
        dot+=['revision [label="Scientific revision recorded"]; review -> revision [style=dashed]; revision -> retention [style=dashed];']
    else:dot+=['review -> retention;']
    dot.append('}');(directory/'workflow.dot').write_text('\n'.join(dot))
    try:
        subprocess.run(['dot','-Tpng','-Gdpi=180','workflow.dot','-o','workflow.png'],cwd=directory,check=True,capture_output=True,timeout=30)
    except (OSError,subprocess.SubprocessError):return ['Diagram rendering unavailable; the complete task graph is preserved in plan.json.','']
    return ['![Executed retained workflow. Solid arrows show analytical dependencies and evidence flow; dashed arrows show planning, delegation or recorded revision history. Colors indicate recorded task status. Compatibility-planner nodes appear only when delegation was recorded.](workflow.png){width=92%}','']
