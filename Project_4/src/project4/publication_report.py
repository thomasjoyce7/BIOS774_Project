"""Shared submission-style scientific reports assembled from fixed evidence.

Domain-specific displays are selected by executed methods, not experiment IDs.
Original requests, quantitative records and API decisions remain authoritative.
"""
import json
import os
import re
import subprocess
import textwrap
from pathlib import Path
from .io import save_json, file_hash
from .report_narrative import ReportTables, ResponseExcerpts, complete_sentences, markdown_text
from .report_document import origin
from .publication_support import SavedEvidence, task_name, readable, METRICS, DIAGNOSES, json_safe
from .publication_figures import prediction_figures, retrieval_figures, mixed_figures


def decision(value):
    return {'accept':'Accepted','accept_with_limitations':'Accepted with limitations','revise':'Revision requested','incomplete':'Incomplete'}.get(value,readable(value).capitalize())


class Publication:
    def __init__(self,directory,request,profile,plan,results,history,state):
        self.directory=Path(directory);self.request=request;self.profile=profile;self.plan=plan
        self.results=results;self.history=history;self.state=state;self.table=ReportTables()
        self.quotes=ResponseExcerpts(directory,state);self.e=SavedEvidence(directory,plan,results)
        self.selection=json.loads((self.directory/'final_selection.json').read_text())
        source=json.loads((self.directory/'source_run.json').read_text()) if (self.directory/'source_run.json').exists() else {}
        self.source=Path(source.get('path',directory))
        self.latest=next((h['review'] for h in history if h['round']==self.selection['selected_round']),{})
        self.domain='retrieval' if any(t.parameters.method=='pretrained_contrastive' for t in plan.tasks) else 'mixed' if any(t.module_id=='project2_generation' for t in plan.tasks) else 'prediction'
        self.options=json.loads((self.directory/'report_presentation.json').read_text())

    def clean(self,value,sentences=None):
        text=complete_sentences(value,sentences)
        for ident,task in sorted(self.e.tasks.items(),key=lambda x:-len(x[0])):text=text.replace(ident,task_name(task,self.e.tasks))
        for ident,label in {'project1_eda':'Project 1 dimensionality reduction','project2_generation':'Project 2 generation','project2_imputation':'Project 2 imputation','project3_representation':'Project 3 representation learning','synthetic_fidelity':'synthetic fidelity','macro_auprc':'macro AUPRC','macro_auroc':'macro AUROC','macro_f1':'macro F1','accept_with_limitations':'accepted with limitations'}.items():text=text.replace(ident,label)
        return markdown_text(text)

    def quote(self,role,round_index,field,value,sentences=2):
        # Keep the authentic text; only the surrounding provenance is streamlined.
        lines=self.quotes.emit(role,round_index,field,value,sentences=sentences,label=role+' — recorded explanation')
        record=self.quotes.records[-1]
        if not record['verified_against_original_api'] and self.state.get('planner_source')=='live_openai':raise ValueError('Unverified original API excerpt')
        return [s for s in lines if not s.startswith('*Selected explicit scientific explanation;')]+[f"*Recorded response, iteration {round_index+1}; excerpt Q{record['number']}.*",'']

    def figure(self,name,width=94):
        f=next(v for v in self.e.figures if v['name']==name)
        path=os.path.relpath(f['path'],self.directory)
        return ['!['+f['caption']+']('+path+'){width='+str(width)+'%}','']

    def metric(self,r,name):return self.e.metric(r,name).value

    def cohort(self):
        spec=self.options.get('cohort_summary_path')
        if not spec:return []
        saved=self.e.json(spec);rows=[]
        for row in saved['rows']:
            name,n,missing,summary=row
            rows.append([readable(name).capitalize(),f'Observed {n}; missing {missing}. '+summary])
        return ['**Training-cohort characteristics.** This table was assembled from saved training records during post-execution verification. The complete display was not supplied to the original autonomous Reviewer. Full categorical counts and proportions accompany the report.','']+self.table(['Variable','Training summary'],rows,caption='Demographic and clinical characteristics of the training cohort')

    def intro(self):
        display=self.request.dataset.display_name or self.request.dataset.dataset_id.replace('_',' ')
        title=self.request.report_title or 'Scientific analysis'
        if display.casefold() not in title.casefold():title=display+': '+title
        lines=['---','title: '+json.dumps(title,ensure_ascii=False),'date: ""','---','','# 1. Scientific objective and dataset','',
               self.request.scientific_objective,'', '**Analytical workflow:** '+('completed' if self.selection.get('execution_complete') else 'incomplete')+'. **Scientific review:** '+decision(self.latest.get('decision','not reviewed'))+'.','']
        counts=self.profile.split_counts
        if self.domain=='prediction':
            lines+=['The dataset pairs twelve-lead ECG recordings with demographic measurements. The five diagnostic superclasses are multilabel outcomes: a recording may have more than one diagnosis. NORM denotes normal ECG; MI, myocardial infarction; STTC, ST/T change; CD, conduction disturbance; and HYP, hypertrophy.','',
                    'Official patient-disjoint development partitions were preserved. The recorded inputs include raw waveforms, conventional ECG descriptors and demographic variables; preprocessing and predictive models were fitted on training observations only.','']
        elif self.domain=='retrieval':
            lines+=['Radiology images are paired with their original captions. ImageNet-pretrained ResNet18 and general-English DistilBERT provide modality encoders; task-specific projections learn correspondence. Manual modality, anatomy and view-direction concepts are auxiliary evaluation metadata and were excluded from representation fitting. They do not constitute independent clinical outcomes.','']
        else:
            lines+=['This demonstration cohort contains '+str(sum(counts.values()))+' patients, with one admission summary per patient, two numerical variables and six categorical variables. It is too small to establish clinical utility or population representativeness. Approximate age is reported in years and length of stay in days.','']
        lines+=self.table(['Partition','Observations','Scientific role'],[(readable(k).capitalize(),v,'Fitting and preprocessing' if k=='train' else 'Development evaluation' if k=='validation' else 'Reserved; not evaluated') for k,v in counts.items()],caption='Evaluation populations and partition roles')
        if self.domain=='prediction':
            lines+=['The official test partition had been examined in earlier work. It was not evaluated in this experiment; all reported performance and model comparisons are internal validation evidence, not independent test confirmation.','']
        elif self.domain=='retrieval':
            lines+=[f"The validation pool contains {counts['validation']:,} eligible image–caption pairs after empty-caption filtering. Validation informed checkpoint selection and later scientific review. Patient grouping and perceptual near-duplicates were not measured; prior official-test exposure limits claims of independent confirmation. No test result is reported here.",'']
        else:lines+=self.cohort()
        return lines

    def planning(self):
        initial=next((h['plan'] for h in self.history if h['round']==0),self.plan.model_dump())
        lines=['# 2. Agent planning and integrated workflow','', 'A centralized Planner selected methods from the registered project capabilities and constructed a typed dependency graph. A separate Central Reviewer assessed the executed evidence and could request one scientific revision.','']
        lines+=self.quote('Central Planner',0,('method_justification',),initial['method_justification'])
        if self.options.get('analytical_detail'):
            lines+=['## Major analytical challenges','',
                    'The initial Central Planner identified the following challenges. Its task selections and scientific rationales below describe how the workflow addresses these constraints; later review findings remain separate.','']
            lines += ['- '+self.clean(c) for c in initial['analytical_challenges']]+['']
        rows=[]
        for number,capability in [(1,'Dimension reduction and exploration'),(2,'Generation and imputation'),(3,'Multimodal representation learning'),(4,'General biomedical analysis')]:
            selected=[t for t in self.plan.tasks if origin(t.module_id)==f'Project {number}']
            decisions=[d for d in self.plan.module_decisions if origin(d.module_id)==f'Project {number}']
            relevant=[d for d in decisions if d.disposition=='selected'] or decisions[:1]
            reason=' '.join(self.clean(d.justification,1) for d in relevant)
            methods=', '.join(dict.fromkeys(self.method_name(t) for t in selected)) if selected else ', '.join(dict.fromkeys(d.disposition.capitalize() for d in decisions)) or 'Not selected'
            rows.append([f'Project {number}: {capability}',methods,reason or 'No selection was recorded.'])
        lines+=self.table(['Capability origin','Methods / disposition','Scientific rationale'],rows,caption='Autonomous project-level capability selection')
        return lines

    def method_selection(self,initial):
        rows=[];records=[]
        for t in self.plan.tasks:
            r=self.e.by_id[t.task_id];p=t.parameters;m=p.method;settings=[]
            if m=='median_standard':
                settings=['Training-fitted median imputation / scaling']
                if p.filter_features:settings+=['Feature filtering']
                if p.reduction!='none':settings+=[f'{p.n_components}-component '+readable(p.reduction).upper()]
                else:settings+=['No dimensionality reduction']
            elif m=='logistic_regression':
                saved=self.e.json(self.e.artifact(r,'model_parameters').path)
                # The typed max_iter field was not used by this adapter. Recover
                # the executed constructor from the recorded, hashed source.
                import ast
                code=next(path for path in r.provenance.source_hashes if path.endswith('/modules/classification.py'))
                if file_hash(code)!=r.provenance.source_hashes[code]:raise ValueError('Executed classifier source changed')
                tree=ast.parse(self.e.check(code).read_text())
                constructor=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='LogisticRegression' and any(v.arg=='C' for v in n.keywords))
                operative={v.arg:ast.literal_eval(v.value) for v in constructor.keywords if v.arg in ('max_iter','solver')}
                settings=[f"C={saved['C']:g}; {operative['solver']}; class weight: {p.class_weight or 'none'}",f'Planned cap {p.max_iter}; executed cap {operative["max_iter"]} iterations']
            elif m in ('ecg_cnn','supervised_fusion','pretrained_contrastive'):
                settings=[f'Embedding {p.n_components}; hidden {p.hidden_dim}',f'Planned ≤{p.epochs} epochs; batch {p.batch_size}; LR {p.learning_rate:g}']
                if m=='pretrained_contrastive':settings[0]=f'Embedding {p.n_components}; pretrained encoders '+readable(p.encoder_tuning)
            elif m=='prediction_bootstrap':
                saved=self.e.json(self.e.artifact(r,'prediction_evaluation').path)
                settings=[f"Executed {saved['replicates']:,} patient-cluster replicates; 95% percentile intervals; fusion − reference"]
            elif m=='kmeans':settings=[f'K={p.n_clusters}; training fit, fixed assignments','Seeds '+', '.join(map(str,p.stability_seeds)),'Resolutions '+', '.join(map(str,p.sensitivity_cluster_counts))]
            elif m=='semantic_characterization':settings=[readable(p.annotation_source)+f' concepts; training support ≥{p.min_support}; validation evaluation only']
            elif m=='tabular_vae':
                settings=[f'Latent {p.latent_dim}; hidden {p.hidden_dim}; epoch cap {p.epochs}; batch {p.batch_size}; learning rate {p.learning_rate:g}']
                if t.module_id=='project2_imputation':settings+=[f'{p.mask_repeats} repeated {p.mask_rate:.0%} MCAR masks; '+readable(p.imputation_reference)+' reference']
                else:settings+=[f'{p.n_samples} complete synthetic records; training-fitted category grouping']
            elif m=='empirical_marginal':settings=[f'{p.n_samples} synthetic records; independently sampled training marginals']
            elif m=='synthetic_fidelity':settings=['Matched validation reference; numerical Wasserstein, categorical total variation, mixed associations and missingness']
            elif m=='pca':settings=[f'{p.n_components} components; real-training fit; common transformation for validation and VAE synthetic records']
            elif m=='descriptive':settings=['Training numerical/categorical summaries and missingness; original Reviewer received limited scalar evidence']
            execution=[]
            facts=[]
            for a in r.artifacts:
                if Path(a.path).name=='training.json':
                    f=self.e.json(a.path);facts.append({'path':a.path,'facts':f})
                    execution.append(f"Completed {f['epochs_completed']}; best epoch {f['best_epoch']}")
                elif Path(a.path).name=='training_diagnostics.json':
                    f=self.e.json(a.path);facts.append({'path':a.path,'facts':f})
                    if isinstance(f,dict) and 'epochs_completed' in f:execution.append(f"Executed {f['epochs_completed']} epochs; selected epoch {f['best_epoch']}")
            if r.provenance.mode.startswith('reuse'):execution.append('Reused fitted evidence')
            inputs=', '.join({'ecg':'ECG descriptors','ecg_waveform':'Raw ECG waveforms','demographics':'Demographics','patients':'Mixed patient table','image':'Radiology images','text':'Original captions'}.get(i,readable(i)) for i in t.input_modalities)
            if t.depends_on:
                inputs='; '.join(task_name(self.e.tasks[i],self.e.tasks) for i in t.depends_on)
            if p.input_artifact in ('image','text','joint'):inputs=p.input_artifact.capitalize()+' embeddings'
            rationale=self.clean(t.rationale.split(';')[0].rstrip('.')+'.' if ';' in t.rationale else t.rationale)
            label=task_name(t,self.e.tasks).removeprefix('Paired comparison: ')
            rows.append([label+'; '+origin(t.module_id),self.method_name(t)+'; '+inputs,'. '.join(settings+execution)+'.',rationale])
            records.append({'task_id':t.task_id,'planned_parameters':p.model_dump(),'rationale':t.rationale,'execution_status':r.status,'provenance_mode':r.provenance.mode,'recorded_fitting':facts})
        save_json(self.directory/'analytical_detail_sources.json',{'initial_challenges':initial['analytical_challenges'],'initial_plan':self.history[0]['plan'],'retained_plan':self.plan.model_dump(),'tasks':records})
        return ['## Detailed analytical method selection','',
                'The table describes every major retained task. Settings and concise rationale excerpts come from the saved plan; execution facts come from recorded artifacts. Epoch caps differ from completed or selected epochs when early stopping occurred. LR denotes learning rate. Section 8 explains changes between scientific iterations.','']+self.table(
                    ['Analytical task / origin','Method / input representation','Selected settings / execution','Scientific rationale'],rows,caption='Retained task-level method selection and recorded analytical settings')

    def method_name(self,t):
        return {'median_standard':'Training-fitted preprocessing','prediction_bootstrap':'Patient-cluster bootstrap','pretrained_contrastive':'Pretrained contrastive learning','tabular_vae':'Conditional VAE' if t.module_id=='project2_imputation' else 'Tabular VAE','empirical_marginal':'Empirical-marginal sampler','synthetic_fidelity':'Synthetic-data evaluation','semantic_characterization':'Concept–embedding associations','descriptive':'Descriptive statistics','logistic_regression':'Logistic regression','pca':'PCA','kmeans':'KMeans','ecg_cnn':'ECG-only CNN','supervised_fusion':'ECG + demographic CNN'}.get(t.parameters.method,readable(t.parameters.method))

    def workflow(self):
        if self.options.get('reuse_figure_assets'):
            return ['# 3. Executed workflow','', 'Solid arrows show executed analytical dependencies and evidence flow; dashed arrows show planning and review. Node colors distinguish project origins. All displayed analytical tasks completed.','',
                '![Retained analytical workflow. Method names and project origins describe the actual dependency graph; the scientific revision history is summarized in Section 8.](figures/workflow.pdf){width=96%}','']
        q=lambda value:json.dumps(value,ensure_ascii=False)
        dot=['digraph workflow {','graph [rankdir=TB,nodesep=.28,ranksep=.34,fontname="DejaVu Sans",pad=.12];',
                         'node [shape=box,style="rounded,filled",fontname="DejaVu Sans",fontsize=14,margin=".14,.10",penwidth=1.0];','edge [arrowsize=.65,color="#556270"];',
                         'inspect [label="Dataset inspection",fillcolor="#e8eef5"];','planner [label="Central Planner",fillcolor="#dce6f1"];','inspect -> planner [style=dashed];']
        palette={'Project 1':'#e9dff2','Project 2':'#f8e8c8','Project 3':'#d5eae5','Project 4':'#e2ebf8'}
        for t in self.plan.tasks:
            project=origin(t.module_id);label=textwrap.fill(task_name(t,self.e.tasks),28)+'\n'+project
            dot.append(q(t.task_id)+' [label='+q(label)+',fillcolor='+q(palette[project])+'];')
            for p in t.depends_on:dot.append(q(p)+' -> '+q(t.task_id)+';')
            if not t.depends_on:dot.append('planner -> '+q(t.task_id)+' [style=dashed];')
        leaves=[t.task_id for t in self.plan.tasks if not any(t.task_id in v.depends_on for v in self.plan.tasks)]
        for start in range(0,len(leaves),3):dot.append('{rank=same; '+';'.join(q(s) for s in leaves[start:start+3])+';}')
        # Invisible layout constraints prevent six independent leaves from
        # shrinking the entire graph into an unreadable single horizontal row.
        for start in range(0,len(leaves)-3,3):
            dot.append(q(leaves[start])+' -> '+q(leaves[start+3])+' [style=invis,weight=20];')
        dot+=['review [label='+q('Central Reviewer\n'+decision(self.latest.get('decision','not reviewed')))+',fillcolor="#dce6f1"];']
        for leaf in leaves:dot.append(q(leaf)+' -> review;')
        selected=self.selection['selected_round']+1
        dot+=['retained [label='+q('Retained analytical workflow\nIteration '+str(selected))+',fillcolor="#e8eef5"];','review -> retained [style=dashed];','}']
        folder=self.directory/'figures';folder.mkdir(exist_ok=True);(folder/'workflow.dot').write_text('\n'.join(dot))
        for ext in ['png','pdf']:subprocess.run(['dot','-T'+ext,'-Gdpi=210',str(folder/'workflow.dot'),'-o',str(folder/('workflow.'+ext))],check=True,capture_output=True,timeout=30)
        source=self.e.check(self.source/'plan.json')
        self.e.figures.append({'name':'workflow','path':str(folder/'workflow.pdf'),'png':str(folder/'workflow.png'),
            'sha256':file_hash(folder/'workflow.pdf'),'caption':'Executed retained dependency graph',
            'data':{'tasks':[t.model_dump() for t in self.plan.tasks],'selected_round':self.selection['selected_round']},
            'source_files':{str(source):file_hash(source)}})
        return ['# 3. Executed workflow','', 'Solid arrows show executed analytical dependencies and evidence flow; dashed arrows show planning and review. Node colors distinguish project origins. All displayed analytical tasks completed.','',
                '![Retained analytical workflow. Method names and project origins describe the actual dependency graph; the scientific revision history is summarized in Section 8.](figures/workflow.pdf){width=96%}','']

    def methods(self):
        lines=['# 4. Analytical methods and evaluation','']
        if self.options.get('analytical_detail'):lines+=self.method_selection(self.history[0]['plan'])
        if self.domain=='prediction':
            descriptor=next(t for t in self.plan.tasks if t.parameters.method=='median_standard' and any('ecg' in m for m in t.input_modalities))
            lines+=['Four predictive models were compared on the same validation recordings: an ECG-only CNN, an ECG + demographic fusion model, demographics-only logistic regression and ECG-descriptor logistic regression. **Macro AUPRC (average precision) was the prespecified primary endpoint.** Macro AUROC and macro F1 were secondary; F1 used threshold 0.5.','',
                    f'The conventional ECG model used training-fitted descriptor filtering and a {descriptor.parameters.n_components}-component PCA transformation. Neural models used all training waveforms with training-only lead normalization and separately fitted ECG-only and fusion networks.','']
            fits=[]
            for t in self.plan.tasks:
                if t.module_id=='project3_representation':
                    r=self.e.by_id[t.task_id];f=self.e.json(self.e.artifact(r,name='training.json').path)
                    fits.append([task_name(t,self.e.tasks),t.parameters.epochs,f['epochs_completed'],f['best_epoch'],t.parameters.batch_size])
            lines+=self.table(['Model','Epoch cap','Completed','Selected epoch','Batch size'],fits,caption='Recorded neural training and validation checkpoint selection')
            boot=self.bootstrap_records();first=boot[0][1]
            lines +=[f"Paired patient-cluster bootstrap comparisons used {first['recordings']:,} validation recordings from {first['patients']:,} patients and {first['replicates']:,} saved replicates. Patients were sampled with replacement; all recordings from sampled patients were retained, and both models used the same resampled patients. The estimand is fusion minus reference predictive performance. Percentile 95% intervals describe patient-sampling uncertainty within this development cohort.",'']
        elif self.domain=='retrieval':
            t=next(t for t in self.plan.tasks if t.parameters.method=='pretrained_contrastive');r=self.e.by_id[t.task_id];f=self.e.json(self.e.artifact(r,name='training.json').path)
            cluster=next(t for t in self.plan.tasks if t.parameters.method=='kmeans').parameters
            lines +=[f"Frozen pretrained encoders were retained, while {t.parameters.n_components}-dimensional modality projection heads were trained with symmetric contrastive loss. The recorded fit completed {f['epochs_completed']} epochs with batch size {t.parameters.batch_size}; epoch {f['best_epoch']} minimized validation loss. Encoder fine-tuning was available but was not selected. Task-independent frozen features were reused.",'',
                     'Image-to-Text and Text-to-Image retrieval ranked the entire validation candidate pool by cosine similarity. Exact-pair retrieval treats only the original paired observation as positive. Normalized-caption equivalence additionally accepts repeated normalized captions as positives and is reported separately. Uniform random ranking and matched untrained projection heads are reference comparisons.','',
                     f'Each representation used KMeans with K={cluster.n_clusters}. Stability seeds were '+', '.join(map(str,cluster.stability_seeds))+'; the resolution grid was '+', '.join(map(str,cluster.sensitivity_cluster_counts))+'. Cluster separation, seed stability and association with semantic concepts measure different properties. Semantic concepts were selected by training frequency, not favorable validation results; retained concept–embedding associations use the matched validation population.','',
                     'For visualization, the reports reuse saved training PCA coordinates from the clustering analyses. No projection was refitted. Single-modality coordinates are raw projection outputs; joint features concatenate L2-normalized branches. Geometry comparisons therefore also change normalization and do not isolate the causal effect of adding a modality.','']
        else:
            gen=next(t for t in self.plan.tasks if t.module_id=='project2_generation' and t.parameters.method=='tabular_vae');impute=next(t for t in self.plan.tasks if t.module_id=='project2_imputation')
            cluster=next(t for t in self.plan.tasks if t.parameters.method=='kmeans').parameters
            lines+=['The VAE and an empirical-marginal sampler generated records using the same training-fitted categorical meanings and validation reference. The marginal sampler draws variables independently, providing a transparent reference that does not preserve cross-variable dependence. Rare substantive race levels were pooled by a training-frequency rule; explicit nonresponse labels remained distinct. Grouped outputs were not expanded back to original rare categories.','',
                    f"The retained generation VAE used latent dimension {gen.parameters.latent_dim}, hidden dimension {gen.parameters.hidden_dim}, batch size {gen.parameters.batch_size}, and at most {gen.parameters.epochs} epochs. The original plans and fitted preprocessing are retained with the analysis artifacts. VAE records are completed synthetic records; this model did not reproduce the natural missingness process.",'',
                    'Fidelity used variable-specific Wasserstein distances for numerical variables, total variation for categorical observed-level distributions, and a descriptive mean of mixed-feature association discrepancies. Lower discrepancies indicate closer agreement. Natural missingness was evaluated separately. The mixed-association average combines different scales and is not a single clinical effect measure.','',
                    f'A common mixed-type encoding and PCA were fitted on real training observations; validation and VAE-synthetic records were transformed using those same saved objects. All three populations were assigned to the same {cluster.n_clusters} fixed training-derived KMeans centers. The empirical-marginal generator was not included in this common-space analysis.','',
                    f"Conditional VAE imputation was compared with a training-based median/mode reference using {impute.parameters.mask_repeats} reproducible {impute.parameters.mask_rate:.0%} MCAR masks. Only originally observed validation entries were artificially hidden and scored; both methods used identical masks. Pooled variable-specific errors were computed from underlying predictions and truths, with unique-patient support and per-mask variability recorded. Originally observed, unmasked entries were preserved. Repeated masks reuse the same patients and are not independent replications.",'']
        if self.options.get('flowing_layout'):
            if self.domain=='prediction':lines+=self.figure('classification_loss')
            elif self.domain=='retrieval':lines+=self.figure('retrieval_loss')
        return lines

    def bootstrap_records(self):
        return [(t,self.e.json(self.e.artifact(self.e.by_id[t.task_id],'prediction_evaluation').path)) for t in self.plan.tasks if t.parameters.method=='prediction_bootstrap']

    def quantitative(self):
        lines=['# 5. Main quantitative results','']
        if self.domain=='prediction':
            models=[(t,self.e.by_id[t.task_id]) for t in self.plan.tasks if any(m.name=='macro_auprc' for m in self.e.by_id[t.task_id].metrics)]
            lines+=self.table(['Model','Macro AUPRC (primary)','Macro AUROC','Macro F1'],[[task_name(t,self.e.tasks)]+[self.metric(r,k) for k in ['macro_auprc','macro_auroc','macro_f1']] for t,r in models],caption='Matched internal validation performance across four predictive models')
            if self.options.get('flowing_layout'):lines+=self.figure('predictive_performance')
            lines+=['ECG-based models achieved strong internal validation performance. The saved paired comparison below determines whether adding demographic measurements demonstrated incremental benefit; close point estimates alone do not establish equivalence.','']
            rows=[]
            for t,b in self.bootstrap_records():
                reference=task_name(self.e.tasks[b['sources'][1]],self.e.tasks)
                for key in ['macro_auprc','macro_auroc','macro_f1']:
                    v=next(x for x in b['rows'] if x['source']=='first_minus_second' and x['metric']==key)
                    rows.append([reference,METRICS[key],v['estimate'],v['ci_lower'],v['ci_upper']])
            lines+=self.table(['Reference model','Endpoint','Fusion − reference','95% lower','95% upper'],rows,caption='Observed paired differences and saved patient-cluster bootstrap intervals')
            lines+=['Adding demographics did not demonstrate an overall incremental predictive benefit over the independent ECG-only CNN. The fusion model substantially outperformed demographics-only logistic regression. Confidence intervals containing zero do not establish equivalence.','']
        elif self.domain=='retrieval':
            r=self.e.result('pretrained_contrastive');s=self.e.json(self.e.artifact(r,name='evaluation.json').path)
            rows=[]
            for key,label in [('strict','Exact pair'),('equivalent_caption_or_patient','Caption equivalent')]:
                for direction,name in [('first_to_second','Image-to-Text'),('second_to_first','Text-to-Image')]:
                    d=s[key][direction];rows.append([label,name]+[d[k] for k in ['recall_at_1','recall_at_5','recall_at_10','median_rank']])
            lines+=self.table(['Positive definition','Direction','R@1','R@5','R@10','Median rank'],rows,caption='Full-pool validation retrieval with exact-pair and caption-equivalence scoring')
            lines+=['Exact-pair retrieval substantially exceeded random and matched untrained references but remained limited in absolute terms. Caption-equivalent recall is a sensitivity analysis for repeated captions, not evidence of clinical semantic relevance. All recalls are proportions.','']
            rows=[]
            for t in self.plan.tasks:
                if t.parameters.method=='kmeans':
                    r=self.e.by_id[t.task_id];rows.append([t.parameters.input_artifact.capitalize(),self.metric(r,'silhouette'),self.metric(r,'seed_stability_mean_ari')])
            lines+=self.table(['Representation','Training silhouette','Mean seed-stability ARI'],rows,caption='Separation and stability on the original training representations')
            semantic={t.parameters.input_artifact:self.e.json(self.e.artifact(self.e.by_id[t.task_id],'semantic_evaluation').path) for t in self.plan.tasks if t.parameters.method=='semantic_characterization'}
            rows=[]
            for cui,item in semantic['image']['concepts'].items():rows.append([item['name'],item['positive_count']]+[semantic[b]['concepts'][cui]['multilabel_binary_geometry_eta_squared'] for b in ['image','text','joint']])
            lines+=self.table(['Manual concept','Validation positives','Image','Text','Joint'],rows,caption='Matched validation concept–embedding associations (binary η²)')
            lines+=['The joint representation did not consistently outperform both individual branches. High seed stability, geometric separation and association with modality/anatomy concepts are distinct findings; none establishes clinically meaningful clusters. These descriptive comparisons lack paired semantic uncertainty and independently trained unimodal controls.','']
            lines+=self.figure('semantic_comparison')
        else:lines+=self.mixed_quantitative()
        return lines

    def mixed_quantitative(self):
        generation=[t for t in self.plan.tasks if t.module_id=='project2_generation'];data={t.parameters.method:self.e.json(self.e.artifact(self.e.by_id[t.task_id],name='evaluation.json').path) for t in generation};a=data['tabular_vae'];b=data['empirical_marginal'];rows=[['Mixed association discrepancy',a['association_summary']['mean_absolute_discrepancy'],b['association_summary']['mean_absolute_discrepancy']]]
        for c,v in a['continuous'].items():rows.append([readable(c)+' — Wasserstein',v['wasserstein_distance'],b['continuous'][c]['wasserstein_distance']])
        for c,v in a['categorical'].items():rows.append([readable(c)+' — total variation',v['total_variation'],b['categorical'][c]['total_variation']])
        lines=self.table(['Measure',f"VAE synthetic (n={a['n_synthetic']})",f"Marginal synthetic (n={b['n_synthetic']})"],rows,caption=f"Synthetic fidelity against {a['n_reference']} validation patients; lower is closer")
        lines+=['The VAE did not demonstrate a convincing fidelity advantage over the empirical-marginal reference. Marginal discrepancies and mixed-association differences remain exploratory estimates on a very small validation cohort.','']
        if self.options.get('flowing_layout'):lines+=self.figure('synthetic_distributions')
        if self.options.get('flowing_layout'):lines+=self.figure('imputation_performance')
        r=self.e.result('tabular_vae','project2_imputation');pool=self.e.json(self.e.artifact(r,name='evaluation.json').path)['pooled_imputation']['per_variable'];num=[];cat=[]
        for c,v in pool.items():
            base=[readable(c),int(v['n_evaluated']),int(v['unique_patients'])]
            if 'vae_mae' in v:num.append(base+[v[k] for k in ['vae_mae','baseline_mae','vae_rmse','baseline_rmse']])
            else:cat.append(base+[v[k] for k in ['vae_accuracy','baseline_accuracy']])
        lines+=self.table(['Numerical variable','Masked entries','Patients','VAE MAE','Reference MAE','VAE RMSE','Reference RMSE'],num,caption='Pooled numerical imputation errors; age in years and length of stay in days')
        lines+=self.table(['Categorical variable','Masked entries','Patients','VAE accuracy','Reference accuracy'],cat,caption='Pooled categorical imputation accuracy on identical artificial masks')
        lines+=['Lower MAE/RMSE and higher categorical accuracy indicate better imputation. The VAE did not demonstrate a consistent advantage over median/mode imputation. Variable-specific support is sparse, repeated masks reuse patients, and naturally missing values have no known ground truth.','']
        return lines

    def diagnostics(self):
        lines=['# 6. Scientific comparisons and diagnostics','']
        if self.options.get('flowing_layout'):
            intro={'prediction':'The figures compare four-model predictive performance and the saved paired fusion-minus-reference contrasts. Aggregate and diagnosis-specific panels distinguish the primary endpoint from exploratory differences.',
                   'retrieval':'The recorded retrieval examples, direction-specific reference comparisons and full-pool recall curves show both learned correspondence and the remaining limitations in absolute retrieval performance.',
                   'mixed':'The mixed-association panels compare validation and both synthetic populations using the same training-fitted categorical meanings. Numerical distributions and repeated-mask imputation diagnostics accompany their quantitative tables in Section 5.'}
            lines+=[intro[self.domain],'']
        if self.domain=='prediction':
            for name in ['predictive_performance','bootstrap_ecg','bootstrap_demographics','classification_loss']:
                if any(f['name']==name for f in self.e.figures) and not (self.options.get('flowing_layout') and name in ('classification_loss','predictive_performance')):lines+=self.figure(name)
        elif self.domain=='retrieval':
            for name in ['retrieval_examples','retrieval_comparison','recall_curves','retrieval_loss']:
                if not (self.options.get('flowing_layout') and name=='retrieval_loss'):lines+=self.figure(name)
        else:
            for name in ['synthetic_distributions','mixed_associations','imputation_performance']:
                if not self.options.get('flowing_layout') or name=='mixed_associations':lines+=self.figure(name)
        return lines

    def application(self):
        lines=['# 7. Application-specific evaluation','']
        if self.domain=='prediction':
            models={t.parameters.method:self.e.by_id[t.task_id] for t in self.plan.tasks if t.parameters.method in ('supervised_fusion','ecg_cnn')};rows=[]
            for d,name in DIAGNOSES.items():
                def value(r,k):return next((m.value for m in r.metrics if m.name==k),None)
                rows.append([d+': '+name,value(models['ecg_cnn'],d+'/prevalence'),value(models['ecg_cnn'],d+'/auprc'),value(models['supervised_fusion'],d+'/auprc')])
            lines+=self.table(['Diagnostic superclass','Validation prevalence','ECG-only AUPRC','Fusion AUPRC'],rows,caption='Diagnosis-specific average precision and recorded validation prevalence')
            lines+=['Average precision should be read alongside outcome prevalence. Diagnosis-specific differences are exploratory; they do not establish a general incremental demographic benefit. Threshold selection, calibration, subgroup robustness and clinical deployment require additional evidence beyond this internal validation.','']
        elif self.domain=='retrieval':
            lines+=self.figure('representation_panels')
            lines+=['Manual concepts describe imaging modality, anatomical region and view direction. Concept-colored training projections are exploratory visualizations, while the matched semantic table uses validation observations. The projections do not establish disease phenotypes, causal mechanisms or independent clinical validity.','']
        else:
            lines+=self.figure('common_population_structure')
            cluster=next(r for r in self.results if any(a.kind=='population_comparison' for a in r.artifacts));metric=self.e.metric(cluster,'synthetic_vs_validation_allocation_total_variation')
            lines+=[f"The recorded total-variation difference between synthetic and validation fixed-cluster allocations was {metric.value:.4f}. This summarizes coarse population allocation in one training-derived space; it does not validate clinical patient subtypes.",'',
                    'The VAE produced completed synthetic records rather than a model of observed missingness. Numerical outputs were constrained to the declared bounds; post-constraint plausibility does not establish unconstrained realism.','',
                    '**Nearest-neighbor interpretation.** The synthetic-neighbor reference population was validation data, not training data. Training leave-one-out distances defined the proximity threshold, but zero exact validation matches does not establish absence of training memorization or any privacy guarantee.','']
        return lines

    def review(self):
        lines=['# 8. Autonomous review and revision',''];rows=[]
        for candidate in self.selection.get('candidates',[]):
            metric=candidate['criterion']['metric_name'];label={'macro_auprc':'Macro AUPRC','bidirectional_recall_at_1':'Bidirectional exact R@1','association_summary/mean_absolute_discrepancy':'Association discrepancy'}.get(metric,readable(metric))
            rows.append([candidate['round']+1,decision(candidate['review_decision']),label,candidate.get('value'),'Yes' if candidate['round']==self.selection['selected_round'] else 'No'])
        lines+=self.table(['Iteration','Scientific decision','Fixed primary criterion','Value','Retained'],rows,caption='Scientific review history and recorded retention')
        if len(self.history)==1:
            h=self.history[0];lines+=self.quote('Central Reviewer',h['round'],('interpretation',),h['review']['interpretation'],2)
            lines+=['The analysis was accepted with limitations without another scientific iteration. Relevant strengths included patient-disjoint evaluation, matched populations and paired patient-level comparisons. Remaining limitations include adaptive validation, one training seed, fixed decision thresholds and incomplete calibration/subgroup evidence.','']
        else:
            first=self.history[0];last=self.history[-1]
            lines+=self.quote('Central Reviewer',first['round'],('revision_justification',),first['review']['revision_justification'],2)
            if self.domain=='retrieval':
                lines+=['The first review identified that the semantic comparison relied on training observations. The Planner preserved the fitted encoder and three clustering models and replaced the training-only semantic assessments with three matched validation concept–embedding analyses. The primary retrieval score was unchanged because the representation model was reused.','']
            else:
                lines+=['The first review requested a more auditable cohort description and calibrated interpretation of generation and imputation. The revised workflow completed, reusing description and the marginal-reference tasks while recomputing the VAE and its dependent analyses. It did not resolve the descriptive-evidence gap supplied to the Reviewer.','']
            revised=last['plan'];lines+=self.quote('Central Planner',last['round'],('revision_rationale',),revised['revision_rationale'],2)
            if self.domain=='retrieval':lines+=self.quote('Central Reviewer',last['round'],('revision_justification',),last['review']['revision_justification'],2)
            else:lines+=self.quote('Central Reviewer',last['round'],('objective_coverage',),last['review']['objective_coverage'],2)
            if self.domain=='retrieval':
                lines+=['The revised analysis was accepted with limitations because it addressed the missing validation comparison without unnecessary retraining. Validation cluster–concept NMI and paired semantic uncertainty were not added. The finding remains that a general joint-representation advantage was not established.','']
            else:
                lines+=['Both analytical workflows completed, but both scientific reviews requested revision. The available scientific iteration budget was exhausted. The initial iteration was retained under the recorded fixed criterion because its association discrepancy was lower; this is analytical completion without scientific acceptance. The experiment remains an exploratory demonstration on a very small cohort.','',
                        'The completed cohort table was assembled after autonomous review and is identified as such in Section 1. It does not retroactively resolve the original evidence-completeness limitation or change either recorded review decision.','']
        return lines

    def conclusion(self):
        lines=['# 9. Conclusions, limitations, and reproducibility','']
        if self.domain=='prediction':
            lines+=['The ECG-only and fusion networks achieved strong internal validation performance. Adding demographic information did not demonstrate an overall incremental benefit over ECG alone, although fusion substantially exceeded a demographics-only reference. An interval including zero does not establish equivalence. Prior test exposure, adaptive validation, a single seed and incomplete calibration/subgroup assessment limit generalization.','']
        elif self.domain=='retrieval':
            lines+=['The agent learned cross-modal correspondence above random and untrained references, but absolute paired retrieval remained limited. The autonomous revision improved the semantic evaluation without changing the fitted model. The joint representation did not consistently outperform both individual branches. Generic pretrained encoders, reused validation, unavailable patient grouping, unmeasured near-duplicates, normalization differences and absent paired semantic uncertainty prevent a clinical or causal multimodal-superiority claim.','']
        else:
            lines+=['The integrated workflow combined descriptive statistics, generative modeling, imputation, common PCA and fixed-cluster population comparison. Neither a convincing VAE fidelity advantage nor consistent imputation improvement was demonstrated. Rare-category grouping loses information; completed VAE records do not reproduce observed missingness. Repeated MCAR masks on a small validation cohort cannot establish effective natural-missingness imputation, population representativeness, clinical utility or privacy. Remaining evidence-completeness concerns explain the unresolved scientific review.','']
        calls=self.e.json(self.directory/'api_calls.json')['attempts'];inputs=sum((a.get('usage') or {}).get('input_tokens',0) for a in calls);outputs=sum((a.get('usage') or {}).get('output_tokens',0) for a in calls)
        usage_table=self.table(['Reproducibility item','Recorded experiment setting'],[
            ['Orchestration / planning-review model',self.request.orchestration.mode.capitalize()+' / '+self.request.llm.model],
            ['Scientific iterations / API attempts',f'{len(self.history)} / {len(calls)}'],['Provider input / output tokens',f'{inputs:,} / {outputs:,}'],
            ['Total analysis runtime',f"{self.state.get('elapsed_seconds',0)/60:.2f} minutes"],['Random seed',self.request.seed]],caption='Original experimental usage and reproducibility summary')
        if self.options.get('flowing_layout'):
            self.table.records[-1]['rendered_as']='paragraph'
            lines+=[f"**Reproducibility.** {self.request.orchestration.mode.capitalize()} orchestration; planning/review model {self.request.llm.model}; scientific iterations: {len(self.history)}; API attempts: {len(calls)}; provider input/output tokens {inputs:,} / {outputs:,}; original analysis runtime {self.state.get('elapsed_seconds',0)/60:.2f} minutes; random seed {self.request.seed}.",'']
        else:lines+=usage_table
        note='These usage and runtime values describe the original experiment. Output tokens include reasoning tokens. Complete scientific plans, original responses, recorded metrics, fitted-object provenance and full evaluation details accompany the report. Representative quotations are traceable through the excerpt manifest.'
        if self.options.get('flowing_layout'):note='Usage and runtime describe the original experiment; output tokens include reasoning. Plans, original responses, metrics, fitted-object provenance and evaluation details accompany the report. Quotations are indexed in the excerpt manifest.'
        lines+=[note,'']
        return lines


def compose(directory,request,profile,plan,results,history,state):
    p=Publication(directory,request,profile,plan,results,history,state)
    if p.options.get('reuse_figure_assets'):
        p.e.figures=json.loads((Path(directory)/'publication_figures.json').read_text())
        for f in p.e.figures:
            if file_hash(f['path'])!=f['sha256']:raise ValueError('Preserved figure hash mismatch')
        p.e.sources=json.loads((Path(directory)/'publication_sources.json').read_text())
    elif p.domain=='prediction':prediction_figures(p.e)
    elif p.domain=='retrieval':retrieval_figures(p.e,request)
    else:mixed_figures(p.e)
    lines=p.intro()+p.planning()+p.workflow()+p.methods()+p.quantitative()+p.diagnostics()+p.application()+p.review()+p.conclusion()
    p.quotes.save();p.e.save();save_json(Path(directory)/'report_tables.json',p.table.records)
    save_json(Path(directory)/'report_figure_sources.json',json_safe(p.e.figures))
    save_json(Path(directory)/'scientific_report_supplement.json',{'plan':plan.model_dump(),'history':history,'state':state,'presentation':'Publication style over unchanged saved evidence'})
    return lines
