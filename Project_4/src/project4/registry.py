"""Capabilities and artifact-aware DAG validation, independent of dataset identity."""
from pathlib import Path
import shutil
import importlib.util
from .contracts import Capability

NUMERIC=['tabular','numerical','representation','time_series']
ALL_TARGETS=['none','binary','multilabel','continuous','multiclass']
NEURAL={'project2_generation','project2_imputation','project2_images','project3_representation'}
FEATURE_PRODUCERS={'preprocessing','project3_representation','multimodal_integration'}


class CapabilityRegistry:
    def __init__(self,runtime):
        self.modules={}
        def add(name,tasks,methods,kinds,targets,assumptions,limitations,owners=None,neural=False):
            self.modules[name]=Capability(module_id=name,tasks=tasks,methods=methods,modalities=kinds,
                formats=['csv','npy','npz','sparse_npz','h5ad','image_manifest','text_csv'],target_types=targets,
                assumptions=assumptions,limitations=limitations,decision_owners=owners or ['central'],
                input_contract='Aligned modality IDs and explicit train/validation populations; typed artifact dependencies',
                output_contract='ExecutionResult with hashed local artifacts, metrics, IDs and fitting provenance',
                requires_compute=neural,verification_status='interface_tested; real fitting requires compute-gated tests' if neural else 'synthetic execution tests')
        add('preprocessing',['preprocessing'],['median_standard','mixed_standard'],NUMERIC+['image','text'],ALL_TARGETS,
            ['Train-only transforms and aligned feature concatenation.'],['Text uses TF-IDF; images use explicit 8x8 RGB views, not clinical/pretrained encoders.'])
        add('classification',['classification'],['logistic_regression','random_forest'],NUMERIC,['binary','multilabel','multiclass'],
            ['Requires train-fitted preprocessing or new Project 3 train/validation embeddings.'],['Fixed bounded models; no hyperparameter search or clinical validation.'])
        add('regression',['regression'],['linear','ridge','random_forest','mean_baseline'],NUMERIC,['continuous'],
            ['Continuous outcomes and train-fitted input transforms.'],['R-squared undefined for constant or singleton validation outcomes.'])
        add('clustering',['clustering'],['kmeans','agglomerative','dbscan'],NUMERIC,ALL_TARGETS,
            ['Finite aligned numerical features.'],['Only KMeans has native out-of-sample assignment; pairwise methods capped at 3000 training rows.'])
        add('statistics',['statistics'],['descriptive','correlation','group_comparison','prediction_comparison'],NUMERIC,ALL_TARGETS,
            ['Explicit variables, population and independent units or pairing.'],['Associational, not causal. Correlation capped at 50 variables; bootstrap bounded.'])
        self.modules['statistics'].methods+=['prediction_bootstrap','subgroup_evaluation','synthetic_fidelity']
        self.modules['statistics'].assumptions+=['synthetic_fidelity consumes one project2_generation dependency (CSV), using the same held-out real validation patients and Project 2 mixed-data metrics.']
        self.modules['statistics'].assumptions+=['prediction_bootstrap: one/two identical-population binary/multilabel validation probability artifacts, explicit patient groups, default 1000 cluster-bootstrap replicates; first dependency minus second. subgroup_evaluation requires registered evaluation metadata and support guards.']
        add('multimodal_integration',['multimodal_integration'],['regularized_cca'],NUMERIC,ALL_TARGETS,
            ['Exactly two aligned bounded numerical views (<=512 features each), train-only scaling/regularized CCA; optional single matching sparse_counts parent.'],
            ['Linear shared-correlation baseline, not a biological/complementarity proof. Outputs joint/branch features and held-out cross-modal retrieval.'])
        add('representation_evaluation',['biological_evaluation'],['annotation_agreement','annotation_probe','cluster_characterization'],NUMERIC,ALL_TARGETS,
            ['Annotations are evaluation-only metadata. Agreement consumes clustering; a secondary probe consumes train-fitted representations; descriptive profiles consume clusters and explicitly named sparse count sources.'],
            ['RNA reference-transfer labels are circular, not independent biological ground truth. No cell-type labels enter unsupervised features/losses; no donor-replicate inference.'])
        self.modules['clustering'].assumptions+=['Complete size/allocation diagnostics; KMeans frozen-center validation assignment, optional <=5 prespecified stability_seeds and <=3 sensitivity_cluster_counts; no best-seed/resolution selection. Undefined sampled silhouettes are reported, not a task failure.']
        if shutil.which(runtime.project1_python) and (Path(runtime.project1_root)/'src/reduction.py').exists():
            methods=['pca','sparse_pca','svd','tsne','mds','lle','laplacian','diffusion','native_auto']
            if importlib.util.find_spec('umap'): methods.append('umap')
            add('project1_eda',['dimensionality_reduction','visualization'],methods,NUMERIC,ALL_TARGETS,
                ['At least 3 training samples and >=2 nonconstant numeric features; native method caps enforced.'],
                ['Training exploration only; never unbiased predictive features. Native selection is offline in Phase 2. UMAP requires optional umap-learn.'],['central','specialist'])
        if shutil.which(runtime.project2_python) and (Path(runtime.project2_root)/'src/Project2/integration.py').exists():
            for name,methods,kind in [('project2_generation',['tabular_vae','tabular_gan','empirical_marginal','bootstrap_records','native_auto'],NUMERIC),
                                       ('project2_imputation',['tabular_vae','native_auto'],NUMERIC),
                                       ('project2_images',['conv_vae','gan','native_auto'],['image'])]:
                add(name,['generation' if name!='project2_imputation' else 'imputation'],methods,kind,ALL_TARGETS,
                    ['No test outcomes, explicit variable types/bounds, no downloads; neural fitting requires compute. Generation methods: tabular_vae, tabular_gan, empirical_marginal (independent train marginals), bootstrap_records (whole train rows; duplicates, not privacy). Outputs synthetic_features for Project 1 common PCA/SVD; synthetic_samples for statistics/synthetic_fidelity. Imputation: conditional tabular_vae with identical MCAR masks versus training mean/mode; mask_repeats 1-5, mask_rate .05-.5; numeric original/SD-normalized errors and categorical accuracy/balanced accuracy/macro F1 separately. Imputed tables can feed preprocessing/mixed_standard then Project 1.'],
                    ['No formal privacy/clinical guarantee. Image models require original 28x28 RGB. Native selection is offline; revisions=0.'],['central','specialist'],True)
        if 'project2_generation' in self.modules:
            self.modules['project2_generation'].assumptions+=['Native metric examples: association_summary/mean_absolute_discrepancy (mixed association scales, descriptive), continuous/<modality:column>/wasserstein_distance (original units), categorical/<modality:column>/total_variation, nearest_neighbor metrics. Consult actual feature names. statistics/synthetic_fidelity returns the same metric names for its upstream table.']
            self.modules['project2_imputation'].assumptions+=['Native metric names: per_variable/<modality:column>/vae_mae, vae_rmse, baseline_mae, baseline_rmse for numerical columns; vae_accuracy and baseline_accuracy for categorical columns. repeated_masks/repeat_0/per_variable/<modality:column>/vae_normalized_rmse uses training SD. Counts can be zero/undefined on tiny masks.']
        if 'project1_eda' in self.modules:self.modules['project1_eda'].assumptions+=['Linear PCA/SVD/sparse_PCA exports a frozen train-fitted common_projection with real train/validation, plus synthetic when depending on generation. One generation parent uses its shared train-fitted mixed encoding; optional second preprocessing parent applies that exact frozen encoding instead when no categorical coarsening is requested. Common projection -> KMeans predicts validation/synthetic allocation and original within-cluster feature distributions without refitting. Nonlinear projections remain descriptive when no out-of-sample transform is supported.']
        if 'project2_generation' in self.modules:self.modules['project2_generation'].assumptions+=['Optional category_grouping: training-only none/frequency rules on explicit modality:column names; native protected nonresponse handling. Same mapping is applied to train, validation, synthetic and dedicated fidelity. VAE outputs complete records; natural missingness fidelity remains a separate metric. GAN supports observed-mask generation. batch_size is propagated to native training.']
        if 'project2_imputation' in self.modules:self.modules['project2_imputation'].assumptions+=['pooled_imputation/per_variable/<modality:column>/vae_mae, vae_rmse, vae_normalized_rmse, baseline equivalents, paired_difference and per-mask difference ranges are computed from pooled predictions/truth; categorical accuracy/balanced accuracy/macro F1 remain separate. n_evaluated counts repeated masked entries; unique_patients supplies independent support. mask_mechanism is MCAR only; imputation_reference can choose mean_mode or median_mode using train-only summaries. No MAR/MNAR claims.']
        if 'clustering' in self.modules:self.modules['clustering'].assumptions+=['A linear Project 1 common_projection parent permits KMeans frozen-center predictions on validation and synthetic populations. Outputs validation_allocation_total_variation and synthetic_allocation_total_variation versus train; synthetic_vs_validation_allocation_total_variation is a validation-reference secondary/primary option. Within-cluster distributions are descriptive; no fitting on synthetic observations.']
        if shutil.which(runtime.project3_python) and (Path(runtime.project3_root)/'src/project3/integration.py').exists():
            add('project3_representation',['multimodal_representation'],['supervised_fusion','contrastive','cross_prediction','native_auto'],
                NUMERIC+['image','text'],ALL_TARGETS,['Exactly two aligned modalities; train-fitted numerical views and fresh MLP encoders.'],
                ['Raw images/text use deterministic views, not native pretrained models. Binary/multilabel supervision only. Native planning offline; revisions=0.'],['central','specialist'],True)

    def compatible(self,profile,request):
        eligible=[m for m in profile.modalities if not m.training_infinite_values and not m.training_all_missing_features
                   and (m.stage!='historical' or request.allow_historical_inputs)]
        if not eligible:return []
        result=[]
        for capability in self.modules.values():
            if profile.target_type not in capability.target_types:continue
            candidates=[m for m in eligible if m.kind in capability.modalities]
            downstream_numeric=capability.module_id in ('classification','regression','clustering','project1_eda')
            if not candidates and downstream_numeric:
                candidates=[m for m in eligible if m.kind in ('image','text')]
            if not candidates:continue
            if capability.module_id=='multimodal_integration' and len(candidates)<2:continue
            raw_counts=[m for m in candidates if m.format=='tenx_counts']
            if raw_counts and capability.module_id=='preprocessing':
                capability=capability.model_copy(update={'methods':capability.methods+['sparse_counts'],'formats':capability.formats+['tenx_counts'],
                    'assumptions':capability.assumptions+['sparse_counts: source task; select one/two inputs and supply count_transforms for every tenx_counts modality. Precomputed views may pass through as an alternative branch.',
                        'RNA normalization library_log1p or none; ATAC tfidf, binary or none. Training feature selection dispersion (RNA only), variance, detection or none; choose min_cells/min_fraction/n_features. All learned transforms fit train only.',
                        'Choose sparse svd, bounded selected-feature pca or none. PCA requires <=5000 selected columns; unreduced dense output <=2000. n_features is a maximum. Depth omission is optional and training-correlation gated.'],
                    'limitations':capability.limitations+['No dense full-count matrix. Executor checks an eight-copy working-memory ceiling from exact selected-cell HDF5 row pointers (both assays, a conservative upper bound). Existing fixed cell QC/splits remain; no fragment/TSS/doublet reconstruction.']})
            if raw_counts and capability.module_id=='project3_representation':
                capability=capability.model_copy(update={'formats':capability.formats+['tenx_counts'],
                    'assumptions':capability.assumptions+['Count inputs require one matching sparse_counts preprocessing dependency with separately named bounded branches. Use the original two source modality names; no full-width counts enter neural encoders.'],
                    'limitations':capability.limitations+['Count/precomputed alternatives sharing a representation_group are the same biological modality, not independent views. Choose one input per group within a task.']})
            raw_ecg=[m for m in candidates if m.format=='waveform_npy']
            if capability.module_id=='project3_representation' and raw_ecg:
                methods=list(capability.methods)
                if profile.target_type in ('binary','multilabel'):methods.append('ecg_cnn')
                capability=capability.model_copy(update={'methods':methods,'formats':capability.formats+['waveform_npy'],
                    'assumptions':['Numerical inputs use exactly two aligned train-fitted views and fresh MLP encoders. waveform_npy instead uses the existing Project 3 12-lead CNN, train-only lead normalization and streaming N x 1000 x 12 batches. Select waveform OR ECG descriptors explicitly.',
                        'ecg_cnn: one raw ECG input, independent supervised CNN. Other methods: one raw ECG plus one numerical demographic view, or the original two numerical views. Waveform tasks require n_components>=8; batch_size 4-128.'],
                    'limitations':capability.limitations+['Independent ECG CNN and fusion comparisons require identical partitions, seed, normalization, embedding/hidden size, batch size, epochs and fitting ceiling. A joint-network branch is not an independent baseline.']})
            if capability.module_id=='project3_representation' and len(candidates)<2:
                if not (raw_ecg and profile.target_type in ('binary','multilabel')):continue
                capability=capability.model_copy(update={'methods':['ecg_cnn']})
            if capability.module_id in ('project1_eda','clustering') and not any(m.numeric_features or m.kind in ('image','text') for m in candidates):continue
            if capability.module_id in ('project1_eda','clustering') and any(m.categorical_features for m in candidates):
                capability=capability.model_copy(update={'assumptions':capability.assumptions+['Mixed inputs require one train-fitted preprocessing/mixed_standard dependency. Project 1 additionally accepts one generation dependency for a shared train-real fitted linear comparison; direct categorical EDA is rejected.']})
            if capability.module_id=='clustering' and profile.split_counts.get('train',0)>3000:
                capability=capability.model_copy(update={'methods':['kmeans']})
            if capability.module_id=='project3_representation' and request.dataset.paired_image_text_root:
                capability=capability.model_copy(update={'methods':capability.methods+['pretrained_contrastive'],
                    'assumptions':capability.assumptions+['pretrained_contrastive: direct image,text cached numerical inputs with registered original paired archives; existing native ResNet18/ImageNet and DistilBERT contrastive model. Fresh projection fit; encoder_tuning frozen/partial/full; n_components>=8, batch_size<=64, epochs<=30; fitting_seconds<=21600 per task. Partial tuning updates ResNet layer4 / last DistilBERT block; full updates all backbones; 1 GPU/32 GiB host memory and potentially several hours, frozen caching disabled for both tuning modes. Frozen mode reuses verified backbone caches. Partial/full tuning trains original pairs, offline weights, no downloads. Outputs processed_features with image/text/joint branches for Project 1.'],
                    'limitations':capability.limitations+['Pretrained encoders are generic natural-image/English models, not radiology foundation models. Non-native contrastive/cross_prediction instead fit fresh numerical MLPs on cached backbone features. Validation is adaptive; test is prohibited.']})
            if capability.module_id=='project3_representation' and profile.target_type not in ('binary','multilabel'):
                capability=capability.model_copy(update={'methods':[m for m in capability.methods if m!='supervised_fusion']})
            if capability.module_id=='representation_evaluation' and not profile.annotation_summary.get('available'):
                capability=capability.model_copy(update={'methods':['cluster_characterization']})
            if capability.module_id=='representation_evaluation' and profile.auxiliary_annotation_summary.get('available'):
                capability=capability.model_copy(update={'methods':capability.methods+['semantic_characterization'],
                    'assumptions':capability.assumptions+['semantic_characterization: choose annotation_source manual or concepts, input_artifact image/text/joint for Project3 or one Project1/clustering parent. Multilabel CUIs remain separate binary annotations; train-frequency top <=12 concepts above min_support. Evaluation only, never encoder inputs/targets. Manual clinical-modality/anatomy/direction concepts were curated/radiologist evaluated per local source metadata; general UMLS concepts may be caption-derived and circular for text/joint. Geometry is not clinical validity.']})
            result.append(capability)
        return result


def validate_plan(plan,registry,profile,request):
    available={c.module_id:c for c in registry.compatible(profile,request)}
    tasks={t.task_id:t for t in plan.tasks}
    grouping={}
    for t in plan.tasks:
        if t.module_id=='project2_generation':
            key=tuple(t.input_modalities);rules=sorted([g.model_dump(exclude={'rationale'}) for g in t.parameters.category_grouping if g.method!='none'],key=lambda g:g['column'])
            if key in grouping and grouping[key]!=rules:raise ValueError('Generation comparisons on the same variables require identical train-only categorical grouping rules')
            grouping[key]=rules
    if request.require_selection_metric and plan.selection_metric is None:raise ValueError('Prespecify selection_metric before execution')
    if plan.selection_metric:
        criterion=plan.selection_metric
        if criterion.task_id not in tasks:raise ValueError('Selection metric task is missing')
        if request.dataset.target.kind in ('binary','multilabel','multiclass','continuous') and criterion.split!='validation':raise ValueError('Predictive primary selection must use validation')
    if request.require_decision_explanations:
        decisions={x.module_id:x for x in plan.module_decisions}
        if len(decisions)!=len(plan.module_decisions) or set(decisions)!=set(registry.modules):raise ValueError('Assess every module in module_catalog once; do not invent modules')
        used={t.module_id for t in plan.tasks}
        for name,decision in decisions.items():
            if (name in used)!=(decision.disposition=='selected'):raise ValueError('Module decision does not match selected tasks: '+name)
            if decision.disposition=='selected' and (decision.feasibility!='feasible' or decision.applicability=='inapplicable'):raise ValueError('Selected module must be scientifically applicable and feasible')
        for t in plan.tasks:
            if not t.expected_outputs or not t.evaluation_criteria or not t.preprocessing_requirements:raise ValueError('Record task outputs, evaluation criteria and preprocessing requirements')
            if not any(d.module_id==t.module_id and d.category in ('method','preprocessing','evaluation') and d.candidate==t.parameters.method and d.disposition=='selected' and d.feasibility=='feasible' for d in plan.method_decisions):raise ValueError('Record method-level selection for '+t.module_id+'/'+t.parameters.method+' (exact candidate; method, preprocessing or evaluation category)')
        for d in plan.method_decisions:
            is_executable=d.category=='method' or d.candidate in registry.modules.get(d.module_id,registry.modules['statistics']).methods
            if d.disposition=='selected' and is_executable and d.category in ('method','preprocessing','evaluation') and not any(t.module_id==d.module_id and t.parameters.method==d.candidate for t in plan.tasks):raise ValueError('Selected method assessment has no executed task: '+d.module_id+'/'+d.candidate)
    if len(tasks)!=len(plan.tasks):raise ValueError('Duplicate task IDs')
    modalities={m.name:m for m in profile.modalities};ordered=[];remaining=dict(tasks)
    while remaining:
        ready=[t for t in remaining.values() if set(t.depends_on)<={x.task_id for x in ordered}]
        if not ready:raise ValueError('Cyclic, missing or self-dependent task dependency')
        for task in ready:
            capability=available.get(task.module_id)
            if capability is None or task.parameters.method not in capability.methods:raise ValueError('Unsupported or incompatible module/method')
            if task.decision_owner not in capability.decision_owners:raise ValueError('Unsupported decision owner')
            if task.decision_owner=='specialist' and task.parameters.method!='native_auto':raise ValueError('Specialist ownership requires native_auto, not a conflicting central method')
            if task.decision_owner=='central' and task.parameters.method=='native_auto':raise ValueError('native_auto requires specialist ownership')
            if not task.input_modalities or len(set(task.input_modalities))!=len(task.input_modalities):raise ValueError('Select unique nonempty input modalities')
            groups=[modalities[n].content_summary.get('representation_group') for n in task.input_modalities if n in modalities]
            groups=[g for g in groups if g]
            if len(set(groups))!=len(groups):raise ValueError('Select only one input representation per biological modality in a task')
            parents=[tasks[x] for x in task.depends_on]
            transformed=bool(parents and parents[0].module_id in FEATURE_PRODUCERS|{'project1_eda','project2_generation'})
            for name in task.input_modalities:
                m=modalities.get(name)
                if m is None or (m.kind not in capability.modalities and not transformed) or m.training_infinite_values or m.training_all_missing_features:raise ValueError('Input modality unavailable or incompatible')
                if m.stage=='historical' and not request.allow_historical_inputs:raise ValueError('Historical inputs require opt-in')
                if m.categorical_features and task.module_id in ('project1_eda','project3_representation','clustering') and not parents:raise ValueError('Numeric input or preprocessing dependency required')
                if m.format=='waveform_npy' and task.module_id!='project3_representation':
                    uses_features=task.module_id in ('preprocessing','classification','clustering','project1_eda','regression') and parents and parents[0].module_id in FEATURE_PRODUCERS
                    comparison=task.module_id=='statistics' and task.parameters.method in ('prediction_comparison','prediction_bootstrap','subgroup_evaluation')
                    if not (uses_features or comparison):raise ValueError('Raw waveform input is CNN-only; generic flattening is prohibited')
                if m.format=='tenx_counts':
                    source=task.module_id=='preprocessing' and task.parameters.method=='sparse_counts' and not parents
                    reduced=parents and len(parents)==1 and parents[0].module_id in FEATURE_PRODUCERS and task.module_id in ('project3_representation','preprocessing','classification','regression','clustering','project1_eda','multimodal_integration','representation_evaluation')
                    evaluation=task.module_id=='representation_evaluation' and task.parameters.method in ('annotation_agreement','cluster_characterization')
                    if not (source or reduced or evaluation):raise ValueError('Original counts require explicit sparse_counts preprocessing before dense modules')
            for field in ['cpus','memory_mb','wall_seconds','gpu_count']:
                if getattr(task.resources,field)>getattr(request.resources,field):raise ValueError('Task resources exceed run constraints')
            if task.resources.gpu_count and task.module_id not in NEURAL:raise ValueError('Only neural specialists support GPU execution')
            if task.module_id in NEURAL and task.parameters.fitting_seconds>=task.resources.wall_seconds:raise ValueError('Fitting budget must leave time for evaluation and artifact collection')
            if task.module_id=='preprocessing':
                if task.parameters.method=='sparse_counts':
                    expected={n for n in task.input_modalities if modalities[n].format=='tenx_counts'}
                    options={x.modality:x for x in task.parameters.count_transforms}
                    if parents or not expected or set(options)!=expected or len(options)!=len(task.parameters.count_transforms):raise ValueError('Supply exactly one count transform for each selected raw count input')
                    for name,opt in options.items():
                        assay=modalities[name].content_summary['assay']
                        if (assay=='rna' and opt.normalization not in ('library_log1p','none')) or (assay=='atac' and opt.normalization not in ('tfidf','binary','none')):raise ValueError('Unsupported assay-specific normalization')
                        if assay!='rna' and opt.feature_selection=='dispersion':raise ValueError('Dispersion HVG selection is RNA-only')
                        width=modalities[name].feature_count if opt.feature_selection=='none' else min(opt.n_features,modalities[name].feature_count)
                        if opt.reduction=='pca' and width>5000:raise ValueError('PCA requires bounded feature selection <=5000 columns')
                        if opt.reduction=='none' and (width>2000 or opt.depth_policy!='keep'):raise ValueError('Unreduced count output requires <=2000 features and no depth-component omission')
                        if opt.reduction!='none' and opt.n_components+(opt.depth_policy!='keep')>=min(width,profile.split_counts['train']):raise ValueError('Count reduction dimensions exceed training shape')
                elif task.parameters.count_transforms:raise ValueError('count_transforms apply only to sparse_counts preprocessing')
                if parents and (len(parents)!=1 or parents[0].module_id not in FEATURE_PRODUCERS|{'project2_imputation'}):raise ValueError('Preprocessing cannot consume exploratory or outcome artifacts')
                if not parents and task.parameters.method=='median_standard' and any(modalities[n].categorical_features for n in task.input_modalities):raise ValueError('Use mixed_standard for categorical predictors')
            if task.module_id in ('classification','regression'):
                if len(parents)!=1 or parents[0].module_id not in FEATURE_PRODUCERS or parents[0].input_modalities!=task.input_modalities:
                    raise ValueError('Prediction requires one matching preprocessing dependency or train-fitted Project 3 source')
            if task.module_id in ('clustering','project1_eda'):
                if (len(parents)>1 and not (task.module_id=='project1_eda' and len(parents)==2 and {p.module_id for p in parents}=={'preprocessing','project2_generation'})) or any(p.module_id not in FEATURE_PRODUCERS|{'project1_eda','project2_generation'} for p in parents):raise ValueError('Clustering/EDA require a compatible numerical artifact')
                if len(parents)==2 and any(p.module_id=='project2_generation' and any(r.method!='none' for r in p.parameters.category_grouping) for p in parents):raise ValueError('Grouped generation uses its own common encoding; independent preprocessing has different category semantics')
                if any(p.module_id=='project2_generation' for p in parents) and (task.module_id!='project1_eda' or task.parameters.method not in ('pca','svd','sparse_pca') or task.parameters.pipeline not in ([],[task.parameters.method])):raise ValueError('Synthetic exploration requires one common linear Project 1 projection')
                if any(p.input_modalities!=task.input_modalities for p in parents):raise ValueError('Upstream modality identity differs')
            if task.module_id=='clustering' and (len(set(task.parameters.sensitivity_cluster_counts))!=len(task.parameters.sensitivity_cluster_counts) or len(set(task.parameters.stability_seeds))!=len(task.parameters.stability_seeds)):raise ValueError('Clustering diagnostic grids must contain unique counts/seeds')
            if task.module_id=='clustering' and (task.parameters.stability_seeds or task.parameters.sensitivity_cluster_counts) and task.parameters.method!='kmeans':raise ValueError('Seed/resolution sensitivity currently supports KMeans only')
            if task.module_id=='multimodal_integration':
                if len(task.input_modalities)!=2:raise ValueError('CCA requires two modalities')
                if parents and (len(parents)!=1 or parents[0].module_id!='preprocessing' or parents[0].parameters.method!='sparse_counts' or parents[0].input_modalities!=task.input_modalities):raise ValueError('CCA supports direct bounded views or one matching sparse_counts parent')
                if not parents and any(modalities[n].feature_count>512 for n in task.input_modalities):raise ValueError('Reduce each CCA view to <=512 features first')
            if task.module_id=='representation_evaluation':
                if task.parameters.method=='semantic_characterization':
                    if len(parents)!=1 or parents[0].module_id not in ('project1_eda','project3_representation','clustering') or not profile.auxiliary_annotation_summary.get('available'):raise ValueError('Semantic characterization requires aligned auxiliary concepts and one representation/clustering parent')
                elif task.parameters.method=='annotation_probe':
                    if len(parents)!=1 or parents[0].module_id not in FEATURE_PRODUCERS:raise ValueError('Annotation probe requires one train-fitted representation source')
                elif len(parents)!=1 or parents[0].module_id!='clustering':raise ValueError('Annotation agreement/characterization requires one clustering source')
                if task.parameters.method in ('annotation_agreement','annotation_probe') and not profile.annotation_summary.get('available'):raise ValueError('Evaluation annotations are unavailable')
                if task.parameters.method=='cluster_characterization':
                    if not task.parameters.count_sources or any(n not in modalities or modalities[n].format!='tenx_counts' for n in task.parameters.count_sources):raise ValueError('Select explicit original sparse count sources for descriptive profiles')
            if task.module_id=='project1_eda':
                methods=task.parameters.pipeline or [task.parameters.method]
                if any(m not in capability.methods or m=='native_auto' for m in task.parameters.pipeline):raise ValueError('Unsupported pipeline method')
                if len(set(methods))!=len(methods):raise ValueError('Repeated native methods unsupported')
                for previous,method in zip(methods,methods[1:]):
                    if previous not in ('pca','svd','sparse_pca') and method not in ('pca','svd','sparse_pca'):raise ValueError('Nonlinear-to-nonlinear native chains unsupported')
                count=sum(modalities[n].feature_count for n in task.input_modalities)
                if not parents and task.parameters.n_components>min(count,profile.split_counts['train']-1):raise ValueError('EDA dimensions exceed input shape')
                if any(m in ('tsne','umap','mds','lle','laplacian','diffusion') for m in methods) and task.parameters.n_components>3:raise ValueError('Nonlinear visualization supports <=3 dimensions')
            if task.module_id in ('project2_generation','project2_imputation','project2_images','project3_representation'):
                count_parent=(task.module_id=='project3_representation' and len(parents)==1 and parents[0].module_id=='preprocessing'
                              and parents[0].parameters.method=='sparse_counts' and parents[0].input_modalities==task.input_modalities)
                if parents and not count_parent:raise ValueError('Current specialist interface owns raw modality preprocessing; only matching sparse_counts inputs are supported')
            if task.module_id=='project2_imputation' and task.parameters.category_grouping:raise ValueError('Imputation scores original categories; grouping is supported for generation only')
            if task.module_id=='project2_images':
                if len(task.input_modalities)!=1:raise ValueError('Image generation accepts one image modality')
                m=modalities[task.input_modalities[0]]
                if m.original_shape[1:]!=[28,28,3]:raise ValueError('Image generation requires verified 28x28 RGB inputs')
            if task.module_id=='project3_representation':
                if task.parameters.fitting_seconds<1:raise ValueError('Project 3 fitting requires at least a one-second budget')
                waveform=[modalities[n] for n in task.input_modalities if modalities[n].format=='waveform_npy']
                if task.parameters.method=='pretrained_contrastive':
                    if not request.dataset.paired_image_text_root or task.input_modalities!=['image','text'] or parents or task.parameters.n_components<8 or task.parameters.batch_size>64 or task.parameters.epochs>30:
                        raise ValueError('Native pretrained image/text contract or bounded resource constraints violated')
                if task.parameters.method=='ecg_cnn':
                    if len(waveform)!=1 or len(task.input_modalities)!=1 or profile.target_type not in ('binary','multilabel'):
                        raise ValueError('ecg_cnn requires exactly one raw waveform and binary/multilabel targets')
                    if task.parameters.objective not in ('','classification'):raise ValueError('ecg_cnn is a supervised classification baseline')
                elif len(task.input_modalities)!=2:raise ValueError('Exactly two modalities required')
                if waveform:
                    if len(waveform)!=1 or waveform[0].original_shape[1:]!=[1000,12] or task.parameters.n_components<8:
                        raise ValueError('Waveform CNN requires N x 1000 x 12 and n_components>=8')
                    other=[modalities[n] for n in task.input_modalities if modalities[n].format!='waveform_npy']
                    if any(m.kind not in ('numerical','tabular') or m.categorical_features for m in other):
                        raise ValueError('Waveform fusion requires one finite numerical demographic view')
                if task.parameters.method=='supervised_fusion' and profile.target_type not in ('binary','multilabel'):raise ValueError('Supervised fusion requires binary/multilabel targets')
                if task.parameters.method=='supervised_fusion' and task.parameters.objective not in ('','classification'):raise ValueError('Supervised fusion requires a classification objective')
                if task.parameters.objective not in ('','classification','retrieval','clustering'):raise ValueError('Unsupported Project 3 objective')
                if task.parameters.objective=='classification' and profile.target_type not in ('binary','multilabel'):raise ValueError('Native classification supports binary/multilabel targets')
            if task.module_id=='statistics':
                if task.parameters.method=='synthetic_fidelity':
                    if len(parents)!=1 or parents[0].module_id!='project2_generation' or parents[0].input_modalities!=task.input_modalities:raise ValueError('Fidelity requires one matching synthetic table producer')
                elif task.parameters.method in ('prediction_bootstrap','subgroup_evaluation'):
                    if profile.target_type not in ('binary','multilabel') or not request.dataset.group_column:raise ValueError('Clinical bootstrap/subgroups require binary/multilabel targets and explicit patient IDs')
                    if len(parents) not in (1,2) or any(p.module_id not in ('classification','project3_representation') for p in parents):raise ValueError('Select one/two matched validation prediction producers')
                    if task.parameters.method=='subgroup_evaluation' and task.parameters.subgroup_variable not in request.dataset.evaluation_group_columns:raise ValueError('Subgroup variable is not registered evaluation metadata')
                elif task.parameters.method=='prediction_comparison':
                    if len(parents)!=2 or any(p.module_id not in ('classification','regression','project3_representation') for p in parents):raise ValueError('Paired comparison requires two prediction producers')
                    neural_pair=all(p.module_id=='project3_representation' for p in parents) and any(p.parameters.method=='ecg_cnn' for p in parents)
                    if neural_pair:
                        if {p.parameters.method for p in parents}!={'supervised_fusion','ecg_cnn'}:
                            raise ValueError('Independent ECG comparison requires matched direct supervised heads')
                        baseline=next(p for p in parents if p.parameters.method=='ecg_cnn')
                        fusion=next(p for p in parents if p.parameters.method=='supervised_fusion')
                        if baseline.input_modalities[0] not in fusion.input_modalities:raise ValueError('Independent ECG comparison requires the same raw waveform source')
                        for field in ('n_components','hidden_dim','epochs','fitting_seconds','batch_size','learning_rate','weight_decay','patience'):
                            if getattr(parents[0].parameters,field)!=getattr(parents[1].parameters,field):raise ValueError('Independent ECG comparison requires matched neural '+field)
                        if parents[0].resources.gpu_count!=parents[1].resources.gpu_count:raise ValueError('Independent ECG comparison requires matched device budgets')
                elif parents and any(p.module_id!='clustering' for p in parents):raise ValueError('Raw descriptive statistics only accept optional clustering annotations')
            if task.parameters.input_artifact and parents and parents[0].module_id in FEATURE_PRODUCERS:
                selectors={p.task_id for p in parents}|{'processed_features','processed','X','joint'}
                if parents[0].module_id in ('project3_representation','multimodal_integration') or (parents[0].module_id=='preprocessing' and parents[0].parameters.method=='sparse_counts'):
                    selectors.update(parents[0].input_modalities)
                if task.parameters.input_artifact not in selectors:raise ValueError('Unknown representation branch or feature artifact selector')
            ordered.append(task);del remaining[task.task_id]
    if sum(t.resources.wall_seconds for t in ordered)>request.resources.wall_seconds:raise ValueError('Sum of task time ceilings exceeds run budget')
    return ordered
