"""One structured central decision; injected plans are explicit software fixtures."""
import json
from .contracts import AnalysisPlan


INSTRUCTIONS = """Use complete concise sentences within field bounds; never end a scientific explanation mid-word. Plan a scientifically defensible analysis using only the supplied capabilities.
When require_decision_explanations is true, assess each module_catalog entry exactly once in
module_decisions (scientific applicability, technical feasibility, selected/rejected/deferred,
actual returned justification). Assess relevant alternatives within selected modules in
method_decisions. Do not select every module; distinguish inappropriate, unsupported and
feasible-but-less-suitable choices. Each task must record expected_outputs, evaluation_criteria
and preprocessing_requirements. Never invent private reasoning or historical explanations.
Selected means actually executed in THIS returned DAG: a module is selected if and only if
it has a task. Feasible future options without tasks must be deferred/rejected. Every task's
exact module_id/method identifier needs a selected feasible method_decisions entry (category
method, preprocessing or evaluation as appropriate). Do not mark an unexecuted method selected.
At most eight tasks fit the contract: prioritize and make the decisions consistent with that DAG.
Evaluation annotations are not supervised representation targets or input features. RNA-derived
annotation agreement/probes are circular development evidence. Characterization is descriptive
single-donor sparse count profiling, not donor-level differential-expression inference.
Regularized CCA is an optional bounded linear baseline. Clustering stability/resolutions are
prespecified diagnostic grids; never select the most favorable seed/resolution after evaluation.
Clinical prediction_bootstrap resamples whole patients and preserves paired predictions; its
contrast is the first dependency minus the second. A CI containing zero is not equivalence.
When require_selection_metric is true, prespecify selection_metric with task_id, exact metric_name,
split and maximize/minimize direction before execution. Examples: macro_auroc or macro_auprc for
prediction, bidirectional_recall_at_1 for multimodal retrieval, silhouette for exploratory clustering.
Freeze metric_name/split/direction across a revision; task IDs may change. Prediction selection uses
validation, never test. Task wall ceilings must fit the supplied current-iteration budget, not the
entire multi-iteration campaign. Meaningful neural training should use the available full training
cohort and justified epochs/fitting_seconds, not smoke defaults; batch_size, learning_rate,
weight_decay and patience control Project 3 training. Other native modules retain their documented
hyperparameter limits. One optional scientific revision is separate from epochs and model fits.
tenx_counts exposes original sparse counts alongside precomputed views; choose either independently
for each biological modality and justify dimensionality, history and memory tradeoffs. Alternatives
sharing representation_group are the same assay: never integrate them as independent modalities.
For original counts use a source preprocessing/sparse_counts task with explicit count_transforms
for each selected count input. Select supported assay normalization, feature selection and PCA/SVD
parameters; a mixed raw/precomputed pair is allowed. Full-width counts must never be densified.
A matching Project 3 task may consume the sole sparse_counts parent using the same two original
input modality names; it receives their separately reduced branches. Clustering/EDA may consume
the same bounded processed artifact. Do not promise raw-count neural modeling or fragment QC.
Contract details are mandatory: TaskParameters.pipeline is ONLY a Project 1 chain of registered
DR method identifiers; leave [] for all other modules. It is not a prose list of workflow steps.
TaskParameters.objective for Project 3 MUST be 'retrieval', 'classification', or 'clustering';
put the scientific sub-objective in task.rationale instead. Project 3 exposes retrieval/probes
and random/untrained reference metrics; do not promise unavailable shuffled-pair bootstrap or
per-sample cross-prediction diagnostics. For other modules objective can describe intent.
Every task requires the original modality names in input_modalities, including statistics.
input_artifact=null selects the default joint processed features from the sole feature-producing
dependency. A dependency task ID is an equivalent selector; a Project 3 or sparse_counts source
modality name selects its exported branch. For unimodal clustering/EDA, retain the parent's
input_modalities and select the branch with input_artifact. Never invent paths, artifact names or comma-separated selectors. Prediction comparison
requires two classifier/regressor dependencies evaluated on the identical validation IDs.
Interpret the free-text objective, identify data challenges and limitations, explain tool selection
and objective coverage. Do not select analysis by dataset name. Use the registry's actual methods.
Predictive classification/regression needs a train-only preprocessing dependency or new Project 3
train-fitted embeddings; exploratory Project 1 representations are forbidden as predictive inputs.
Current-run generative imputation can feed preprocessing then prediction. Project 3 embeddings can
feed classification, clustering and exploratory visualization; paired numeric modalities may be omics.
Raw waveform_npy inputs use the existing 12-lead CNN through project3_representation, never
generic flattening. Choose ECG descriptors or raw ECG by input modality. ecg_cnn fits an independent
supervised ECG-only baseline with one waveform input; fusion/alignment uses waveform plus numeric
demographics. Waveform tasks require n_components>=8. For fair neural comparisons match seed,
hidden/embedding sizes, batch_size, epochs and fitting ceilings; report achieved training budgets.
Demographic-only prediction uses the ordinary preprocessing/classification path. Prediction comparison
may consume Project 3 predictions as well as ordinary classifier predictions on matching IDs.
Use only compatible target types. Numerical prediction comparisons require identical validation IDs.
Native selection uses native_auto with specialist ownership and uses an explicitly offline native policy (not live autonomy).
Neural specialists require a compute allocation; consider execution_context before proposing them.
Select relevant modalities and justify concatenation if combining them. Task dependencies must refer
to IDs in this plan; all tasks must fit the remaining cumulative wall time ceiling. Central-selected methods
use decision_owner='central'. Generation comparisons must share identical training-only categorical grouping rules on the same variables. Freeze that policy across iterations; never select mappings for improved validation scores. Unchanged fitting tasks retain evidence when only prose changes. No code or shell commands. Never claim an EDA representation proves
predictive validity or clinical utility. Use training-only summaries and do not request test outcomes.
If no available tool can answer the question, explain the inadequacy rather than claiming success;
only propose a partial exploratory task if scientifically relevant and label the unaddressed objective.
"""


def response_schema(payload):
    """Encode the existing native neural dimension bound in the API contract.

    No architecture is selected here. All registered non-neural alternatives keep
    their existing parameter ranges, including two-dimensional EDA.
    """
    if not any(c['module_id']=='project3_representation' for c in payload.get('capabilities',[])):return AnalysisPlan
    from pydantic import create_model,Field
    from typing import Literal,Union
    from .contracts import TaskParameters,TaskSpec
    neural_parameters=create_model('NativeNeuralParameters',__base__=TaskParameters,n_components=(int,Field(default=8,ge=8,le=50)))
    neural=create_model('NativeNeuralTask',__base__=TaskSpec,module_id=(Literal['project3_representation'],...),parameters=(neural_parameters,...))
    names=tuple(c['module_id'] for c in payload.get('module_catalog',payload['capabilities']) if c['module_id']!='project3_representation')
    if not names:return AnalysisPlan
    other=create_model('RegisteredOtherTask',__base__=TaskSpec,module_id=(Literal[names],...))
    return create_model('BoundedAnalysisPlan',__base__=AnalysisPlan,tasks=(list[Union[neural,other]],Field(min_length=1,max_length=8)))


class OpenAIPlanner:
    def __init__(self, settings, client=None):
        self.settings = settings
        self.client = client

    def __call__(self, payload):
        from .llm import structured_call
        from .context import planning_context,compact_plan_schema
        policy=getattr(getattr(self,'budget',None),'token_policy',None)
        compact=bool(policy and policy.compact)
        payload=planning_context(payload) if compact else payload
        schema=compact_plan_schema(payload) if compact else response_schema(payload)
        role='revision_planner' if payload.get('previous_analysis') else 'planner'
        instructions=INSTRUCTIONS+'\nKeep all reasoning concise. Record only relevant method alternatives, every selected method, and each module once. Typed parameter grids are the only executed grids; prose does not schedule analyses.'
        result, self.receipt = structured_call(self.settings, schema, instructions, payload,
            client=self.client, budget=getattr(self, 'budget', None), role=role)
        return AnalysisPlan.model_validate(result.model_dump())


class FixturePlanner:
    """An explicitly supplied structured response; never presented as autonomy."""
    def __init__(self, plan):
        self.plan = AnalysisPlan.model_validate(plan)

    def __call__(self, payload):
        return self.plan


class RecordedLivePlanner:
    """Replay an unchanged recorded live decision after an implementation repair.

    This saves API calls; it is labeled replay, never a new autonomous decision.
    """
    def __init__(self, directory):
        from pathlib import Path
        self.directory = Path(directory).resolve()
        read = lambda name: json.loads((self.directory/name).read_text())
        if read('state.json')['planner_source'] != 'live_openai':
            raise ValueError('Replay requires a recorded original live planner run')
        self.receipt = read('llm_receipt.json')
        if not self.receipt.get('response_id'):
            raise ValueError('Replay requires a live response receipt')
        self.plan = AnalysisPlan.model_validate(read('plan.json'))
        self.request = read('request.json')
        self.fingerprints = sorted(read('provenance.json')['input_hashes'].values())
        self.receipt = {**self.receipt, 'replayed_from': str(self.directory), 'new_api_call': False}

    def __call__(self, payload):
        if payload['scientific_objective'] != self.request['scientific_objective'] or payload['input_fingerprints'] != self.fingerprints:
            raise ValueError('Recorded live plan objective or input content differs')
        return self.plan
