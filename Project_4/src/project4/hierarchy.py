"""Bounded planning adapters; shared execution, no specialist review or fitting loop.

Native standalone planners couple their schemas to dataset-specific defaults and
unmetered transports. These adapters reuse their recorded method guidance, not
those live planner functions. All model calls use Project4's ledger and contracts.
"""
import ast
import hashlib
from pathlib import Path
from typing import Literal
from pydantic import Field, create_model
from .contracts import Contract, Resources, TaskSpec, TaskParameters, AnalysisPlan, SelectionMetric, ModuleDecision, MethodDecision
from .context import planning_context, parameter_schema, plan_context, compact_plan_schema
from .llm import structured_call
from .io import save_json


class Delegation(Contract):
    task_id: str = Field(pattern=r'^[a-zA-Z][a-zA-Z0-9_-]*$')
    module_id: str
    objective: str = Field(min_length=5,max_length=600)
    input_modalities: list[str]
    depends_on: list[str]
    allowed_methods: list[str] = Field(min_length=1)
    required_outputs: list[str] = Field(min_length=1)
    evaluation_criteria: list[str] = Field(min_length=1)
    resources: Resources
    preprocessing_requirements: str


class CentralStrategy(Contract):
    objective_interpretation: str = Field(max_length=500)
    analytical_challenges: list[str]
    method_justification: str = Field(max_length=800)
    objective_coverage: str = Field(max_length=500)
    limitations: list[str]
    evaluation_strategy: str = Field(max_length=1200)
    general_tasks: list[TaskSpec] = Field(max_length=8)
    delegations: list[Delegation] = Field(max_length=6)
    selection_metric: SelectionMetric | None
    module_decisions: list[ModuleDecision]
    method_decisions: list[MethodDecision]
    revision_rationale: str | None = None


def project(module):
    return next((f'project{i}' for i in (1,2,3) if module.startswith(f'project{i}_')),None)


def native_guidance(runtime, name):
    i=int(name[-1]);root=Path(getattr(runtime,name+'_root'))
    relative={1:'src/planning.py',2:'src/Project2/planning.py',3:'src/project3/llm.py'}[i]
    key='PLANNER' if i==3 else 'PLANNER_INSTRUCTIONS'
    path=root/relative;tree=ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==key for t in node.targets):
            return ast.literal_eval(node.value),{'source_path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'reuse':'native method instructions; Project4 compatibility planner, not standalone live planner function'}
    raise ValueError('Native planner guidance unavailable')


class SpecialistPlanner:
    def __init__(self,name,runtime,settings,budget,client=None):
        self.name,self.runtime,self.settings,self.budget,self.client=name,runtime,settings,budget,client

    def __call__(self,payload):
        guidance,self.provenance=native_guidance(self.runtime,self.name)
        schema=create_model('Bounded_'+self.name,__config__=Contract.model_config,
            parameters=(parameter_schema(payload['delegation']['allowed_methods']),...),
            input_modalities=(list[str],Field(min_length=1,max_length=4)),
            rationale=(str,Field(min_length=5,max_length=500)),
            alternatives=(list[str],Field(max_length=3)),limitations=(list[str],Field(max_length=4)))
        instructions=('Select executable parameters for this single delegated task. Use ONLY the Project4 response schema and supplied capabilities. '
            'The native guidance below describes original methods; its standalone dataset names, budgets and unsupported options do not apply. '
            'Select input_modalities from the delegated permitted inputs, using one representation per biological assay. '
            'No fitting, reviewers or scientific revision loops. Respect fixed evaluation, required baselines and dependencies. '
            'No test outcomes or historical weights. Do not invent native options absent from this schema.\n'+guidance)
        result,self.receipt=structured_call(self.settings,schema,instructions,payload,client=self.client,budget=self.budget,role='specialist_'+self.name)
        return result.model_dump()


from .planner import OpenAIPlanner


class HierarchicalPlanner(OpenAIPlanner):
    def __init__(self,settings,config,runtime,budget,directory,client=None,central=None,specialists=None):
        self.settings,self.config,self.runtime,self.budget=settings,config,runtime,budget
        self.directory=Path(directory);self.client=client;self.central=central
        self.specialists=specialists or {};self.cache={};self.round=0

    def __call__(self,payload):
        self.receipt={}
        try:
            return self._call(payload)
        except Exception as exc:
            if self.receipt.get('attempt_id') is not None:
                self.budget.record_validation(self.receipt,'rejected',{'category':'hierarchical_assembly','error_code':type(exc).__name__})
            raise

    def _call(self,payload):
        context=planning_context(payload,True)
        context['orchestration']={'mode':'hierarchical','enabled_specialists':self.config.specialist_planners,'maximum_tasks':8,'specialist_revisions':0}
        instructions=('Coordinate a scientific workflow. Select general Project4 tasks directly and delegate project1/project2/project3 method choices in delegations. '
            'Do not assign project-specific methods through general_tasks. Each delegation is ONE stable task slot; multiple slots may use the same specialist. '
            'Specify dependencies using slot task_ids, required outputs, permitted methods, evaluation and resources. '
            'Central strategy owns baselines, frozen selection metric and test protection. Cover every module_catalog entry once. '
            'Only selected modules have tasks or delegations. No more than eight assembled tasks. Use typed task parameters for every planned diagnostic grid. '
            'On revision preserve unchanged delegation slots to reuse their decisions. Select only useful specialists; general-only workflows are valid. '
            'Keep explanations concise. No independent specialist reviewers or iterations.')
        general=[c for c in context['capabilities'] if not project(c['module_id'])]
        central_schema=CentralStrategy
        if general:
            compact=compact_plan_schema({**context,'capabilities':general})
            central_schema=create_model('CompactCentralStrategy',__base__=CentralStrategy,general_tasks=(compact.model_fields['tasks'].annotation,Field(max_length=8)))
        if self.central:
            strategy=CentralStrategy.model_validate(self.central(context));receipt={'source':'injected_offline_central'}
        else:
            strategy,receipt=structured_call(self.settings,central_schema,instructions,context,client=self.client,budget=self.budget,role='revision_planner' if self.round else 'planner')
        strategy=CentralStrategy.model_validate(strategy.model_dump())
        self.receipt=receipt
        capabilities={c['module_id']:c for c in payload['capabilities']}
        tasks=list(strategy.general_tasks);methods=list(strategy.method_decisions);records=[]
        if any(project(t.module_id) for t in tasks):raise ValueError('Project methods must use selected specialist delegation')
        ids=[t.task_id for t in tasks]+[d.task_id for d in strategy.delegations]
        if len(ids)>8 or len(ids)!=len(set(ids)):raise ValueError('Assembled task IDs must be unique and bounded')
        for d in strategy.delegations:
            name=project(d.module_id)
            if not name or not self.config.specialist_planners.get(name,False):raise ValueError('Specialist disabled or invalid module')
            cap=capabilities.get(d.module_id)
            if not cap or not set(d.allowed_methods)<=set(cap['methods']) or 'native_auto' in d.allowed_methods:raise ValueError('Delegation contains unsupported methods')
            if set(d.depends_on)-set(ids):raise ValueError('Unknown cross-module dependency')
            modalities=[m for m in context['dataset_profile']['modalities'] if m['name'] in d.input_modalities]
            if len(modalities)!=len(d.input_modalities):raise ValueError('Unknown delegated modality')
            bounded={'delegation':d.model_dump(),'dataset_profile':{**context['dataset_profile'],'modalities':modalities},
                'capability':cap,'central_evaluation':strategy.evaluation_strategy,'selection_metric':strategy.selection_metric.model_dump() if strategy.selection_metric else None,
                'constraints':context['constraints'],'token_budget':self.budget.token_policy.specialist.model_dump() if self.budget.token_policy else None}
            # Full central constraints and delegated interface form the identity;
            # changes to upstream task/delegation specifications invalidate reuse.
            bounded['upstream_contracts']=[next((t.model_dump() for t in strategy.general_tasks if t.task_id==p),next((v.model_dump() for v in strategy.delegations if v.task_id==p),{})) for p in d.depends_on]
            from copy import deepcopy
            identity=deepcopy(bounded)
            identity.get('constraints',{}).get('resources',{}).pop('wall_seconds',None) # delegated task ceiling is fixed separately
            for upstream in identity['upstream_contracts']:
                for key in ('rationale','objective'):upstream.pop(key,None)
            signature=hashlib.sha256(__import__('json').dumps(identity,sort_keys=True).encode()).hexdigest()
            reused=signature in self.cache
            specialist=self.specialists.get(name) or SpecialistPlanner(name,self.runtime,self.settings,self.budget,self.client)
            response=self.cache[signature] if reused else specialist(bounded)
            params=TaskParameters.model_validate(response['parameters'])
            if params.method not in d.allowed_methods:raise ValueError('Specialist violated central method constraints')
            if params.specialist_revisions:raise ValueError('Independent specialist revisions forbidden')
            selected_inputs=response.get('input_modalities',d.input_modalities)
            if not selected_inputs or len(set(selected_inputs))!=len(selected_inputs) or not set(selected_inputs)<=set(d.input_modalities):raise ValueError('Specialist selected an undelegated input representation')
            task=TaskSpec(task_id=d.task_id,module_id=d.module_id,depends_on=d.depends_on,input_modalities=selected_inputs,
                decision_owner='central', # execute exact parameters, never run a second native offline planner
                rationale=response['rationale'],parameters=params,resources=d.resources,expected_outputs=d.required_outputs,
                evaluation_criteria=d.evaluation_criteria,preprocessing_requirements=d.preprocessing_requirements)
            tasks.append(task)
            methods=[m for m in methods if not(m.module_id==d.module_id and m.candidate==params.method)]
            methods.append(MethodDecision(module_id=d.module_id,candidate=params.method,disposition='selected',feasibility='feasible',justification=response['rationale']))
            self.cache[signature]=response
            records.append({'task_id':d.task_id,'planner':name,'reused':reused,'delegation':d.model_dump(),'response':response,
                'provenance':getattr(specialist,'provenance',{'source':'injected_offline_specialist'}),'receipt':getattr(specialist,'receipt',None),
                'execution_owner_note':'central executes specialist-selected exact parameters; no replanning'})
        base=strategy.model_dump(exclude={'general_tasks','delegations'})
        plan=AnalysisPlan.model_validate({**base,'tasks':[t.model_dump() for t in tasks],'method_decisions':[m.model_dump() for m in methods]})
        save_json(self.directory/f'hierarchy_round_{self.round:02d}.json',{'central':strategy.model_dump(),'central_receipt':receipt,'specialists':records,'assembled':plan.model_dump(),'source':'live' if not self.central else 'offline_injected'})
        self.round+=1
        return plan
