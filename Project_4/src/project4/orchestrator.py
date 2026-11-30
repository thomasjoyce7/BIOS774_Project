"""Minimal inspect → plan → validate → execute → report state machine."""
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4
import os
import platform
import json
import hashlib
from .contracts import AnalysisPlan, ExecutionResult, ScientificProvenance
from .runtime import PROJECT_ROOT, RuntimeConfig, resolve_request_paths,validate_allocation
from .loading import LoaderRegistry
from .inspection import inspect_dataset
from .registry import CapabilityRegistry, validate_plan
from .planner import OpenAIPlanner, FixturePlanner, RecordedLivePlanner
from .execution import execute_task
from .io import file_hash, save_json, versions
from .reporting import write_report
from .llm import CallBudget, APICallBudgetExhausted, APIQuotaUnavailable, IncompleteStructuredResponse
from .reviewer import OpenAIReviewer, build_evidence, validate_review


def run(request, *, planner=None, reviewer=None, runtime=None, input_base=None, loaders=None):
    runtime = runtime or RuntimeConfig()
    if Path(runtime.project4_root).resolve() != PROJECT_ROOT.resolve():
        raise ValueError("Runtime project4_root must be the current Project4 checkout")
    request = resolve_request_paths(request.model_copy(deep=True), Path(input_base or PROJECT_ROOT), runtime)
    root = runtime.output_path(request.output_root)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    directory = root / run_id
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "request.json", request)
    save_json(directory / "runtime.json", runtime)
    source = "injected_mock" if planner is not None else "live_openai"
    if isinstance(planner, FixturePlanner):
        source = "offline_fixture"
    if isinstance(planner, RecordedLivePlanner):
        source = 'recorded_live_openai_replay'
    budget = CallBudget(directory / 'api_calls.json', request.max_api_calls, token_policy=request.token_policy)
    if planner is None and request.orchestration.mode=='hierarchical':
        from .hierarchy import HierarchicalPlanner
        planner=HierarchicalPlanner(request.llm,request.orchestration,runtime,budget,directory)
    planner = planner or OpenAIPlanner(request.llm)
    if request.orchestration.mode=='hierarchical' and hasattr(planner,'directory'):planner.directory=directory
    if isinstance(planner, OpenAIPlanner):
        planner.budget = budget
    skip_review = reviewer is False
    if skip_review:
        reviewer = None
    review_source = 'disabled_by_caller' if skip_review else 'live_openai' if source in ('live_openai', 'recorded_live_openai_replay') and reviewer is None else 'injected' if reviewer else 'not_requested_offline'
    if not skip_review and reviewer is None and source in ('live_openai', 'recorded_live_openai_replay'):
        reviewer = OpenAIReviewer(request.llm, budget,review_images=request.review_images,max_images=request.review_max_images)
    history = []
    cache = {}
    evidence_records=[]
    save_json(directory / 'review_history.json', history)
    state = {"run_id": run_id, "status": "running", "stage": "inspection", "planner_source": source,
             "orchestration_mode":request.orchestration.mode, "task_statuses": {}, "scientific_review": review_source, "revision_count": 0}
    save_json(directory / "state.json", state)
    profile, plan, results, failure = None, None, [], None
    started = monotonic()
    try:
        validate_allocation(request.resources)
        data = (loaders or LoaderRegistry()).load(request.dataset, request.seed,inspection_limit=runtime.inspection_rows)
        profile = inspect_dataset(data)
        # Raw ECG has a separately bounded 1000 x 12 streaming contract, not
        # 12,000 flattened numerical predictors.
        if sum(m.feature_count for m in profile.modalities if m.format not in ('waveform_npy','tenx_counts')) > runtime.max_features or len(data.metadata) > runtime.max_samples:
            raise ValueError("Input exceeds configured execution size ceilings; inspect a scientifically defined subset")
        if profile.estimated_dense_bytes * 8 > request.resources.memory_mb * 1024**2:
            raise ValueError("Estimated dense working memory exceeds the requested RAM budget")
        save_json(directory / "inspection.json", profile)
        save_json(directory / "split_ids.json", {split: data.splits.index[data.splits.eq(split)].tolist()
                                                for split in data.splits.unique()})
        paths = [request.dataset.metadata_path] + [m.path for m in request.dataset.modalities]
        paths += [m.ids_path for m in request.dataset.modalities if m.ids_path]
        if request.dataset.evaluation_annotations:paths += [request.dataset.evaluation_annotations.path,request.dataset.evaluation_annotations.source_manifest_path]
        if request.dataset.evaluation_metadata_path:paths.append(request.dataset.evaluation_metadata_path)
        if request.dataset.preparation_manifest_path:
            paths.append(request.dataset.preparation_manifest_path)
        paths += [p for p in [request.dataset.auxiliary_annotations_path,request.dataset.auxiliary_mapping_path] if p]
        input_hashes = {path: file_hash(path) for path in paths}
        save_json(directory / "provenance.json", {"input_hashes": input_hashes, "seed": request.seed,
            "source_hashes": {str(p): file_hash(p) for p in Path(__file__).parent.rglob("*.py")},
            "package_versions": versions(), "metadata_test_outcomes": "not_retained_or_type_parsed"})
        registry = CapabilityRegistry(runtime)
        compatible = registry.compatible(profile, request)
        save_json(directory / "capabilities.json", [c.model_dump() for c in compatible])
        if not compatible:
            raise ValueError("No callable capability supports these inputs; see inspection challenges")
        payload = {"scientific_objective": request.scientific_objective,
            "input_fingerprints": sorted(input_hashes.values()),
            "dataset_profile": profile.model_dump(), "capabilities": [c.model_dump() for c in compatible],
            "module_catalog":[{**c.model_dump(),'currently_compatible':c.module_id in {x.module_id for x in compatible}} for c in registry.modules.values()],
            "execution_context":{"slurm_allocation":bool(os.getenv('SLURM_JOB_ID')),"login_node":'login' in platform.node().lower()},
            "constraints": {"resources": request.resources.model_dump(), "test_outcomes_allowed": False,
                            "central_revisions": request.max_revisions, "api_calls": request.max_api_calls,
                            "require_selection_metric":request.require_selection_metric,"historical_inputs_allowed": request.allow_historical_inputs}}
        payload['constraints']['require_decision_explanations']=request.require_decision_explanations
        deadline = started + request.resources.wall_seconds - request.finalization_reserve_seconds
        for revision in range(request.max_revisions + 1):
            round_dir = directory / 'history' / f'round_{revision:02d}'
            round_dir.mkdir(parents=True)
            round_deadline=min(deadline,started+(request.resources.wall_seconds-request.finalization_reserve_seconds)*request.initial_iteration_fraction) if revision==0 and request.max_revisions else deadline
            review_reserve=min(2*request.llm.timeout_seconds+30,max(0,(round_deadline-monotonic())*.2)) if request.require_selection_metric else 0.
            task_deadline=round_deadline-review_reserve
            validation_request=request.model_copy(deep=True)
            if request.require_selection_metric or request.initial_iteration_fraction<1:
                validation_request.resources.wall_seconds=max(1,task_deadline-monotonic())
            payload['constraints']['resources']=validation_request.resources.model_dump()
            payload['budget_policy']={'analysis_seconds':request.resources.wall_seconds,'slurm_wall_seconds':request.slurm_wall_seconds,
                'initial_iteration_fraction':request.initial_iteration_fraction,'finalization_reserve_seconds':request.finalization_reserve_seconds,
                'iteration_review_reserve_seconds':review_reserve,'maximum_scientific_iterations':request.max_revisions+1,
                'final_selection':'Scientific adequacy, fewer material deficiencies, then frozen primary validation metric; no test access.'}
            payload['remaining_budget'] = {'wall_seconds': max(0, task_deadline-monotonic()),'experiment_seconds':max(0,deadline-monotonic()),
                'revisions': request.max_revisions-revision, 'api_calls': budget.remaining}
            if history:
                payload['previous_analysis'] = {'plans': [h['plan'] for h in history],
                    'reviews': [h['review'] for h in history],
                    'current_evidence': evidence,
                    'available_current_run_artifacts': [a.model_dump() for r in results for a in r.artifacts]}
            save_json(round_dir / 'planner_input.json', payload)
            if revision == 0:
                save_json(directory / 'planner_input.json', payload)
            state['stage'] = 'planning'
            save_json(directory / 'state.json', state)
            candidate = None
            for attempt in range(2):
                candidate = None
                if deadline-monotonic() < 1:
                    raise RuntimeError('RunBudgetExhausted')
                if isinstance(planner, OpenAIPlanner):
                    planner.settings = request.llm.model_copy(update={'timeout_seconds': min(request.llm.timeout_seconds, deadline-monotonic())})
                try:
                    candidate = AnalysisPlan.model_validate(planner(payload))
                    save_json(round_dir / f'candidate_{attempt}.json', candidate)
                    ordered = validate_plan(candidate, registry, profile, validation_request)
                    if revision:
                        initial_grouping={tuple(t['input_modalities']):[{k:v for k,v in g.items() if k!='rationale'} for g in t['parameters'].get('category_grouping',[]) if g['method']!='none'] for t in history[0]['plan']['tasks'] if t['module_id']=='project2_generation'}
                        for t in candidate.tasks:
                            if t.module_id=='project2_generation' and tuple(t.input_modalities) in initial_grouping:
                                rules=[g.model_dump(exclude={'rationale'}) for g in t.parameters.category_grouping if g.method!='none']
                                if rules!=initial_grouping[tuple(t.input_modalities)]:raise ValueError('Retain the original training-only category grouping policy across scientific iterations')
                    if revision and request.require_selection_metric:
                        original=history[0]['plan']['selection_metric'];current=candidate.selection_metric.model_dump()
                        if any(current[k]!=original[k] for k in ('metric_name','split','direction')):
                            raise ValueError('Revision must retain the prespecified primary metric, population split and direction')
                    if isinstance(planner, OpenAIPlanner) and getattr(planner,'receipt',{}).get('attempt_id') is not None:
                        budget.record_validation(planner.receipt, 'passed')
                    break
                except Exception as exc:
                    if candidate is not None and isinstance(planner, OpenAIPlanner) and getattr(planner,'receipt',{}).get('attempt_id') is not None:
                        budget.record_validation(planner.receipt, 'rejected',
                            {'category': 'plan_contract_violation', 'message': str(exc)[:400]})
                    save_json(round_dir / f'planning_error_{attempt}.json', {'error_code': type(exc).__name__})
                    if isinstance(exc,(APICallBudgetExhausted,APIQuotaUnavailable,IncompleteStructuredResponse)) or attempt or not isinstance(planner, OpenAIPlanner):
                        raise
                    payload['correction'] = {'instruction': 'Return a valid compatible plan within the original constraints.',
                        'error_code': type(exc).__name__,
                        'validation_error': str(exc)[:400] if isinstance(exc, ValueError) and candidate is not None else 'Structured response or API failed'}
            plan = candidate
            save_json(round_dir / 'plan.json', plan)
            save_json(directory / 'plan.json', plan)
            if hasattr(planner, 'receipt'):
                save_json(round_dir / 'planner_receipt.json', planner.receipt)
                save_json(directory / 'llm_receipt.json', planner.receipt)
            save_json(directory / 'decisions.json', {'planner_source': source, 'execution_order': [t.task_id for t in ordered],
                'method_justification': plan.method_justification, 'objective_coverage': plan.objective_coverage})
            state.update(stage='execution', revision_count=revision)
            completed, signatures, results, reused = {}, {}, [], []
            for task in ordered:
                effective = task.model_dump(exclude={'rationale','resources','expected_outputs','evaluation_criteria','preprocessing_requirements'})
                effective['parameters']['category_grouping']=[g.model_dump(exclude={'rationale'}) for g in task.parameters.category_grouping]
                effective['input_hashes']=input_hashes
                effective['seed']=request.seed
                effective['source_hashes']={str(p):file_hash(p) for p in Path(__file__).parent.rglob('*.py')}
                effective['upstream'] = {p: signatures[p] for p in task.depends_on}
                signature = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()
                signatures[task.task_id] = signature
                prior = cache.get(signature)
                if prior and all(Path(a.path).is_file() and file_hash(a.path) == a.sha256 for a in prior.artifacts):
                    result = prior
                    reused.append(task.task_id)
                elif any(completed[parent].status != 'succeeded' for parent in task.depends_on):
                    result = ExecutionResult(task_id=task.task_id, module_id=task.module_id, status='blocked',
                        provenance=ScientificProvenance(mode='fresh_fit', seed=request.seed),
                        error_code='DependencyFailed', error_message='A required upstream task failed')
                elif task_deadline-monotonic() < 1:
                    result = ExecutionResult(task_id=task.task_id, module_id=task.module_id, status='timed_out',
                        provenance=ScientificProvenance(mode='fresh_fit', seed=request.seed),
                        error_code='RunBudgetExhausted', error_message='Global wall budget exhausted')
                else:
                    bounded = task.model_copy(deep=True)
                    bounded.resources.wall_seconds = min(task.resources.wall_seconds, max(1., task_deadline-monotonic()))
                    state['task_statuses'][task.task_id] = 'running'
                    save_json(directory / 'state.json', state)
                    executor = execute_task
                    if task.module_id == 'project1_eda':
                        from .adapters.project1 import Project1Adapter
                        executor = Project1Adapter().execute
                    task_dir = directory / 'tasks' / task.task_id if revision == 0 else round_dir / 'tasks' / task.task_id
                    result = executor(bounded, request=request, runtime=runtime, directory=task_dir,
                        parents=[completed[parent] for parent in task.depends_on], input_hashes=input_hashes)
                if result.status == 'succeeded':
                    cache[signature] = result
                signatures[task.task_id] = hashlib.sha256(json.dumps({'configuration': signature, 'status': result.status, 'artifacts': [a.sha256 for a in result.artifacts]}, sort_keys=True).encode()).hexdigest()
                completed[task.task_id] = result
                results.append(result)
                state['task_statuses'][task.task_id] = result.status
                save_json(directory / 'results.json', [r.model_dump() for r in results])
                save_json(directory / 'state.json', state)
            from .evidence_reuse import retain_previous,add_retained_evidence
            retained=retain_previous(evidence_records,ordered,signatures,input_hashes)
            save_json(round_dir/'retained_evidence.json',retained)
            for task,result in zip(ordered,results):
                evidence_records.append({'round':revision,'task':task,'result':result,'signature':signatures[task.task_id],
                    'upstream':{p:signatures[p] for p in task.depends_on}})
            save_json(round_dir / 'reuse.json', {'reused_task_ids': reused, 'effective_signatures': signatures})
            save_json(round_dir / 'results.json', [r.model_dump() for r in results])
            state['status'] = 'succeeded' if all(r.status == 'succeeded' for r in results) else 'partial'
            evidence = build_evidence(request, profile, plan, results,
                {'wall_seconds': max(0, deadline-monotonic()), 'revisions': request.max_revisions-revision,
                 'api_calls': budget.remaining}, [h['review'] for h in history])
            evidence=add_retained_evidence(evidence,retained)
            save_json(round_dir / 'evidence.json', evidence)
            if reviewer is None:
                break  # Offline execution never masquerades as scientific LLM review.
            state['stage'] = 'scientific_review'
            if isinstance(reviewer,OpenAIReviewer):reviewer.figure_candidates=[(f'artifact:{r.task_id}:{i}',a) for r in results for i,a in enumerate(r.artifacts) if a.kind=='visualization']
            save_json(directory / 'state.json', state)
            for attempt in range(2):
                if deadline-monotonic() < 1:
                    raise RuntimeError('RunBudgetExhaustedBeforeReview')
                if isinstance(reviewer, OpenAIReviewer):
                    reviewer.settings = request.llm.model_copy(update={'timeout_seconds': min(request.llm.timeout_seconds, deadline-monotonic())})
                try:
                    review = validate_review(reviewer(evidence), evidence)
                    break
                except Exception as exc:
                    error = getattr(exc, 'audit', {'category': 'contract_or_transport_error', 'error_code': type(exc).__name__})
                    save_json(round_dir / f'review_error_{attempt}.json', error)
                    if isinstance(exc,(APICallBudgetExhausted,APIQuotaUnavailable,IncompleteStructuredResponse)) or attempt or not isinstance(reviewer, OpenAIReviewer):
                        raise
                    evidence['correction'] = {'instruction': 'Correct the rejected response; cite only supplied evidence IDs and exact computed metric values.',
                                              'validation_error': error}
            save_json(round_dir / 'review.json', review)
            save_json(round_dir / 'evidence.json',evidence)
            if hasattr(reviewer, 'receipt'):
                save_json(round_dir / 'reviewer_receipt.json', reviewer.receipt)
            history.append({'round': revision, 'plan': plan.model_dump(), 'review': review.model_dump(), 'source': review_source})
            save_json(directory / 'review_history.json', history)
            state['scientific_review'] = review.decision
            if review.decision == 'incomplete':
                state['status'] = 'partial'
            if review.decision != 'revise':
                break
            if revision == request.max_revisions:
                state.update(status='partial', unresolved_deficiencies='Revision budget exhausted')
                break
            if deadline-monotonic() < 1:
                state.update(status='partial', unresolved_deficiencies='Global wall budget exhausted')
                break
    except Exception as exc:
        if state.get('stage') == 'scientific_review':
            state['scientific_review'] = 'unvalidated_final_review'
        # Never persist arbitrary API/transport exception text containing request details.
        failure = str(exc)[:1000] if isinstance(exc, ValueError) and source != "live_openai" else type(exc).__name__
        state.update(status="failed", error_code=type(exc).__name__, error_message=failure)
    finally:
        if request.require_selection_metric:
            from .selection import select_final
            selected=select_final(directory,history,state)
            if selected:plan,results=selected
        state.update(stage="reporting", elapsed_seconds=monotonic()-started)
        save_json(directory / "state.json", state)
        save_json(directory / "metrics.json", [m.model_dump() for r in results for m in r.metrics])
        retained_path=directory/'history'/f"round_{state.get('selected_round',state.get('revision_count',0)):02d}"/'retained_evidence.json'
        if retained_path.is_file():save_json(directory/'retained_evidence_summary.json',{'evidence':json.loads(retained_path.read_text())})
        write_report(directory, request, profile, plan, results, source, failure, history=history, state=state)
        rendering = json.loads((directory / 'report_render.json').read_text())
        state['pdf_report'] = rendering['status']
        if request.render_pdf and rendering['status'] != 'succeeded':
            state['status'] = 'partial'
        state["stage"] = "finished"
        save_json(directory / "state.json", state)
    return directory
