"""Objective-specific scientific review over compact, addressable evidence."""
from .contracts import ScientificReview
from .llm import structured_call


class ReviewValidationError(ValueError):
    def __init__(self, category, message, **details):
        super().__init__(message)
        self.audit = {'category': category, 'message': message, **details}

INSTRUCTIONS = '''Write complete concise scientific sentences within field bounds. Act as the central scientific reviewer, not a task-completion checker.
Evaluate the objective against ACTUAL evidence. Select criteria relevant to the question:
prediction requires leakage safeguards, fair populations and relevant baselines; clustering
requires sizes, degeneracy and cautious interpretation; generation needs fidelity, diversity
and memorization diagnostics; imputation needs masked-observed evaluation and conventional
baselines; multimodal claims need alignment and unimodal/random comparisons; statistical
claims need assumptions, effect estimates, uncertainty and multiplicity where relevant.
Do not demand irrelevant diagnostics. Weak or negative performance is a valid finding and
alone is not grounds for repeated fitting. Never infer causality from association. Distinguish
missing evidence from failed assumptions. Cite ONLY evidence IDs supplied in this package.
Every deficiency needs supporting evidence references and a concrete feasible recommendation
with expected scientific benefit. Put any numerical findings in quantitative_claims using the
exact metric evidence_ref and value. Do not invent numbers in prose. Inspect plot pixels only
when protocol.plot_pixels_supplied is true and cite supplied image_evidence_refs. Artifact existence
alone does not establish visual quality. Distinguish direct observations, interpretations and hypotheses.
Assess execution, workflow suitability, preprocessing/evaluation validity, learning, baselines and
biological relevance in the corresponding structured fields. Recommend only feasible registered
methods; label unavailable capabilities as future work. Annotation agreement with RNA-derived labels
is not independent biological validation. Revisions are bounded: prioritize material
scientific gaps over tuning for favorable scores. Mark incomplete when the objective cannot
be addressed. Acceptance must acknowledge material unresolved limitations. Review prior
changes against previous decisions. Do not claim independent test confirmation: repeated
validation is adaptive development. A recommendation may exceed remaining budget; be honest.'''


def build_evidence(request, profile, plan, results, remaining, previous):
    evidence = {
        'objective': {'text': request.scientific_objective},
        'dataset': profile.model_dump(),
        'plan': plan.model_dump(),
        'budget': remaining,
        'protocol': {'test_outcomes_available': False, 'prediction_fit': 'training only',
                     'plot_pixels_supplied': False, 'validation_uses': len(previous)+1,
                     'native_decisions': 'native_auto uses offline policies; central methods execute directly'},
    }
    evidence['protocol'].update(require_review_sections=request.require_decision_explanations,annotation_role='evaluation only; never unsupervised loss/features',image_evidence_refs=[])
    for result in results:
        key = 'task:' + result.task_id
        provenance = result.provenance
        evidence[key] = {'status': result.status, 'module': result.module_id,
            'error_code': result.error_code, 'warnings': result.warnings,
            'elapsed_seconds': result.elapsed_seconds,
            'provenance': {'mode': provenance.mode, 'fit_split': provenance.fit_split,
                'evaluation_split': provenance.evaluation_split, 'seed': provenance.seed,
                'source_files_hashed': len(provenance.source_hashes),
                'input_files_hashed': len(provenance.input_hashes), 'notes': provenance.notes}}
        for index, metric in enumerate(result.metrics):
            evidence[f'metric:{result.task_id}:{index}'] = metric.model_dump()
        for index, artifact in enumerate(result.artifacts):
            evidence[f'artifact:{result.task_id}:{index}'] = {
                'kind': artifact.kind, 'sha256': artifact.sha256,
                'split': artifact.split, 'fit_scope': artifact.fit_scope,
                'id_mapping_available': artifact.sample_ids_path is not None}
    from pathlib import Path
    import json
    from .io import file_hash
    for r in results:
        for a in r.artifacts:
            if a.kind=='annotation_predictions' and Path(a.path).is_file() and file_hash(a.path)==a.sha256:
                import numpy as np,hashlib
                with np.load(a.path,allow_pickle=False) as saved:
                    pairs=sorted(zip(saved['ids'].astype(str).tolist(),saved['labels'].astype(str).tolist()))
                evidence['task:'+r.task_id]['annotation_population']={'n':len(pairs),'ids_and_labels_sha256':hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),'comparison_rule':'Only identical population/label fingerprints support matched branch comparisons'}
            if Path(a.path).name=='cluster_summary.json' and Path(a.path).is_file() and file_hash(a.path)==a.sha256:
                summary=json.loads(Path(a.path).read_text())
                evidence['task:'+r.task_id]['executed_clustering_diagnostics']={k:summary.get(k) for k in ('requested_stability_seeds','requested_resolution_counts','stability','resolution_sensitivity','selection_policy')}
    return {'evidence': evidence, 'previous_reviews': previous}


def validate_review(review, package):
    review = ScientificReview.model_validate(review)
    evidence = package['evidence']
    if evidence.get('protocol',{}).get('require_review_sections'):
        for field in ['execution_validity','scientific_adequacy','workflow_assessment','preprocessing_evaluation','learning_evidence','baseline_assessment','biological_relevance','revision_justification']:
            if not getattr(review,field):raise ReviewValidationError('missing_review_assessment','Missing required scientific review field: '+field)
    supplied=set(evidence.get('protocol',{}).get('image_evidence_refs',[]))
    if any(ref not in supplied for ref in review.figure_evidence_refs):raise ReviewValidationError('invalid_figure_reference','Reviewer cited plot pixels not supplied')
    refs = review.evidence_refs + [ref for f in review.deficiencies for ref in f.evidence_refs]
    if any(ref not in evidence for ref in refs):
        raise ReviewValidationError('invalid_evidence_identifier', 'Review references nonexistent evidence',
                                    invalid_refs=[ref for ref in refs if ref not in evidence])
    for claim in review.quantitative_claims:
        item = evidence.get(claim.evidence_ref, {})
        if not claim.evidence_ref.startswith('metric:') or claim.evidence_ref not in evidence or 'value' not in item:
            raise ReviewValidationError('invalid_evidence_identifier', 'Quantitative claim references nonexistent metric evidence',
                                        invalid_refs=[claim.evidence_ref])
        if item['value'] != claim.value:
            raise ReviewValidationError('incorrect_quantitative_value', 'Review quantitative claim differs from computed evidence',
                                        evidence_ref=claim.evidence_ref, expected=item['value'], received=claim.value)
    if review.decision == 'accept' and review.deficiencies:
        raise ReviewValidationError('inconsistent_scientific_decision', 'Unqualified acceptance cannot retain deficiencies')
    if review.decision in ('accept', 'accept_with_limitations') and any(f.severity == 'critical' for f in review.deficiencies):
        raise ReviewValidationError('inconsistent_scientific_decision', 'Critical deficiencies preclude acceptance')
    if review.decision == 'revise' and not review.deficiencies:
        raise ReviewValidationError('inconsistent_scientific_decision', 'Revision requires an evidence-grounded deficiency')
    return review


class OpenAIReviewer:
    def __init__(self, settings, budget, client=None, *,review_images=False,max_images=3):
        self.settings, self.budget, self.client = settings, budget, client
        self.review_images,self.max_images=review_images,max_images
        self.figure_candidates=[];self.image_failure=None;self.supplied_hashes=set()

    def __call__(self, package):
        images=[]
        if self.review_images and not self.image_failure:
            from .review_images import prepare_images
            images=prepare_images(self.figure_candidates,self.budget.path.parent,self.max_images,exclude_hashes=self.supplied_hashes)
        package['evidence']['protocol'].update(plot_pixels_supplied=bool(images),image_evidence_refs=[i['evidence_ref'] for i in images],
            image_support='request format supported; model vision capability not certified without a live image call',image_fallback_reason=self.image_failure)
        try:
            from .context import review_context,compact_review_schema
            policy=getattr(self.budget,'token_policy',None)
            context=review_context(package) if policy and policy.compact else package
            from .io import save_json
            save_json(self.budget.path.parent/'review_context_manifest.json',{'omitted_evidence_refs':sorted(set(package['evidence'])-set(context['evidence'])),'policy':context.get('context_omissions',{}),'complete_package_retained':True})
            schema=compact_review_schema(package['evidence']['protocol'].get('require_review_sections',False)) if policy and policy.compact else ScientificReview
            result, self.receipt = structured_call(self.settings, schema, INSTRUCTIONS+' Keep each assessment brief; do not repeat findings across sections.', context,
                client=self.client, budget=self.budget, role='reviewer',images=images)
        except Exception as exc:
            if images and getattr(exc,'status_code',None) in (400,422):self.image_failure=type(exc).__name__+'; structured evidence only on the next bounded outer retry'
            raise
        self.supplied_hashes.update(i['source_sha256'] for i in images)
        try:
            validated = validate_review(result.model_dump(), context)
        except ValueError as exc:
            error = getattr(exc, 'audit', {'category': 'contract_violation', 'error_code': type(exc).__name__})
            self.budget.record_validation(self.receipt, 'rejected', error)
            raise
        self.budget.record_validation(self.receipt, 'passed')
        return validated
