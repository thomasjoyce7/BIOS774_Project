"""Reviewer protocol/value checks and labeled uncertainty without expensive live decisions."""
import pytest
from project3.schemas import AutonomousReview,Review,ScientificAssessment
from project3.review_evidence import comparison_context,validate_review
from project3.llm import validate_evidence


def assessment(comparisons,interpretations=None):
    item={'verdict':'uncertain','explanation':'Single-seed point estimates do not establish generalized usefulness.'}
    return AutonomousReview(decision='accept',reasons=['Execution is numerically valid; absolute retrieval is still modest.'],
        recommendations=['Consider a feasible temperature adjustment.'],evidence=['validation.score'],
        execution_validity=item,useful_learning=item,experimental_adequacy=item,incremental_multimodal_benefit=None,
        limitations=['Single-seed validation evidence only.'],metric_comparisons=comparisons,
        interpretations=interpretations or [{'kind':'hypothesis','statement':'Domain mismatch could contribute to weak retrieval.','evidence':['validation.score']}])


def test_named_comparisons_reject_mixed_baselines_and_unknown_evidence():
    metrics={'strict':{'first_to_second':{'candidate_count':9903}},'bidirectional_recall_at_1':.0086,
        'random_baseline':{'recall_at_1':1/9903},'untrained_baseline':{'bidirectional_recall_at_1':2/9903}}
    context=comparison_context(None,metrics);pairs=context['matched_comparisons']
    payload={'training':{},'validation':{'score':.0086},'available_evidence':['validation.score'],'evidence_context':context}
    comparisons=[{'comparison_id':k,'observed':v['observed'],'reference':v['reference'],'interpretation':'Absolute performance is weak despite a relative improvement.'} for k,v in pairs.items()]
    result=assessment(comparisons)
    validate_review(result,payload,type('P',(),{'strategy':'contrastive'})(),True)
    result.metric_comparisons[0].reference=2/9903
    with pytest.raises(ValueError,match='values'):validate_review(result,payload,None,True)
    result=assessment(comparisons);result.interpretations[0].evidence=['fabricated.path']
    with pytest.raises(ValueError,match='unknown'):validate_review(result,payload,None,True)
    with pytest.raises(ValueError):validate_evidence(assessment(comparisons).model_copy(update={'evidence':['unknown']}),payload)


def test_causal_claim_requires_hypothesis_label():
    payload={'available_evidence':['validation.score'],'evidence_context':{'matched_comparisons':{}}}
    # A structured comparison remains required; use a valid generic named protocol fixture.
    payload['evidence_context']['matched_comparisons']['uniform_random']={'observed':.01,'reference':.001}
    c=[{'comparison_id':'uniform_random','observed':.01,'reference':.001,'interpretation':'A point estimate exceeds random; practical usefulness is unestablished.'}]
    result=assessment(c,[{'kind':'observed','statement':'Low variance caused poor semantic retrieval.','evidence':['validation.score']}])
    with pytest.raises(ValueError,match='causal'):validate_review(result,payload,None,True)
    result.interpretations[0].kind='hypothesis'
    validate_review(result,payload,None,True)


def test_classifier_comparisons_require_separate_incremental_assessment():
    metrics={'macro_auroc':.92,'trained_fusion_head':{'macro_auroc':.921},'ecg_only_neural_baseline':{'macro_auroc':.918,'linear_probe':{'macro_auroc':.917}}}
    context=comparison_context(None,metrics)
    c=[{'comparison_id':k,'observed':v['observed'],'reference':v['reference'],'interpretation':'Matched single-seed point comparison; uncertainty remains.'} for k,v in context['matched_comparisons'].items()]
    result=assessment(c);payload={'available_evidence':['validation.score'],'evidence_context':context}
    with pytest.raises(ValueError,match='separate'):validate_review(result,payload,None,True)
    result.incremental_multimodal_benefit=ScientificAssessment(verdict='uncertain',explanation='Single-seed point estimates need paired uncertainty before claiming utility.')
    result=AutonomousReview.model_validate(result.model_dump())
    validate_review(result,payload,None,True)


def test_variance_is_not_an_established_cause_or_a_wrong_random_denominator():
    metrics={'strict':{'first_to_second':{'candidate_count':9903}},'bidirectional_recall_at_1':.0086,'random_baseline':{'recall_at_1':.0002}}
    with pytest.raises(ValueError,match='reciprocal'):comparison_context(None,metrics)
    result=Review(decision='revise',reasons=['Low variance caused poor retrieval.'],recommendations=['Adjust the learning rate.'],evidence=['validation.score'])
    with pytest.raises(ValueError,match='hypotheses'):validate_review(result,{'evidence_context':{},'available_evidence':['validation.score']},None)
    result.reasons=['Low variance could contribute to retrieval errors, a hypothesis requiring an experiment.']
    validate_review(result,{'evidence_context':{},'available_evidence':['validation.score']},None)
