"""Named evaluation protocols and narrow deterministic checks for Reviewer claims."""
import math,re


def comparison_context(plan,metrics):
    pairs={};baselines=[]
    if 'macro_auroc' in metrics:
        ecg=metrics.get('ecg_only_neural_baseline',{});head=metrics.get('trained_fusion_head',{})
        probe=ecg.get('linear_probe',{})
        for key,observed,reference,desc in [('direct_heads',head.get('macro_auroc'),ecg.get('macro_auroc'),'Fusion neural head versus independent ECG-only neural head'),
            ('linear_probes',metrics.get('macro_auroc'),probe.get('macro_auroc'),'Joint linear probe versus ECG-only linear probe; both fitted on training embeddings')]:
            if observed is not None and reference is not None:
                pairs[key]={'observed':observed,'reference':reference,'difference':observed-reference,'protocol':desc,
                    'conclusive_incremental_utility':False,'uncertainty':'single-seed point estimates; no paired confidence interval or replication'}
    if 'macro_auroc' in metrics:
        for key,observed,reference,desc in [('direct_heads_f1',head.get('macro_f1'),ecg.get('macro_f1'),'Direct heads: macro F1 at threshold 0.5'),('linear_probes_f1',metrics.get('macro_f1'),probe.get('macro_f1'),'Linear probes: macro F1 at threshold 0.5')]:
            if observed is not None and reference is not None:pairs[key]={'observed':observed,'reference':reference,'difference':observed-reference,'protocol':desc,'conclusive_incremental_utility':False}
    if 'strict' in metrics:
        n=metrics['strict']['first_to_second']['candidate_count'];observed=metrics['bidirectional_recall_at_1']
        random=1/n
        if not math.isclose(metrics['random_baseline']['recall_at_1'],random,rel_tol=1e-8,abs_tol=1e-12):raise ValueError('Uniform random baseline must equal reciprocal candidate count')
        baselines.append({'id':'uniform_random','description':'Expected strict-pair uniformly random ranking; not a neural model','candidate_count':n,'metric':'bidirectional_recall_at_1','value':random})
        pairs['uniform_random']={'observed':observed,'reference':random,'difference':observed-random,'protocol':'same full candidate pool; strict pairs'}
        initial=metrics.get('untrained_baseline',{})
        if initial.get('bidirectional_recall_at_1') is not None:
            value=initial['bidirectional_recall_at_1']
            baselines.append({'id':'untrained_neural','description':'Same initialized encoders/projections before fitting; not uniformly random ranking','candidate_count':n,'metric':'bidirectional_recall_at_1','value':value})
            pairs['untrained_neural']={'observed':observed,'reference':value,'difference':observed-value,'protocol':'same initialized model; same strict-pair validation pool'}
    return {'baselines':baselines,'matched_comparisons':pairs,
        'variance_scale_note':'Retrieval joint vectors concatenate L2-normalized modality projections; per-axis variance depends on dimension/normalization. Numerical validity is not proof of semantic usefulness or a cause of retrieval performance.',
        'interpretation_rules':['Absolute performance and candidate counts must accompany relative gains.',
            'Variance, nonfinite values and constant axes are numerical diagnostics, not causes of poor semantic retrieval.',
            'Use hypothesis/proposed_experiment for untested causal explanations.',
            'Early stopping trigger is final evaluated epoch, not best checkpoint epoch.',
            'Clinical deployment is not required for exploratory acceptance; above-random alone is not practical usefulness.']}


def validate_review(result,payload,plan,require_structured=False):
    context=payload.get('evidence_context',{});comparisons=context.get('matched_comparisons',{})
    recorded=getattr(result,'metric_comparisons',None)
    if require_structured and recorded is None:raise ValueError('Autonomous review requires structured matched metric comparisons')
    if recorded is not None:
        supplied={c.comparison_id for c in recorded}
        if require_structured and not set(comparisons)<=supplied:raise ValueError('Review must assess every available matched protocol separately')
        for c in recorded:
            if c.comparison_id not in comparisons:raise ValueError('Unknown comparison protocol')
            actual=comparisons[c.comparison_id]
            if not math.isclose(c.observed,actual['observed'],rel_tol=1e-8,abs_tol=1e-12) or not math.isclose(c.reference,actual['reference'],rel_tol=1e-8,abs_tol=1e-12):
                raise ValueError('Comparison values do not match named baseline/protocol')
    benefit=getattr(result,'incremental_multimodal_benefit',None)
    if require_structured and ('direct_heads' in comparisons or 'linear_probes' in comparisons) and benefit is None:raise ValueError('Classification review requires a separate incremental multimodal benefit assessment')
    if benefit is not None and benefit.verdict=='supported' and not re.search(r'single|uncertain|point estimate|not conclusive|replicat',benefit.explanation,re.I):
        raise ValueError('Incremental benefit assessment must acknowledge single-seed uncertainty')
    for item in getattr(result,'interpretations',[]) or []:
        if not set(item.evidence)<=set(payload['available_evidence']):raise ValueError('Interpretation contains unknown evidence')
        if item.kind in ('observed','interpretation') and re.search(r'(?:caus\w*|due to|explains|responsible for)',item.statement,re.I):
            raise ValueError('Untested causal explanations must be labeled hypothesis or proposed_experiment')
    for statement in result.reasons:
        if re.search(r'low (?:representation |embedding )?variance|representation collapse',statement,re.I) and re.search(r'caus|due to|explains|leads to|because',statement,re.I) and not re.search(r'may|could|hypothes|possible|not establish|no evidence',statement,re.I):
            raise ValueError('Variance/collapse explanations are untested hypotheses, not established causes')
    recommendations=' '.join(result.recommendations)
    if plan and getattr(plan,'strategy',None)!='cross_prediction' and re.search(r'alignment[_ -]?weight',recommendations,re.I) and not re.search(r'inapplicable|inactive|does not affect|not applicable|unused',recommendations,re.I):
        raise ValueError('alignment_weight does not affect the executed non-cross-prediction objective')
    if re.search(r'fine.?tun|unfreez',recommendations,re.I) and re.search(r'(?:retain\w*|keep\w*|preserv\w*)\s+(?:the\s+)?(?:frozen[- ](?:output |feature )?)?cach',recommendations,re.I) and not re.search(r'disabl\w*\s+(?:the\s+)?cach|uncached',recommendations,re.I):
        raise ValueError('Backbone tuning requires disabling frozen-output caching')
    # Catch the observed random-versus-initialized numerical confusion when prose quotes a value.
    random=next((b['value'] for b in context.get('baselines',[]) if b['id']=='uniform_random'),None)
    if random is not None:
        text=' '.join(result.reasons)+ ' '+ ' '.join(v.explanation for v in [getattr(result,'useful_learning',None),getattr(result,'execution_validity',None)] if v)
        for match in re.finditer(r'(?:random baseline|uniform random(?: retrieval)?|random retrieval)\s*(?:\([^0-9]*|[:=~]|is|of|approximately|about|around|\s)*\s*(0\.\d+(?:e[-+]?\d+)?)',text,re.I):
            value=float(match.group(1));decimals=len(match.group(1).split('.')[1].split('e')[0])
            tolerance=.5*10**(-decimals) if 'e' not in match.group(1).lower() else abs(value)*.05
            if abs(value-random)>max(tolerance,1e-12):raise ValueError('Uniform random retrieval confused with another baseline')
    return result
