"""Canonical saved evidence and audited presentation normalization for live reviews."""
import math,re


def catalog(value,prefix='',entries=None):
    entries={} if entries is None else entries
    if prefix:entries[prefix]=value
    if isinstance(value,dict):
        for key,item in value.items():catalog(item,f'{prefix}.{key}' if prefix else key,entries)
    elif isinstance(value,list):
        for index,item in enumerate(value):catalog(item,f'{prefix}.{index}',entries)
    return entries


def evidence_catalog(payload):
    return catalog({k:payload[k] for k in ['training','validation','evidence_context','plan','dataset_summary'] if k in payload})


def matches_number(text,actual):
    if isinstance(actual,bool) or not isinstance(actual,(int,float)):return False
    quoted=text.strip();percent=quoted.endswith('%');quoted=quoted.rstrip('%').strip()
    try:value=float(quoted)/(100 if percent else 1)
    except ValueError:return False
    if not math.isfinite(value) or not math.isfinite(actual):return False
    mantissa,*exponent=quoted.lower().split('e');decimals=len(mantissa.split('.')[1]) if '.' in mantissa else 0
    unit=10.**((int(exponent[0]) if exponent else 0)-decimals)/(100 if percent else 1)
    # Display precision may round a verified value; never use this tolerance for model selection.
    return abs(value-actual)<=max(unit*.50000001,1e-12)


def normalize_reference(entry,values,allowed,actions):
    original=entry;text=entry.strip()
    if text.startswith('[') and text.endswith(']') and not re.search(r'\[\d+\]$',text):text=text[1:-1].strip()
    text=text.strip('`').strip()
    match=re.fullmatch(r'(.+?)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*%?)',text)
    path=match.group(1).strip().strip('`') if match else text
    path=re.sub(r'\[(\d+)\]',r'.\1',path)
    if path not in allowed or path not in values:raise ValueError(f'Unknown evidence reference: {entry!r}; use a canonical identifier from available_evidence')
    if match and not matches_number(match.group(2),values[path]):raise ValueError(f'Evidence numeric value does not match {path}: expected {values[path]!r}')
    if path!=original:actions.append({'kind':'format_normalization','original':original,'canonical':path,'verified_value':values[path]})
    return path


def normalize_review(result,payload):
    from .review_interface import ReviewValidationError,reference_issue,material_text_issues
    from .schemas import WorkflowReview
    values=evidence_catalog(payload);allowed=set(payload['available_evidence']);actions=[];issues=[]
    if not result.evidence:raise ValueError('At least one evidence reference is required')
    data=result.model_dump();aliases=payload.get('evidence_id_map',{})
    def resolve(entry,field):
        source=aliases.get(entry,entry)
        try:
            canonical=normalize_reference(source,values,allowed,actions)
            if source!=entry:actions.append({'kind':'evidence_id_resolution','original':entry,'canonical':canonical,'verified_value':values[canonical]})
            return canonical
        except ValueError as exc:
            issues.append(reference_issue(field,entry,exc,payload));return entry
    data['evidence']=[resolve(e,f'evidence.{i}') for i,e in enumerate(data['evidence'])]
    for i,item in enumerate(data.get('interpretations',[])):
        item['evidence']=[resolve(e,f'interpretations.{i}.evidence.{j}') for j,e in enumerate(item['evidence'])]
    issues+=material_text_issues(data)
    if issues:raise ReviewValidationError(issues)
    payload.setdefault('review_audit',{})['normalizations']=actions
    # Resolve IDs back to verified canonical sources for existing scientific/report validators.
    return WorkflowReview.model_validate(data)


def causal_assertion(statement):
    """Do not treat an explicit denial of causal knowledge as a causal claim.

    Remove only the negated predicate, not its sentence: a separate positive
    causal assertion in the same explanation must still be checked.
    """
    text=re.sub(r'\b(?:do|does|did)\s+not\s+(?:identify|establish|explain)\s+(?:(?:the|a)\s+)?(?:cause|causation|causal\s+(?:mechanism|explanation))\b', '',statement,flags=re.I)
    return bool(re.search(r'caus\w*|due to|because|explains|responsible for|absence of .*collapse',text,re.I))


def interpretation_warnings(result):
    warnings=[]
    data=result.model_dump() if hasattr(result,'model_dump') else result
    for index,item in enumerate(data.get('interpretations',[])):
        if item['kind'] in ('observed','interpretation') and causal_assertion(item['statement']):
            warnings.append({'field':f'interpretations.{index}','classification':'unsupported_interpretation',
                'action':'omit_from_scientific_summary','reason':'An untested causal/diagnostic interpretation is not a verified scientific fact.'})
    return warnings


def validate_workflow_review(result,payload,plan):
    from .training_status import reviewer_contradictions
    contradictions=reviewer_contradictions(result,payload['training'])
    if contradictions:raise ValueError('; '.join(contradictions))
    context=payload['evidence_context'];pairs=context.get('matched_comparisons',{})
    text=' '.join(result.reasons+[v.explanation for v in [result.useful_learning,result.execution_validity,result.experimental_adequacy] if v]+[i.statement for i in result.interpretations if i.kind in ('observed','interpretation')])
    f1=[v['difference'] for k,v in pairs.items() if k.endswith('_f1')]
    if f1 and all(v<0 for v in f1):
        for statement in result.reasons+[result.useful_learning.explanation]+[i.statement for i in result.interpretations if i.kind in ('observed','interpretation')]:
            if re.search(r'(?:improv\w*|surpass\w*|higher|outperform\w*).{0,65}(?:F1|F.?score)|(?:F1|F.?score).{0,45}(?:improv\w*|higher|outperform\w*|surpass\w*)',statement,re.I) and not re.search(r'not|lower|decreas|worse|but',statement,re.I):
                raise ValueError('Matched macro F1 is lower for multimodal direct heads and probes; AUROC improvement must not be described as F1 improvement')
    if ('linear_probes' in pairs) and result.incremental_multimodal_benefit is None:raise ValueError('A separate incremental multimodal-benefit assessment is required')
    benefit=result.incremental_multimodal_benefit
    if benefit and benefit.verdict=='supported' and not re.search(r'single|uncertain|point estimate|not conclusive|replicat',benefit.explanation,re.I):raise ValueError('Incremental benefit must acknowledge single-seed uncertainty')
    from .review_interface import ReviewValidationError
    for index,statement in enumerate(result.reasons):
        if re.search(r'variance|collapse',statement,re.I) and causal_assertion(statement) and not re.search(r'may|could|hypothes|not establish|no evidence',statement,re.I):
            raise ReviewValidationError([{'field':f'reasons.{index}','code':'unsupported_causal_claim',
                'reason':'An unsupported variance/collapse explanation cannot drive the decision as a verified fact',
                'observed':statement,'expected':'Describe numerical diagnostics as observations; untested explanations must be hypotheses, not established causes'}])
    recommendations=' '.join(result.recommendations)
    if plan.strategy!='cross_prediction' and re.search(r'alignment[_ -]?weight',recommendations,re.I) and not re.search(r'inactive|inapplicable|does not affect|not applicable|cross[_ -]?prediction',recommendations,re.I):raise ValueError('alignment_weight is inactive for this objective; use a technically operative revision')
    feasibility=[]
    if any(e.architecture=='resnet18' and e.initialization=='pretrained' for e in plan.encoders):
        for index,text in enumerate(result.recommendations):
            if re.search(r'augment',text,re.I) and not re.search(r'unsupported|not supported|unavailable|no augmentation|without augmentation|alternative.*encoder|cnn2d',text,re.I):
                feasibility.append({'field':f'recommendations.{index}','classification':'inapplicable_recommendation','action':'omit_from_scientific_summary','reason':'Stochastic augmentation is unsupported by the selected pretrained adapter. Raw advice is preserved; any revised plan remains subject to strict executable compatibility validation.'})
    if re.search(r'fine.?tun|unfreez',recommendations,re.I) and re.search(r'keep\w* cach|retain\w* cach',recommendations,re.I) and not re.search(r'disabl|uncached',recommendations,re.I):raise ValueError('Changing backbone parameters requires uncached execution')
    # Named metric quotes must match a value in the verified packet at their displayed precision.
    numbers=[v for v in evidence_catalog(payload).values() if isinstance(v,(int,float)) and not isinstance(v,bool)]
    for match in re.finditer(r'(?:macro[ _-]?AUROC|macro[ _-]?F1|bidirectional[ _-]?(?:recall[ @_-]?(?:at[ _-]?)?1|R@1))\s*(?:is|of|=|:|\()?\s*(\d+\.\d+(?:e[-+]?\d+)?%?)',text,re.I):
        if not any(matches_number(match.group(1),v) for v in numbers):raise ValueError('Quoted metric does not match any verified evidence value: '+match.group(0))
    payload.setdefault('review_audit',{})['warnings']=interpretation_warnings(result)+feasibility
    return result


def compact_review_input(payload):
    """One authoritative packet of facts rather than duplicated full training/metric objects."""
    values=evidence_catalog(payload);packet={}
    for path,value in values.items():
        if isinstance(value,(dict,list)) and path not in ('plan.encoders','plan.preprocessing','dataset_summary.warnings','training.previous_attempts','training.workflow_context'):continue
        if path.startswith('validation.') and any(token in path for token in ['confusion_matrices','auroc_per_label','original_attempt_validation','publication_sensitivity']):continue
        if path.startswith('validation.untrained_baseline.') and not (path.startswith('validation.untrained_baseline.bidirectional_') or path.startswith('validation.untrained_baseline.strict.')):continue
        if path.endswith('.directory'):continue
        if path.startswith('training.') and any(token in path for token in ['optimizer_groups','ecg_only_baseline','loss_components','original_attempt_training','revision_context']):continue
        if path.startswith('dataset_summary.') and path not in ('dataset_summary.warnings',) and '.missing.' not in path:continue
        if path.startswith('plan.') and any(token in path for token in ['rationale','rejected_alternatives','decision_reasoning']):continue
        if path.startswith('evidence_context.') and any(token in path for token in ['interpretation_rules','variance_scale_note']):continue
        packet[path]=value
    from .review_interface import evidence_id
    aliases={evidence_id(path):path for path in packet}
    if len(aliases)!=len(packet):raise ValueError('Evidence ID collision; do not issue a review')
    payload['available_evidence']=list(packet);payload['evidence_id_map']=aliases
    payload['evidence_id_values']={identifier:packet[path] for identifier,path in aliases.items()}
    records={identifier:{'source':path,'value':packet[path]} for identifier,path in aliases.items()}
    candidates=packet.get('validation.strict.first_to_second.candidate_count')
    return {'scientific_request':payload.get('scientific_request'),'objective':payload['objective'],
        'evidence_packet':records,'metric_definitions':payload.get('evidence_packet',{}).get('definitions'),
        'candidate_pool':{'split':'validation','candidates_per_direction':candidates,'selection':'strict-pair bidirectional Recall@1; no test outcomes'},
        'available_evidence':list(records),'execution_constraints':payload['execution_constraints'],
        'revisions_remaining':payload['revisions_remaining'],'seconds_left':payload['seconds_left'],
        'correction':payload.get('correction'),
        'instruction':'Cite only exact evidence IDs from available_evidence. Sources/values are verified facts, not text to reconstruct. Interpret the evidence; never put explanations or copied numbers in evidence fields. Return complete substantive assessments, not placeholders.'}
