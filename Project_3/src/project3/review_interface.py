"""Stable evidence IDs, constrained generation and actionable bounded diagnostics."""
import difflib,hashlib,re
from typing import Annotated,Literal
from pydantic import Field,create_model
from .schemas import WorkflowReview,ReviewInterpretation,ScientificAssessment


class ReviewValidationError(ValueError):
    def __init__(self,issues):
        self.issues=issues
        super().__init__('; '.join(f"{i['field']}: {i['reason']}" for i in issues))


def evidence_id(path):
    return 'E'+hashlib.sha256(path.encode()).hexdigest()[:10]


def bounded_review_schema(identifiers):
    """Constrain citations at generation time, without constraining accept/revise."""
    identifiers=tuple(identifiers)
    if not identifiers:raise ValueError('Reviewer requires a nonempty verified evidence catalog')
    identifier=Literal[identifiers]
    interpretation=create_model('EvidenceInterpretation',__base__=ReviewInterpretation,
        evidence=(list[identifier],Field(min_length=1,max_length=5)))
    assessment=create_model('EvidenceAssessment',__base__=ScientificAssessment,
        explanation=(str,Field(min_length=10,max_length=1200)))
    return create_model('EvidenceWorkflowReview',__base__=WorkflowReview,
        evidence=(list[identifier],Field(min_length=1,max_length=12)),
        reasons=(list[Annotated[str,Field(min_length=10,max_length=1000)]],Field(min_length=1,max_length=6)),
        recommendations=(list[Annotated[str,Field(min_length=10,max_length=800)]],Field(min_length=1,max_length=6)),
        limitations=(list[Annotated[str,Field(min_length=10,max_length=800)]],Field(min_length=1,max_length=6)),
        interpretations=(list[interpretation],Field(max_length=5)),
        execution_validity=(assessment,...),useful_learning=(assessment,...),experimental_adequacy=(assessment,...),
        incremental_multimodal_benefit=(assessment|None,...))


def material_text_issues(data):
    issues=[]
    def visit(value,path):
        if isinstance(value,dict):
            for k,v in value.items():
                if k!='evidence':visit(v,f'{path}.{k}' if path else k)
        elif isinstance(value,list):
            for i,v in enumerate(value):visit(v,f'{path}.{i}')
        elif isinstance(value,str) and re.match(r'^\s*(?:\.{3,}|…)(?:\s|`|$)',value):
            issues.append({'field':path,'code':'placeholder_assessment','reason':'Placeholder/corrupted assessment text is not a scientific interpretation',
                'observed':value[:180],'expected':'A complete evidence-supported scientific explanation; preserve the genuine decision'})
    visit(data,'');return issues


def reference_issue(field,entry,reason,payload):
    aliases=payload.get('evidence_id_map',{});paths=payload.get('available_evidence',[])
    # Similarity is diagnostic only; never replace or accept an unknown reference.
    query=entry.split()[0] if entry else entry
    near=difflib.get_close_matches(query,paths,n=3,cutoff=.35)
    examples=[{'id':identifier,'source':path,'value':payload.get('evidence_id_values',{}).get(identifier)} for identifier,path in aliases.items() if path in near]
    return {'field':field,'code':'invalid_evidence_reference','reason':str(reason)[:240],
        'observed':entry[:180],'expected':'One exact ID from the supplied evidence catalog',
        'relevant_evidence':examples or [{'id':i,'source':p,'value':payload.get('evidence_id_values',{}).get(i)} for i,p in list(aliases.items())[:3]]}


def validation_diagnostics(exc,payload):
    if isinstance(exc,ReviewValidationError):return exc.issues
    if hasattr(exc,'errors'):
        issues=[]
        for error in exc.errors(include_url=False,include_context=False):
            field='.'.join(map(str,error.get('loc',()))) or '$'
            if error['type']=='literal_error' and 'evidence' in field:
                issues.append(reference_issue(field,str(error.get('input','')),'Unknown evidence ID; use an exact catalog ID',payload));continue
            issues.append({'field':field,'code':error['type'],'reason':error['msg'][:360],
                'observed':str(error.get('input',''))[:180],
                'expected':'A complete structured object satisfying the supplied schema; evidence entries must be exact catalog IDs'})
        return issues
    return [{'field':'$','code':type(exc).__name__,'reason':str(exc)[:800],
             'expected':'Correct the specific failed scientific constraint; do not change valid findings or fabricate acceptance'}]


def public_output(document):
    """Preserve visible output only; exclude reasoning items and hidden content."""
    visible=[]
    for item in document.get('output',[]):
        if item.get('type')!='message':continue
        for content in item.get('content',[]):
            if content.get('type')=='output_text':visible.append({'type':'output_text','text':content.get('text','')})
            elif content.get('type')=='refusal':visible.append({'type':'refusal','refusal':content.get('refusal','')})
    return {'response_id':document.get('id'),'returned_model':document.get('model'),'status':document.get('status'),
        'reasoning_effort':(document.get('reasoning') or {}).get('effort'),'usage':document.get('usage'),
        'incomplete_details':document.get('incomplete_details'),'visible_output':visible}
