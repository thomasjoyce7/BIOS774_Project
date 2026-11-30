"""Configurable, scoped API options shared by initial/revision planning and review."""
from contextvars import ContextVar
DEFAULT_MODEL='gpt-5.6-sol'
DEFAULT_EFFORT='medium'
DEFAULT_MAX_OUTPUT_TOKENS=16000
DEFAULT_TIMEOUT_SECONDS=240.
api_options=ContextVar('project3_api_options',default=None)


def reasoning_for(model,effort):
    # Known non-reasoning alternatives remain usable without an unsupported API parameter.
    return effort if effort is not None and model.startswith(('gpt-5','o1','o3','o4')) else None


def settings_for(request,role):
    reviewer=role=='reviewer';model=(request.reviewer_model or request.model) if reviewer else request.model
    effort=request.reviewer_reasoning_effort if reviewer and request.reviewer_reasoning_effort is not None else request.reasoning_effort
    return {'model':model,'requested_reasoning_effort':effort,'reasoning_effort':reasoning_for(model,effort),
        'max_output_tokens':request.llm_max_output_tokens,'timeout_seconds':request.llm_timeout_seconds}


def configured_request(schema,instructions,payload,model,request,client=None):
    from .llm import request_structured
    from .schemas import Plan
    role='planner' if issubclass(schema,Plan) else 'reviewer'
    token=api_options.set(settings_for(request,role))
    try:return request_structured(schema,instructions,payload,model,client)
    finally:api_options.reset(token)


def recorded_calls(path):
    import json
    from pathlib import Path
    path=Path(path)
    if not path.is_file():return []
    return [{k:r.get(k) for k in ['role','stage','requested_model','returned_model','requested_reasoning_effort','reasoning_effort','returned_reasoning_effort','max_output_tokens','timeout_seconds','status','parsed','elapsed_seconds','usage']} for r in (json.loads(line) for line in path.read_text().splitlines())]
