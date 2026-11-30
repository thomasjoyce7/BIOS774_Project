"""Scoped API metadata logging; never store credentials or hidden reasoning content."""
from contextvars import ContextVar
from datetime import datetime, timezone
import json

audit_path = ContextVar('api_audit_path', default=None)
MAX_OUTPUT_TOKENS = 16000


def log_call(record):
    path = audit_path.get()
    if path is not None:
        with path.open('a') as stream:
            stream.write(json.dumps({'time_utc': datetime.now(timezone.utc).isoformat(), **record}, allow_nan=False)+'\n')


def save_decision(decision, role):
    """Keep even a subsequently rejected explicit proposal available for diagnosis."""
    from uuid import uuid4
    from .io_utils import save_json
    path = audit_path.get()
    if path is None:
        return None
    relative = 'api_decisions/' + role + '_' + uuid4().hex + '.json'
    save_json(path.parent / relative, decision)
    return relative
