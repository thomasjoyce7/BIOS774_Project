"""Small atomic manifests and hashed file artifacts."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
from importlib.metadata import PackageNotFoundError, version
from .contracts import Artifact


def save_json(path, value):
    path = Path(path)
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def versions():
    result = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "pydantic", "matplotlib", "openai"]:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "unavailable"
    return result


def artifact(path, kind, split, ids=None):
    return Artifact(artifact_id=Path(path).stem, kind=kind, path=str(Path(path).resolve()),
                    sha256=file_hash(path), split=split,
                    sample_ids_path=str(Path(ids).resolve()) if ids else None)
