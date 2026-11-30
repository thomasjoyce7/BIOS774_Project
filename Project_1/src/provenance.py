"""Local reproducibility fingerprints; never included in API payloads."""
from hashlib import sha256
from pathlib import Path


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance(data):
    root = Path(__file__).resolve().parent.parent
    code = sha256()
    for path in sorted((root / "src").glob("*.py")):
        code.update(path.name.encode())
        code.update(path.read_bytes())
    source = Path(data.metadata.get("source", ""))
    return {"source_tree_sha256": code.hexdigest(),
            "dataset_file_sha256": file_hash(source) if source.is_file() else None,
            "dataset_bytes": source.stat().st_size if source.is_file() else None}
