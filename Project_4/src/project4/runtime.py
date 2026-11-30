"""Runtime paths and protection of independent legacy checkouts."""
from pathlib import Path
import sys
import os
from pydantic import Field
from .contracts import Contract

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def validate_allocation(resources):
    if resources.gpu_count and not os.getenv('SLURM_JOB_ID'):
        raise ValueError('GPU analysis requires a real GPU allocation')
    if resources.gpu_count and os.getenv('CUDA_VISIBLE_DEVICES', '') in ('', '-1', 'NoDevFiles'):
        raise ValueError('GPU requested but no allocated CUDA device is visible')
    cpus=os.getenv('SLURM_CPUS_PER_TASK')
    memory=os.getenv('SLURM_MEM_PER_NODE')
    if cpus and cpus.isdigit() and resources.cpus>int(cpus):
        raise ValueError('Requested CPUs exceed the current allocation')
    if memory and memory.isdigit() and resources.memory_mb>int(memory):
        raise ValueError('Requested RAM exceeds the current allocation')


class RuntimeConfig(Contract):
    project4_root: str = str(PROJECT_ROOT)
    project1_root: str = str(PROJECT_ROOT.parent / "Project_1")
    project2_root: str = str(PROJECT_ROOT.parent / "Project_2")
    project3_root: str = str(PROJECT_ROOT.parent / "Project_3")
    python: str = sys.executable
    project1_python: str = sys.executable
    project2_python: str = sys.executable
    project3_python: str = sys.executable
    max_samples: int = Field(default=100000, ge=4)
    max_features: int = Field(default=10000, ge=2)
    inspection_rows: int = Field(default=512,ge=4,le=4096)

    def output_path(self, path):
        root = Path(self.project4_root).resolve()
        requested = Path(path)
        candidate = (requested if requested.is_absolute() else root / requested).resolve()
        protected = [root.parent / f"Project_{i}" for i in (1, 2, 3)] + [Path(getattr(self,f'project{i}_root')) for i in (1,2,3)]
        if candidate == root or root not in candidate.parents:
            raise ValueError("Outputs must be in a subdirectory of Project4")
        if '.git' in candidate.relative_to(root).parts:
            raise ValueError('Outputs cannot modify Git metadata')
        if any(candidate == p.resolve() or p.resolve() in candidate.parents for p in protected):
            raise ValueError("Outputs cannot modify a legacy project")
        return candidate


def resolve_request_paths(request, base, runtime):
    """Resolve input paths from the request location; outputs from Project4."""
    def absolute(value):
        expanded = os.path.expanduser(os.path.expandvars(value))
        if "$" in expanded:
            raise ValueError(f"Unset environment variable in input path: {value}")
        p = Path(expanded)
        return str((base / p if not p.is_absolute() else p).resolve())
    spec = request.dataset
    spec.metadata_path = absolute(spec.metadata_path)
    if spec.preparation_manifest_path:
        spec.preparation_manifest_path = absolute(spec.preparation_manifest_path)
    for field in ('paired_image_text_root','frozen_feature_cache_root','pretrained_cache_root','auxiliary_annotations_path','auxiliary_mapping_path'):
        if getattr(spec,field):setattr(spec,field,absolute(getattr(spec,field)))
    if spec.evaluation_annotations:
        spec.evaluation_annotations.path=absolute(spec.evaluation_annotations.path)
        spec.evaluation_annotations.source_manifest_path=absolute(spec.evaluation_annotations.source_manifest_path)
    if spec.evaluation_metadata_path:spec.evaluation_metadata_path=absolute(spec.evaluation_metadata_path)
    for modality in spec.modalities:
        modality.path = absolute(modality.path)
        if modality.ids_path:
            modality.ids_path = absolute(modality.ids_path)
    request.output_root = str(runtime.output_path(request.output_root))
    sources = [Path(spec.metadata_path)] + [Path(m.path) for m in spec.modalities]
    sources += [Path(m.ids_path) for m in spec.modalities if m.ids_path]
    if spec.evaluation_annotations:sources += [Path(spec.evaluation_annotations.path),Path(spec.evaluation_annotations.source_manifest_path)]
    if spec.evaluation_metadata_path:sources.append(Path(spec.evaluation_metadata_path))
    if spec.preparation_manifest_path:
        sources.append(Path(spec.preparation_manifest_path))
    output = Path(request.output_root)
    if any(output == p or output in p.parents for p in sources):
        raise ValueError("Inputs cannot be inside the run output root")
    return request
