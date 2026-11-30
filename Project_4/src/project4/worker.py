"""One isolated bounded task; writes only its Project 4 task directory."""
import argparse
import json
from pathlib import Path
from time import monotonic
from .contracts import AnalysisRequest, TaskSpec, ExecutionResult, ScientificProvenance
from .runtime import RuntimeConfig
from .loading import LoaderRegistry
from .io import file_hash, save_json, versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text())
    task = TaskSpec.model_validate(payload["task"])
    request = AnalysisRequest.model_validate(payload["request"])
    runtime = RuntimeConfig.model_validate(payload["runtime"])
    directory = runtime.output_path(Path(args.input).parent)
    parents = [ExecutionResult.model_validate(p) for p in payload["parents"]]
    started = monotonic()
    sources = {str(p): file_hash(p) for p in Path(__file__).parent.rglob("*.py")}
    if task.module_id == "project1_eda":
        sources.update({str(p): file_hash(p) for p in (Path(runtime.project1_root) / "src").glob("*.py")})
    if task.module_id.startswith('project2_'):
        sources.update({str(p):file_hash(p) for p in (Path(runtime.project2_root)/'src/Project2').rglob('*.py')})
    if task.module_id in ('project3_representation','multimodal_integration'):
        sources.update({str(p):file_hash(p) for p in (Path(runtime.project3_root)/'src/project3').glob('*.py')})
    provenance = ScientificProvenance(mode="fresh_fit", fit_split="train",
        evaluation_split="train" if task.module_id == "project1_eda" else "validation",
        source_hashes=sources, input_hashes=payload["input_hashes"], package_versions=versions(), seed=request.seed)
    try:
        for path, expected in payload["input_hashes"].items():
            if file_hash(path) != expected:
                raise ValueError("Input changed after inspection")
        data = LoaderRegistry().load(request.dataset, request.seed)
        for spec in request.dataset.modalities:
            if spec.format=='image_manifest':
                paths=data.features[spec.name].loc[data.splits.ne('test')].iloc[:,0]
                provenance.input_hashes.update({str(p):file_hash(p) for p in set(paths)})
        if task.module_id == "preprocessing":
            from .modules.preprocessing import execute
            metrics, artifacts, warnings = execute(task, data, directory, parents,request.seed)
            provenance.mode = "fresh_transform"
        elif task.module_id == "classification":
            from .modules.classification import execute
            metrics, artifacts, warnings = execute(task, data, directory, parents, request.seed)
        elif task.module_id == "project1_eda":
            from .adapters.project1 import execute_native
            metrics, artifacts, warnings = execute_native(task, data, directory, parents, runtime, request.seed)
        elif task.module_id.startswith('project2_'):
            from .adapters.project2 import execute_native
            metrics,artifacts,warnings=execute_native(task,data,directory,parents,runtime,request.seed)
        elif task.module_id=='project3_representation':
            from .adapters.project3 import execute_native
            metrics,artifacts,warnings=execute_native(task,data,directory,parents,runtime,request.seed)
        elif task.module_id=='multimodal_integration':
            from .modules.integration import execute
            metrics,artifacts,warnings=execute(task,data,directory,parents,request.seed,runtime)
        elif task.module_id=='representation_evaluation' and task.parameters.method=='semantic_characterization':
            from .modules.semantic import execute
            metrics,artifacts,warnings=execute(task,data,directory,parents,request.seed)
        elif task.module_id=='representation_evaluation':
            from .modules.biological import execute
            metrics,artifacts,warnings=execute(task,data,directory,parents,request.seed)
        elif task.module_id=='statistics' and task.parameters.method=='synthetic_fidelity':
            from .adapters.mixed_table import evaluate_synthetic
            metrics,artifacts,warnings=evaluate_synthetic(task,data,directory,parents,runtime,request.seed)
        elif task.module_id in ('regression','clustering','statistics'):
            from importlib import import_module
            execute=import_module('project4.modules.'+task.module_id).execute
            metrics,artifacts,warnings=execute(task,data,directory,parents,request.seed)
            if task.module_id=='statistics':provenance.mode='inspection'
        else:
            raise ValueError("Unknown module")
        from .diagnostics import loss_figures
        artifacts+=loss_figures(artifacts,directory)
        result = ExecutionResult(task_id=task.task_id, module_id=task.module_id, status="succeeded",
            metrics=metrics, artifacts=artifacts, warnings=warnings, provenance=provenance,
            elapsed_seconds=monotonic()-started)
    except Exception as exc:
        # Only allowlisted deterministic errors are public; SDK/arbitrary exception text is excluded.
        message = str(exc)[:500] if isinstance(exc, (ValueError, FileNotFoundError)) else "See sanitized worker status."
        if isinstance(exc,RuntimeError) and 'requires a compute allocation' in str(exc):
            message='Neural specialist fitting requires a compute allocation; no job was submitted.'
        result = ExecutionResult(task_id=task.task_id, module_id=task.module_id, status="failed",
            error_code=type(exc).__name__, error_message=message, provenance=provenance,
            elapsed_seconds=monotonic()-started)
    save_json(directory / "result.json", result)
    return 0 if result.status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
