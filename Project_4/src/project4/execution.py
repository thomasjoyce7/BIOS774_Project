"""Sequential local workers with process-group deadlines and isolated environments."""
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic
import json
from .contracts import ExecutionResult, ScientificProvenance
from .io import file_hash, save_json


def execute_task(task, *, request, runtime, directory, parents, input_hashes=None):
    directory = runtime.output_path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    if input_hashes is None:
        paths = [request.dataset.metadata_path]
        paths += [m.path for m in request.dataset.modalities]
        paths += [m.ids_path for m in request.dataset.modalities if m.ids_path]
        if request.dataset.evaluation_annotations:paths += [request.dataset.evaluation_annotations.path,request.dataset.evaluation_annotations.source_manifest_path]
        if request.dataset.evaluation_metadata_path:paths.append(request.dataset.evaluation_metadata_path)
        if request.dataset.preparation_manifest_path:
            paths.append(request.dataset.preparation_manifest_path)
        input_hashes = {p: file_hash(p) for p in paths}
    save_json(directory / "worker_input.json", {"task": task.model_dump(), "request": request.model_dump(),
        "runtime": runtime.model_dump(), "parents": [p.model_dump() for p in parents], "input_hashes": input_hashes})
    interpreter=runtime.project1_python if task.module_id=='project1_eda' else runtime.project2_python if task.module_id.startswith('project2_') else runtime.project3_python if task.module_id=='project3_representation' else runtime.python
    command = [interpreter,
               "-B", "-m", "project4.worker", "--input", str(directory / "worker_input.json")]
    save_json(directory / "command.json", {"argv": command, "cwd": str(directory),
        "resource_policy": "Wall time enforced; CPU threads capped; RAM is estimated/preflighted, not OS-enforced."})
    environment = os.environ.copy()
    # Native Phase 1 computations are offline; inherited credentials have no reason to enter workers.
    for name in list(environment):
        if any(word in name.upper() for word in ["API_KEY", "TOKEN", "SECRET"]):
            environment.pop(name)
    environment.update(PYTHONPATH=str(Path(__file__).resolve().parent.parent), PYTHONDONTWRITEBYTECODE="1",
        MPLCONFIGDIR=str(directory / "mpl-cache"), NUMBA_CACHE_DIR=str(directory / "numba-cache"),
        XDG_CACHE_HOME=str(directory / "cache"),
        OMP_NUM_THREADS=str(task.resources.cpus), OPENBLAS_NUM_THREADS=str(task.resources.cpus),
        MKL_NUM_THREADS=str(task.resources.cpus), NUMEXPR_NUM_THREADS=str(task.resources.cpus))
    (directory / "cache").mkdir(exist_ok=True)
    started = monotonic()
    provenance = ScientificProvenance(mode="fresh_fit", seed=request.seed, input_hashes=input_hashes)
    try:
        with (directory / "worker.log").open("w") as log:
            process = subprocess.Popen(command, cwd=directory, env=environment, stdout=log, stderr=log, start_new_session=True)
            try:
                code = process.wait(timeout=task.resources.wall_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                result = ExecutionResult(task_id=task.task_id, module_id=task.module_id, status="timed_out",
                    provenance=provenance, error_code="WallTimeout", error_message="Worker exceeded task wall time",
                    elapsed_seconds=monotonic()-started)
                save_json(directory / "result.json", result)
                return result
        path = directory / "result.json"
        if not path.exists():
            raise ValueError("Worker exited without a result manifest")
        result = ExecutionResult.model_validate(json.loads(path.read_text()))
        if result.task_id != task.task_id or result.module_id != task.module_id:
            raise ValueError("Worker result identity mismatch")
        if code != 0 and result.status == "succeeded":
            raise ValueError("Worker exit code contradicts result status")
        for item in result.artifacts:
            location = Path(item.path).resolve()
            if directory not in location.parents or not location.is_file() or file_hash(location) != item.sha256:
                raise ValueError("Worker artifact missing, outside task directory or hash mismatch")
        return result
    except (ValueError, OSError) as exc:
        result = ExecutionResult(task_id=task.task_id, module_id=task.module_id, status="failed",
            provenance=provenance, error_code=type(exc).__name__, error_message=str(exc)[:500],
            elapsed_seconds=monotonic()-started)
        save_json(directory / "result.json", result)
        return result
