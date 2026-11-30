import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from project4.orchestrator import run
from project4.runtime import PROJECT_ROOT, RuntimeConfig
from project4.modules.classification import metric_values


def read(path):
    return json.loads(path.read_text())


def test_prediction_and_training_only_transforms(fixture_data, prediction_plan):
    request, path = fixture_data
    table = pd.read_csv(path)
    table.loc[table.split.eq("validation"), "x1"] = 10000
    table.to_csv(path, index=False)
    payloads = []
    def planner(payload):
        payloads.append(payload)
        return prediction_plan
    directory = run(request, planner=planner)
    assert read(directory / "state.json")["status"] == "succeeded"
    state = read(directory / "tasks/prepare/preprocessing_state.json")
    assert state["median"][0] == pytest.approx(table.loc[table.split.eq("train"), "x1"].median())
    assert state["mean"][0] < 10
    assert set(state["training_ids"]).isdisjoint(state["validation_ids"])
    with np.load(directory / "tasks/predict/validation_predictions.npz", allow_pickle=False) as out:
        assert out["probabilities"].shape == (12, 1)
    names = {m["name"] for m in read(directory / "metrics.json")}
    assert {"macro_auroc", "macro_auprc", "macro_f1"} <= names
    assert "injected_mock" in (directory / "report.md").read_text()
    assert "training_target_summary" in payloads[0]["dataset_profile"]
    assert "validation_targets" not in json.dumps(payloads[0])


def test_multilabel_and_constant_training_target(fixture_data, prediction_plan):
    request, _ = fixture_data
    request.dataset.target.kind = "multilabel"
    request.dataset.target.columns = ["y", "y_aux", "constant"]
    directory = run(request, planner=lambda _: prediction_plan)
    assert read(directory / "state.json")["status"] == "succeeded"
    with np.load(directory / "tasks/predict/validation_predictions.npz", allow_pickle=False) as out:
        assert out["probabilities"].shape == (12, 3)
        assert np.all(out["probabilities"][:, 2] == 1)
    results = read(directory / "results.json")[-1]
    constant = next(m for m in results["metrics"] if m["name"] == "constant/auroc")
    assert constant["value"] is None and constant["undefined_reason"]
    assert any("constant" in w for w in results["warnings"])


def test_known_metric_values_and_undefined():
    metrics = metric_values(np.array([[0], [1], [0], [1]]), np.array([[.1], [.9], [.2], [.8]]), ["y"])
    assert all(m.value == 1 for m in metrics if not m.name.endswith('/prevalence'))
    assert next(m for m in metrics if m.name=='y/prevalence').value==.5
    constant = metric_values(np.zeros((3, 1)), np.zeros((3, 1)), ["y"])
    assert next(m for m in constant if m.name == "y/auprc").value is None


def test_same_data_different_objectives_and_real_project1(fixture_data, prediction_plan, exploration_plan):
    from project4.io import file_hash
    request, _ = fixture_data
    root = Path(RuntimeConfig().project1_root)
    before = {str(p): file_hash(p) for p in (root / "src").glob("*.py")}
    def planner(payload):
        # Explicit injected software fixture; production code has no keyword router.
        return exploration_plan if "variation" in payload["scientific_objective"] else prediction_plan
    first = run(request, planner=planner)
    request.scientific_objective = "Explore dominant variation in the training predictors."
    second = run(request, planner=planner)
    assert read(first / "plan.json")["tasks"][-1]["module_id"] == "classification"
    assert read(second / "plan.json")["tasks"][-1]["module_id"] == "project1_eda"
    assert read(second / "state.json")["status"] == "succeeded"
    with np.load(second / "tasks/explore/representation.npz", allow_pickle=False) as out:
        assert out["X"].shape == (28, 2)
        assert out["ids"].tolist() == [f"s{i:02}" for i in range(28)]
    assert (second / "tasks/explore/embedding.png").stat().st_size > 0
    assert any(m["name"] == "explained_variance_ratio_sum" for m in read(second / "metrics.json"))
    assert before == {p: file_hash(p) for p in before}


def test_worker_failure_blocks_dependents(fixture_data, prediction_plan):
    request, path = fixture_data
    table = pd.read_csv(path)
    table.loc[28, "x1"] = np.inf  # Not visible to training-only planner inspection.
    table.to_csv(path, index=False)
    directory = run(request, planner=lambda _: prediction_plan)
    assert read(directory / "state.json")["status"] == "partial"
    assert [r["status"] for r in read(directory / "results.json")] == ["failed", "blocked"]
    assert (directory / "report.md").exists()


def test_worker_timeout(fixture_data, exploration_plan, tmp_path):
    from project4.execution import execute_task
    request, _ = fixture_data
    task = exploration_plan.tasks[0]
    task.resources.wall_seconds = .01  # Force transport timeout before native import/fitting.
    result = execute_task(task, request=request, runtime=RuntimeConfig(), directory=tmp_path / "timed", parents=[])
    assert result.status == "timed_out"


def test_protected_paths_and_symlinks(fixture_data, tmp_path):
    request, _ = fixture_data
    runtime = RuntimeConfig()
    with pytest.raises(ValueError, match="Project4"):
        runtime.output_path(PROJECT_ROOT.parent / "Project_1/outputs/new")
    link = tmp_path / "legacy"
    link.symlink_to(PROJECT_ROOT.parent / "Project_1", target_is_directory=True)
    with pytest.raises(ValueError):
        runtime.output_path(link / "outputs/new")


def test_cli_single_command(fixture_data, tmp_path):
    request, _ = fixture_data
    path = tmp_path / "request.json"
    path.write_text(request.model_dump_json())
    command = [sys.executable, "-B", str(PROJECT_ROOT / "main.py"), "--request", str(path),
               "--plan-file", str(PROJECT_ROOT / "examples/prediction_plan.json")]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Run succeeded:" in completed.stdout


def test_multimodal_prediction_and_current_run_reuse(fixture_data, prediction_plan, exploration_plan, tmp_path):
    from project4.contracts import ModalitySpec
    request, path = fixture_data
    table = pd.read_csv(path)
    array, ids = tmp_path / "second.npz", tmp_path / "second_ids.csv"
    np.savez_compressed(array, X=table[["x2", "x3"]].to_numpy())
    table[["sample_id"]].to_csv(ids, index=False)
    request.dataset.modalities.append(ModalitySpec(name="second", kind="numerical", format="npz",
        path=str(array), ids_path=str(ids)))
    for task in prediction_plan.tasks:
        task.input_modalities = ["table", "second"]
        task.resources.wall_seconds = 30
    eda = exploration_plan.tasks[0]
    eda.input_modalities = ["table", "second"]
    eda.depends_on = ["prepare"]
    eda.resources.wall_seconds = 30
    eda.parameters.method = "svd"
    prediction_plan.tasks.append(eda)
    directory = run(request, planner=lambda _: prediction_plan)
    assert read(directory / "state.json")["status"] == "succeeded"
    with np.load(directory / "tasks/explore/representation.npz", allow_pickle=False) as out:
        assert out["X"].shape == (28, 2)
    native = read(directory / "tasks/explore/native_plan.json")
    assert native["scaling"] == "none"  # Existing train-fit preprocessing consumed directly.
    assert read(directory / "inspection.json")["modalities"][1]["name"] == "second"


def test_openai_structured_boundary_without_network(prediction_plan):
    from types import SimpleNamespace
    from project4.planner import OpenAIPlanner
    from project4.contracts import LLMSettings
    calls = []
    def parse(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_parsed=prediction_plan, id="fixture", model="mock", usage=None)
    client = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    planner = OpenAIPlanner(LLMSettings(reasoning_effort=None), client=client)
    assert planner({"scientific_objective": "Predict outcome"}) == prediction_plan
    assert calls[0]["store"] is False and "reasoning" not in calls[0]
    assert calls[0]["text_format"].__name__ == "AnalysisPlan"


def test_eda_metric_population_is_bounded_sample(fixture_data, exploration_plan):
    request, path = fixture_data
    table = pd.concat([pd.read_csv(path)] * 16, ignore_index=True)
    table["sample_id"] = [f"row{i}" for i in range(len(table))]
    table["patient"] = [f"group{i//2}" for i in range(len(table))]
    table["split"] = ["train"] * 560 + ["validation"] * 80
    table.to_csv(path, index=False)
    directory = run(request, planner=lambda _: exploration_plan)
    assert read(directory / "state.json")["status"] == "succeeded"
    metrics = {m["name"]: m for m in read(directory / "metrics.json")}
    assert metrics["explained_variance_ratio_sum"]["n"] == 560
    assert metrics["reconstruction_mse_sample"]["n"] == 500
