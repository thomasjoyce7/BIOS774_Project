from pathlib import Path
import json
from uuid import uuid4
import pytest
from project4.contracts import AnalysisRequest
from project4.runtime import PROJECT_ROOT, RuntimeConfig, resolve_request_paths


def pytest_configure(config):
    if config.option.basetemp is None:
        config.option.basetemp = str(PROJECT_ROOT / "outputs" / ("tests-" + uuid4().hex[:8]))
    Path(config.option.basetemp).resolve().parent.mkdir(parents=True, exist_ok=True)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        monkeypatch.setenv(name, "1")


@pytest.fixture
def fixture_data(tmp_path):
    # Test basetemp is explicitly placed under Project4/outputs in documented commands.
    source = PROJECT_ROOT / "examples/data/synthetic.csv"
    path = tmp_path / "data.csv"
    path.write_bytes(source.read_bytes())
    raw = json.loads((PROJECT_ROOT / "examples/prediction_request.json").read_text())
    raw["dataset"]["metadata_path"] = str(path)
    raw["dataset"]["modalities"][0]["path"] = str(path)
    raw["output_root"] = str(tmp_path / "runs")
    request = AnalysisRequest.model_validate(raw)
    return resolve_request_paths(request, tmp_path, RuntimeConfig()), path


@pytest.fixture
def prediction_plan():
    from project4.contracts import AnalysisPlan
    return AnalysisPlan.model_validate_json((PROJECT_ROOT / "examples/prediction_plan.json").read_text())


@pytest.fixture
def exploration_plan():
    from project4.contracts import AnalysisPlan
    return AnalysisPlan.model_validate_json((PROJECT_ROOT / "examples/exploration_plan.json").read_text())
