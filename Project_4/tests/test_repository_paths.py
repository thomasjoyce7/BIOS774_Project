"""Portable submission paths and final configurations; no datasets or APIs."""
import json
from pathlib import Path
import pytest
from project4.contracts import AnalysisRequest
from project4.runtime import PROJECT_ROOT, RuntimeConfig, resolve_request_paths


def test_all_specialist_roots_are_inside_submission():
    runtime = RuntimeConfig()
    for i, entry in [(1, 'src/planning.py'), (2, 'src/Project2/integration.py'), (3, 'src/project3/integration.py')]:
        root = Path(getattr(runtime, f'project{i}_root'))
        assert root == PROJECT_ROOT.parent / f'Project_{i}'
        assert (root / entry).is_file()


def test_external_data_variable_expands(fixture_data, tmp_path, monkeypatch):
    request, _ = fixture_data
    monkeypatch.setenv('BIOS774_DATA_ROOT', str(tmp_path))
    request.dataset.metadata_path = '${BIOS774_DATA_ROOT}/metadata.csv'
    request.dataset.modalities[0].path = '${BIOS774_DATA_ROOT}/table.csv'
    resolved = resolve_request_paths(request, PROJECT_ROOT, RuntimeConfig())
    assert resolved.dataset.metadata_path == str(tmp_path / 'metadata.csv')
    assert resolved.dataset.modalities[0].path == str(tmp_path / 'table.csv')


def test_unset_data_variable_fails_explicitly(fixture_data, monkeypatch):
    request, _ = fixture_data
    monkeypatch.delenv('BIOS774_DATA_ROOT', raising=False)
    request.dataset.metadata_path = '${BIOS774_DATA_ROOT}/metadata.csv'
    with pytest.raises(ValueError, match='Unset environment variable'):
        resolve_request_paths(request, PROJECT_ROOT, RuntimeConfig())


@pytest.mark.parametrize('name', ['ptbxl', 'rocov2', 'mimic'])
def test_final_templates_preserve_centralized_mode(name, tmp_path, monkeypatch):
    monkeypatch.setenv('BIOS774_DATA_ROOT', str(tmp_path))
    path = PROJECT_ROOT / 'configs/final' / f'{name}_request.json'
    request = AnalysisRequest.model_validate(json.loads(path.read_text()))
    resolved = resolve_request_paths(request, path.parent, RuntimeConfig())
    assert resolved.orchestration.mode == 'centralized'
    assert all(resolved.orchestration.specialist_planners.values())
    assert Path(resolved.dataset.metadata_path).is_relative_to(tmp_path)
    assert Path(resolved.output_root).is_relative_to(PROJECT_ROOT / 'outputs')
