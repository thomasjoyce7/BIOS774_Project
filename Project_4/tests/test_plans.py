import pytest
from project4.loading import LoaderRegistry
from project4.inspection import inspect_dataset
from project4.registry import CapabilityRegistry, validate_plan
from project4.runtime import RuntimeConfig


@pytest.mark.parametrize("change", ["unknown", "cycle", "missing", "wrong_input", "owner", "budget", "duplicate", "bad_method"])
def test_invalid_plans(fixture_data, prediction_plan, change):
    request, _ = fixture_data
    profile = inspect_dataset(LoaderRegistry().load(request.dataset, 42))
    first, last = prediction_plan.tasks
    if change == "unknown": last.module_id = "project3"
    if change == "cycle": first.depends_on = [last.task_id]
    if change == "missing": last.depends_on = ["no_such_task"]
    if change == "wrong_input": last.input_modalities = ["no_such_modality"]
    if change == "owner": last.decision_owner = "specialist"
    if change == "budget": last.resources.memory_mb = request.resources.memory_mb + 1
    if change == "duplicate": last.task_id = first.task_id
    if change == "bad_method": last.parameters.method = "pca"
    with pytest.raises(ValueError):
        validate_plan(prediction_plan, CapabilityRegistry(RuntimeConfig()), profile, request)


def test_out_of_order_dependencies_sorted(fixture_data, prediction_plan):
    request, _ = fixture_data
    profile = inspect_dataset(LoaderRegistry().load(request.dataset, 42))
    prediction_plan.tasks.reverse()
    order = validate_plan(prediction_plan, CapabilityRegistry(RuntimeConfig()), profile, request)
    assert [t.task_id for t in order] == ["prepare", "predict"]


def test_classification_requires_matching_preprocessing(fixture_data, prediction_plan):
    request, _ = fixture_data
    profile = inspect_dataset(LoaderRegistry().load(request.dataset, 42))
    prediction_plan.tasks[-1].depends_on = []
    with pytest.raises(ValueError, match="preprocessing dependency"):
        validate_plan(prediction_plan, CapabilityRegistry(RuntimeConfig()), profile, request)


def test_historical_inputs_opt_in(fixture_data, prediction_plan):
    request, _ = fixture_data
    request.dataset.modalities[0].stage = "historical"
    profile = inspect_dataset(LoaderRegistry().load(request.dataset, 42))
    assert CapabilityRegistry(RuntimeConfig()).compatible(profile, request) == []
    request.allow_historical_inputs = True
    assert validate_plan(prediction_plan, CapabilityRegistry(RuntimeConfig()), profile, request)
