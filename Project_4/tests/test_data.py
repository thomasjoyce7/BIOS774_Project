import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from project4.contracts import DatasetSpec, ModalitySpec
from project4.loading import LoaderRegistry
from project4.inspection import inspect_dataset


def test_roles_and_specs(fixture_data):
    request, _ = fixture_data
    raw = request.dataset.model_dump()
    raw["modalities"][0]["feature_columns"].append("y")
    with pytest.raises(ValidationError, match="overlap"):
        DatasetSpec.model_validate(raw)
    with pytest.raises(ValidationError, match="IDs CSV"):
        ModalitySpec(name="array", kind="numerical", format="npy", path="x.npy")


def test_inspection_and_sealed_test_outcomes(fixture_data):
    request, path = fixture_data
    table = pd.read_csv(path)
    # Test targets deliberately invalid strings: they must not be parsed/validated.
    table.loc[36:, "split"] = "test"
    table["y"] = table.y.astype(object)
    table.loc[36:, "y"] = "SEALED_OUTCOME"
    table.to_csv(path, index=False)
    data = LoaderRegistry().load(request.dataset, request.seed)
    profile = inspect_dataset(data)
    assert profile.modalities[0].training_missing_values == 2
    assert profile.modalities[0].training_infinite_values == 0
    assert profile.grouping["cross_split_overlap"] is False
    assert profile.batch["training_levels"] == 2
    assert len(data.targets) == 36 and not data.targets.isin(["SEALED_OUTCOME"]).any().any()
    assert profile.training_target_summary["y"] == {"positive": 14, "negative": 14}


def test_multimodal_join_and_mismatch(fixture_data, tmp_path):
    request, _ = fixture_data
    data = LoaderRegistry().load(request.dataset, 42)
    ids = data.metadata.index[::-1]
    mapping = tmp_path / "ids.csv"
    pd.DataFrame({"sample_id": ids}).to_csv(mapping, index=False)
    array = tmp_path / "array.npy"
    np.save(array, np.asarray([[int(i[1:]), 1] for i in ids], dtype=float))
    modality = ModalitySpec(name="signal", kind="numerical", format="npy", path=str(array), ids_path=str(mapping))
    request.dataset.modalities.append(modality)
    aligned = LoaderRegistry().load(request.dataset, 42)
    assert aligned.features["signal"].loc["s00", "feature_0"] == 0
    assert len(inspect_dataset(aligned).modalities) == 2
    pd.DataFrame({"sample_id": ["missing"] + list(ids[1:])}).to_csv(mapping, index=False)
    with pytest.raises(ValueError, match="pairing mismatch"):
        LoaderRegistry().load(request.dataset, 42)


def test_duplicate_and_group_split_rejected(fixture_data):
    request, path = fixture_data
    table = pd.read_csv(path)
    table.loc[0, "sample_id"] = table.loc[1, "sample_id"]
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate IDs"):
        LoaderRegistry().load(request.dataset, 42)
    table.loc[0, "sample_id"] = "s00"
    table.loc[28, "patient"] = table.loc[0, "patient"]
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="multiple splits"):
        LoaderRegistry().load(request.dataset, 42)


def test_generated_group_split(fixture_data):
    request, _ = fixture_data
    request.dataset.split_column = None
    data = LoaderRegistry().load(request.dataset, 42)
    train = set(data.metadata.loc[data.splits.eq("train"), "patient"])
    valid = set(data.metadata.loc[data.splits.eq("validation"), "patient"])
    assert train.isdisjoint(valid)


def test_categorical_inspection_exposes_only_conditional_eda(fixture_data):
    from project4.registry import CapabilityRegistry
    from project4.runtime import RuntimeConfig
    request, path = fixture_data
    table = pd.read_csv(path)
    table["x1"] = "category"
    table.to_csv(path, index=False)
    profile = inspect_dataset(LoaderRegistry().load(request.dataset, 42))
    assert profile.modalities[0].categorical_features == 1
    capabilities=CapabilityRegistry(RuntimeConfig()).compatible(profile, request)
    # Mixed tables expose EDA conditionally through train-fitted preprocessing.
    # validate_plan still rejects direct categorical input (covered by Phase 10 tests).
    assert 'preprocessing' in {c.module_id for c in capabilities}
    assert 'project1_eda' in {c.module_id for c in capabilities}


def test_unknown_loader_and_modality(fixture_data):
    request, _ = fixture_data
    request.dataset.loader_id = "future_loader"
    with pytest.raises(ValueError, match="Unsupported loader"):
        LoaderRegistry().load(request.dataset, 42)
    request.dataset.loader_id = "aligned_numeric"
    request.dataset.modalities[0].kind = "image"
    with pytest.raises(ValueError, match="No Phase 1 loader"):
        LoaderRegistry().load(request.dataset, 42)
