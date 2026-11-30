"""Small deterministic checks for data integrity and preparation contracts."""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from Project2.bloodmnist import BloodMNISTDataset, DEFAULT_PATH, load_bloodmnist
from Project2.inspection import inspect_tabular
from Project2.io_utils import file_hash
from Project2.mimic import (ADMISSION_COLUMNS, PATIENT_COLUMNS, download_tables,
                       load_processed, prepare_mimic, preprocess)


def tables():
    patients = pd.DataFrame({'subject_id': [1, 2, 3], 'gender': ['F', 'M', 'F'],
                             'anchor_age': [50, 91, 30], 'anchor_year': [2150, 2150, 2150]})
    admissions = pd.DataFrame([
        [1, 12, '2152-01-01', '2152-01-03', 'URGENT', 'A', 'R', 'M', 'REHAB'],
        [1, 11, '2151-01-01', '2151-01-02', 'ELECTIVE', 'B', 'R', None, 'SNF'],
        [1, 10, '2151-01-01', '2151-01-04', 'EMERGENCY', None, 'R', 'S', 'HOME'],
        [2, 20, '2150-01-01', '2149-12-31', 'URGENT', 'A', 'UNKNOWN', None, None],
        [3, 30, 'invalid', '', 'URGENT', 'A', 'R', 'M', 'HOME'],
    ], columns=ADMISSION_COLUMNS)
    return patients, admissions


def test_earliest_tie_missingness_and_no_identifiers():
    p, a = tables()
    frame, metadata = preprocess(p, a)
    assert frame.shape == (2, 8)
    assert frame.loc[0, 'age_at_admission'] == 51
    assert frame.loc[0, 'length_of_stay_days'] == 3
    assert frame.loc[0, 'admission_type'] == 'EMERGENCY'
    assert pd.isna(frame.loc[0, 'insurance'])
    assert pd.isna(frame.loc[1, 'length_of_stay_days'])
    assert frame.loc[1, 'race'] == 'UNKNOWN'
    assert frame.loc[0, 'discharge_location'] == 'HOME'
    assert pd.isna(frame.loc[1, 'discharge_location'])
    assert not {'subject_id', 'hadm_id'} & set(frame.columns)
    assert all(str(frame[c].dtype) == 'category' for c in ['gender', 'race', 'insurance', 'discharge_location'])
    audit = metadata['data_quality']
    assert audit['negative_length_of_stay'] == 1
    assert audit['invalid_admittime'] == 1
    assert audit['patients_without_usable_admission'] == 1
    assert audit['anchor_age_91_selected'] == 1
    assert inspect_tabular(frame, metadata)['missing_cells'] == 4
    shuffled, _ = preprocess(p.sample(frac=1, random_state=2), a.sample(frac=1, random_state=2))
    pd.testing.assert_frame_equal(frame, shuffled)


def test_duplicate_and_orphan_ids_rejected():
    p, a = tables()
    with pytest.raises(ValueError, match='Duplicate'):
        preprocess(pd.concat([p, p.iloc[:1]]), a)
    a.loc[0, 'subject_id'] = 99
    with pytest.raises(ValueError, match='absent'):
        preprocess(p, a)


def test_invalid_anchor_becomes_missing():
    p, a = tables()
    p['anchor_age'] = p['anchor_age'].astype(float)
    p.loc[0, 'anchor_age'] = np.inf
    frame, metadata = preprocess(p, a)
    assert pd.isna(frame.loc[0, 'age_at_admission'])
    assert metadata['data_quality']['invalid_anchor_age'] == 1


def test_cache_and_processed_roundtrip(tmp_path):
    p, a = tables()
    raw = tmp_path / 'raw'
    raw.mkdir()
    p.to_csv(raw / 'patients.csv.gz', index=False)
    a.to_csv(raw / 'admissions.csv.gz', index=False)
    with patch('Project2.mimic.urlopen', side_effect=AssertionError('Cache must avoid network')):
        frame, metadata = prepare_mimic(raw, tmp_path / 'processed')
    restored = load_processed(tmp_path / 'processed/patients.csv', metadata)
    pd.testing.assert_frame_equal(frame, restored, check_dtype=False)
    assert all(len(s['sha256']) == 64 for s in metadata['sources'].values())
    assert json.loads((tmp_path / 'processed/metadata.json').read_text())['n_patients'] == 2


def test_download_failure_once_and_partial_cleanup(tmp_path):
    with patch('Project2.mimic.urlopen', side_effect=OSError('network unavailable')) as request:
        with pytest.raises(RuntimeError, match='No retries'):
            download_tables(tmp_path)
    assert request.call_count == 1
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileNotFoundError, match='Missing cached'):
        download_tables(tmp_path, download=False)


def test_atomic_download_and_invalid_response(tmp_path):
    import io
    import gzip
    p, a = tables()
    payloads = [io.BytesIO(gzip.compress(t.to_csv(index=False).encode())) for t in (p, a)]
    with patch('Project2.mimic.urlopen', side_effect=payloads) as request:
        paths = download_tables(tmp_path)
    assert request.call_count == 2
    assert set(paths) == {'patients.csv.gz', 'admissions.csv.gz'}
    bad = tmp_path / 'bad'
    with patch('Project2.mimic.urlopen', return_value=io.BytesIO(b'<html>error</html>')):
        with pytest.raises(RuntimeError):
            download_tables(bad)
    assert not list(bad.iterdir())


def test_blood_splits_and_tensor_ranges(tmp_path):
    path = tmp_path / 'tiny.npz'
    data = {}
    for i, split in enumerate(['train', 'val', 'test']):
        data[f'{split}_images'] = np.full((3, 28, 28, 3), 255 if i == 0 else i, dtype=np.uint8)
        data[f'{split}_labels'] = np.array([[0], [1], [7]])
    np.savez(path, **data)
    for i, split in enumerate(['train', 'val', 'test']):
        images, labels = load_bloodmnist(path, split=split)
        assert images[0, 0, 0, 0] == (255 if i == 0 else i)
        assert labels.tolist() == [0, 1, 7]
    import torch
    from torch.utils.data import DataLoader
    vae = BloodMNISTDataset(path)
    gan = BloodMNISTDataset(path, normalization='gan')
    batch, labels = next(iter(DataLoader(vae, batch_size=2, shuffle=False, num_workers=0)))
    assert batch.shape == (2, 3, 28, 28) and batch.dtype == torch.float32
    assert batch.min() == batch.max() == 1
    assert gan[0][0].min() == gan[0][0].max() == 1
    low = BloodMNISTDataset(path, split='val', normalization='gan')[0][0]
    assert torch.allclose(low, torch.full_like(low, 2 / 255 - 1))
    assert vae.images.dtype == np.uint8
    with pytest.raises(ValueError, match='split'):
        load_bloodmnist(path, split='invalid')
    np.savez(tmp_path / 'generic.npz', X=data['train_images'])
    with pytest.raises(ValueError, match='requires'):
        load_bloodmnist(tmp_path / 'generic.npz')


def test_existing_archive_matches_recorded_fingerprint():
    # Published Phase 1 provenance is retained locally; no neighboring code/data imports.
    if not DEFAULT_PATH.is_file():
        pytest.skip("External BloodMNIST archive is excluded from this repository")
    assert file_hash(DEFAULT_PATH) == '062023e186f537e26b3c21ea3b2614ddfc475e8a14825dfd20663bbb7e37bddc'
    expected = {'train': 11959, 'val': 1712, 'test': 3421}
    with np.load(DEFAULT_PATH, allow_pickle=False) as archive:
        for split, count in expected.items():
            images, labels = load_bloodmnist(split=split)
            assert len(images) == count
            assert np.array_equal(images, archive[f'{split}_images'])
            assert np.array_equal(labels, archive[f'{split}_labels'].reshape(-1))


def test_unsupported_objective_fails_before_preparation():
    result = subprocess.run([sys.executable, 'main.py', '--dataset', 'bloodmnist', '--objective', 'imputation'],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert 'imputation supports only' in result.stderr
