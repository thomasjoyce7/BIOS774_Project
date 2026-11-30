"""Synthetic alignment/partition checks for relocated data preparation."""
import importlib.util
import json
from types import SimpleNamespace
import zipfile
import numpy as np
import pandas as pd
from project4.io import file_hash
from project4.runtime import PROJECT_ROOT


def script():
    spec = importlib.util.spec_from_file_location('submission_preparation', PROJECT_ROOT / 'scripts/data/prepare_final_inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_roco_alignment_and_evaluation_annotations(tmp_path):
    module = script()
    raw = tmp_path / 'raw'; raw.mkdir()
    caches = tmp_path / 'features'; caches.mkdir()
    output = tmp_path / 'prepared'; output.mkdir()
    licenses = []
    for prefix, split in [('train', 'train'), ('valid', 'validation'), ('test', 'test')]:
        ids = [f'{prefix}_1', f'{prefix}_2']
        pd.DataFrame({'ID': ids, 'Caption': ['Heart image', 'Chest image']}).to_csv(raw / f'{prefix}_captions.csv', index=False)
        for suffix in ['concepts', 'concepts_manual']:
            pd.DataFrame({'ID': ids, 'CUIs': ['C001;C002', 'C003']}).to_csv(raw / f'{prefix}_{suffix}.csv', index=False)
        with zipfile.ZipFile(raw / f'{prefix}_images.zip', 'w') as archive:
            for identity in ids:
                archive.writestr(identity + '.jpg', b'archive-identity-fixture')
                licenses.append({'ID': identity, 'PMCID': identity})
        if split != 'test':
            cache = caches / split; cache.mkdir()
            np.savez(cache / 'features.npz', ids=np.array(ids), image=np.ones((2, 3)), text=np.ones((2, 4)))
            meta = {'features_sha256': file_hash(cache / 'features.npz'), 'identity': {'partition': split, 'ids': ids, 'encoders': [{'initialization': 'pretrained', 'tuning': 'frozen'}]}}
            (cache / 'metadata.json').write_text(json.dumps(meta))
    pd.DataFrame(licenses).to_csv(raw / 'license_information.csv', index=False)
    module.prepare_roco(SimpleNamespace(rocov2=raw, frozen_features=caches), output)
    metadata = pd.read_csv(output / 'roco_metadata.csv')
    assert metadata.sample_id.tolist() == ['train_1', 'train_2', 'valid_1', 'valid_2']
    assert not metadata.partition.eq('test').any()
    assert np.load(output / 'roco_image.npy').shape == (4, 3)
    assert pd.read_csv(output / 'roco_concepts.csv').concepts.iloc[0] == 'C001;C002'


def test_mimic_subject_identity_and_partitions(tmp_path):
    module = script()
    from Project2.mimic import preprocess
    raw = tmp_path / 'raw'; raw.mkdir()
    processed = tmp_path / 'processed'; processed.mkdir()
    output = tmp_path / 'prepared'; output.mkdir()
    patients = pd.DataFrame({'subject_id': np.arange(100, 120), 'gender': ['F', 'M'] * 10, 'anchor_age': np.arange(30, 50), 'anchor_year': 2150})
    admissions = pd.DataFrame({'subject_id': patients.subject_id, 'hadm_id': np.arange(200, 220), 'admittime': '2151-01-01', 'dischtime': '2151-01-03', 'admission_type': 'URGENT', 'insurance': 'Public', 'race': 'fixture', 'marital_status': 'SINGLE', 'discharge_location': 'HOME'})
    patients.to_csv(raw / 'patients.csv.gz', index=False)
    admissions.to_csv(raw / 'admissions.csv.gz', index=False)
    frame, meta = preprocess(patients, admissions)
    frame.to_csv(processed / 'patients.csv', index=False)
    (processed / 'metadata.json').write_text(json.dumps(meta))
    module.prepare_mimic(SimpleNamespace(mimic_raw=raw, mimic_processed=processed), output)
    metadata = pd.read_csv(output / 'mimic_metadata.csv')
    assert metadata.sample_id.tolist() == patients.subject_id.tolist()
    assert metadata.subject_id.is_unique
    assert metadata.partition.value_counts().to_dict() == {'train': 14, 'validation': 3, 'test': 3}
    assert set(pd.read_csv(output / 'mimic_patients.csv')) == set(frame) | {'sample_id'}
