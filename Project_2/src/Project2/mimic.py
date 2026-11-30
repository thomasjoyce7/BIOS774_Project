"""Version-pinned, cached MIMIC-IV demo preparation; no learned transforms."""
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .io_utils import file_hash, save_json

BASE_URL = 'https://physionet.org/files/mimic-iv-demo/2.2/hosp/'
CONTINUOUS = ['age_at_admission', 'length_of_stay_days']
CATEGORICAL = ['gender', 'admission_type', 'insurance', 'race', 'marital_status', 'discharge_location']
PATIENT_COLUMNS = ['subject_id', 'gender', 'anchor_age', 'anchor_year']
ADMISSION_COLUMNS = ['subject_id', 'hadm_id', 'admittime', 'dischtime', *CATEGORICAL[1:]]


def read_table(path, required):
    # Only empty CSV fields represent missingness; preserve literal category labels.
    frame = pd.read_csv(path, keep_default_na=False, na_values=[''])
    missing = set(required) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f'{Path(path).name}: empty table or missing columns {sorted(missing)}')
    return frame


def download_tables(raw_dir, *, download=True):
    """One bounded request per missing file, atomic cache writes, no retry loop."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, columns in [('patients.csv.gz', PATIENT_COLUMNS),
                          ('admissions.csv.gz', ADMISSION_COLUMNS)]:
        path = raw_dir / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f'Missing cached {path}; see docs/DOWNLOADS.md.')
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=raw_dir, suffix='.csv.gz', delete=False) as out:
                    temporary = Path(out.name)
                    with urlopen(BASE_URL + name, timeout=30) as response:
                        shutil.copyfileobj(response, out)
                read_table(temporary, columns)
                temporary.replace(path)
            except Exception as error:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    f'Download/validation failed for {BASE_URL + name} ({type(error).__name__}). '
                    f'No retries performed. Download both files on a networked computer and copy '
                    f'them to {raw_dir}; see docs/DOWNLOADS.md.'
                ) from error
        read_table(path, columns)  # Reject a corrupt cache rather than silently redownload.
        paths[name] = path
    return paths


def preprocess(patients, admissions):
    """Return eight patient-level features plus an explicit data-quality audit."""
    patients, admissions = patients.copy(), admissions.copy()
    for frame, required in [(patients, PATIENT_COLUMNS), (admissions, ADMISSION_COLUMNS)]:
        if frame.empty or not set(required).issubset(frame.columns):
            raise ValueError('Empty input or missing required MIMIC columns.')
    for frame, column in [(patients, 'subject_id'), (admissions, 'subject_id'), (admissions, 'hadm_id')]:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
        if frame[column].isna().any() or (frame[column] % 1 != 0).any():
            raise ValueError(f'{column} must be nonmissing integer identifiers.')
    if patients.subject_id.duplicated().any() or admissions.hadm_id.duplicated().any():
        raise ValueError('Duplicate patient or admission identifiers.')
    if not admissions.subject_id.isin(patients.subject_id).all():
        raise ValueError('Admission references a patient absent from patients.csv.gz.')
    quality = {}
    for column in ['admittime', 'dischtime']:
        parsed = pd.to_datetime(admissions[column], errors='coerce')
        quality[f'invalid_{column}'] = int((admissions[column].notna() & parsed.isna()).sum())
        admissions[column] = parsed
    quality['admissions_without_usable_admittime'] = int(admissions.admittime.isna().sum())
    eligible = admissions.dropna(subset=['admittime'])
    first = eligible.sort_values(['subject_id', 'admittime', 'hadm_id'], kind='mergesort').drop_duplicates('subject_id')
    merged = patients.merge(first[ADMISSION_COLUMNS], on='subject_id', how='inner', validate='one_to_one')
    merged = merged.sort_values('subject_id').reset_index(drop=True)
    if merged.empty:
        raise ValueError('No patients have a usable admission timestamp.')
    quality['patients_without_usable_admission'] = int(len(patients) - len(merged))
    age_values = {}
    for column in ['anchor_age', 'anchor_year']:
        numeric = pd.to_numeric(merged[column], errors='coerce')
        invalid = merged[column].notna() & (~np.isfinite(numeric) | (numeric % 1 != 0))
        if column == 'anchor_age':
            invalid |= numeric < 0
        quality[f'invalid_{column}'] = int(invalid.sum())
        age_values[column] = numeric.mask(invalid)
    age = age_values['anchor_age'] + merged.admittime.dt.year - age_values['anchor_year']
    los = (merged.dischtime - merged.admittime).dt.total_seconds() / 86400
    quality['negative_age'] = int((age < 0).sum())
    quality['negative_length_of_stay'] = int((los < 0).sum())
    quality['anchor_age_91_selected'] = int((age_values['anchor_age'] == 91).sum())
    features = pd.DataFrame({'age_at_admission': age.mask(age < 0),
                             'length_of_stay_days': los.mask(los < 0)})
    for column in CATEGORICAL:
        features[column] = merged[column].astype('string').replace('', pd.NA).astype('category')
    features = features[['age_at_admission', *CATEGORICAL, 'length_of_stay_days']]
    metadata = {
        'dataset': 'MIMIC-IV Clinical Database Demo', 'version': '2.2',
        'source_page': 'https://physionet.org/content/mimic-iv-demo/2.2/hosp/',
        'raw_patients': len(patients), 'raw_admissions': len(admissions), 'n_patients': len(features),
        'feature_types': {c: 'continuous' if c in CONTINUOUS else 'categorical' for c in features},
        'units': {'age_at_admission': 'approximate years', 'length_of_stay_days': 'days'},
        'selection': 'Earliest usable admittime per subject_id; smallest numeric hadm_id breaks ties; rows ordered by subject_id.',
        'age_formula': 'anchor_age + year(admittime) - anchor_year',
        'age_caveat': 'Year resolution only; anchor_age 91 represents patients over 89, not their exact age.',
        'length_of_stay_formula': '(dischtime - admittime).total_seconds() / 86400',
        'missingness_policy': 'Preserve empty fields; unparseable dates, invalid numeric anchors, negative age/LOS become missing and are counted. Unknown category strings are retained.',
        'excluded_features': ['subject_id', 'hadm_id', 'anchor_year', 'admittime', 'dischtime'],
        'transformations': 'No encoding, scaling, imputation, category pooling, or train/test fitting.',
        'data_quality': quality,
        'limitations': ['Small demo: substantial overfitting risk; prefer compact regularized models.',
                        'Earliest available admission is not necessarily the first lifetime admission.',
                        'No synthetic-data privacy guarantee; nearest neighbors alone cannot establish privacy.'],
    }
    return features.reset_index(drop=True), metadata


def load_processed(path, metadata):
    """Restore declared categorical types when reading the processed CSV."""
    frame = pd.read_csv(path, keep_default_na=False, na_values=[''])
    for column, kind in metadata['feature_types'].items():
        frame[column] = frame[column].astype('string').astype('category') if kind == 'categorical' else pd.to_numeric(frame[column], errors='raise')
    return frame


def prepare_mimic(raw_dir, processed_dir, *, download=True):
    paths = download_tables(raw_dir, download=download)
    frame, metadata = preprocess(read_table(paths['patients.csv.gz'], PATIENT_COLUMNS),
                                 read_table(paths['admissions.csv.gz'], ADMISSION_COLUMNS))
    metadata['sources'] = {name: {'url': BASE_URL + name, 'sha256': file_hash(path),
                                 'bytes': path.stat().st_size} for name, path in paths.items()}
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed_dir / 'patients.csv', index=False)
    save_json(processed_dir / 'metadata.json', metadata)
    return frame, metadata
