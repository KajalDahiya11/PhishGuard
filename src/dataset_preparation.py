from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import combine_subject_body, strip_html

RAW_DIR = ROOT_DIR / 'data' / 'raw'
PROCESSED_DIR = ROOT_DIR / 'data' / 'processed'
CEAS_DATASET_PATH = RAW_DIR / 'CEAS_08.csv'
PHISHING_DATASET_PATH = RAW_DIR / 'phishing_legit_dataset_KD_10000.csv'
METADATA_PATH = RAW_DIR / 'dataset_metadata.json'

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CEAS_LABEL_MAP = {0: 'legitimate', 1: 'spam'}
PHISHING_LABEL_MAP = {0: 'legitimate', 1: 'phishing'}


def load_ceas_dataset(dataset_path: str | Path = CEAS_DATASET_PATH) -> pd.DataFrame:
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(
            f'CEAS dataset not found at {path}. Put the Kaggle file at {CEAS_DATASET_PATH}.'
        )

    required_columns = {'subject', 'body', 'label'}
    available_columns = set(pd.read_csv(path, nrows=0).columns)
    missing_columns = required_columns - available_columns
    if missing_columns:
        raise ValueError(f'CEAS dataset is missing required columns: {sorted(missing_columns)}')

    df = pd.read_csv(path, usecols=sorted(required_columns))
    df = df.dropna(subset=['body', 'label']).copy()
    df['subject'] = df['subject'].fillna('').astype(str).map(strip_html)
    df['body'] = df['body'].astype(str).map(strip_html)

    numeric_labels = pd.to_numeric(df['label'], errors='coerce')
    if numeric_labels.isna().any():
        invalid_labels = sorted(df.loc[numeric_labels.isna(), 'label'].astype(str).unique())
        raise ValueError(f'CEAS dataset contains non-numeric labels: {invalid_labels}')

    unsupported_labels = sorted(set(numeric_labels.unique()) - set(CEAS_LABEL_MAP))
    if unsupported_labels:
        raise ValueError(f'CEAS dataset contains unsupported labels: {unsupported_labels}')

    df['label'] = numeric_labels.astype(int).map(CEAS_LABEL_MAP)
    df['source'] = 'CEAS_08'
    df['synthetic'] = False
    df['combined_text'] = df.apply(
        lambda row: combine_subject_body(row['subject'], row['body']),
        axis=1,
    )
    df = df[df['combined_text'].str.len() > 0]
    df = df.drop_duplicates(subset=['combined_text']).reset_index(drop=True)

    labels = set(df['label'])
    if labels != set(CEAS_LABEL_MAP.values()):
        raise ValueError(
            'CEAS dataset must contain both label classes: legitimate and spam.'
        )
    return df


def load_phishing_legit_dataset(
    dataset_path: str | Path = PHISHING_DATASET_PATH,
) -> pd.DataFrame:
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Phishing dataset not found at {path}. Put the supplied file at {PHISHING_DATASET_PATH}.'
        )

    available_columns = set(pd.read_csv(path, nrows=0).columns)
    required_columns = {'text', 'label'}
    missing_columns = required_columns - available_columns
    if missing_columns:
        raise ValueError(f'Phishing dataset is missing required columns: {sorted(missing_columns)}')

    use_columns = ['text', 'label']
    if 'phishing_type' in available_columns:
        use_columns.append('phishing_type')
    source = pd.read_csv(path, usecols=use_columns)
    source = source.dropna(subset=['text', 'label']).copy()
    text = source['text'].astype(str).map(strip_html)

    numeric_labels = pd.to_numeric(source['label'], errors='coerce')
    if numeric_labels.isna().any():
        invalid_labels = sorted(source.loc[numeric_labels.isna(), 'label'].astype(str).unique())
        raise ValueError(f'Phishing dataset contains non-numeric labels: {invalid_labels}')

    unsupported_labels = sorted(set(numeric_labels.unique()) - set(PHISHING_LABEL_MAP))
    if unsupported_labels:
        raise ValueError(f'Phishing dataset contains unsupported labels: {unsupported_labels}')

    labels = numeric_labels.astype(int).map(PHISHING_LABEL_MAP)
    if 'phishing_type' in source:
        phishing_types = source['phishing_type'].fillna('').astype(str).str.strip().str.lower()
        inconsistent = (
            (labels.eq('legitimate') & phishing_types.ne('legitimate'))
            | (labels.eq('phishing') & phishing_types.eq('legitimate'))
        )
        if inconsistent.any():
            raise ValueError('Phishing dataset labels conflict with its phishing_type column.')

    df = pd.DataFrame({
        'subject': '',
        'body': text,
        'label': labels,
    })
    df['source'] = path.stem
    df['synthetic'] = False
    df['combined_text'] = df.apply(
        lambda row: combine_subject_body(row['subject'], row['body']),
        axis=1,
    )
    df = df[df['combined_text'].str.len() > 0]

    conflicting_duplicates = df.groupby('combined_text')['label'].nunique().gt(1)
    if conflicting_duplicates.any():
        raise ValueError('Phishing dataset contains identical emails with conflicting labels.')

    df = df.drop_duplicates(subset=['combined_text']).reset_index(drop=True)
    if set(df['label']) != set(PHISHING_LABEL_MAP.values()):
        raise ValueError('Phishing dataset must contain both legitimate and phishing labels.')
    return df


def prepare_dataset(
    dataset_path: str | Path = CEAS_DATASET_PATH,
    phishing_dataset_path: str | Path | None = PHISHING_DATASET_PATH,
) -> pd.DataFrame:
    source_datasets = [load_ceas_dataset(dataset_path)]
    label_mappings = {
        Path(dataset_path).name: {str(key): value for key, value in CEAS_LABEL_MAP.items()},
    }
    if phishing_dataset_path is not None:
        source_datasets.append(load_phishing_legit_dataset(phishing_dataset_path))
        label_mappings[Path(phishing_dataset_path).name] = {
            str(key): value for key, value in PHISHING_LABEL_MAP.items()
        }

    df = pd.concat(source_datasets, ignore_index=True)
    conflicting_duplicates = df.groupby('combined_text')['label'].nunique().gt(1)
    if conflicting_duplicates.any():
        raise ValueError('Source datasets contain identical emails with conflicting labels.')
    df = df.drop_duplicates(subset=['combined_text']).reset_index(drop=True)

    required_labels = {'legitimate', 'spam'}
    if phishing_dataset_path is not None:
        required_labels.add('phishing')
    if not required_labels.issubset(set(df['label'])):
        raise ValueError(f'Combined dataset must contain these labels: {sorted(required_labels)}')

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    final_path = PROCESSED_DIR / 'final_dataset.csv'
    df.to_csv(final_path, index=False)

    metadata = {
        'source': 'Combined CEAS spam data and phishing/legitimate dataset provided for this project',
        'files': [Path(dataset_path).name]
        + ([Path(phishing_dataset_path).name] if phishing_dataset_path is not None else []),
        'rows': len(df),
        'label_mappings': label_mappings,
        'label_counts': {
            label: int(count) for label, count in df['label'].value_counts().items()
        },
        'source_counts': {
            source: int(count) for source, count in df['source'].value_counts().items()
        },
        'note': 'CEAS labels 0/1 map to legitimate/spam; the supplied phishing dataset labels 0/1 map to legitimate/phishing.',
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return df


if __name__ == '__main__':
    dataset = prepare_dataset()
    print(f'Prepared {len(dataset)} CEAS emails with labels: {dataset["label"].value_counts().to_dict()}')
