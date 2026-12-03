import json

import pandas as pd
import pytest

from src.classifier import EmailClassifier
from src import dataset_preparation
from src.dataset_preparation import load_ceas_dataset, load_phishing_legit_dataset


def test_load_ceas_dataset_maps_binary_labels(tmp_path):
    source = tmp_path / 'CEAS_08.csv'
    pd.DataFrame([
        {'subject': 'Team meeting', 'body': 'Review the team meeting notes.', 'label': 0},
        {'subject': 'Claim a prize', 'body': 'Claim your prize from this offer.', 'label': 1},
        {'subject': None, 'body': 'Please review the project schedule.', 'label': 0},
        {'subject': 'Limited offer', 'body': 'Click now for a limited offer.', 'label': 1},
    ]).to_csv(source, index=False)

    dataset = load_ceas_dataset(source)

    assert dataset['label'].value_counts().to_dict() == {'legitimate': 2, 'spam': 2}
    assert dataset['subject'].isna().sum() == 0
    assert set(dataset['source']) == {'CEAS_08'}
    assert not dataset['synthetic'].any()


def test_load_ceas_dataset_rejects_unknown_labels(tmp_path):
    source = tmp_path / 'CEAS_08.csv'
    pd.DataFrame([
        {'subject': 'Known', 'body': 'Text', 'label': 0},
        {'subject': 'Unknown', 'body': 'Text', 'label': 2},
    ]).to_csv(source, index=False)

    with pytest.raises(ValueError, match='unsupported labels'):
        load_ceas_dataset(source)


def test_prepare_dataset_writes_only_the_ceas_processed_copy(tmp_path, monkeypatch):
    source = tmp_path / 'CEAS_08.csv'
    pd.DataFrame([
        {'subject': 'Team meeting', 'body': 'Review the team meeting notes.', 'label': 0},
        {'subject': 'Claim a prize', 'body': 'Claim your prize from this offer.', 'label': 1},
    ]).to_csv(source, index=False)
    processed_dir = tmp_path / 'processed'
    metadata_path = tmp_path / 'dataset_metadata.json'
    monkeypatch.setattr(dataset_preparation, 'PROCESSED_DIR', processed_dir)
    monkeypatch.setattr(dataset_preparation, 'METADATA_PATH', metadata_path)

    dataset = dataset_preparation.prepare_dataset(source, phishing_dataset_path=None)

    assert len(dataset) == 2
    assert (processed_dir / 'final_dataset.csv').is_file()
    assert not (processed_dir / 'cleaned_email_dataset.csv').exists()
    assert metadata_path.is_file()


def test_load_phishing_dataset_maps_labels_and_checks_type_consistency(tmp_path):
    source = tmp_path / 'phishing_legit_dataset.csv'
    pd.DataFrame([
        {'text': 'A normal team update.', 'label': 0, 'phishing_type': 'legitimate'},
        {'text': 'Verify your password now.', 'label': 1, 'phishing_type': 'credential_harvesting'},
        {'text': 'Send money to claim a refund.', 'label': 1, 'phishing_type': 'financial_scam'},
    ]).to_csv(source, index=False)

    dataset = load_phishing_legit_dataset(source)

    assert dataset['label'].value_counts().to_dict() == {'phishing': 2, 'legitimate': 1}
    assert set(dataset['source']) == {'phishing_legit_dataset'}
    assert not dataset['synthetic'].any()


def test_load_phishing_dataset_rejects_label_type_conflicts(tmp_path):
    source = tmp_path / 'phishing_legit_dataset.csv'
    pd.DataFrame([
        {'text': 'This is marked as a conflict.', 'label': 1, 'phishing_type': 'legitimate'},
        {'text': 'A normal team update.', 'label': 0, 'phishing_type': 'legitimate'},
    ]).to_csv(source, index=False)

    with pytest.raises(ValueError, match='conflict with its phishing_type'):
        load_phishing_legit_dataset(source)


def test_prepare_dataset_combines_ceas_and_phishing_sources(tmp_path, monkeypatch):
    ceas_source = tmp_path / 'CEAS_08.csv'
    phishing_source = tmp_path / 'phishing_legit_dataset.csv'
    pd.DataFrame([
        {'subject': 'Team schedule', 'body': 'Review the team schedule.', 'label': 0},
        {'subject': 'Prize offer', 'body': 'Claim a cash prize now.', 'label': 1},
    ]).to_csv(ceas_source, index=False)
    pd.DataFrame([
        {'text': 'A normal team update.', 'label': 0, 'phishing_type': 'legitimate'},
        {'text': 'Verify your password now.', 'label': 1, 'phishing_type': 'credential_harvesting'},
    ]).to_csv(phishing_source, index=False)
    processed_dir = tmp_path / 'processed'
    metadata_path = tmp_path / 'dataset_metadata.json'
    monkeypatch.setattr(dataset_preparation, 'PROCESSED_DIR', processed_dir)
    monkeypatch.setattr(dataset_preparation, 'METADATA_PATH', metadata_path)

    dataset = dataset_preparation.prepare_dataset(ceas_source, phishing_source)
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))

    assert set(dataset['label']) == {'legitimate', 'spam', 'phishing'}
    assert dataset['label'].value_counts().to_dict() == {
        'legitimate': 2,
        'spam': 1,
        'phishing': 1,
    }
    assert set(metadata['label_counts']) == {'legitimate', 'spam', 'phishing'}
    assert (processed_dir / 'final_dataset.csv').is_file()


def test_classifier_trains_and_reports_binary_ceas_labels(tmp_path):
    rows = [
        ('Team meeting notes', 'Please review the team meeting schedule.', 'legitimate'),
        ('Project meeting agenda', 'Please review the project meeting notes.', 'legitimate'),
        ('Weekly team schedule', 'The team meeting agenda is ready to review.', 'legitimate'),
        ('Meeting schedule update', 'Please check the weekly meeting schedule.', 'legitimate'),
        ('Win a cash prize', 'Click to claim your cash prize offer now.', 'spam'),
        ('Claim your prize now', 'Claim the cash offer and win a prize.', 'spam'),
        ('Special cash offer', 'Win a special prize by clicking this offer.', 'spam'),
        ('Prize offer today', 'Click now to claim the special cash prize.', 'spam'),
        ('Exclusive prize offer', 'Win your prize now with this cash offer.', 'spam'),
        ('Team agenda update', 'Please review the project schedule today.', 'legitimate'),
    ]
    dataset = pd.DataFrame(rows, columns=['subject', 'body', 'label'])
    dataset['combined_text'] = dataset.apply(
        lambda row: f"{row['subject']} {row['body']}".lower(),
        axis=1,
    )
    classifier = EmailClassifier(tmp_path / 'binary-model.joblib')

    _, metrics = classifier.train_and_evaluate(dataset)
    predicted_class, probabilities = classifier.predict('claim the cash prize now')

    assert metrics['labels'] == ['legitimate', 'spam']
    assert 'phishing' not in metrics['classification_report']
    assert metrics['per_class_f1']['phishing'] == 0
    assert metrics['classification_report']['macro avg']['f1-score'] == pytest.approx(metrics['f1_macro'])
    assert predicted_class == 'spam'
    assert set(probabilities) == {'legitimate', 'spam'}
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_classifier_trains_and_predicts_three_classes(tmp_path):
    rows = [
        ('Team meeting notes', 'Please review the team meeting schedule.', 'legitimate'),
        ('Project meeting agenda', 'Please review the project meeting notes.', 'legitimate'),
        ('Weekly team schedule', 'The team meeting agenda is ready to review.', 'legitimate'),
        ('Meeting schedule update', 'Please check the weekly meeting schedule.', 'legitimate'),
        ('Team agenda update', 'Please review the project schedule today.', 'legitimate'),
        ('Win a cash prize', 'Click to claim your cash prize offer now.', 'spam'),
        ('Claim your prize now', 'Claim the cash offer and win a prize.', 'spam'),
        ('Special cash offer', 'Win a special prize by clicking this offer.', 'spam'),
        ('Prize offer today', 'Click now to claim the special cash prize.', 'spam'),
        ('Exclusive prize offer', 'Win your prize now with this cash offer.', 'spam'),
        ('Urgent account verification', 'Verify your password or the account will be suspended.', 'phishing'),
        ('Confirm your account', 'Use this login link to reset your password immediately.', 'phishing'),
        ('Security alert', 'Your account is locked. Send your verification code now.', 'phishing'),
        ('Payment issue', 'Confirm your bank credentials to prevent account closure.', 'phishing'),
        ('Unusual sign-in', 'Verify your identity and password using this secure link.', 'phishing'),
    ]
    dataset = pd.DataFrame(rows, columns=['subject', 'body', 'label'])
    dataset['combined_text'] = dataset.apply(
        lambda row: f"{row['subject']} {row['body']}".lower(),
        axis=1,
    )
    classifier = EmailClassifier(tmp_path / 'three-class-model.joblib')

    _, metrics = classifier.train_and_evaluate(dataset)
    predicted_class, probabilities = classifier.predict(
        'Urgent account security alert. Verify your password immediately.'
    )

    assert metrics['labels'] == ['legitimate', 'spam', 'phishing']
    assert set(probabilities) == {'legitimate', 'spam', 'phishing'}
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert predicted_class == 'phishing'
