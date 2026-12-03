from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import BertForSequenceClassification, BertTokenizerFast

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / 'models' / 'hybrid'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ['legitimate', 'spam', 'phishing']
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}


def extract_structured_features(df: pd.DataFrame):
    features = []
    for _, row in df.iterrows():
        text = f"{row.get('subject', '')} {row.get('body', '')}".lower()
        feature_row = {
            'urgency_count': text.count('urgent') + text.count('immediately') + text.count('verify') + text.count('confirm'),
            'threat_count': text.count('suspended') + text.count('warning') + text.count('security') + text.count('fraud'),
            'credential_count': text.count('password') + text.count('login') + text.count('account') + text.count('username'),
            'financial_count': text.count('invoice') + text.count('payment') + text.count('bank') + text.count('refund'),
            'url_count': int(row.get('url_count', 0) or 0),
            'length': len(text),
            'caps_ratio': sum(1 for c in str(row.get('subject', '')) if c.isupper()) / max(1, len(str(row.get('subject', '')))),
            'punctuation_count': sum(1 for ch in text if ch in '!?,;:'),
        }
        features.append(feature_row)
    return pd.DataFrame(features)


def compute_bert_probabilities(texts, model_dir: str | Path):
    tokenizer = BertTokenizerFast.from_pretrained(str(model_dir))
    model = BertForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(text, truncation=True, padding=True, max_length=128, return_tensors='pt')
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=1)[0].numpy().tolist()
            outputs.append(probs)
    return np.array(outputs)


def train_hybrid_model(dataset_path: str | Path | None = None):
    if dataset_path is None:
        dataset_path = ROOT_DIR / 'data' / 'processed' / 'final_dataset.csv'
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f'Dataset not found at {dataset_path}')

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError('Dataset is empty.')

    labels = df['label'].map(LABEL_TO_ID).to_numpy()
    structured_df = extract_structured_features(df)
    bert_dir = ROOT_DIR / 'models' / 'bert' / 'fine_tuned_bert'
    if not bert_dir.exists():
        raise FileNotFoundError('Trained BERT model not found. Please train the BERT model first.')

    bert_probs = compute_bert_probabilities(df['combined_text'].fillna('').astype(str).tolist(), bert_dir)
    X = np.hstack([bert_probs, structured_df.to_numpy()])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        labels,
        test_size=0.5,
        random_state=42,
        stratify=labels,
    )

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1500, class_weight='balanced')),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        'accuracy': float(accuracy_score(y_test, pred)),
        'precision_macro': float(precision_score(y_test, pred, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(y_test, pred, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(y_test, pred, average='macro', zero_division=0)),
        'per_class_f1': {
            label: float(f1_score(y_test, pred, labels=[LABEL_TO_ID[label]], average='macro', zero_division=0))
            for label in LABELS
        },
        'confusion_matrix': confusion_matrix(y_test, pred, labels=[0, 1, 2]).tolist(),
        'dataset_size': len(df),
        'train_size': len(X_train),
        'test_size': len(X_test),
    }

    model_path = MODEL_DIR / 'hybrid_model.joblib'
    metrics_path = MODEL_DIR / 'evaluation_metrics.json'
    import joblib
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return model, metrics


def predict_hybrid_email(text: str, subject: str = '', urls: list[str] | None = None):
    model_path = MODEL_DIR / 'hybrid_model.joblib'
    if not model_path.exists():
        raise FileNotFoundError('Hybrid model not trained yet.')

    import joblib
    model = joblib.load(model_path)
    bert_dir = ROOT_DIR / 'models' / 'bert' / 'fine_tuned_bert'
    bert_probs = compute_bert_probabilities([text], bert_dir)[0]
    feature_row = {
        'urgency_count': text.lower().count('urgent') + text.lower().count('immediately') + text.lower().count('verify') + text.lower().count('confirm'),
        'threat_count': text.lower().count('suspended') + text.lower().count('warning') + text.lower().count('security') + text.lower().count('fraud'),
        'credential_count': text.lower().count('password') + text.lower().count('login') + text.lower().count('account') + text.lower().count('username'),
        'financial_count': text.lower().count('invoice') + text.lower().count('payment') + text.lower().count('bank') + text.lower().count('refund'),
        'url_count': len(urls or []),
        'length': len(text),
        'caps_ratio': sum(1 for c in subject if c.isupper()) / max(1, len(subject)),
        'punctuation_count': sum(1 for ch in text if ch in '!?,;:'),
    }
    feature_vector = np.array([*bert_probs, *[feature_row[k] for k in [
        'urgency_count', 'threat_count', 'credential_count', 'financial_count', 'url_count', 'length', 'caps_ratio', 'punctuation_count'
    ]]], dtype=float)
    prediction = model.predict_proba([feature_vector])[0]
    probs = {LABELS[i]: float(prediction[i]) for i in range(len(LABELS))}
    predicted_label = max(probs, key=probs.get)
    return predicted_label, probs


if __name__ == '__main__':
    model, metrics = train_hybrid_model()
    print(json.dumps(metrics, indent=2))
