from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models' / 'tfidf'
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class EmailClassifier:
    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else MODEL_DIR / 'email_classifier.joblib'
        self.pipeline = None
        self.label_map = {'legitimate': 0, 'spam': 1, 'phishing': 2}
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}

    def _build_pipeline(self):
        return Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, strip_accents='unicode', sublinear_tf=True)),
            ('clf', LogisticRegression(max_iter=1500, class_weight='balanced')),
        ])

    def _encode_labels(self, labels: pd.Series) -> pd.Series:
        encoded = labels.map(self.label_map)
        if encoded.isna().any():
            invalid_labels = sorted(labels[encoded.isna()].astype(str).unique())
            raise ValueError(
                f'Unsupported email labels: {invalid_labels}. '
                f'Expected one of {sorted(self.label_map)}.'
            )
        return encoded.astype(int)

    def fit(self, df: pd.DataFrame, text_column: str = 'combined_text', label_column: str = 'label'):
        X = df[text_column].fillna('').astype(str)
        y = self._encode_labels(df[label_column])
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X, y)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, self.model_path)
        return self.pipeline

    def train_and_evaluate(
        self,
        df: pd.DataFrame,
        text_column: str = 'combined_text',
        label_column: str = 'label',
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        X = df[text_column].fillna('').astype(str)
        y = self._encode_labels(df[label_column])
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_train, y_train)
        y_pred = self.pipeline.predict(X_test)

        report_label_ids = sorted(int(label) for label in y.unique())
        report_label_names = [self.reverse_label_map[label] for label in report_label_ids]
        classification = classification_report(
            y_test,
            y_pred,
            labels=report_label_ids,
            target_names=report_label_names,
            output_dict=True,
            zero_division=0,
        )
        metrics = {
            'test_size': len(X_test),
            'train_size': len(X_train),
            'labels': [self.reverse_label_map[int(label)] for label in sorted(y.unique())],
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision_macro': float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
            'recall_macro': float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
            'f1_macro': float(f1_score(y_test, y_pred, average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist(),
            'classification_report': classification,
        }
        metrics['per_class_f1'] = {
            'legitimate': float(metrics['classification_report']['legitimate']['f1-score']),
            'spam': float(metrics['classification_report']['spam']['f1-score']),
            'phishing': float(metrics['classification_report'].get('phishing', {}).get('f1-score', 0.0)),
        }

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, self.model_path)
        metrics_path = self.model_path.parent / 'evaluation_metrics.json'
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        return self.pipeline, metrics

    def load(self):
        if self.model_path.exists():
            self.pipeline = joblib.load(self.model_path)
            return self.pipeline
        raise FileNotFoundError(f'Model not found at {self.model_path}')

    def predict(self, text: str):
        if self.pipeline is None:
            self.load()
        probs = self.pipeline.predict_proba([text])[0]
        pred_index = int(probs.argmax())
        class_ids = [int(class_id) for class_id in self.pipeline.named_steps['clf'].classes_]
        pred_label = self.reverse_label_map.get(class_ids[pred_index], 'legitimate')
        result = {
            self.reverse_label_map.get(class_id, 'legitimate'): float(prob)
            for class_id, prob in zip(class_ids, probs)
        }
        return pred_label, result

    def evaluate(self, df: pd.DataFrame, text_column: str = 'combined_text', label_column: str = 'label'):
        if self.pipeline is None:
            self.load()
        X = df[text_column].fillna('').astype(str)
        y_true = self._encode_labels(df[label_column])
        y_pred = self.pipeline.predict(X)
        report_label_ids = sorted(int(label) for label in y_true.unique())
        report_label_names = [self.reverse_label_map[label] for label in report_label_ids]
        classification = classification_report(
            y_true,
            y_pred,
            labels=report_label_ids,
            target_names=report_label_names,
            output_dict=True,
            zero_division=0,
        )
        report = {
            'labels': [self.reverse_label_map[int(label)] for label in sorted(y_true.unique())],
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
            'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
            'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
            'per_class_f1': {
                'legitimate': float(classification['legitimate']['f1-score']),
                'spam': float(classification['spam']['f1-score']),
                'phishing': float(classification.get('phishing', {}).get('f1-score', 0.0)),
            },
            'confusion_matrix': confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
            'classification_report': classification,
        }
        output = self.model_path.parent / 'evaluation_metrics.json'
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        return report


def train_default_model(dataset_path: str | Path):
    df = pd.read_csv(dataset_path)
    model = EmailClassifier()
    model.fit(df)
    return model
