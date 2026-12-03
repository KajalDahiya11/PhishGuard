from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classifier import EmailClassifier
from src.dataset_preparation import prepare_dataset

MODEL_PATH = ROOT_DIR / 'models' / 'tfidf' / 'email_classifier.joblib'


def main():
    df = prepare_dataset()
    if df.empty:
        raise ValueError('CEAS dataset is empty. Please check the source CSV.')

    model = EmailClassifier(MODEL_PATH)
    pipeline, metrics = model.train_and_evaluate(df)
    print('Model trained successfully.')
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['f1_macro']:.4f}")
    print(f"Per-class F1: {metrics['per_class_f1']}")
    return pipeline, metrics


if __name__ == '__main__':
    main()
