from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import BertForSequenceClassification, BertTokenizerFast

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / 'models' / 'bert'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ['legitimate', 'spam', 'phishing']
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


class EmailBertDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item


def train_bert_model(dataset_path: str | Path | None = None, epochs: int = 3, batch_size: int = 2):
    if dataset_path is None:
        dataset_path = ROOT_DIR / 'data' / 'processed' / 'final_dataset.csv'
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f'Dataset not found at {dataset_path}')

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError('Dataset is empty.')

    texts = df['combined_text'].fillna('').astype(str).tolist()
    labels = df['label'].map(LABEL_TO_ID).astype(int).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.5,
        random_state=42,
        stratify=labels,
    )

    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    train_enc = tokenizer(X_train, truncation=True, padding=True, max_length=128)
    test_enc = tokenizer(X_test, truncation=True, padding=True, max_length=128)

    train_dataset = EmailBertDataset(train_enc, y_train)
    test_dataset = EmailBertDataset(test_enc, y_test)

    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)
    output_dir = str(MODEL_DIR / 'fine_tuned_bert')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

    model.eval()
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits
            predictions = logits.argmax(dim=-1)
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(batch['labels'].cpu().tolist())

    pred_ids = all_predictions
    gold = all_labels

    metrics = {
        'accuracy': float(accuracy_score(gold, pred_ids)),
        'precision_macro': float(precision_score(gold, pred_ids, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(gold, pred_ids, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(gold, pred_ids, average='macro', zero_division=0)),
        'per_class_f1': {
            label: float(f1_score(gold, pred_ids, labels=[LABEL_TO_ID[label]], average='macro', zero_division=0))
            for label in LABELS
        },
        'confusion_matrix': confusion_matrix(gold, pred_ids, labels=[0, 1, 2]).tolist(),
        'dataset_size': len(df),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'epochs': epochs,
    }

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics_path = MODEL_DIR / 'evaluation_metrics.json'
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return model, tokenizer, metrics


def predict_text(text: str, model_dir: str | Path = MODEL_DIR / 'fine_tuned_bert'):
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f'BERT model directory not found at {model_dir}')

    tokenizer = BertTokenizerFast.from_pretrained(str(model_dir))
    model = BertForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
    model.eval()
    encoded = tokenizer(text, truncation=True, padding=True, max_length=128, return_tensors='pt')
    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=1)[0].numpy().tolist()
    result = {label: float(prob) for label, prob in zip(LABELS, probabilities)}
    predicted_label = max(result, key=result.get)
    return predicted_label, result


if __name__ == '__main__':
    model, tokenizer, metrics = train_bert_model()
    print(json.dumps(metrics, indent=2))
