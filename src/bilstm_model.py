from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / 'models' / 'bilstm'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ['legitimate', 'spam', 'phishing']
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


class EmailSequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx], dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class BiLSTMEmailClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 32, hidden_dim: int = 64, num_classes: int = 3, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        output, _ = self.lstm(embedded)
        pooled = output[:, -1, :]
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


def build_vocab(texts):
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for text in texts:
        for token in str(text).lower().split():
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def encode_texts(texts, vocab, max_len=30):
    encoded = []
    for text in texts:
        tokens = str(text).lower().split()
        token_ids = [vocab.get(token, vocab['<UNK>']) for token in tokens[:max_len]]
        if len(token_ids) < max_len:
            token_ids += [vocab['<PAD>']] * (max_len - len(token_ids))
        encoded.append(token_ids[:max_len])
    return encoded


def train_bilstm_model(dataset_path: str | Path | None = None, epochs: int = 25, learning_rate: float = 1e-3):
    if dataset_path is None:
        dataset_path = ROOT_DIR / 'data' / 'processed' / 'final_dataset.csv'
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f'Dataset not found at {dataset_path}')

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError('Dataset is empty.')

    texts = df['combined_text'].fillna('').astype(str).tolist()
    labels = df['label'].map(LABEL_TO_ID).tolist()
    vocab = build_vocab(texts)
    sequences = encode_texts(texts, vocab, max_len=40)

    X_train, X_test, y_train, y_test = train_test_split(
        sequences,
        labels,
        test_size=0.5,
        random_state=42,
        stratify=labels,
    )

    train_dataset = EmailSequenceDataset(X_train, y_train)
    test_dataset = EmailSequenceDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

    model = BiLSTMEmailClassifier(vocab_size=len(vocab), embedding_dim=32, hidden_dim=64, num_classes=3)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f'Epoch {epoch + 1}/{epochs} loss={running_loss / max(1, len(train_loader)):.4f}')

    model.eval()
    predictions = []
    gold = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=1)
            predictions.extend(preds.cpu().tolist())
            gold.extend(batch_y.cpu().tolist())

    accuracy = accuracy_score(gold, predictions)
    precision = precision_score(gold, predictions, average='macro', zero_division=0)
    recall = recall_score(gold, predictions, average='macro', zero_division=0)
    f1 = f1_score(gold, predictions, average='macro', zero_division=0)
    per_class_f1 = {
        label: float(f1_score(gold, predictions, labels=[LABEL_TO_ID[label]], average='macro', zero_division=0))
        for label in LABELS
    }
    metrics = {
        'accuracy': float(accuracy),
        'precision_macro': float(precision),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'per_class_f1': per_class_f1,
        'confusion_matrix': confusion_matrix(gold, predictions, labels=[0, 1, 2]).tolist(),
        'num_classes': 3,
        'dataset_size': len(df),
        'vocab_size': len(vocab),
        'max_len': 40,
    }

    model_path = MODEL_DIR / 'email_bilstm.pt'
    vocab_path = MODEL_DIR / 'bilstm_vocab.json'
    metrics_path = MODEL_DIR / 'evaluation_metrics.json'

    torch.save({'state_dict': model.state_dict(), 'vocab': vocab, 'labels': LABELS}, model_path)
    vocab_path.write_text(json.dumps(vocab, indent=2), encoding='utf-8')
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    return model, metrics


def predict_text(text: str, model_path: str | Path = MODEL_DIR / 'email_bilstm.pt', vocab_path: str | Path = MODEL_DIR / 'bilstm_vocab.json'):
    model_path = Path(model_path)
    vocab_path = Path(vocab_path)
    if not model_path.exists() or not vocab_path.exists():
        raise FileNotFoundError('Trained BiLSTM model or vocab not found.')

    vocab = json.loads(vocab_path.read_text(encoding='utf-8'))
    payload = encode_texts([text], vocab, max_len=40)[0]
    sequence = torch.tensor([payload], dtype=torch.long)
    checkpoint = torch.load(model_path, map_location='cpu')
    model = BiLSTMEmailClassifier(vocab_size=len(vocab), embedding_dim=32, hidden_dim=64, num_classes=3)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    with torch.no_grad():
        logits = model(sequence)
        probabilities = torch.softmax(logits, dim=1)[0].numpy().tolist()
    class_probs = {label: float(prob) for label, prob in zip(LABELS, probabilities)}
    predicted_label = max(class_probs, key=class_probs.get)
    return predicted_label, class_probs


if __name__ == '__main__':
    model, metrics = train_bilstm_model()
    print(json.dumps(metrics, indent=2))
