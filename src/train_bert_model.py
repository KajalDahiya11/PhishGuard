from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bert_model import train_bert_model


if __name__ == '__main__':
    model, tokenizer, metrics = train_bert_model(ROOT_DIR / 'data' / 'processed' / 'final_dataset.csv')
    print('BERT training complete.')
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['f1_macro']:.4f}")
    print(f"Per-class F1: {metrics['per_class_f1']}")
