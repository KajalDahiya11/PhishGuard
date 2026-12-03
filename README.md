# AI-Powered Hybrid NLP System for Phishing and Spam Email Detection with Explainable AI

This project implements a full pipeline for phishing and spam email detection, including dataset preparation, preprocessing, feature engineering, multiple model baselines, explainability, a FastAPI backend, and a front-end dashboard.

## Phase 1 delivered

- Environment inspection and project structure
- Dataset acquisition script for publicly available phishing email datasets and Enron corpus fallback strategy
- Preprocessing and feature engineering utilities
- Model training pipeline for TF-IDF + Logistic Regression baseline
- FastAPI backend with SQLite history storage
- Frontend dashboard shell

## Phase 2 delivered

- Real TF-IDF model training and saved evaluation metrics
- Live /model-performance API response using measured values
- Validation workflow for dataset preparation and inference

## Phase 3 delivered

- BiLSTM email classifier with embedding + bidirectional LSTM + dense classifier
- Training script that saves model weights and vocabulary
- Real evaluation metrics under models/bilstm/

## Phase 4 delivered

- BERT-base-uncased fine-tuning workflow for the three-class email classifier
- Training script that saves tokenizer and model weights under models/bert/
- Real evaluation metrics generated from the prepared dataset

## Phase 5 delivered

- Hybrid model combining transformer probabilities with structured security features
- Logistic-regression fusion layer trained on BERT outputs and engineered email features
- Real evaluation metrics and saved hybrid model under models/hybrid/

## Project structure

AI_Email_Threat_Detector/
├── data/
│   ├── raw/
│   │   ├── CEAS_08.csv
│   │   └── phishing_legit_dataset_KD_10000.csv
│   ├── processed/
│   │   └── final_dataset.csv
├── models/
│   ├── tfidf/
│   ├── bilstm/
│   ├── bert/
│   └── hybrid/
├── src/
│   ├── __init__.py
│   ├── dataset_preparation.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── url_analyzer.py
│   ├── classifier.py
│   ├── explainability.py
│   └── evaluation.py
├── backend/
│   ├── __init__.py
│   ├── database.py
│   ├── main.py
│   └── schemas.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
│   ├── test_preprocessing.py
│   └── test_api.py
├── requirements.txt
├── README.md
└── .gitignore

## Quick start

```bash
cd AI_Email_Threat_Detector
python -m venv .venv
python -m pip install -r requirements.txt
python src/dataset_preparation.py
python -m src.train_tfidf_model
python -m pytest tests -q
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

## Deploy on Render

The repository includes a Render Blueprint in `render.yaml` and pins Python 3.11 for runtime dependency compatibility. Create a new Blueprint from the `KajalDahiya11/PhishGuard` GitHub repository in the Render dashboard and deploy the `phishguard` web service. The build installs only the runtime dependencies and downloads the required NLTK resources; training dependencies and experimental model files are not needed by the hosted API.

The dashboard and API share the same service URL. The TF-IDF model used by the API is included in the repository; source datasets, local virtual environments, SQLite history, and large experimental model weights are excluded.

The public Render service disables email-history storage and retrieval to prevent visitors from seeing other users' submitted messages. Local runs keep history enabled. The free Render service also uses an ephemeral filesystem; use authenticated access and persistent storage before enabling hosted history.

## Dataset acquisition

Place both supplied source files in `data/raw/` before preparing or training:

- `CEAS_08.csv`: label `0` maps to legitimate and `1` maps to spam.
- `phishing_legit_dataset_KD_10000.csv`: label `0` maps to legitimate and `1` maps to phishing. Its `phishing_type` column is checked for consistency, but is not used as a model feature.

The training pipeline combines the two sources into legitimate, spam, and phishing classes. It normalizes email text, removes duplicate messages, rejects conflicting labels, and records the source mappings and class counts in `data/raw/dataset_metadata.json`. It does not download or generate fallback training data.

Run `python -m src.train_tfidf_model` to prepare the combined dataset and retrain the TF-IDF model used by the website API. The BiLSTM, BERT, and hybrid model files are separate experimental artifacts and are not retrained by this command.

## Notes

This repository is built in phases. Phase 1 focuses on environment setup, dataset acquisition readiness, preprocessing primitives, and a real training baseline that can run on a local machine.
