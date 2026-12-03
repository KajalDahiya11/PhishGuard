from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.database import fetch_history, fetch_summary, init_db, save_prediction
from backend.schemas import EmailRequest, PredictionResponse
from src.classifier import EmailClassifier
from src.dataset_preparation import prepare_dataset
from src.explainability import generate_explanation, highlight_suspicious_phrases
from src.explainability_module import build_explainability_report
from src.feature_extraction import extract_security_features
from src.preprocessing import combine_subject_body

APP_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = APP_ROOT / 'data' / 'processed' / 'final_dataset.csv'
MODEL_PATH = APP_ROOT / 'models' / 'tfidf' / 'email_classifier.joblib'
HISTORY_ENABLED = os.getenv('PHISHGUARD_HISTORY_ENABLED', 'true').lower() == 'true'

app = FastAPI(title='AI Email Threat Detector')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)
app.mount('/static', StaticFiles(directory=APP_ROOT / 'frontend'), name='static')

init_db()


def ensure_model_ready():
    model = EmailClassifier(MODEL_PATH)
    if MODEL_PATH.exists() and (MODEL_PATH.parent / 'evaluation_metrics.json').exists():
        model.load()
        return model

    dataset_path = DATASET_PATH
    if not dataset_path.exists():
        df = prepare_dataset()
        df.to_csv(dataset_path, index=False)
    else:
        df = pd.read_csv(dataset_path)
    if df.empty:
        return None
    model.train_and_evaluate(df)
    return model


@app.get('/health')
def health():
    return {'status': 'ok', 'service': 'AI Email Threat Detector'}


@app.post('/analyze', response_model=PredictionResponse)
def analyze_email(request: EmailRequest):
    model = ensure_model_ready()
    combined = combine_subject_body(request.subject, request.body)
    features = extract_security_features(request.subject, request.body, request.urls)
    suspicious_terms = highlight_suspicious_phrases(combined)
    explainability = build_explainability_report(request.subject, request.body, request.urls)
    suspicious_terms = explainability['suspicious_terms'] if explainability['suspicious_terms'] else suspicious_terms

    if model is None:
        predicted_class = 'Needs Manual Review'
        probabilities = {'legitimate': 0.34, 'spam': 0.33, 'phishing': 0.33}
        risk_level = 'Unknown'
        explanation = ['Model could not be trained from the current dataset. Review manually.']
        alert = 'Needs Manual Review'
    else:
        predicted_class, probabilities = model.predict(combined)
        threat_probability = max(
            probabilities.get('phishing', 0),
            probabilities.get('spam', 0),
        )
        risk_level = 'High' if threat_probability >= 0.6 else 'Medium' if threat_probability >= 0.4 else 'Low'
        if max(probabilities.values()) < 0.45:
            predicted_class = 'Needs Manual Review'
            risk_level = 'Needs Manual Review'
        explanation = generate_explanation(request.subject, request.body, request.urls, predicted_class, probabilities)
        explanation.extend(explainability['explanation'])
        alert = 'High Risk' if risk_level in {'High', 'Medium', 'Needs Manual Review'} else 'Low Risk'

    response = PredictionResponse(
        predicted_class='Phishing' if predicted_class == 'phishing' else 'Spam' if predicted_class == 'spam' else 'Legitimate' if predicted_class == 'legitimate' else 'Needs Manual Review',
        probabilities={
            'legitimate': float(probabilities.get('legitimate', 0.0)),
            'spam': float(probabilities.get('spam', 0.0)),
            'phishing': float(probabilities.get('phishing', 0.0)),
        },
        risk_level=risk_level,
        explanation=explanation,
        alert=alert,
        suspicious_terms=suspicious_terms,
    )
    if HISTORY_ENABLED:
        save_prediction({
            'subject': request.subject,
            'body': request.body,
            'urls': request.urls or [],
            'predicted_class': response.predicted_class,
            'probabilities': json.dumps(response.probabilities),
            'risk_level': response.risk_level,
            'explanation': '; '.join(response.explanation),
        })
    return response


@app.get('/history')
def history(limit: int = 20):
    return {
        'history': fetch_history(limit) if HISTORY_ENABLED else [],
        'enabled': HISTORY_ENABLED,
    }


@app.get('/dashboard')
def dashboard():
    return fetch_summary() if HISTORY_ENABLED else {
        'total': 0,
        'phishing': 0,
        'spam': 0,
        'legitimate': 0,
    }


@app.get('/model-performance')
def model_performance():
    metrics_path = APP_ROOT / 'models' / 'tfidf' / 'evaluation_metrics.json'
    if not metrics_path.exists():
        return {'status': 'not_available', 'message': 'Model metrics not yet generated. Train a model first.'}
    return json.loads(metrics_path.read_text(encoding='utf-8'))


@app.get('/')
def root():
    return FileResponse(APP_ROOT / 'frontend' / 'index.html')
