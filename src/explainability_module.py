from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent


def explain_text(text: str, subject: str = '', urls: list[str] | None = None):
    combined = f"{subject} {text}".strip()
    lowered = combined.lower()
    suspicious_terms = []
    for token in [
        'urgent', 'verify', 'password', 'account', 'suspended', 'security',
        'invoice', 'immediately', 'confirm', 'bank', 'warning', 'limited',
        'credit', 'reset', 'final', 'claim', 'today', 'free', 'locked'
    ]:
        if token in lowered:
            suspicious_terms.append(token)

    url_flags = []
    for url in urls or []:
        url_lower = url.lower()
        if 'tinyurl' in url_lower or 'bit.ly' in url_lower or 'googl' in url_lower:
            url_flags.append('shortened_url_detected')
        if 'http://' in url_lower and 'https://' not in url_lower:
            url_flags.append('non_https_url')
        if url_lower.count('.') < 2:
            url_flags.append('suspicious_domain_pattern')

    explanation = []
    if suspicious_terms:
        explanation.append('Suspicious terms detected: ' + ', '.join(suspicious_terms[:5]))
    if url_flags:
        explanation.append('URL behavior risk: ' + ', '.join(url_flags[:3]))
    if 'urgent' in lowered or 'immediately' in lowered:
        explanation.append('Urgency language suggests possible phishing pressure.')
    if 'password' in lowered or 'verify' in lowered or 'account' in lowered:
        explanation.append('Credential request pattern is consistent with phishing behavior.')
    if not explanation:
        explanation.append('No major phishing indicators were explicitly detected in the supplied text.')

    return {
        'suspicious_terms': suspicious_terms,
        'url_indicators': url_flags,
        'explanation': explanation,
    }


def build_explainability_report(subject: str, body: str, urls: list[str] | None = None):
    return explain_text(body, subject=subject, urls=urls)
