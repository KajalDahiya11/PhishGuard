import re
from typing import Iterable

from src.preprocessing import normalize_text

SUSPICIOUS_PATTERNS = [
    'urgent', 'verify', 'password', 'account', 'suspended', 'security', 'invoice', 'immediately',
    'final notice', 'warning', 'confirm', 'reset', 'locked', 'bank', 'credit', 'refund'
]


def highlight_suspicious_phrases(text: str) -> list[str]:
    normalized = normalize_text(text)
    matches = []
    lowered = normalized.lower()
    for pattern in SUSPICIOUS_PATTERNS:
        if pattern in lowered:
            matches.append(pattern)
    return sorted(set(matches))


def generate_explanation(subject: str, body: str, urls: Iterable[str] | None = None, predicted_class: str = 'Phishing', probabilities: dict | None = None) -> list[str]:
    text = f"{subject or ''} {body or ''}"
    phrases = highlight_suspicious_phrases(text)
    url_list = list(urls or [])
    explanation = []
    if predicted_class.lower() == 'phishing':
        explanation.append('Phishing indicators detected in urgency and credential prompts.')
    elif predicted_class.lower() == 'spam':
        explanation.append('Bulk promotional or repetitive messaging patterns detected.')
    else:
        explanation.append('No strong phishing indicators were observed in this email.')
    
    if phrases:
        explanation.append('Suspicious terms: ' + ', '.join(phrases[:5]))
    if url_list:
        explanation.append(f"{len(url_list)} external link(s) detected for review.")
    if probabilities:
        top_label = max(probabilities, key=probabilities.get)
        explanation.append(f"Model confidence in {top_label} class is {probabilities[top_label]:.2f}.")
    return explanation
