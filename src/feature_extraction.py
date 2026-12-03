import re
from collections import Counter

from src.preprocessing import count_suspicious_markers, normalize_text

URGENT_WORDS = {'urgent', 'immediately', 'asap', 'now', 'today', 'confirm', 'verify', 'expires', 'deadline'}
THREAT_WORDS = {'suspended', 'restricted', 'terminated', 'fraud', 'alert', 'security', 'warning', 'lock', 'blocked'}
CREDENTIAL_WORDS = {'password', 'credentials', 'username', 'login', 'account', 'verify', 'reset', 'update'}
FINANCIAL_WORDS = {'invoice', 'payment', 'refund', 'bank', 'wire', 'transfer', 'card', 'balance', 'salary'}


def extract_security_features(subject: str, body: str, urls: list[str] | None = None) -> dict:
    text = ' '.join(filter(None, [subject, body]))
    normalized = normalize_text(text)
    words = re.findall(r"[a-zA-Z']+", normalized.lower())
    token_counter = Counter(words)

    feature_dict = {
        'urgency_count': sum(token_counter[w] for w in URGENT_WORDS if w in token_counter),
        'threat_count': sum(token_counter[w] for w in THREAT_WORDS if w in token_counter),
        'credential_count': sum(token_counter[w] for w in CREDENTIAL_WORDS if w in token_counter),
        'financial_count': sum(token_counter[w] for w in FINANCIAL_WORDS if w in token_counter),
        'total_chars': len(normalized),
        'word_count': len(words),
        'capital_ratio': sum(1 for ch in text if ch.isupper()) / max(len(text), 1),
        'bullet_like_count': len(re.findall(r'(?i)(urgent|alert|verify|confirm|warning|suspended)', normalized)),
        'excessive_punctuation': len(re.findall(r'[!?,;:]{2,}', normalized)),
        'url_count': len(urls or []),
    }
    feature_dict.update(count_suspicious_markers(normalized))
    return feature_dict
