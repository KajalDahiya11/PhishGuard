import html
import re
from typing import List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

STOPWORDS = set(stopwords.words('english'))

HTML_TAG_RE = re.compile(r'<[^>]+>')
URL_RE = re.compile(r'https?://\S+|www\.\S+')
EMAIL_RE = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
NONWORD_RE = re.compile(r'[^a-zA-Z0-9\s]')
MULTI_SPACE_RE = re.compile(r'\s+')


def strip_html(text: Optional[str]) -> str:
    if not text:
        return ''
    unescaped = html.unescape(text)
    stripped = HTML_TAG_RE.sub(' ', unescaped)
    stripped = stripped.replace('&nbsp;', ' ')
    return normalize_whitespace(stripped)


def normalize_whitespace(text: str) -> str:
    return MULTI_SPACE_RE.sub(' ', text).strip()


def extract_urls(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return [match.group(0) for match in URL_RE.finditer(text)]


def extract_emails(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return EMAIL_RE.findall(text)


def normalize_text(text: Optional[str], lowercase: bool = True) -> str:
    if not text:
        return ''
    text = strip_html(text)
    text = text.replace('\n', ' ')
    text = text.replace('\r', ' ')
    if lowercase:
        text = text.lower()
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = normalize_whitespace(text)
    return text


def tokenize(text: Optional[str], remove_stopwords: bool = False) -> List[str]:
    clean = normalize_text(text)
    tokens = word_tokenize(clean)
    if remove_stopwords:
        tokens = [token for token in tokens if token.lower() not in STOPWORDS]
    return tokens


def combine_subject_body(subject: Optional[str], body: Optional[str]) -> str:
    subject_text = normalize_text(subject or '')
    body_text = normalize_text(body or '')
    combined = ' '.join(part for part in [subject_text, body_text] if part)
    return normalize_whitespace(combined)


def count_suspicious_markers(text: Optional[str]) -> dict:
    normalized = normalize_text(text or '')
    suspicious = {
        'urgent_words': len(re.findall(r'\b(urgent|immediately|asap|verify|confirm|suspended|suspension|restricted|limited|final|warning|expires|activate|deactivate)\b', normalized)),
        'threat_words': len(re.findall(r'\b(threat|security|fraud|alert|account|bank|payment|invoice|mismatch|unauthorized|suspicious|lock)\b', normalized)),
        'financial_words': len(re.findall(r'\b(billing|payment|invoice|refund|transfer|wire|bank|credit|card|balance|account|salary|bonus)\b', normalized)),
        'credential_words': len(re.findall(r'\b(password|username|login|credential|verify|reset|update|account|session)\b', normalized)),
        'punctuation_count': len(re.findall(r'[!?,;:]{2,}', normalized)),
        'upper_ratio': len(re.findall(r'[A-Z]', normalized)) / max(len(normalized), 1),
    }
    return suspicious
