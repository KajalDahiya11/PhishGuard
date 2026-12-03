import re
from urllib.parse import urlparse

SHORTENER_DOMAINS = {
    'bit.ly', 'tinyurl.com', 'goo.gl', 'ow.ly', 't.co', 'is.gd', 'tiny.cc', 'buff.ly', 'lnkd.in'
}


def analyze_url(url: str) -> dict:
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    path = parsed.path.lower()
    suspicious = {
        'url': url,
        'domain': domain,
        'has_https': parsed.scheme.lower() == 'https',
        'is_ip_address': bool(re.search(r'^(\d+\.){3}\d+$', domain)),
        'is_shortener': any(short in domain for short in SHORTENER_DOMAINS),
        'subdomain_count': max(len(domain.split('.')) - 2, 0),
        'has_special_chars': bool(re.search(r'[%+=_~]', path)),
        'length': len(url),
        'suspicious_tokens': [
            token for token in ['login', 'verify', 'secure', 'update', 'confirm', 'bank', 'account', 'click', 'urgent']
            if token in path
        ],
    }
    suspicious['risk_score'] = sum([
        1 if suspicious['is_ip_address'] else 0,
        1 if suspicious['is_shortener'] else 0,
        1 if suspicious['subdomain_count'] > 0 else 0,
        1 if suspicious['has_special_chars'] else 0,
        1 if not suspicious['has_https'] else 0,
    ])
    return suspicious


def analyze_urls(urls: list[str]) -> list[dict]:
    if not urls:
        return []
    return [analyze_url(url) for url in urls]
