import pytest
from fastapi.testclient import TestClient

from backend import main as backend_main
from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'


def test_dashboard_and_assets_are_served():
    page = client.get('/')
    stylesheet = client.get('/static/style.css')

    assert page.status_code == 200
    assert 'PhishGuard AI' in page.text
    assert stylesheet.status_code == 200
    assert 'text/css' in stylesheet.headers['content-type']


def test_history_can_be_disabled_for_public_deployment(monkeypatch):
    class StubClassifier:
        def predict(self, text):
            return 'legitimate', {'legitimate': 0.9, 'spam': 0.05, 'phishing': 0.05}

    monkeypatch.setattr(backend_main, 'HISTORY_ENABLED', False)
    monkeypatch.setattr(backend_main, 'ensure_model_ready', lambda: StubClassifier())
    monkeypatch.setattr(
        backend_main,
        'save_prediction',
        lambda record: pytest.fail('Disabled history must not save submitted emails'),
    )
    response = client.post(
        '/analyze',
        json={'subject': 'Status update', 'body': 'A normal message.', 'urls': []},
    )

    assert response.status_code == 200
    assert client.get('/history').json() == {'history': [], 'enabled': False}
    assert client.get('/dashboard').json() == {
        'total': 0,
        'phishing': 0,
        'spam': 0,
        'legitimate': 0,
    }


def test_analyze_email_endpoint():
    payload = {
        'subject': 'Urgent: Verify your account',
        'body': 'Your account will be suspended. Verify your password immediately.',
        'urls': ['https://secure-login.example.com/verify']
    }
    response = client.post('/analyze', json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 'predicted_class' in body
    assert 'probabilities' in body
    assert 'risk_level' in body


@pytest.mark.parametrize(
    ('predicted_class', 'probabilities', 'expected_risk'),
    [
        ('legitimate', {'legitimate': 0.92, 'spam': 0.08}, 'Low'),
        ('spam', {'legitimate': 0.05, 'spam': 0.95}, 'High'),
    ],
)
def test_risk_level_uses_threat_probability(
    monkeypatch,
    predicted_class,
    probabilities,
    expected_risk,
):
    class StubClassifier:
        def predict(self, text):
            return predicted_class, probabilities

    monkeypatch.setattr(backend_main, 'ensure_model_ready', lambda: StubClassifier())
    response = client.post(
        '/analyze',
        json={'subject': 'Status update', 'body': 'Please review this message.', 'urls': []},
    )

    assert response.status_code == 200
    assert response.json()['risk_level'] == expected_risk
