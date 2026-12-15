"""Tests for the Flask routes of the ML service.

    python -m pytest -q ml-service/tests
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402


@pytest.fixture()
def client():
    app.testing = True
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["service"] == "flask"


def test_model_has_45_features(client):
    assert client.get("/model").get_json()["n_features"] == 45


def test_predict_phishing(client):
    r = client.post("/predict", json={"url": "http://192.168.4.2:8080/paypal/login.php"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["prediction"] == "phishing"
    assert body["model_service"] == "flask"


def test_predict_legitimate(client):
    r = client.post("/predict", json={"url": "https://www.wikipedia.org"})
    assert r.get_json()["prediction"] == "legitimate"


@pytest.mark.parametrize("payload", [{}, {"url": ""}, {"url": 5}, {"url": "a" * 3000}])
def test_bad_input_is_400(client, payload):
    assert client.post("/predict", json=payload).status_code == 400


def test_not_json_is_400(client):
    assert client.post("/predict", data="hello", content_type="text/plain").status_code == 400
