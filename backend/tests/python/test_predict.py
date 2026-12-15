"""Tests for the Python model used by the PHP API.

    python -m pytest -q backend/tests/python
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ML = Path(__file__).resolve().parents[2] / "ml"
ROOT = ML.parents[1]
sys.path.insert(0, str(ML))

import predict as P  # noqa: E402


@pytest.fixture(scope="module")
def booster():
    return P.load_booster()


def test_obvious_phishing(booster):
    r = P.predict("http://192.168.4.2:8080/paypal/login.php", booster)
    assert r["prediction"] == "phishing"
    assert any(i["feature"] == "ip_literal_host" for i in r["indicators"])


def test_well_known_legitimate(booster):
    r = P.predict("https://www.wikipedia.org", booster)
    assert r["prediction"] == "legitimate"
    assert r["sdrs_score"] == 0


def test_fields_and_normalisation(booster):
    r = P.predict("paypal-secure-login.xyz/verify", booster)
    for k in ("prediction", "probability_phishing", "threshold", "sdrs_score", "indicators",
              "top_reasons", "normalised_url"):
        assert k in r
    assert r["normalised_url"].startswith("http://")
    assert len(r["top_reasons"]) == 5


@pytest.mark.parametrize("payload,code", [
    ('{"url": "https://example.com"}', 0),
    ('{}', 2),
    ('{"url": ""}', 2),
    ('not json', 2),
])
def test_cli_contract(payload, code):
    """PHP calls predict.py with JSON on stdin; check exit codes and JSON on stdout."""
    p = subprocess.run([sys.executable, str(ML / "predict.py")], input=payload,
                       capture_output=True, text=True, cwd=ML)
    assert p.returncode == code
    assert isinstance(json.loads(p.stdout), dict)


def test_backend_copy_matches_research_code():
    """backend/ml/novelty_features.py must be identical to ml/novelty_features.py."""
    research = ROOT / "ml" / "novelty_features.py"
    if not research.exists():
        pytest.skip("research folder not present")
    assert (ML / "novelty_features.py").read_bytes() == research.read_bytes()
