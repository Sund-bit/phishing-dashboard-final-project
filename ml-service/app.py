"""
PhishGuard ML service (Flask).

Internal model service called by the PHP REST API (backend container). The browser never
talks to it directly: Angular -> Nginx -> PHP -> Flask.

    GET  /            welcome message
    GET  /health      service and model status
    GET  /model       model description and its test metrics
    POST /predict     {"url": "..."} -> prediction, probability, SDRS score, reasons

Model: proposed D6 XGBoost (mixed format-randomised training + 29 suspicious-domain
features), exported by ml/export_model.py. The prediction code is in predict.py.
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, request

import predict as P

BOOSTER = P.load_booster()          # loaded once per gunicorn worker

app = Flask(__name__)


@app.get("/")
def home():
    return jsonify({"message": "PhishGuard Flask ML service",
                    "endpoints": ["/health", "/model", "/predict"]})


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "flask", "model_loaded": True,
                    "model": P.META["model"], "defence": P.META["defence"]})


@app.get("/model")
def model_info():
    meta = P.META
    return jsonify({k: meta.get(k) for k in ("defence", "model", "seed", "threshold",
                                             "false_alarm_budget", "test_metrics")}
                   | {"n_features": len(P.COLUMNS)})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(url, str) or not url.strip() or len(url) > P.MAX_URL_LENGTH:
        return jsonify({"error": "Field 'url' must be a non-empty string of at most "
                                 f"{P.MAX_URL_LENGTH} characters"}), 400
    return jsonify(P.predict(url, BOOSTER) | {"model_service": "flask"})


if __name__ == "__main__":       # local run: python app.py  (Docker uses gunicorn)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
