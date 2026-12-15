"""
Inference script called by the PHP API (backend/src/Inference.php).

Reads one JSON object from stdin:   {"url": "http://example.com/login"}
Writes one JSON object to stdout:   prediction, probability, threshold, SDRS score,
                                    suspicious-domain indicators and top-5 TreeSHAP reasons.

Model: proposed D6 (mixed format-randomised training + 29 suspicious-domain features, XGBoost),
exported by ml/export_model.py. Exit code 0 = success, 2 = bad input, 1 = internal error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

from features import featurize_one, indicators  # noqa: E402

META = json.loads((HERE / "model" / "meta.json").read_text())
COLUMNS = META["feature_columns"]
THRESHOLD = float(META["threshold"])
MAX_URL_LENGTH = 2048


def normalise(url: str) -> str:
    url = url.strip()
    return url if "://" in url else "http://" + url


def predict(url: str, booster: xgb.Booster) -> dict:
    norm = normalise(url)
    X, novel = featurize_one(norm, COLUMNS)
    dm = xgb.DMatrix(X.to_numpy(), feature_names=COLUMNS)
    prob = float(booster.predict(dm)[0])
    contrib = booster.predict(dm, pred_contribs=True)[0][:-1]  # last column = bias
    order = np.argsort(-np.abs(contrib))[:5]
    reasons = [{"feature": COLUMNS[i], "value": round(float(X.iloc[0, i]), 4),
                "contribution": round(float(contrib[i]), 4),
                "direction": "towards phishing" if contrib[i] > 0 else "towards legitimate"}
               for i in order]
    return {
        "url": url,
        "normalised_url": norm,
        "prediction": "phishing" if prob >= THRESHOLD else "legitimate",
        "probability_phishing": round(prob, 4),
        "threshold": round(THRESHOLD, 4),
        "sdrs_score": round(float(novel["sdrs_score"]), 2),
        "indicators": indicators(novel),
        "top_reasons": reasons,
    }


def load_booster() -> xgb.Booster:
    b = xgb.Booster()
    b.load_model(str(HERE / "model" / "model.json"))
    return b


def main() -> int:
    try:
        data = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        print(json.dumps({"error": "Input is not valid JSON"}))
        return 2
    url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(url, str) or not url.strip() or len(url) > MAX_URL_LENGTH:
        print(json.dumps({"error": "Field 'url' must be a non-empty string of at most 2048 characters"}))
        return 2
    print(json.dumps(predict(url, load_booster())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
