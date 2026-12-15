"""
Export the proposed model (D6: mixed format-randomised training + 29 suspicious-domain
features, XGBoost, seed 42) for the PHP backend (backend/ml/predict.py).

It uses exactly the same split, augmentation and threshold rule as ml/extended.py, so the
exported model is the one reported in the paper (seed 42 row of seeds_raw.csv).

    python ml/export_model.py          # ~5 min, writes backend/ml/model/

Outputs
    backend/ml/model/model.json   XGBoost booster
    backend/ml/model/meta.json    feature order, threshold (1 % false-alarm budget), test metrics
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extended as E  # noqa: E402

DEFENCE = "D6 Proposed: mixed FRT (clean + 2 copies) + suspicious-domain"
MODEL = "XGBoost"
SEED = 42
OUT = HERE.parent / "backend" / "ml" / "model"


def main():
    U, y = E.load_legitphish()
    S = E.prepare(U, y, SEED)
    m, view, thr = E.fit(DEFENCE, MODEL, S)
    bench = E.bench_metrics(m, view, thr, S["tests"])

    OUT.mkdir(parents=True, exist_ok=True)
    m.get_booster().save_model(str(OUT / "model.json"))
    meta = {
        "defence": DEFENCE,
        "model": MODEL,
        "seed": SEED,
        "feature_view": view,
        "feature_columns": E.cols(view),
        "threshold": thr,
        "false_alarm_budget": E.FA_BUDGET,
        "test_metrics": {k: round(float(v), 4) for k, v in bench.items()},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("defence", "threshold", "test_metrics")}, indent=2))


if __name__ == "__main__":
    main()
