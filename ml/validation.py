"""
Validation of the accuracy drop (response to review).

Question: is the fall from ~99.7 % clean accuracy to ~43-59 % robust balanced accuracy real,
or an artefact of the synthetic benchmark, the threshold or the code?

  V1  Re-run from scratch (seed 42): clean metrics of D0 and D6 at the default 0.5 threshold and at
      the 1 % false-alarm threshold used in the paper.
  V2  Per-test breakdown of the synthetic benchmark (detection rate on P1-P5, false-alarm rate on
      L1-L4) and the robust balanced accuracy recomputed from it.
  V3  REAL URLs only, no synthetic edits: the rare real LegitPhish test URLs that break the
      shortcut (legitimate inner pages, legitimate without www, phishing over HTTPS, phishing on
      a registered domain, phishing with www).
  V4  REAL URLs from a second dataset (PhiUSIIL), grouped by format.

    python ml/validation.py          (about 20 minutes on 2 CPU cores)
Writes frontend/public/research-data/v_*.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import extended as E
import robustness as R

OUT = E.OUT
PHI = Path(sys.argv[1]) if len(sys.argv) > 1 else E.PHI
MODELS = ["XGBoost", "Random Forest"]
DEFS = ["D0 Standard (16 features)", "D6 Proposed: mixed FRT (clean + 2 copies) + suspicious-domain"]
SHORT = {DEFS[0]: "D0", DEFS[1]: "D6"}


def url_groups(urls):
    p = [urlsplit(u) for u in urls]
    host = [(x.hostname or "") for x in p]
    return {
        "https": np.array([x.scheme == "https" for x in p]),
        "www": np.array([h.startswith("www.") for h in host]),
        "path": np.array([x.path not in ("", "/") or bool(x.query) for x in p]),
        "ip": np.array([R._is_ip(h) for h in host]),
    }


def main():
    t0 = time.time()
    U, y = E.load_legitphish()
    S = E.prepare(U, y, 42)
    te_urls = S["tests"]["P0 Clean phishing"][0] + S["tests"]["L0 Clean legitimate"][0]
    te_y = np.r_[np.ones(len(S["tests"]["P0 Clean phishing"][0])),
                 np.zeros(len(S["tests"]["L0 Clean legitimate"][0]))].astype(int)
    g = url_groups(te_urls)
    real_groups = {
        "Legitimate inner page (real)": (g["path"] & (te_y == 0), 0),
        "Legitimate without www (real)": (~g["www"] & (te_y == 0), 0),
        "Legitimate over HTTP (real)": (~g["https"] & (te_y == 0), 0),
        "Phishing over HTTPS (real)": (g["https"] & (te_y == 1), 1),
        "Phishing on a registered domain (real)": (~g["ip"] & (te_y == 1), 1),
        "Phishing with www (real)": (g["www"] & (te_y == 1), 1),
        "Phishing on a registered domain over HTTPS (real)": (~g["ip"] & g["https"] & (te_y == 1), 1),
    }

    PU, Py = E.load_phiusiil(S["train_set"] | set(te_urls))
    pg = url_groups(list(PU))
    phi_groups = {
        "PhiUSIIL legitimate (all)": (Py == 0, 0),
        "PhiUSIIL phishing (all)": (Py == 1, 1),
        "PhiUSIIL phishing, HTTPS + www + homepage": (pg["https"] & pg["www"] & ~pg["path"] & (Py == 1), 1),
        "PhiUSIIL phishing, HTTPS, other forms": (pg["https"] & ~(pg["www"] & ~pg["path"]) & (Py == 1), 1),
        "PhiUSIIL phishing, plain HTTP": (~pg["https"] & (Py == 1), 1),
    }

    v1, v2, v3, v4 = [], [], [], []
    for d in DEFS:
        for mn in MODELS:
            t1 = time.time()
            m, view, thr = E.fit(d, mn, S)
            # V1 clean
            p = m.predict_proba(E.feat(te_urls, view))[:, 1]
            for name, th in [("0.5 (default)", 0.5), ("1 % false-alarm (paper)", thr)]:
                pred = (p > th).astype(int)
                v1.append({"Defence": SHORT[d], "Model": mn, "Threshold": name, "Threshold_value": th,
                           "Accuracy": accuracy_score(te_y, pred) * 100, "F1": f1_score(te_y, pred) * 100,
                           "ROC_AUC": roc_auc_score(te_y, p) * 100, "N": len(te_y)})
            # V2 synthetic per test
            rates = {}
            for k, (urls, lab) in S["tests"].items():
                pp = m.predict_proba(E.feat(urls, view))[:, 1]
                for name, th in [("0.5", 0.5), ("paper", thr)]:
                    r = (pp > th).mean() * 100
                    rates[(k, name)] = r
                    v2.append({"Defence": SHORT[d], "Model": mn, "Threshold": name, "Test": k,
                               "Kind": "Detection" if lab == 1 else "False alarm", "Rate": r,
                               "N": len(urls)})
            for name in ("0.5", "paper"):
                det = np.mean([rates[(k, name)] for k in S["tests"] if k[:2] in ("P1", "P2", "P3", "P4", "P5")])
                fa = np.mean([rates[(k, name)] for k in S["tests"] if k[:2] in ("L1", "L2", "L3", "L4")])
                v2.append({"Defence": SHORT[d], "Model": mn, "Threshold": name, "Test": "SUMMARY",
                           "Kind": f"det={det:.2f} fa={fa:.2f}", "Rate": (det + 100 - fa) / 2, "N": 0})
            # V3 real LegitPhish subgroups
            for gname, (mask, lab) in real_groups.items():
                n = int(mask.sum())
                rate = ((p[mask] > thr).mean() * 100) if n else np.nan
                v3.append({"Defence": SHORT[d], "Model": mn, "Group": gname, "N": n,
                           "Measure": "Detection rate" if lab == 1 else "False-alarm rate", "Rate": rate})
            # V4 real PhiUSIIL
            pp = m.predict_proba(E.feat(list(PU), view))[:, 1]
            for gname, (mask, lab) in phi_groups.items():
                n = int(mask.sum())
                v4.append({"Defence": SHORT[d], "Model": mn, "Group": gname, "N": n,
                           "Measure": "Detection rate" if lab == 1 else "False-alarm rate",
                           "Rate": (pp[mask] > thr).mean() * 100})
            print(f"{SHORT[d]} {mn}: {time.time() - t1:.0f}s", flush=True)

    for name, rows in [("v1_clean_rerun", v1), ("v2_benchmark_breakdown", v2),
                       ("v3_real_subgroups_legitphish", v3), ("v4_real_subgroups_phiusiil", v4)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "v_meta.json").write_text(json.dumps({
        "seed": 42, "train_urls": len(S["U_tr"]), "test_urls": len(te_urls),
        "phiusiil_urls": int(len(PU)), "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    print("done", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
