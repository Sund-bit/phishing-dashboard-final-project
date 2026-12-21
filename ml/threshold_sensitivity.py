"""
Threshold sensitivity of the main result (response to review).

The paper fixes each model's threshold at a 1 % false-alarm budget on clean legitimate validation
URLs. This script re-trains D0 (standard) and D6 (proposed) for all four classifiers and the same
three seeds as the main experiments, and reports the benchmark at BOTH operating points:
  * "1% FA"  : threshold = 99th percentile of clean legitimate validation scores (paper)
  * "0.5"    : the library default decision threshold
It also runs a Wilcoxon signed-rank test of D6 - D0 on the 12 model-seed pairs at each threshold.

    python ml/threshold_sensitivity.py
Writes frontend/public/research-data/t1_threshold_raw.csv, t1_threshold_summary.csv,
t1_threshold_significance.csv
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score

import extended as E

OUT = E.OUT
SEEDS = [42, 1, 2]
DEFS = {"D0": "D0 Standard (16 features)",
        "D6": "D6 Proposed: mixed FRT (clean + 2 copies) + suspicious-domain"}
P_TESTS = ("P1", "P2", "P3", "P4", "P5")
L_TESTS = ("L1", "L2", "L3", "L4")


def evaluate(m, view, thr, tests):
    probs = {k: m.predict_proba(E.feat(urls, view))[:, 1] for k, (urls, _) in tests.items()}
    rows = {}
    for name, th in [("1% FA", thr), ("0.5", 0.5)]:
        rate = {k: (p > th).mean() * 100 for k, p in probs.items()}
        det = np.mean([rate[k] for k in tests if k[:2] in P_TESTS])
        fa = np.mean([rate[k] for k in tests if k[:2] in L_TESTS])
        yc = np.r_[np.ones(len(probs["P0 Clean phishing"])), np.zeros(len(probs["L0 Clean legitimate"]))]
        pc = np.r_[probs["P0 Clean phishing"], probs["L0 Clean legitimate"]] > th
        rows[name] = {"Threshold_value": th, "Clean_accuracy": accuracy_score(yc, pc) * 100,
                      "Clean_F1": f1_score(yc, pc) * 100, "Clean_false_alarm": rate["L0 Clean legitimate"],
                      "Avg_detection": det, "Avg_false_alarm": fa, "RBA": (det + 100 - fa) / 2}
    return rows


def main():
    t0 = time.time()
    U, y = E.load_legitphish()
    raw = []
    for seed in SEEDS:
        S = E.prepare(U, y, seed)
        for short, d in DEFS.items():
            for mn in E.MODELS:
                t1 = time.time()
                m, view, thr = E.fit(d, mn, S)
                for th_name, r in evaluate(m, view, thr, S["tests"]).items():
                    raw.append({"Seed": seed, "Defence": short, "Model": mn, "Threshold": th_name, **r})
                pd.DataFrame(raw).to_csv(OUT / "t1_threshold_raw.csv", index=False)
                print(f"[seed {seed}] {short} {mn:18s} {time.time() - t1:5.0f}s  "
                      f"RBA@1%={raw[-2]['RBA']:.2f}  RBA@0.5={raw[-1]['RBA']:.2f}", flush=True)
        for v in list(E._CACHE):
            for u in S["aug_urls"]:
                E._CACHE[v].pop(u, None)

    d = pd.DataFrame(raw)
    cols = ["Threshold_value", "Clean_accuracy", "Clean_F1", "Clean_false_alarm",
            "Avg_detection", "Avg_false_alarm", "RBA"]
    agg = d.groupby(["Threshold", "Defence", "Model"])[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(OUT / "t1_threshold_summary.csv", index=False)

    sig = []
    for th in ["1% FA", "0.5"]:
        A = d[(d.Threshold == th) & (d.Defence == "D6")].set_index(["Seed", "Model"])
        B = d[(d.Threshold == th) & (d.Defence == "D0")].set_index(["Seed", "Model"])
        idx = A.index.intersection(B.index)
        for mt in ["RBA", "Avg_detection", "Avg_false_alarm", "Clean_accuracy", "Clean_F1"]:
            diff = (A.loc[idx, mt] - B.loc[idx, mt]).to_numpy()
            sig.append({"Threshold": th, "Metric": mt, "Pairs": len(diff),
                        "D0_mean": B.loc[idx, mt].mean(), "D6_mean": A.loc[idx, mt].mean(),
                        "Mean_difference": diff.mean(), "Pairs_D6_higher": int((diff > 0).sum()),
                        "Wilcoxon_p_value": wilcoxon(diff).pvalue if np.any(diff != 0) else np.nan})
    s = pd.DataFrame(sig)
    s.to_csv(OUT / "t1_threshold_significance.csv", index=False)
    print(s.round(4).to_string())
    print("done", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
