#!/usr/bin/env python3
"""Cross-cohort versions of the model-family (A5) and floor-sweep (R2) checks.

A5 and R2 in analysis.py use within-cohort 5-fold CV. This script repeats both
as train-on-one-cohort, test-on-the-other, with the same floor, mask, rank
transform and F-test top-500 as analysis.py. AddNeuroMed centres only (DCR out).

Usage (from the repo root):
    python checks/xcohort_robust.py [OUT_JSON]      # default output/xcohort_robust.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import analysis as A  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "output", "xcohort_robust.json")
A.CONFIG["EXCLUDE_SITES"] = ["DCR"]
D, info = A.load_data()
S = A.CONFIG["SEED"]
FAMILIES = {
    "XGBoost": lambda: A.make_xgb(),
    "L2 logistic": lambda: LogisticRegression(C=1.0, max_iter=2000, random_state=S),
    "Random forest": lambda: RandomForestClassifier(n_estimators=500, random_state=S, n_jobs=A.NTHREAD),
}
out = {"versions": A.versions(), "data": info, "model_family": {}, "floor_sweep": {}}
for a, b in A.directions():
    Xa, ya, Xb, yb = D[a]["X"], D[a]["y"], D[b]["X"], D[b]["y"]
    tag = f"{a[-2:]}->{b[-2:]}"
    T = A.floor_of(Xa)
    for rule in ("STRICT-100", "DETECTED"):
        Atr, Bte, n = A.prep(Xa, Xb, rule, T)
        sel = SelectKBest(f_classif, k=min(A.CONFIG["N_TOP"], Atr.shape[1])).fit(Atr, ya)
        row = {}
        for name, make in FAMILIES.items():
            m = make().fit(sel.transform(Atr), ya)
            row[name] = float(roc_auc_score(yb, m.predict_proba(sel.transform(Bte))[:, 1]))
        out["model_family"][f"{tag}|{rule}"] = row
        print(tag, rule, {k: round(v, 3) for k, v in row.items()}, flush=True)
    for k in A.CONFIG["FLOOR_KS"]:
        Tk = A.floor_of(Xa, k=k)
        row = {}
        for rule in ("STRICT-100", "DETECTED"):
            Atr, Bte, n = A.prep(Xa, Xb, rule, Tk)
            row[rule] = dict(auc=float(roc_auc_score(yb, A.fit_score(Atr, ya, Bte))), n_probes=n)
        out["floor_sweep"][f"{tag}|k={k}"] = row
        print(tag, f"k={k}", row["STRICT-100"]["n_probes"], round(row["STRICT-100"]["auc"], 3),
              round(row["DETECTED"]["auc"], 3), flush=True)
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(out, f, indent=1, default=A._jsonable)
print("done ->", out_path)
