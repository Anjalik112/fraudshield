"""Data drift check with the Population Stability Index (PSI): is new traffic still like the training data?

PSI compares two distributions of one feature, bucketed by the reference data's deciles:
    PSI = sum over buckets of (current% - reference%) * ln(current% / reference%)
Common reading: < 0.1 stable, 0.1-0.25 some shift (watch), > 0.25 large shift (investigate / retrain).

Here: reference = PaySim training hours 1-449, current = the test week (hours 550+), the same split the
model was evaluated on. Also day by day, to see when the shift starts, and the model's score distribution
(prediction drift), which needs no labels and so works in production too.

Run from the project folder:   python monitoring/drift.py
Writes reports/drift.json and reports/drift_by_day.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realistic_features import FEATURES, LABELS, load

EPS = 1e-4


def psi(ref, cur, bins=10):
    """PSI with reference-decile buckets. Repeated values (e.g. many zeros) collapse buckets, which is fine."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:                       # (almost) constant or binary feature: compare category shares
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([(ref == c).mean() for c in cats])
        c = np.array([(cur == c).mean() for c in cats])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def level(v):
    return "stable" if v < 0.1 else "watch" if v < 0.25 else "large shift"


def main():
    df = load()
    df = df[df.type.isin(["TRANSFER", "CASH_OUT"])] if "type" in df else df
    model = xgb.XGBClassifier()
    model.load_model("models/xgb_fraud_realistic.json")
    df["score"] = model.predict_proba(df[FEATURES])[:, 1]
    ref, cur = df[df.step < 450], df[df.step >= 550]

    rows = [{"feature": f, "label": LABELS.get(f, f), "psi": round(psi(ref[f], cur[f]), 4)} for f in FEATURES]
    rows.append({"feature": "score", "label": "model score (prediction drift)", "psi": round(psi(ref.score, cur.score), 4)})
    for r in rows:
        r["level"] = level(r["psi"])
    rows.sort(key=lambda r: -r["psi"])

    # day by day: when does it start?
    df["day"] = (df.step - 1) // 24 + 1
    days = []
    for d, g in df[df.step >= 450].groupby("day"):
        days.append({"day": int(d), "rows": len(g), "fraud_rate": round(float(g.isFraud.mean()), 5),
                     "score_psi": round(psi(ref.score, g.score), 4),
                     "max_feature_psi": round(max(psi(ref[f], g[f]) for f in FEATURES), 4)})

    out = {"reference": f"hours 1-449, {len(ref):,} rows, fraud {ref.isFraud.mean():.3%}",
           "current": f"hours 550+, {len(cur):,} rows, fraud {cur.isFraud.mean():.3%}",
           "thresholds": "PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 large shift",
           "features": rows, "by_day": days}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(8, 3.5))
    x = [d["day"] for d in days]
    ax.plot(x, [max(d["score_psi"], 0.005) for d in days], marker="o", label="model score PSI")
    ax.plot(x, [max(d["max_feature_psi"], 0.005) for d in days], marker="s", label="largest feature PSI")
    ax.axhline(0.1, ls=":", c="grey")
    ax.axhline(0.25, ls="--", c="grey")
    ax.set_xlabel("day of simulation")
    ax.set_ylabel("PSI vs training days")
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("PaySim drift after training (dotted 0.1 = watch, dashed 0.25 = act)")
    fig.tight_layout()
    fig.savefig("reports/drift_by_day.png", dpi=140)

    print(out["reference"], "|", out["current"])
    for r in rows:
        print(f"  {r['psi']:>8.3f}  {r['level']:<11}  {r['label']}")
    print("by day:", [(d["day"], d["score_psi"]) for d in days])


if __name__ == "__main__":
    main()
