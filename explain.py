"""Step 5: explain the model's decisions with SHAP.

Run:  python explain.py
Needs models/xgb_fraud_realistic.json (from leakage_check.py).
Writes reports/shap_summary.png and reports/explanations.txt.

A bank can't block a customer's payment without a reason, and regulators expect models to
be explainable. SHAP splits each prediction into "how much each feature pushed it towards
fraud or towards normal".
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from xgboost import XGBClassifier

from realistic_features import FEATURES, LABELS, load

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

model = XGBClassifier()
model.load_model("models/xgb_fraud_realistic.json")

df = load()
test = df[df["_part"] == "test"].reset_index(drop=True)
X = test[FEATURES]
prob = model.predict_proba(X)[:, 1]

# SHAP values for the test week (a 20k sample keeps it fast; every fraud is included)
rng = np.random.default_rng(42)
idx = np.union1d(np.flatnonzero(test["isFraud"] == 1),
                 rng.choice(len(test), size=min(20_000, len(test)), replace=False))
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X.iloc[idx])

# 1. Global picture: which features matter most, and in which direction
shap.summary_plot(sv, X.iloc[idx].rename(columns=LABELS), show=False, max_display=11)
plt.title("What pushes a transaction towards fraud (SHAP, test week)")
plt.tight_layout()
plt.savefig(REPORTS / "shap_summary.png", dpi=150)
plt.close()
print("Saved reports/shap_summary.png")


def fmt(feature, value):
    if feature == "log_amount":
        return f"Rs {np.expm1(value):,.0f}"
    if feature == "share_of_balance":
        return f"{value:.0%}" if value < 100 else "far more than the balance"
    if feature in ("sender_balance_before", "receiver_prior_amount"):
        return f"Rs {value:,.0f}"
    if feature == "receiver_hours_since_last":
        return "first payment" if value < 0 else f"{value:.0f} h"
    if feature in ("is_transfer", "drains_balance", "sender_balance_zero", "amount_at_cap"):
        return "yes" if value else "no"
    return f"{value:g}"


def explain(i, title):
    """Top 4 reasons for one transaction (i = row in test)."""
    row = X.iloc[[i]]
    contrib = explainer.shap_values(row)[0]
    order = np.argsort(-np.abs(contrib))[:4]
    lines = [f"--- {title}",
             f"    fraud probability {prob[i]:.1%} | actually {'FRAUD' if test.isFraud[i] else 'normal'} | "
             f"amount Rs {test.amount[i]:,.0f} | {'TRANSFER' if test.is_transfer[i] else 'CASH_OUT'}"]
    for j in order:
        f = FEATURES[j]
        arrow = "towards FRAUD " if contrib[j] > 0 else "towards normal"
        lines.append(f"    {arrow}  {LABELS[f]} = {fmt(f, row.iloc[0, j])}  ({contrib[j]:+.2f})")
    return "\n".join(lines)


threshold = 0.5
y = test["isFraud"].values
caught = np.flatnonzero((prob >= threshold) & (y == 1))
false_alarm = np.flatnonzero((prob >= threshold) & (y == 0))
missed = np.flatnonzero((prob < threshold) & (y == 1))

out = ["2. Why did the model decide this? (one example of each case)\n"]
if len(caught):
    out.append(explain(caught[np.argmax(prob[caught])], "Caught fraud (most confident)"))
if len(false_alarm):
    out.append(explain(false_alarm[np.argmax(prob[false_alarm])], "False alarm (normal payment flagged)"))
if len(missed):
    out.append(explain(missed[np.argmin(prob[missed])], "Missed fraud (model was most wrong)"))
out.append(f"\ncounts at threshold {threshold}: caught {len(caught):,} | false alarms {len(false_alarm):,} | missed {len(missed):,}")
text = "\n\n".join(out)
print("\n" + text)
(REPORTS / "explanations.txt").write_text(text, encoding="utf-8")
print("\nSaved reports/explanations.txt")
