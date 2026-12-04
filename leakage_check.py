"""Step 4: a perfect score is a warning sign. Find out why, then fix it.

Run:  python leakage_check.py

The first model scored PR-AUC 1.000 with 1 false alarm in 83,731 transactions. Real fraud
models never do that, so something in the data is giving the answer away ("leakage").

1. Look at the top feature, sender_balance_error, for fraud vs normal transactions.
2. Retrain using only features a real bank would have, computed the way a real bank
   would compute them, and compare.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score
from xgboost import XGBClassifier

DATA, MODELS = Path("data"), Path("models")
VALID_FROM_STEP = 450

train_full = pd.read_parquet(DATA / "train.parquet")
test = pd.read_parquet(DATA / "test.parquet")

# ---------------------------------------------------------------- 1. the evidence
print("=== 1. Does the sender's balance arithmetic add up? ===")
print("sender_balance_error = balance before - amount - balance after (should be 0 in a real bank)\n")
for name, d in (("normal", train_full[train_full.isFraud == 0]), ("fraud", train_full[train_full.isFraud == 1])):
    err = d["sender_balance_error"]
    print(f"{name:<7} error exactly 0: {(err == 0).mean():6.1%}   error not 0: {(err != 0).mean():6.1%}")
zero_fraud = (train_full.loc[train_full.isFraud == 1, "sender_balance_error"] == 0).mean()
zero_norm = (train_full.loc[train_full.isFraud == 0, "sender_balance_error"] == 0).mean()
print("\nIn a real bank the books always add up, so this error would always be 0 and tell you nothing.")
print(f"Here it is 0 for {zero_fraud:.1%} of frauds but {zero_norm:.1%} of normal transactions.")
if abs(zero_fraud - zero_norm) > 0.3:
    print("-> The simulator's bookkeeping differs between fraud and normal rows, so it reveals the label.")
    print("   A model that learns this would fail in a real bank.")

# ---------------------------------------------------------------- 2. realistic features
# Recompute from columns a bank knows BEFORE approving the payment:
# the amount, the sender's balance before, the type, the time, and the receiver's history.
both = pd.concat([train_full.assign(_part="train"), test.assign(_part="test")], ignore_index=True)
both = both.sort_values("step", kind="stable").reset_index(drop=True)
both["amount"] = np.expm1(both["log_amount"])
both["drains_balance"] = (both["amount"] >= both["sender_balance_before"]).astype(int)
both["sender_balance_zero"] = (both["sender_balance_before"] == 0).astype(int)
# receiver history, using only EARLIER transactions (shift(1) excludes the current one)
g = both.groupby("nameDest")["amount"]
both["receiver_prior_amount"] = g.cumsum() - both["amount"]
both["receiver_hours_since_last"] = both["step"] - both.groupby("nameDest")["step"].shift(1)
both["receiver_hours_since_last"] = both["receiver_hours_since_last"].fillna(-1)

LEAKY = ["is_transfer", "log_amount", "hour_of_day", "sender_balance_before", "share_of_balance",
         "empties_account", "sender_balance_error", "receiver_balance_error",
         "receiver_zero_before_and_after", "amount_at_cap", "receiver_prior_txns"]
REALISTIC = ["is_transfer", "log_amount", "hour_of_day", "sender_balance_before", "share_of_balance",
             "drains_balance", "sender_balance_zero", "amount_at_cap", "receiver_prior_txns",
             "receiver_prior_amount", "receiver_hours_since_last"]

tr_all = both[both._part == "train"]
tr, va = tr_all[tr_all.step < VALID_FROM_STEP], tr_all[tr_all.step >= VALID_FROM_STEP]
te = both[both._part == "test"]


def fit_and_score(features, label):
    spw = (tr.isFraud == 0).sum() / max((tr.isFraud == 1).sum(), 1)
    m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                      early_stopping_rounds=30, n_jobs=-1, random_state=42)
    m.fit(tr[features], tr.isFraud, eval_set=[(va[features], va.isFraud)], verbose=False)
    # threshold: best F1 on validation (simple and easy to explain; cost-based comes later)
    pv = m.predict_proba(va[features])[:, 1]
    ts = np.linspace(0.05, 0.95, 91)
    f1 = [2 * precision_score(va.isFraud, pv >= t, zero_division=0) * recall_score(va.isFraud, pv >= t)
          / max(precision_score(va.isFraud, pv >= t, zero_division=0) + recall_score(va.isFraud, pv >= t), 1e-9)
          for t in ts]
    t = float(ts[int(np.argmax(f1))])
    p = m.predict_proba(te[features])[:, 1]
    y = te.isFraud.values
    order = np.argsort(-p)
    res = {
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "precision": round(float(precision_score(y, p >= t, zero_division=0)), 3),
        "recall": round(float(recall_score(y, p >= t)), 3),
        "precision_at_500": round(float(y[order[:500]].mean()), 3),
        "threshold": round(t, 2),
    }
    print(f"{label:<22} PR-AUC {res['pr_auc']:.3f}  precision {res['precision']:.3f}  "
          f"recall {res['recall']:.3f}  precision@500 {res['precision_at_500']:.3f}")
    return m, res


print("\n=== 2. Same model, two feature sets (test week) ===")
print(f"test fraud rate: {te.isFraud.mean():.2%} (a model guessing randomly gets PR-AUC ~ this)")
_, leaky_res = fit_and_score(LEAKY, "with leaky features")
model, real_res = fit_and_score(REALISTIC, "realistic features")

print("\n=== What the realistic model relies on ===")
imp = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(REALISTIC).fillna(0)
print((imp / imp.sum()).sort_values(ascending=False).round(3).to_string())

model.save_model(MODELS / "xgb_fraud_realistic.json")
(MODELS / "leakage_check.json").write_text(json.dumps(
    {"leaky": leaky_res, "realistic": real_res, "realistic_features": REALISTIC,
     "test_fraud_rate": round(float(te.isFraud.mean()), 4)}, indent=2))
print("\nSaved models/xgb_fraud_realistic.json and models/leakage_check.json")
