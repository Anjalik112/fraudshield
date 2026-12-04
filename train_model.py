"""Step 3: train the fraud model and measure it honestly.

Run:  python train_model.py
Reads data/train.parquet and data/test.parquet, writes models/xgb_fraud.json and
models/metrics.json.

What it does:
1. Holds back the last part of train (hours 450-549) as a VALIDATION set. The threshold
   is chosen there. The test set is touched only once, at the very end.
2. Compares three things: the bank's old rule, logistic regression, and XGBoost.
3. Scores with PR-AUC, precision and recall (not accuracy), and picks the decision
   threshold by money: a missed fraud costs far more than a false alarm.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA, MODELS = Path("data"), Path("models")
MODELS.mkdir(exist_ok=True)
VALID_FROM_STEP = 450

# Money assumptions for choosing the threshold (stated, so they can be changed)
COST_MISSED_FRAUD = 1.0   # we lose the fraud amount (counted per transaction below)
COST_FALSE_ALARM = 500.0  # a blocked genuine payment: support call, angry customer (~Rs 500)

FEATURES = [
    "is_transfer", "log_amount", "hour_of_day", "sender_balance_before", "share_of_balance",
    "empties_account", "sender_balance_error", "receiver_balance_error",
    "receiver_zero_before_and_after", "amount_at_cap", "receiver_prior_txns",
]

full_train = pd.read_parquet(DATA / "train.parquet")
test = pd.read_parquet(DATA / "test.parquet")
train = full_train[full_train["step"] < VALID_FROM_STEP]
valid = full_train[full_train["step"] >= VALID_FROM_STEP]
print(f"train {len(train):,} | valid {len(valid):,} | test {len(test):,} rows")


def report(name, y, score, flag):
    """Metrics for one model. score: probability-like; flag: 0/1 decision."""
    out = {
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "precision": round(float(precision_score(y, flag, zero_division=0)), 4),
        "recall": round(float(recall_score(y, flag)), 4),
        "flagged": int(flag.sum()),
        "frauds_caught": int((flag & (y == 1)).sum()),
        "frauds_total": int(y.sum()),
    }
    print(f"{name:<22} PR-AUC {out['pr_auc']:.3f}  precision {out['precision']:.3f}  "
          f"recall {out['recall']:.3f}  caught {out['frauds_caught']:,}/{out['frauds_total']:,}  "
          f"flagged {out['flagged']:,}")
    return out


def best_threshold(y, prob, amount):
    """Threshold with the lowest total cost on the validation set."""
    best = (None, np.inf)
    for t in np.linspace(0.01, 0.99, 99):
        flag = prob >= t
        missed = amount[(~flag) & (y == 1)].sum() * COST_MISSED_FRAUD
        alarms = ((flag) & (y == 0)).sum() * COST_FALSE_ALARM
        if missed + alarms < best[1]:
            best = (float(t), float(missed + alarms))
    return best


ytr, yva, yte = train["isFraud"].values, valid["isFraud"].values, test["isFraud"].values
amount_va = np.expm1(valid["log_amount"].values)
amount_te = np.expm1(test["log_amount"].values)

# --- Baseline 1: a simple hand-written rule, like the bank's (big transfer that empties the account)
print("\n=== TEST results ===")
rule = ((test["is_transfer"] == 1) & (test["empties_account"] == 1) & (test["log_amount"] > np.log1p(200_000))).astype(int).values
results = {"simple_rule": report("simple rule", yte, rule, rule)}

# --- Baseline 2: logistic regression (a linear model)
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
logreg.fit(train[FEATURES], ytr)
t_lr, _ = best_threshold(yva, logreg.predict_proba(valid[FEATURES])[:, 1], amount_va)
p_lr = logreg.predict_proba(test[FEATURES])[:, 1]
results["logistic_regression"] = report("logistic regression", yte, p_lr, (p_lr >= t_lr).astype(int))

# --- Main model: XGBoost
# scale_pos_weight tells the model a fraud example matters as much as ~440 normal ones
spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
xgb = XGBClassifier(
    n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=spw, eval_metric="aucpr", early_stopping_rounds=30, n_jobs=-1, random_state=42,
)
xgb.fit(train[FEATURES], ytr, eval_set=[(valid[FEATURES], yva)], verbose=False)
p_va = xgb.predict_proba(valid[FEATURES])[:, 1]
threshold, _ = best_threshold(yva, p_va, amount_va)
p_te = xgb.predict_proba(test[FEATURES])[:, 1]
flag_te = (p_te >= threshold).astype(int)
results["xgboost"] = report("XGBoost", yte, p_te, flag_te)

# Money view on the test week
missed = amount_te[(flag_te == 0) & (yte == 1)].sum()
caught = amount_te[(flag_te == 1) & (yte == 1)].sum()
false_alarms = int(((flag_te == 1) & (yte == 0)).sum())
print(f"\nXGBoost threshold {threshold:.2f} (chosen on validation by cost)")
print(f"fraud money stopped: {caught:,.0f} | missed: {missed:,.0f} | false alarms: {false_alarms:,}")

# Precision in the top 100 / 500 most suspicious transactions (what an analyst team reviews daily)
order = np.argsort(-p_te)
for k in (100, 500):
    print(f"precision@{k}: {yte[order[:k]].mean():.3f}")

print("\n=== What the model relies on (XGBoost gain) ===")
imp = pd.Series(xgb.get_booster().get_score(importance_type="gain")).reindex(FEATURES).fillna(0)
print((imp / imp.sum()).sort_values(ascending=False).round(3).to_string())

xgb.save_model(MODELS / "xgb_fraud.json")
results["xgboost"].update(threshold=threshold, best_iteration=int(xgb.best_iteration),
                          test_fraud_rate=round(float(yte.mean()), 4))
(MODELS / "metrics.json").write_text(json.dumps(results, indent=2))
print("\nSaved models/xgb_fraud.json and models/metrics.json")
