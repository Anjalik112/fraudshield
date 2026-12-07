"""Phase 3, Step 3: does looking at the network catch more laundering?

Run (from the project folder):   python graph/train_aml_model.py
Reads data/aml/features.parquet, writes models/aml_xgb_graph.json, reports/aml_results.json
and reports/aml_predictions_test.parquet (used by find_rings.py).

Same XGBoost, two feature sets:
  A. transaction only: amount, time, payment format, currency, cross-bank...
  B. transaction + graph: plus fan-in/fan-out, pass-through, cycles, history of the pair...

Split by time (no peeking at the future): train 1-6 Sep, validation 7-8 Sep (threshold
chosen here), test 9-10 Sep (touched once). Scored with PR-AUC and F1 for the laundering
class, the usual metrics for this dataset, and recall per laundering pattern.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

AML, MODELS, REPORTS = Path("data/aml"), Path("models"), Path("reports")
MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)

TEXT = ["src", "dst", "Payment Currency", "Payment Format", "pattern"]
# Read without the text columns (5 million strings each would need several GB of memory)
all_cols = pq.ParquetFile(AML / "features.parquet").schema.names
f = pd.read_parquet(AML / "features.parquet", columns=[c for c in all_cols if c not in TEXT])
f["day"] = (f["minute"] // 1440).astype(np.int8)
num = f.columns.difference(["label", "attempt", "minute", "day"])
f[num] = f[num].astype(np.float32)
META = ["minute", "amount", "label", "attempt", "day"]
GRAPH = ["src_out_deg", "src_out_distinct", "src_in_deg", "src_in_distinct", "dst_in_deg", "dst_in_distinct",
         "dst_out_deg", "dst_out_distinct", "src_in_24h", "src_out_24h", "dst_in_24h", "dst_out_24h",
         "src_forward_ratio_24h", "src_mins_since_in", "dst_mins_since_in", "pair_prior_txns", "reverse_edge", "cycle3",
         "src_out_distinct_24h", "dst_in_distinct_24h", "src_mins_since_out", "dst_mins_since_out",
         "src_ach_out_share", "src_ach_in_share", "dst_ach_in_share", "amount_vs_src_usual"]
TXN = [c for c in f.columns if c not in META + GRAPH]

train, valid, test = f[f["day"] <= 5], f[f["day"].between(6, 7)], f[f["day"] >= 8].copy()
del f
# the text columns are only needed for the test days (pattern names, accounts for find_rings.py)
test_text = pd.read_parquet(AML / "features.parquet", columns=TEXT + ["minute"], filters=[("minute", ">=", 8 * 1440)])
for c in TEXT:
    test[c] = test_text[c].to_numpy()
del test_text
for name, part in (("train (1-6 Sep)", train), ("valid (7-8 Sep)", valid), ("test (9-10 Sep)", test)):
    print(f"{name:<17} {len(part):>9,} transactions, {part['label'].sum():>5,} laundering ({part['label'].mean():.3%})")


def fit(cols):
    spw = (train["label"] == 0).sum() / train["label"].sum()
    m = XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=5, scale_pos_weight=spw, eval_metric="aucpr", early_stopping_rounds=50,
                      tree_method="hist", n_jobs=-1, random_state=42)
    m.fit(train[cols], train["label"], eval_set=[(valid[cols], valid["label"])], verbose=False)
    pv = m.predict_proba(valid[cols])[:, 1]
    ts = np.unique(np.quantile(pv, np.linspace(0.95, 0.99999, 400)))
    f1s = [f1_score(valid["label"], pv >= t) for t in ts]
    return m, float(ts[int(np.argmax(f1s))])


def evaluate(name, m, cols, thr):
    p = m.predict_proba(test[cols])[:, 1]
    y = test["label"].to_numpy()
    flag = p >= thr
    order = np.argsort(-p)
    res = {
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "f1": round(float(f1_score(y, flag)), 4),
        "precision": round(float(precision_score(y, flag, zero_division=0)), 4),
        "recall": round(float(recall_score(y, flag)), 4),
        "flagged": int(flag.sum()),
        "precision_at_500": round(float(y[order[:500]].mean()), 4),
        "threshold": round(thr, 4),
        "best_iteration": int(m.best_iteration),
    }
    per = test.assign(caught=flag)[test["label"] == 1].groupby("pattern")["caught"].agg(["sum", "count"])
    res["recall_by_pattern"] = {k: round(v["sum"] / v["count"], 3) for k, v in per.iterrows()}
    print(f"{name:<24} PR-AUC {res['pr_auc']:.3f} | F1 {res['f1']:.3f} | precision {res['precision']:.3f} "
          f"| recall {res['recall']:.3f} | flagged {res['flagged']:,} | precision@500 {res['precision_at_500']:.3f}")
    return res, p


print(f"\n{len(TXN)} transaction features, {len(GRAPH)} graph features\n=== TEST (9-10 Sep) ===")
results, preds = {}, {}
for name, cols in (("A. transaction only", TXN), ("B. transaction + graph", TXN + GRAPH)):
    m, thr = fit(cols)
    results[name], preds[name] = evaluate(name, m, cols, thr)
    model_b = m

print("\nRecall by laundering pattern (test):")
pats = sorted(results["B. transaction + graph"]["recall_by_pattern"])
counts = test[test["label"] == 1]["pattern"].value_counts()
print(f"  {'pattern':<16}{'count':>7}{'A: txn only':>14}{'B: + graph':>13}")
for p in pats:
    a = results["A. transaction only"]["recall_by_pattern"].get(p, 0)
    b = results["B. transaction + graph"]["recall_by_pattern"].get(p, 0)
    print(f"  {p:<16}{counts.get(p, 0):>7}{a:>14.2f}{b:>13.2f}")

imp = pd.Series(model_b.get_booster().get_score(importance_type="gain")).reindex(TXN + GRAPH).fillna(0)
imp = (imp / imp.sum()).sort_values(ascending=False)
print("\nTop 12 features of model B (share of gain):")
print("\n".join(f"  {k:<24}{v:.3f}{'  (graph)' if k in GRAPH else ''}" for k, v in imp.head(12).items()))
print(f"graph features' total share: {imp[GRAPH].sum():.2f}")

model_b.save_model(MODELS / "aml_xgb_graph.json")
results["feature_importance_top12"] = {k: round(float(v), 4) for k, v in imp.head(12).items()}
results["graph_importance_share"] = round(float(imp[GRAPH].sum()), 3)
(REPORTS / "aml_results.json").write_text(json.dumps(results, indent=2))
out = test[["minute", "src", "dst", "amount", "Payment Currency", "Payment Format", "label", "pattern", "attempt"]].copy()
out["score_txn_only"] = preds["A. transaction only"]
out["score_graph"] = preds["B. transaction + graph"]
out["flag"] = out["score_graph"] >= results["B. transaction + graph"]["threshold"]
out.to_parquet(REPORTS / "aml_predictions_test.parquet", index=False)
print("\nSaved models/aml_xgb_graph.json, reports/aml_results.json, reports/aml_predictions_test.parquet")
