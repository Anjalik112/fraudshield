"""A calibrated decision model on the investigator's findings (no LLM needed, runs on all 472 cases).

Why: the rule (file a SAR when similar past alerts were laundering 50%+ of the time) is right 83% of the
time but closes every innocent ring wrongly as SAR (0/9) and misses many laundering lone alerts.
The LLM agent matched the rule but did not beat it. Here the agent's tools produce structured findings
(case shape, typologies, account behaviour, model scores, base rate) and a small, calibrated model turns
them into the decision. The LLM is kept for what it is good at: reading the evidence and writing a cited report.

Every feature comes from the same tools the agent calls; none reads the labels. Evaluation: 10 x repeated
stratified 5-fold cross-validation over all 472 cases (cases share no accounts, so folds do not leak),
out-of-fold probabilities, decision threshold chosen inside each training fold.

Run from the project folder:   python agent/decision_model.py
Writes reports/decision_model.json and models/decision_model.joblib (refit on all cases, for the API).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from tools import Investigator  # noqa: E402

PATTERNS = {"fan-in": "fan_in", "fan-out": "fan_out", "pass-through": "pass_through", "cycle": "cycle",
            "scatter-gather": "scatter_gather", "layering chain": "layering_chain"}


def case_features(inv: Investigator, case_id: str) -> dict:
    """The findings an investigator would collect, as numbers. Uses only the agent's tools."""
    case = inv.get_case(case_id)
    stats = inv.alert_statistics(case_id)
    typ = inv.match_typology(case_id)
    t = pd.DataFrame(case["transfers"])
    f = {"n_transfers": case["n_transfers"], "n_accounts": case["n_accounts"],
         "is_ring": int(case["n_transfers"] > 1), "hours_spanned": typ["hours_spanned"],
         "n_currencies": len(case["currencies"]), "log_total_amount": float(np.log1p(t.amount.sum())),
         "log_max_amount": float(np.log1p(t.amount.max())),
         "top_model_score": stats["top_model_score"], "mean_model_score": float(t.model_score.mean()),
         "past_hit_rate": stats["hit_rate"], "past_cases": stats["past_cases"],
         "share_ach": float((t.format == "ACH").mean()), "share_cash": float((t.format == "Cash").mean()),
         "cross_currency_accounts": 0}
    found = Counter()
    for p in typ["patterns_found"]:
        for key, name in PATTERNS.items():
            if p["pattern"].startswith(key):
                found[name] += 1
    f.update({f"typ_{n}": found[n] for n in PATTERNS.values()})
    f["n_typologies"] = sum(found.values())
    # account behaviour, from account_history (at most 15 accounts per case, to keep it quick)
    hist = [inv.account_history(a) for a in case["accounts"][:15]]
    hist = [h for h in hist if "error" not in h]
    deg = [h["distinct_payees"] + h["distinct_payers"] for h in hist]
    f.update({"acct_max_flagged": max(h["n_flagged"] for h in hist), "acct_mean_degree": float(np.mean(deg)),
              "acct_max_degree": max(deg), "acct_min_activity": min(h["n_in"] + h["n_out"] for h in hist),
              "acct_share_self_transfers": float(np.mean([h["self_transfers"] > 0 for h in hist])),
              "acct_share_multi_currency": float(np.mean([len(h["totals_by_currency"]) > 1 for h in hist])),
              "acct_share_multi_format": float(np.mean([len(h["formats"]) > 1 for h in hist]))})
    return f


def best_threshold(y, p):
    grid = np.linspace(0.1, 0.9, 81)
    return float(grid[int(np.argmax([((p >= t) == y).mean() for t in grid]))])


def ece(y, p, bins=10):
    """Expected calibration error: average gap between predicted probability and observed rate."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def main():
    inv = Investigator()
    truth = inv.con.execute("""select case_id, count(*) n, avg(label) share
                               from cases join ground_truth using (txn_id) group by 1 order by 1""").df()
    truth["y"] = (truth.share >= 0.5).astype(int)
    truth["group"] = np.where(truth.n > 1, "ring", "lone alert") + np.where(truth.y == 1, ", laundering", ", not laundering")
    print(f"building features for {len(truth)} cases ...", flush=True)
    X = pd.DataFrame([case_features(inv, c) for c in truth.case_id])
    y = truth.y.values
    rule = (X.past_hit_rate >= 0.5).astype(int).values

    models = {
        "logistic (calibrated)": lambda: CalibratedClassifierCV(
            make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")),
            method="sigmoid", cv=3),
        "gradient boosting (calibrated)": lambda: CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                           class_weight="balanced", random_state=0), method="isotonic", cv=3),
    }
    # stratify on the 4 groups so every fold holds some innocent rings
    strata = truth.group.astype("category").cat.codes.values
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=7)
    results, oof_store = {}, {}
    for name, make in models.items():
        P, D = np.zeros((10, len(y))), np.zeros((10, len(y)))
        for k, (tr, te) in enumerate(cv.split(X, strata)):
            m = make().fit(X.iloc[tr], y[tr])
            p_tr = m.predict_proba(X.iloc[tr])[:, 1]
            t = best_threshold(y[tr], p_tr)
            P[k // 5, te] = m.predict_proba(X.iloc[te])[:, 1]
            D[k // 5, te] = P[k // 5, te] >= t
        acc_runs = (D == y).mean(1)
        p_mean = P.mean(0)
        dec = (D.mean(0) >= 0.5).astype(int)
        oof_store[name] = (p_mean, dec)
        results[name] = {
            "accuracy_mean_over_repeats": round(float(acc_runs.mean()), 3),
            "accuracy_std_over_repeats": round(float(acc_runs.std()), 3),
            "accuracy_95ci": wilson(int((dec == y).sum()), len(y)),
            "ROC_AUC": round(roc_auc_score(y, p_mean), 3), "brier": round(brier_score_loss(y, p_mean), 4),
            "ECE": round(ece(y, p_mean), 4),
            "SAR_precision": round(float(y[dec == 1].mean()), 3), "SAR_recall": round(float(dec[y == 1].mean()), 3),
            "by_group": {g: f"{int(((dec == y) & (truth.group == g)).sum())}/{int((truth.group == g).sum())}"
                         for g in sorted(truth.group.unique())},
        }
        print(name, json.dumps(results[name]), flush=True)
    results["rule (past hit rate >= 50%)"] = {
        "accuracy_mean_over_repeats": round(float((rule == y).mean()), 3),
        "accuracy_95ci": wilson(int((rule == y).sum()), len(y)),
        "SAR_precision": round(float(y[rule == 1].mean()), 3), "SAR_recall": round(float(rule[y == 1].mean()), 3),
        "by_group": {g: f"{int(((rule == y) & (truth.group == g)).sum())}/{int((truth.group == g).sum())}"
                     for g in sorted(truth.group.unique())},
    }
    # paired comparison, best model vs rule (exact McNemar)
    best = max(models, key=lambda n: results[n]["accuracy_mean_over_repeats"])
    dec = oof_store[best][1]
    b, c = int(((dec == y) & (rule != y)).sum()), int(((dec != y) & (rule == y)).sum())
    from math import comb
    p = min(1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c)) if b + c else 1.0
    results["paired_test"] = {"model": best, "model_right_rule_wrong": b, "rule_right_model_wrong": c,
                              "mcnemar_p": round(p, 5)}
    # what drives the decision: logistic coefficients (standardised), refit on all cases
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")).fit(X, y)
    coef = pd.Series(lr[-1].coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
    results["logistic_top_coefficients"] = coef.head(10).round(3).to_dict()
    results["n_cases"], results["features"] = len(y), list(X.columns)
    results["evaluation"] = "10 x repeated stratified 5-fold CV, out-of-fold, threshold chosen in training folds"

    Path("reports").mkdir(exist_ok=True)
    Path("reports/decision_model.json").write_text(json.dumps(results, indent=2))
    out = truth[["case_id", "group", "y"]].assign(rule=rule, model_p=oof_store[best][0].round(4), model=oof_store[best][1])
    out.to_csv("reports/decision_model_cases.csv", index=False)
    final = models[best]().fit(X, y)
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": list(X.columns), "threshold": best_threshold(y, final.predict_proba(X)[:, 1]),
                 "name": best}, "models/decision_model.joblib")
    print(json.dumps({k: results[k] for k in ("paired_test", "logistic_top_coefficients")}, indent=2))


if __name__ == "__main__":
    main()
