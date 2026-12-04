"""Phase 2, Step 3: a simple baseline before any fine-tuning.

Run (from C:\\personal\\fraudshield):   python sms\\baseline.py
Reads sms/train_sms.csv and sms/test_sms.csv, writes sms/results_baseline.json.

TF-IDF on character n-grams + logistic regression. Character n-grams (pieces of 2-5
letters) work for English, Hinglish and Hindi alike, and catch spelling tricks like
"K.Y.C" or "acc0unt". A fine-tuned model has to beat this to be worth its cost.

Two tasks:
1. label: scam / promo / normal
2. scam_type: kyc / prize / job / ... (only for scams)
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
train = pd.read_csv(HERE / "train_sms.csv", encoding="utf-8-sig").fillna("")
test = pd.read_csv(HERE / "test_sms.csv", encoding="utf-8-sig").fillna("")
print(f"train {len(train):,} messages | test {len(test):,} messages "
      f"(test source: {', '.join(test['source'].unique())})")


def model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0),
    )


results = {}

# ---------- 1. scam / promo / normal
print("\n=== 1. label: scam / promo / normal ===")
m = model().fit(train["text"], train["label"])
pred = m.predict(test["text"])
labels = ["scam", "promo", "normal"]
print(classification_report(test["label"], pred, labels=labels, digits=3, zero_division=0))
cm = pd.DataFrame(confusion_matrix(test["label"], pred, labels=labels),
                  index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels])
print(cm.to_string())
results["label_macro_f1"] = round(float(f1_score(test["label"], pred, average="macro")), 3)
results["scam_recall"] = round(float(((pred == "scam") & (test["label"] == "scam")).sum() / max((test["label"] == "scam").sum(), 1)), 3)
results["normal_flagged_as_scam"] = int(((pred == "scam") & (test["label"] == "normal")).sum())

print("\nBy language (accuracy):")
for lang, g in test.assign(pred=pred).groupby("language"):
    print(f"  {lang:<9} {(g['pred'] == g['label']).mean():.3f}  ({len(g)} messages)")

print("\nMistakes:")
for t, y, p in zip(test["text"], test["label"], pred):
    if y != p:
        print(f"  [{y} -> predicted {p}] {t[:110]}")

# ---------- 2. scam type
print("\n=== 2. scam_type (scams only) ===")
tr_s, te_s = train[train["label"] == "scam"], test[test["label"] == "scam"]
m2 = model().fit(tr_s["text"], tr_s["scam_type"])
pred2 = m2.predict(te_s["text"])
print(classification_report(te_s["scam_type"], pred2, digits=3, zero_division=0))
results["scam_type_macro_f1"] = round(float(f1_score(te_s["scam_type"], pred2, average="macro")), 3)

(HERE / "results_baseline.json").write_text(json.dumps(results, indent=2))
print("Saved sms/results_baseline.json:", results)
