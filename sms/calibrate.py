"""Phase 2, Step 8: calibrate MuRIL's confidence (temperature scaling).

Run (from C:\\personal\\fraudshield):   python sms\\calibrate.py
Writes models/muril-scam-sms/calibration.json, which detector.py then uses automatically.

The cascade showed MuRIL's confidence is squeezed: it was right on every promo but only
~0.85 sure, so a 0.9 threshold sent 49% of messages to the expensive LLM. Training with
class weights tends to do this. Temperature scaling fixes it without retraining: divide
the scores by one number T, chosen so that "90% confident" really means right ~90% of the
time. T is fitted on the VALIDATION split (the same 10% held out during training on
Kaggle), never on the test set.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from detector import ScamDetector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def to_class(r):
    return f"scam_{r['scam_type']}" if r["label"] == "scam" else r["label"]


def softmax(z):
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def nll(logits, y, t):
    p = softmax(logits / t)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def ece(probs, y, bins=10):
    """Expected calibration error: average gap between confidence and accuracy."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total


det = ScamDetector(use_llm=False)
c2i = {c: i for i, c in enumerate(det.classes)}

# the same validation split as finetune_muril.py (same file, seed and stratification)
train = pd.read_csv(HERE / "train_sms.csv", encoding="utf-8-sig").fillna("")
train["y"] = train.apply(to_class, axis=1)
_, va = train_test_split(train, test_size=0.1, stratify=train["y"], random_state=42)
test = pd.read_csv(HERE / "test_sms.csv", encoding="utf-8-sig").fillna("")
test["y"] = test.apply(to_class, axis=1)
print(f"validation {len(va)} messages (fit T) | test {len(test)} messages (check only)")

lv, yv = det.logits(list(va["text"])), va["y"].map(c2i).values
lt, yt = det.logits(list(test["text"])), test["y"].map(c2i).values

grid = np.round(np.arange(0.05, 3.001, 0.01), 2)
best_t = float(grid[np.argmin([nll(lv, yv, t) for t in grid])])

print(f"\nbest temperature T = {best_t}  (T < 1 sharpens confidence, T > 1 softens it)")
print(f"{'':<22}{'T = 1.0':>10}{f'T = {best_t}':>12}")
for name, l, y in (("validation ECE", lv, yv), ("test ECE", lt, yt)):
    print(f"{name:<22}{ece(softmax(l), y):>10.3f}{ece(softmax(l / best_t), y):>12.3f}")
for name, l in (("valid mean confidence", lv), ("test mean confidence", lt)):
    print(f"{name:<22}{softmax(l).max(1).mean():>10.3f}{softmax(l / best_t).max(1).mean():>12.3f}")
print("(lower ECE = confidence matches accuracy better; accuracy itself doesn't change)")

out = ROOT / "models" / "muril-scam-sms" / "calibration.json"
if out.parent.exists():
    out.write_text(json.dumps({"temperature": best_t, "fitted_on": "validation split of train_sms.csv",
                               "valid_ece_before": round(ece(softmax(lv), yv), 4),
                               "valid_ece_after": round(ece(softmax(lv / best_t), yv), 4)}, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}. Now run: python sms\\cascade_eval.py")
