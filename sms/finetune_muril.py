# Phase 2, Step 4 (v2): fine-tune MuRIL on Kaggle's GPU, and test on WRITTEN and REAL messages
#
# v2: TRAIN_FILE picks the training set (train_sms_v2.csv adds real scam reports and real genuine SMS,
# see sms/build_train_v2.py). Every run is scored on BOTH test sets: the 61 written messages
# (test_sms.csv) and 418 real messages (test_sms_real.csv), so v1 and v2 compare directly.
#
# MuRIL is Google's BERT model trained on 17 Indian languages, including Hindi written in
# English letters (transliterated), which makes it a strong fit for Hinglish SMS.
#
# One model predicts 11 classes at once: normal, promo, and scam_<type> for the 9 scam
# types. From that we get both answers: scam / promo / normal, and which kind of scam.

import os
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MODEL_NAME = os.getenv("MODEL_NAME", "google/muril-base-cased")
DATA_DIR = os.getenv("DATA_DIR", "/kaggle/input")   # searched for the 2 CSVs
OUT_DIR = os.getenv("OUT_DIR", "/kaggle/working/muril-scam-sms")
TRAIN_FILE = os.getenv("TRAIN_FILE", "train_sms_v2.csv")
EPOCHS, BATCH, LR, MAX_LEN = int(os.getenv("EPOCHS", 10)), 32, float(os.getenv("LR", 5e-5)), 128
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| model:", MODEL_NAME)

# ---------------- data
def find(name):
    for root, _, files in os.walk(DATA_DIR):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(f"{name} not found under {DATA_DIR}")

train_df = pd.read_csv(find(TRAIN_FILE), encoding="utf-8-sig").fillna("")
test_df = pd.read_csv(find("test_sms.csv"), encoding="utf-8-sig").fillna("")
real_df = pd.read_csv(find("test_sms_real.csv"), encoding="utf-8-sig").fillna("")
print("training file:", TRAIN_FILE, len(train_df), "messages")

def to_class(r):
    return f"scam_{r['scam_type']}" if r["label"] == "scam" else r["label"]

train_df["y"] = train_df.apply(to_class, axis=1)
test_df["y"] = test_df.apply(to_class, axis=1)
real_df["y"] = real_df.apply(to_class, axis=1)
classes = sorted(train_df["y"].unique())
c2i = {c: i for i, c in enumerate(classes)}
print("classes:", classes)

# 10% of train for validation (model selection). The test set is used once, at the end.
tr, va = train_test_split(train_df, test_size=0.1, stratify=train_df["y"], random_state=SEED)
print(f"train {len(tr):,} | valid {len(va):,} | test {len(test_df):,}")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def loader(df, shuffle):
    enc = tok(list(df["text"]), truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
    y = torch.tensor([c2i.get(c, -100) for c in df["y"]])
    ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"], y)
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle)

dl_tr, dl_va, dl_te = loader(tr, True), loader(va, False), loader(test_df, False)

# ---------------- model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(classes),
    id2label={i: c for c, i in c2i.items()}, label2id=c2i, ignore_mismatched_sizes=True,
).to(device)

# class weights: rare classes (promo, each scam type) count more, like class_weight="balanced"
counts = tr["y"].value_counts().reindex(classes).values
weights = torch.tensor(len(tr) / (len(classes) * counts), dtype=torch.float, device=device)
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * len(dl_tr)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

def predict(dl):
    model.eval(); preds, probs = [], []
    with torch.no_grad():
        for ids, mask, _ in dl:
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            p = torch.softmax(logits.float(), -1).cpu().numpy()
            probs.append(p); preds += list(p.argmax(-1))
    return np.array(preds), np.concatenate(probs)

best_f1, best_state = -1, None
for epoch in range(1, EPOCHS + 1):
    model.train(); t0, total = time.time(), 0.0
    for ids, mask, y in dl_tr:
        opt.zero_grad()
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        loss = loss_fn(logits.float(), y.to(device))
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        total += loss.item()
    pv, _ = predict(dl_va)
    f1 = f1_score([c2i[c] for c in va["y"]], pv, average="macro")
    print(f"epoch {epoch}: train loss {total / len(dl_tr):.4f} | valid macro-F1 {f1:.4f} | {time.time() - t0:.0f}s")
    if f1 > best_f1:
        best_f1 = f1
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)

# ---------------- test (once)
pt, probs = predict(dl_te)
pred_cls = [classes[i] for i in pt]
pred_label = ["scam" if c.startswith("scam_") else c for c in pred_cls]
true_label = list(test_df["label"])
labels = ["scam", "promo", "normal"]
print("\n=== TEST 1. label: scam / promo / normal ===")
print(classification_report(true_label, pred_label, labels=labels, digits=3, zero_division=0))
print(pd.DataFrame(confusion_matrix(true_label, pred_label, labels=labels),
                   index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels]).to_string())
t = test_df.assign(pred=pred_label)
print("\nBy language (accuracy):")
for lang, g in t.groupby("language"):
    print(f"  {lang:<9} {(g['pred'] == g['label']).mean():.3f}  ({len(g)} messages)")
print("\nMistakes:")
for text, y, p in zip(test_df["text"], true_label, pred_label):
    if y != p:
        print(f"  [{y} -> predicted {p}] {text[:110]}")

scam_mask = test_df["label"] == "scam"
st_true = list(test_df.loc[scam_mask, "y"])
st_pred = [c if c.startswith("scam_") else "scam_other" for c, m in zip(pred_cls, scam_mask) if m]
print("\n=== TEST 2. scam type (scams only) ===")
print(classification_report(st_true, st_pred, digits=3, zero_division=0))

# speed: messages per second on this GPU, one at a time (like a live API)
model.eval(); sample = list(test_df["text"][:50]); t0 = time.time()
with torch.no_grad():
    for s in sample:
        e = tok(s, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        model(**e)
ms_per_msg = (time.time() - t0) / len(sample) * 1000

# ---------------- temperature scaling on the validation split (one number, fitted once)
_, pv_probs = predict(dl_va)
yv = np.array([c2i[c] for c in va["y"]])
logp = np.log(np.clip(pv_probs, 1e-9, 1))
def nll(T):
    z = logp / T; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    return -np.mean(np.log(p[np.arange(len(yv)), yv] + 1e-12))
T_best = min(np.arange(0.3, 3.01, 0.01), key=nll)
print(f"temperature T = {T_best:.2f}")

# ---------------- REAL messages (once)
def label_scores(df, probs_):
    z = np.log(np.clip(probs_, 1e-9, 1)) / T_best; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    pc = [classes[i] for i in p.argmax(1)]
    pl = ["scam" if c.startswith("scam_") else c for c in pc]
    yl = list(df["label"])
    sc = [i for i, l in enumerate(yl) if l == "scam"]
    by_type = {st: f"{sum(pl[i] == 'scam' for i in sc if df['scam_type'].iloc[i] == st)}/{sum(1 for i in sc if df['scam_type'].iloc[i] == st)}"
               for st in sorted(set(df.loc[df.label == "scam", "scam_type"]))}
    conf = np.array([p[i, [c2i[c] for c in classes if (c.startswith("scam_") if pl[i] == "scam" else c == pl[i])]].sum() for i in range(len(pl))])
    wrong = np.array([a != b for a, b in zip(pl, yl)])
    return {"macro_f1": round(float(f1_score(yl, pl, average="macro")), 3),
            "scam_recall": round(float(np.mean([pl[i] == "scam" for i in sc])), 3),
            "genuine_flagged_as_scam": int(sum(a == "scam" and b == "normal" for a, b in zip(pl, yl))),
            "promo_flagged_as_scam": int(sum(a == "scam" and b == "promo" for a, b in zip(pl, yl))),
            "scams_caught_by_type": by_type,
            "mean_confidence_when_wrong": round(float(conf[wrong].mean()), 3) if wrong.any() else None}, pl

dl_real = loader(real_df, False)
_, real_probs = predict(dl_real)
real_res, real_pred = label_scores(real_df, real_probs)
print("\n=== REAL messages (418) ===", json.dumps(real_res, indent=1))
for text, y, p in zip(real_df["text"], real_df["label"], real_pred):
    if y != p:
        print(f"  [{y} -> {p}] {text[:100]}")

results = {
    "model": MODEL_NAME,
    "label_macro_f1": round(float(f1_score(true_label, pred_label, average="macro")), 3),
    "scam_recall": round(float(np.mean([p == "scam" for p, y in zip(pred_label, true_label) if y == "scam"])), 3),
    "normal_flagged_as_scam": int(sum(p == "scam" and y == "normal" for p, y in zip(pred_label, true_label))),
    "scam_type_macro_f1": round(float(f1_score(st_true, st_pred, average="macro")), 3),
    "valid_macro_f1_11_classes": round(float(best_f1), 3),
    "ms_per_message": round(ms_per_msg, 1),
    "device": device,
    "train_file": TRAIN_FILE,
    "temperature": round(float(T_best), 2),
    "real_test": real_res,
}
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
json.dump(results, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=2)
json.dump({"temperature": round(float(T_best), 2)}, open(os.path.join(OUT_DIR, "calibration.json"), "w"))
print("\nResults:", results)
print("Model saved to", OUT_DIR)
