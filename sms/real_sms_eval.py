"""Evaluate the SMS detector on REAL messages (sms/test_sms_real.csv, built by sms/make_real_test.py).

Run from the project folder (needs models/muril-scam-sms and GROQ_API_KEY in .env):
    python sms/real_sms_eval.py              MuRIL, MuRIL + risk rule (LLM only for risky messages), TF-IDF
    python sms/real_sms_eval.py --llm-all    also gpt-oss-120b on every message (~420 calls, ~15 min, cached)
    python sms/real_sms_eval.py --model models/muril-scam-sms-v2 --tag v2     score another MuRIL (results_real_v2.json)
Routing variants (LLM answers are cached in sms/llm_cache.json, so re-runs are free):
  risk rule     MuRIL says safe, but the text has a link or number   -> LLM decides   (catches missed scams)
  confirm       MuRIL says scam                                        -> LLM confirms  (cuts false alarms)
  two-sided     both of the above
Writes sms/results_real.json and prints MuRIL's mistakes.

Same models, same rules as on the 61 written messages, so the two results compare directly.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from detector import LLM_MODEL, ScamDetector
from llm_zero_shot import SCAM_TYPES, ask, load_env

HERE = Path(__file__).resolve().parent
CACHE = HERE / "llm_cache.json"
RISKY = re.compile(r"https?://|www\.|bit\.ly|tinyurl|wa\.me|t\.me|\b[\w-]+\.(in|com|xyz|top|app|click|co)\b|\[NUMBER\]|\d{10}", re.I)

ap = argparse.ArgumentParser()
ap.add_argument("--llm-all", action="store_true")
ap.add_argument("--test", default=str(HERE / "test_sms_real.csv"))
ap.add_argument("--model", default=None, help="MuRIL folder; default models/muril-scam-sms")
ap.add_argument("--tag", default="", help="suffix for the results file, e.g. v2")
args = ap.parse_args()
load_env()
test = pd.read_csv(args.test, encoding="utf-8-sig").fillna("")
texts, y = list(test.text), list(test.label)
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def llm(t):
    if t not in cache:
        for attempt in range(5):   # network hiccups (connection reset) should not end a 15-minute run
            try:
                out, ms, pi, po = ask(LLM_MODEL, t)
                break
            except (OSError, requests.exceptions.RequestException) as e:
                if attempt == 4:
                    raise
                print(f"  (network error, retrying in {10 * (attempt + 1)}s: {type(e).__name__})", flush=True)
                time.sleep(10 * (attempt + 1))
        cache[t] = {"label": str(out.get("label", "")).lower(), "scam_type": str(out.get("scam_type", "")).lower(),
                    "reason": out.get("reason", ""), "tokens_in": pi, "tokens_out": po}
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        time.sleep(2.1)   # Groq free tier: ~8k tokens a minute
    return cache[t]


def score(name, preds, types=None, routed=None):
    scam_i = [i for i, l in enumerate(y) if l == "scam"]
    by_type = {}
    for st in sorted(set(test.scam_type[test.label == "scam"])):
        idx = [i for i in scam_i if test.scam_type[i] == st]
        by_type[st] = f"{sum(preds[i] == 'scam' for i in idx)}/{len(idx)}"
    src = {s: round(float(sum(preds[i] == y[i] for i in g.index) / len(g)), 3) for s, g in test.groupby("source")}
    r = {"model": name, "macro_f1": round(float(f1_score(y, preds, average="macro")), 3),
         "scam_recall": round(sum(preds[i] == "scam" for i in scam_i) / len(scam_i), 3),
         "scam_precision": round(sum(y[i] == "scam" for i, p in enumerate(preds) if p == "scam") / max(sum(p == "scam" for p in preds), 1), 3),
         "genuine_flagged_as_scam": sum(p == "scam" and l == "normal" for p, l in zip(preds, y)),
         "accuracy_by_source": src, "scams_caught_by_type": by_type}
    if routed is not None:
        r["sent_to_llm"] = f"{routed / len(texts):.0%}"
    if types is not None:
        tt = [test.scam_type[i] for i in scam_i if preds[i] == "scam"]
        pt = [types[i] for i in scam_i if preds[i] == "scam"]
        r["scam_type_accuracy_on_caught"] = round(sum(a == b for a, b in zip(tt, pt)) / max(len(tt), 1), 3)
    print(f"{name:<34} macro-F1 {r['macro_f1']:.3f}  scam recall {r['scam_recall']:.3f}  "
          f"false alarms {r['genuine_flagged_as_scam']}" + (f"  to LLM {r['sent_to_llm']}" if routed is not None else ""))
    return r


results = []
# TF-IDF baseline (same settings as sms/baseline.py)
train = pd.read_csv(HERE / "train_sms.csv", encoding="utf-8-sig").fillna("")
tf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                   LogisticRegression(max_iter=2000, class_weight="balanced", C=5.0)).fit(train.text, train.label)
results.append(score("TF-IDF + logistic regression", list(tf.predict(texts))))

# MuRIL alone
det = ScamDetector(model_dir=args.model, use_llm=False)
muril = [det.from_muril(p) for p in det.probabilities(texts)]
results.append(score("MuRIL fine-tuned", [m["label"] for m in muril], [m["scam_type"] or "other" for m in muril]))

def routed_run(name, route):
    """route(text, muril) -> True when the LLM decides this message."""
    preds, types, routed = [], [], 0
    for t, m in zip(texts, muril):
        if route(t, m):
            a = llm(t)
            if a["label"] in ("scam", "promo", "normal"):
                routed += 1
                preds.append(a["label"])
                types.append(a["scam_type"] if a["scam_type"] in SCAM_TYPES else "other")
                continue
        preds.append(m["label"])
        types.append(m["scam_type"] or "other")
    return score(name, preds, types, routed)


risky = lambda t, m: m["label"] != "scam" and bool(RISKY.search(t))  # noqa: E731
confirm = lambda t, m: m["label"] == "scam"  # noqa: E731
results.append(routed_run("MuRIL + risk rule -> gpt-oss-120b", risky))
results.append(routed_run("MuRIL + LLM confirms scams", confirm))
results.append(routed_run("MuRIL + two-sided routing", lambda t, m: risky(t, m) or confirm(t, m)))

if args.llm_all:
    ans = [llm(t) for t in texts]
    results.append(score("gpt-oss-120b on every message", [a["label"] if a["label"] in ("scam", "promo", "normal") else "normal" for a in ans],
                         [a["scam_type"] for a in ans], len(texts)))

out = {"test_set": f"{len(texts)} real SMS: " + ", ".join(f"{k} {v}" for k, v in test.label.value_counts().items()),
       "sources": test.source.value_counts().to_dict(), "results": results}
out["muril_model"] = args.model or "models/muril-scam-sms"
(HERE / f"results_real{'_' + args.tag if args.tag else ''}.json").write_text(json.dumps(out, indent=2))
print("\nMuRIL's mistakes:")
for m, t, l in zip(muril, texts, y):
    if m["label"] != l:
        print(f"  {m['confidence']:.2f}  MuRIL {m['label']:<6} true {l:<6} | {t[:90]}")
print(f"\nSaved sms/results_real{'_' + args.tag if args.tag else ''}.json")
