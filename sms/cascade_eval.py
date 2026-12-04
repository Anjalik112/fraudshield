"""Phase 2, Step 7: the cascade. MuRIL decides when it's confident; the LLM handles the rest.

Run (from C:\\personal\\fraudshield):   python sms\\cascade_eval.py
Needs the fine-tuned model (models/muril-scam-sms, or it downloads anjalik11/muril-scam-sms
from Hugging Face) and GROQ_API_KEY in .env.
Writes sms/results_cascade.json.

1. MuRIL scores every test message on this laptop's CPU (time is measured).
2. gpt-oss-120b answers every test message once; answers are cached in
   sms/llm_cache.json so threshold experiments cost nothing extra.
3. For each confidence threshold: messages below it go to the LLM. We report quality,
   the share sent to the LLM, and cost per 1,000 messages.
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from detector import LLM_MODEL, ScamDetector
from llm_zero_shot import PRICES, SCAM_TYPES, ask, load_env

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "llm_cache.json"
THRESHOLDS = [0.0, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.01]   # 0.0 = MuRIL only, 1.01 = LLM only
# Risk rule: a message MuRIL calls safe (normal/promo) that still contains a link or a phone
# number is checked by the LLM anyway. Missing a scam costs far more than one LLM call.
RISKY = re.compile(r"https?://|www\.|bit\.ly|tinyurl|wa\.me|t\.me|\b[\w-]+\.(in|com|xyz|top|app|click|co)\b|\[NUMBER\]|\d{10}", re.I)

load_env()
test = pd.read_csv(HERE / "test_sms.csv", encoding="utf-8-sig").fillna("")
texts, y = list(test["text"]), list(test["label"])

# 1. MuRIL on CPU
det = ScamDetector(use_llm=False)  # local models/muril-scam-sms, or the Hugging Face copy
det.probabilities(texts[:2])  # warm-up
t0 = time.perf_counter()
for t in texts:
    det.probabilities([t])
cpu_ms = (time.perf_counter() - t0) / len(texts) * 1000
muril = [det.from_muril(p) for p in det.probabilities(texts)]
print(f"MuRIL on this CPU: {cpu_ms:.0f} ms per message (one at a time)")

# 2. LLM answers, cached
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
todo = [t for t in texts if t not in cache]
if todo:
    print(f"asking {LLM_MODEL} about {len(todo)} messages (cached afterwards)...")
tokens_in = tokens_out = 0
for i, t in enumerate(todo, 1):
    out, ms, pi, po = ask(LLM_MODEL, t)
    cache[t] = {"label": str(out.get("label", "")).lower(), "scam_type": str(out.get("scam_type", "")).lower(),
                "reason": out.get("reason", ""), "tokens_in": pi, "tokens_out": po}
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\r  {i}/{len(todo)}", end="", flush=True)
    time.sleep(2.1)
if todo:
    print()
pin, pout = PRICES[LLM_MODEL]
llm_usd_per_msg = sum((cache[t]["tokens_in"] * pin + cache[t]["tokens_out"] * pout) / 1e6 for t in texts) / len(texts)
cpu_usd_per_msg = cpu_ms / 1000 / 3600 * 0.05   # a small cloud CPU at ~$0.05/hour

# 3. threshold sweep, with and without the risk rule
rows = []
scam_idx = [i for i, l in enumerate(y) if l == "scam"]
for th, risk_rule in [(th, False) for th in THRESHOLDS] + [(th, True) for th in (0.0, 0.95, 0.98)]:
    preds, types, routed = [], [], 0
    for t, m in zip(texts, muril):
        risky = risk_rule and m["label"] != "scam" and bool(RISKY.search(t))
        if (m["confidence"] < th or risky) and cache[t]["label"] in ("scam", "promo", "normal"):
            routed += 1
            preds.append(cache[t]["label"])
            st = cache[t]["scam_type"]
            types.append(st if st in SCAM_TYPES else "other")
        else:
            preds.append(m["label"]); types.append(m["scam_type"] or "other")
    rows.append({
        "threshold": ("MuRIL only" if th == 0 else ("LLM only" if th > 1 else th)) + (" + risk rule" if risk_rule else "") if isinstance(th, float) and (th == 0 or th > 1) else (f"{th}" + (" + risk rule" if risk_rule else "")),
        "sent_to_llm": f"{routed / len(texts):.0%}",
        "label_macro_f1": round(float(f1_score(y, preds, average="macro")), 3),
        "scam_recall": round(sum(preds[i] == "scam" for i in scam_idx) / len(scam_idx), 3),
        "normal_flagged_as_scam": sum(p == "scam" and l == "normal" for p, l in zip(preds, y)),
        "scam_type_macro_f1": round(float(f1_score([test["scam_type"][i] for i in scam_idx],
                                                   [types[i] for i in scam_idx], average="macro")), 3),
        "usd_per_1000_messages": round(1000 * (cpu_usd_per_msg + routed / len(texts) * llm_usd_per_msg), 4),
    })

table = pd.DataFrame(rows).set_index("threshold")
print("\n=== Cascade: MuRIL first, LLM below the confidence threshold ===")
print(table.to_string())
print("\nMuRIL's mistakes and how confident it was:")
for m, t, l in zip(muril, texts, y):
    if m["label"] != l:
        print(f"  {m['confidence']:.3f}  MuRIL says {m['label']:<6} (true {l:<6}) | {t[:80]}")
print("\nThe 5 messages MuRIL was least sure about:")
for m, t, l in sorted(zip(muril, texts, y), key=lambda x: x[0]["confidence"])[:5]:
    print(f"  {m['confidence']:.3f}  MuRIL says {m['label']:<6} (true {l:<6}) | {t[:80]}")

(HERE / "results_cascade.json").write_text(json.dumps(
    {"muril_cpu_ms_per_message": round(cpu_ms, 1), "llm_model": LLM_MODEL,
     "llm_usd_per_message": llm_usd_per_msg, "sweep": rows}, indent=2))
print("\nSaved sms/results_cascade.json")
