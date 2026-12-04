"""Phase 2, Step 6: is fine-tuning worth it? Compare MuRIL with big LLMs (no training).

Run (from C:\\personal\\fraudshield):   python sms\\llm_zero_shot.py
Needs GROQ_API_KEY in .env. Writes sms/results_llm.json and prints a comparison with
sms/results_baseline.json and sms/results_muril.json.

Each LLM gets the same 61 test messages with a description of the classes (zero-shot:
no examples, no training) and must answer in JSON. We measure quality, latency per
message and cost per 1,000 messages from the token counts Groq reports.
"""
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# USD per 1M tokens (input, output). Groq's list prices as reported on Dec 1, 2026;
# check https://groq.com/pricing and update if they change.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}
# MuRIL cost estimate: a T4 GPU rented at ~$0.35/hour, at the measured ms per message
T4_USD_PER_HOUR = 0.35

SCAM_TYPES = ["kyc", "prize", "job", "loan", "delivery", "bill", "investment", "account_block", "other"]
PROMPT = """Classify this SMS received in India. Labels:
- scam: tries to steal money or data (fake KYC/account block, prize, job fee, instant loan fee,
  parcel fee, electricity cut, fake investment, impersonation, asks for OTP or payment via link/number)
- promo: genuine advertising or offers from a business
- normal: genuine transactional or personal message (OTP, bank alert, delivery update, chat)
If scam, scam_type is one of: {types}. Otherwise scam_type is "".
Return JSON only: {{"label": "...", "scam_type": "...", "reason": "<10 words max>"}}

SMS: {sms}"""


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def ask(model, sms):
    for attempt in range(5):
        t0 = time.perf_counter()
        r = requests.post(
            os.getenv("GROQ_BASEURL", "https://api.groq.com/openai/v1") + "/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={"model": model, "temperature": 0, "reasoning_effort": "low",
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "user", "content": PROMPT.format(types=", ".join(SCAM_TYPES), sms=sms)}]},
            timeout=60,
        )
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code == 429:
            time.sleep(float(r.headers.get("retry-after", 10)))
            continue
        if r.status_code != 200:
            return {"label": "error", "scam_type": "", "reason": f"HTTP {r.status_code}"}, ms, 0, 0
        body = r.json()
        text = body["choices"][0]["message"]["content"] or ""
        m = re.search(r"\{.*\}", text, re.S)
        try:
            out = json.loads(m.group(0)) if m else {}
        except ValueError:
            out = {}
        u = body.get("usage", {})
        return out, ms, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    return {"label": "error", "scam_type": "", "reason": "rate limited"}, 0, 0, 0


def main():
    load_env()
    test = pd.read_csv(HERE / "test_sms.csv", encoding="utf-8-sig").fillna("")
    y = list(test["label"])
    results = {}
    for model in PRICES:
        print(f"\n=== {model} ({len(test)} messages) ===")
        preds, types, lat, tin, tout, mistakes = [], [], [], 0, 0, []
        for i, sms in enumerate(test["text"], 1):
            out, ms, pi, po = ask(model, sms)
            label = str(out.get("label", "")).strip().lower()
            label = label if label in ("scam", "promo", "normal") else "normal"
            preds.append(label)
            types.append(str(out.get("scam_type", "")).strip().lower())
            lat.append(ms); tin += pi; tout += po
            if label != y[i - 1]:
                mistakes.append(f"  [{y[i - 1]} -> {label}] {sms[:90]}  ({out.get('reason', '')})")
            print(f"\r  {i}/{len(test)}", end="", flush=True)
            time.sleep(2.1)  # free tier: 30 requests per minute
        print()
        scam = test["label"] == "scam"
        st_true = list(test.loc[scam, "scam_type"])
        st_pred = [t if t in SCAM_TYPES else "other" for t, s in zip(types, scam) if s]
        pin, pout = PRICES[model]
        cost_per_1k = (tin * pin + tout * pout) / 1e6 / len(test) * 1000
        res = {
            "label_macro_f1": round(float(f1_score(y, preds, average="macro")), 3),
            "scam_recall": round(float(sum(p == "scam" for p, t in zip(preds, y) if t == "scam") / scam.sum()), 3),
            "normal_flagged_as_scam": int(sum(p == "scam" and t == "normal" for p, t in zip(preds, y))),
            "scam_type_macro_f1": round(float(f1_score(st_true, st_pred, average="macro")), 3),
            "median_ms_per_message": round(float(pd.Series(lat).median()), 0),
            "avg_tokens_per_message": round((tin + tout) / len(test)),
            "usd_per_1000_messages": round(cost_per_1k, 4),
        }
        results[model] = res
        print(res)
        print("Mistakes:", *mistakes, sep="\n") if mistakes else print("No mistakes")

    (HERE / "results_llm.json").write_text(json.dumps(results, indent=2))

    # ---------- comparison table
    rows = {}
    for name, file in (("TF-IDF baseline", "results_baseline.json"), ("MuRIL fine-tuned", "results_muril.json")):
        f = HERE / file
        if f.exists():
            rows[name] = json.loads(f.read_text())
    if "MuRIL fine-tuned" in rows and "ms_per_message" in rows["MuRIL fine-tuned"]:
        ms = rows["MuRIL fine-tuned"]["ms_per_message"]
        rows["MuRIL fine-tuned"]["median_ms_per_message"] = ms
        rows["MuRIL fine-tuned"]["usd_per_1000_messages"] = round(ms / 1000 * 1000 / 3600 * T4_USD_PER_HOUR, 4)
    for m, r in results.items():
        rows[m.split("/")[-1] + " (zero-shot)"] = r
    cols = ["label_macro_f1", "scam_recall", "normal_flagged_as_scam", "scam_type_macro_f1",
            "median_ms_per_message", "usd_per_1000_messages"]
    table = pd.DataFrame(rows).T.reindex(columns=cols)
    print("\n=== Comparison on the same 61 test messages ===")
    print(table.to_string())
    print("\nMuRIL cost assumes a T4 GPU at $0.35/hour; latency is GPU time per message.")
    print("LLM latency includes the network round trip to Groq.")


if __name__ == "__main__":
    main()
